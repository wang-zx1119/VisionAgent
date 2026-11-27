import json

import httpx
import pytest

from visionagent.config import Endpoint
from visionagent.providers import CompatibleProvider, ProviderError


def test_streaming_function_arguments_and_token_cost(monkeypatch):
    calls = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1",
          "function": {"name": "detect_objects", "arguments": '{"thresh'}}]}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'old":0.5}'}}]},
                      "finish_reason": "tool_calls"}]},
        {"usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}, "choices": []},
    ]
    text = ("data: " + json.dumps({"choices": [{"delta": {"content": "Report"}, "finish_reason": "stop"}]})
            + "\n\ndata: [DONE]\n\n")
    seen = []

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer synthetic-test"
        seen.append(json.loads(request.content))
        if len(seen) > 1:
            return httpx.Response(200, text=text)
        return httpx.Response(200, text="".join("data: " + json.dumps(item) + "\n\n" for item in calls) +
                              "data: [DONE]\n\n")

    endpoint = Endpoint(base_url="https://mock.invalid/v1", model="fixture", api_key="synthetic-test",
                        input_rate=1, output_rate=3)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        provider = CompatibleProvider(endpoint, timeout=5, retries=0)
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "Detect"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
        ]}]
        plan = provider.complete(messages, [{"type": "function", "function": {"name": "detect_objects"}}],
                                 lambda _: None, lambda: None)
        assert json.loads(plan.calls[0].arguments) == {"threshold": 0.5}
        assert plan.usage["estimated_usd"] == 0.00005
        assert seen[0]["tool_choice"] == "auto" and seen[0]["messages"] == messages
        messages.extend([{"role": "assistant", "tool_calls": [plan.calls[0].message()]},
                         {"role": "tool", "tool_call_id": "call_1", "content": "Structured result"}])
        chunks = []
        assert provider.complete(messages, [], chunks.append, lambda: None).text == "Report"
        assert chunks == ["Report"]
        assert seen[1]["messages"][-1]["tool_call_id"] == "call_1"


def test_bounded_retry_and_no_provider_response_body_leak(monkeypatch):
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(429, text="sensitive diagnostic text")

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        provider = CompatibleProvider(Endpoint(base_url="https://mock.invalid/v1", model="fixture"), 10, 1)
        with pytest.raises(ProviderError, match="^Model provider returned HTTP 429"):
            provider.complete([], [], lambda _: None, lambda: None)
    assert len(attempts) == 2
