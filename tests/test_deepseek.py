import json

import httpx
import pytest
from pydantic import ValidationError

from visionagent.api_ledger import BudgetExhausted, Ledger
from visionagent.config import Endpoint
from visionagent.preferences import Connection
from visionagent.providers import CompatibleProvider, ProviderError


def deepseek():
    return Endpoint(base_url="https://api.deepseek.com", model="deepseek-flash", thinking=True, api_key="test-key")


def sse(*chunks):
    return "".join("data: "+json.dumps(chunk)+"\n\n" for chunk in chunks)+"data: [DONE]\n\n"


def test_reasoning_is_replayed_only_via_tool_protocol_and_usage_is_metered(monkeypatch, tmp_path):
    requests = []
    usage = {"prompt_tokens": 200, "completion_tokens": 50, "total_tokens": 250,
             "prompt_cache_hit_tokens": 160, "prompt_cache_miss_tokens": 40,
             "completion_tokens_details": {"reasoning_tokens": 25}}

    def reply(request):
        requests.append(json.loads(request.content))
        if len(requests)==1:
            return httpx.Response(200, text=sse(
                {"id":"fixture-1","choices":[{"delta":{"reasoning_content":"internal state"}}]},
                {"choices":[{"delta":{"tool_calls":[
                    {"index":0,"id":"call_a","function":{"name":"probe","arguments":"{}"}},
                    {"index":1,"id":"call_b","function":{"name":"probe","arguments":'{"value":"b"}'}}]},
                    "finish_reason":"tool_calls"}]},
                {"usage":usage}))
        return httpx.Response(200, text=sse(
            {"choices":[{"delta":{"content":"Grounded result"},"finish_reason":"stop"}]}, {"usage":usage}))

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        ledger = Ledger(tmp_path/"usage.sqlite3", "pilot")
        provider = CompatibleProvider(deepseek(), 5, 0, ledger)
        tools = [{"type":"function","function":{"name":"probe"}}]
        history = [{"role":"user","content":"verify"}]
        emitted = []
        first = provider.complete(history, tools, emitted.append, lambda: None)
        assert not emitted and "internal state" not in repr(first)
        history.append(first.assistant_message())
        history += [{"role":"tool","tool_call_id":call.id,"content":"result"} for call in first.calls]
        provider.complete(history, tools, emitted.append, lambda: None)
        assert requests[0]["thinking"] == {"type":"enabled"}
        assert requests[1]["messages"][1]["reasoning_content"] == "internal state"
        assert requests[1]["messages"][-1]["tool_call_id"] == "call_b"
        assert emitted == ["Grounded result"]
        assert first.usage["reasoning_tokens"] == 25
        evidence = ledger.summary()
        assert evidence["requests"] == 2 and evidence["with_metered_usage"] == 2
        assert evidence["estimated_or_reserved_cny"] == pytest.approx(0.0009728)
        assert "internal state" not in json.dumps(evidence)


@pytest.mark.parametrize("code,retries,attempts", [(400,2,1),(401,2,1),(402,2,1),(429,1,2),(503,1,2)])
def test_errors_redacted_and_budget_reservation_survives(monkeypatch, tmp_path, code, retries, attempts):
    def reply(request):
        return httpx.Response(code, text="diagnostic contains private content")

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        monkeypatch.setattr(httpx, "stream", client.stream)
        ledger = Ledger(tmp_path/"usage.sqlite3", "debug")
        provider = CompatibleProvider(deepseek(), 8, retries, ledger)
        with pytest.raises(ProviderError, match=f"HTTP {code}") as failure:
            provider.complete([], [], lambda _: None, lambda: None)
        assert "private content" not in str(failure.value)
        rows = ledger.summary()["entries"]
        assert len(rows) == attempts
        assert all(row["usage"] is None and row["charged_cny"]==row["reserved_cny"] for row in rows)


def test_budget_raises_before_transport_and_endpoint_scope(tmp_path, monkeypatch):
    ledger = Ledger(tmp_path/"usage.sqlite3", "pilot")
    with pytest.raises(BudgetExhausted):
        ledger.reserve(deepseek(), [{"role":"user","content":"p"*1_500_001}], [], 500, 0)
    with pytest.raises(ValueError, match="new API key"):
        Connection(base_url="https://other.invalid", model="next").endpoint(deepseek())
    with pytest.raises(ValidationError):
        Connection(base_url="https://169.254.169.254", model="blocked")
