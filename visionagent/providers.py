import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic, sleep
from typing import Callable, Protocol

import httpx

from .api_ledger import BudgetExhausted, cny_usage
from .config import Endpoint


class ProviderError(RuntimeError):
    pass


@dataclass
class Call:
    id: str
    name: str = ""
    arguments: str = ""

    def message(self) -> dict:
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}


@dataclass
class Turn:
    text: str = ""
    calls: list[Call] = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    reasoning: str = field(default="", repr=False)

    def assistant_message(self):
        message = {"role": "assistant", "content": self.text or None}
        if self.calls:
            message["tool_calls"] = [call.message() for call in self.calls]
        if self.reasoning:
            message["reasoning_content"] = self.reasoning
        return message


class Provider(Protocol):
    def complete(self, messages: list[dict], tools: list[dict], emit: Callable[[str], None],
                 check: Callable[[], None]) -> Turn: ...


REQUEST_BUDGET = ContextVar("request_budget", default=None)


@contextmanager
def request_budget(handler):
    token = REQUEST_BUDGET.set(handler)
    try:
        yield
    finally:
        REQUEST_BUDGET.reset(token)


class CompatibleProvider:
    def __init__(self, endpoint: Endpoint, timeout: float, retries: int, ledger=None):
        self.endpoint = endpoint
        self.timeout = timeout
        self.retries = retries
        self.ledger = ledger

    def _usage(self, raw: dict) -> dict:
        def count(value):
            return value if type(value) is int and value >= 0 else None

        usage = {key: count(raw.get(key)) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        if self.endpoint.deepseek:
            for key in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens"):
                usage[key] = count(raw.get(key))
            details = raw.get("completion_tokens_details") or {}
            usage["reasoning_tokens"] = count(details.get("reasoning_tokens"))
            if self.endpoint.model == "deepseek-flash":
                usage["estimated_peak_cny"] = cny_usage(usage)
        input_rate, output_rate = self.endpoint.input_rate, self.endpoint.output_rate
        tokens_in, tokens_out = usage["prompt_tokens"], usage["completion_tokens"]
        usage["estimated_usd"] = (
            round((tokens_in * input_rate + tokens_out * output_rate) / 1_000_000, 9)
            if None not in (tokens_in, tokens_out, input_rate, output_rate) else None
        )
        return usage

    def complete(self, messages: list[dict], tools: list[dict], emit: Callable[[str], None],
                 check: Callable[[], None]) -> Turn:
        endpoint = self.endpoint
        if not endpoint.configured:
            raise ProviderError("Save the provider base URL and model in Settings.")
        key = endpoint.api_key.get_secret_value()
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        keep_reasoning = bool(endpoint.deepseek and endpoint.thinking and tools)
        if not keep_reasoning:
            messages = [{key: value for key, value in message.items() if key != "reasoning_content"}
                        for message in messages]
        payload = {"model": endpoint.model, "messages": messages, "stream": True}
        if endpoint.deepseek:
            payload["thinking"] = {"type": "enabled" if endpoint.thinking else "disabled"}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        default_output = 2500 if tools and tools[0]["function"]["name"] == "submit_plan" else (1536 if keep_reasoning else 768)
        usage_supported = True
        deadline = monotonic() + self.timeout
        attempt = 0
        while True:
            check()
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ProviderError("Model request timed out.")
            guard = REQUEST_BUDGET.get()
            max_output = guard(endpoint, messages, tools, default_output) if guard else default_output
            if endpoint.deepseek or guard or self.ledger:
                payload["max_tokens"] = max_output
            receipt = None
            turn = Turn()
            started = False
            vendor_id = None
            state = "interrupted"
            try:
                if self.ledger:
                    receipt = self.ledger.reserve(endpoint, messages, tools, max_output, attempt)
                body = {**payload, "stream_options": {"include_usage": True}} if usage_supported else payload
                with httpx.stream("POST", endpoint.base_url.rstrip("/") + "/chat/completions",
                                  json=body, headers=headers, timeout=remaining, follow_redirects=False) as response:
                    if response.status_code in {400, 422} and usage_supported and not endpoint.deepseek:
                        message = next(response.iter_bytes(chunk_size=4096), b"").lower()
                        if b"stream_options" in message or b"include_usage" in message:
                            usage_supported = False
                            continue
                    response.raise_for_status()
                    calls: dict[int, Call] = {}
                    finish = False
                    reasoning = []
                    reasoning_size = 0
                    for line in response.iter_lines():
                        check()
                        if monotonic() > deadline:
                            raise ProviderError("Model stream exceeded its time limit.")
                        if not line.startswith("data:"):
                            continue
                        if len(line) > 1_000_000:
                            raise ProviderError("Model stream exceeded the chunk limit.")
                        datum = line[5:].strip()
                        if datum == "[DONE]":
                            finish = True
                            break
                        chunk = json.loads(datum)
                        raw_id = chunk.get("id")
                        if vendor_id is None and isinstance(raw_id, str) and re.fullmatch(r"[0-9a-zA-Z_-]{1,120}", raw_id):
                            vendor_id = raw_id
                        if chunk.get("error"):
                            raise ProviderError("The model returned an error during streaming.")
                        if chunk.get("usage"):
                            turn.usage = self._usage(chunk["usage"])
                        for choice in chunk.get("choices", [])[:1]:
                            delta = choice.get("delta", {})
                            if choice.get("finish_reason") in {"length", "content_filter"}:
                                raise ProviderError("Model output was truncated or filtered.")
                            finish = finish or bool(choice.get("finish_reason"))
                            hidden = delta.get("reasoning_content")
                            if hidden and endpoint.deepseek:
                                started = True
                                if keep_reasoning:
                                    reasoning_size += len(hidden)
                                    if reasoning_size > 256_000:
                                        raise ProviderError("Model reasoning exceeded the protocol buffer limit.")
                                    reasoning.append(hidden)
                            if delta.get("content"):
                                started = True
                                turn.text += delta["content"]
                                if len(turn.text) > 64_000:
                                    raise ProviderError("Model response exceeds the text limit.")
                                emit(delta["content"])
                            for part in delta.get("tool_calls", []):
                                started = True
                                index = part.get("index", 0)
                                if type(index) is not int or not 0 <= index < 12:
                                    raise ProviderError("Too many tool calls in a single model turn.")
                                item = calls.setdefault(index, Call(""))
                                call_id = part.get("id")
                                if call_id and item.id and item.id != call_id:
                                    raise ProviderError("Provider changed a tool call ID during streaming.")
                                item.id = call_id or item.id
                                fn = part.get("function") or {}
                                item.name += fn.get("name") or ""
                                item.arguments += fn.get("arguments") or ""
                                if len(item.arguments) > 16_000 or len(item.name) > 128:
                                    raise ProviderError("Tool call exceeds the size limit.")
                    turn.calls = [calls[i] for i in sorted(calls)]
                    if not finish or not (turn.text or calls):
                        raise ProviderError("The provider returned an incomplete or empty stream.")
                    if len({item.id for item in turn.calls}) != len(turn.calls) or any(
                        not re.fullmatch(r"[0-9a-zA-Z_-]{1,256}", item.id) or not item.name for item in turn.calls
                    ):
                        raise ProviderError("The provider returned invalid or repeated tool call IDs.")
                    turn.reasoning = "".join(reasoning)
                    state = "completed"
                    return turn
            except BudgetExhausted as exc:
                raise ProviderError(str(exc)) from None
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                state = f"http_{status}"
                if started or attempt >= self.retries or status not in {408, 429, 500, 502, 503, 504}:
                    hint = {400: " Check the selected model and request capabilities.",
                            401: " Check the saved API key.", 402: " The provider account has insufficient balance.",
                            429: " The provider rate limit was reached."}.get(status, "")
                    raise ProviderError(f"Model provider returned HTTP {status}.{hint}") from None
            except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError):
                if started or attempt >= self.retries:
                    raise ProviderError("Model connection failed or timed out.") from None
            except (httpx.HTTPError, ValueError, AttributeError, TypeError):
                raise ProviderError("The provider returned an invalid model response.") from None
            finally:
                if receipt:
                    self.ledger.finish(receipt, vendor_id, turn.usage, state)
            sleep(max(0, min(0.4 * 2**attempt, deadline - monotonic())))
            attempt += 1


class TestProvider:
    """Scripted scenarios for test mode. Tools and detector outputs are real."""

    def complete(self, messages: list[dict], tools: list[dict], emit: Callable[[str], None],
                 check: Callable[[], None]) -> Turn:
        check()
        request = json.loads(next(message["content"] for message in messages if message["role"] == "user"))
        feedback = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
        scenario = {
            "识别并统计图片中的所有物体": "detect",
            "Detect and count all objects in the image": "detect",
            "只检测图片中的人物": "person",
            "Detect only people in the image": "person",
            "提取视频第 1 秒的画面并检测物体": "video",
            "Extract the frame at 1 second and detect objects": "video",
            "测试无效参数": "invalid",
            "读取媒体信息": "metadata",
            "缩放至 320 像素宽": "transform",
        }.get(request["request"])
        inputs = request["inputs"]
        result = feedback[-1] if feedback else None
        if not inputs or scenario is None:
            answer = "[测试模式] 请选择预设验收场景并上传媒体。"
        elif not result:
            name = {"detect": "detect_objects", "person": "detect_objects", "video": "extract_frame",
                    "invalid": "detect_objects", "metadata": "media_metadata", "transform": "transform_image"}[scenario]
            params = {"artifact_id": inputs[0]["id"]}
            params.update({"person": {"labels": ["person"]}, "video": {"seconds": 1},
                           "invalid": {"threshold": 5}, "transform": {"width": 320}}.get(scenario, {}))
            return Turn(calls=[Call("test_1", name, json.dumps(params))])
        elif scenario == "video" and len(feedback) == 1 and result.get("kind") == "frame":
            return Turn(calls=[Call("test_2", "detect_objects", json.dumps({"artifact_id": result["artifacts"][0]["id"]}))])
        elif result.get("error"):
            answer = "[测试模式] 工具拒绝了该请求。"
        elif result["kind"] == "detections":
            data = result["data"]
            counts = "，".join(f"{label} {count}" for label, count in data["counts"].items()) or "无"
            answer = f"[测试模式] 真实检测结果共 {data['total']} 个。分类统计为 {counts}。"
        else:
            answer = "[测试模式] 工具已完成。结果和产物见执行记录。"
        for index in range(0, len(answer), 8):
            emit(answer[index:index + 8])
        return Turn(text=answer)
