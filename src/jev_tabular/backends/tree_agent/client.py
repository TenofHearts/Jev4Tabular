import time
from urllib.parse import urlsplit

from openai import APIError

from ...errors import PredictionValidationError
from ..llm import LLMBackend, is_request_blocked
from .tools import schemas


class AgentBackend(LLMBackend):
    agent_type = "tree-agent"

    @property
    def identity(self):
        return {**super().identity, "model_type": self.agent_type, "processing": f"{self.agent_type}-v1"}

    def resolve(self, *, model=None):
        if self.resolution_record is None:
            calls, record = self.turn(
                [{"role": "user", "content": "Call inspect_dataset once."}],
                schemas(False)[:1],
                self.settings.timeout,
                model,
            )
            if not calls or calls[0][1] != "inspect_dataset":
                raise PredictionValidationError("Agent preflight requires tool calling")
            self.resolution_record = record
        return self.resolution_record

    def turn(self, history, tools, timeout, expected=None):
        if self.resolution_record:
            expected = self.resolution_record["model"]
        model = self._request_model(expected)
        deadline = time.monotonic() + timeout
        for attempt in range(self.settings.retries + 1):
            left = deadline - time.monotonic()
            if left <= 0:
                raise PredictionValidationError("Agent wall-clock budget exhausted")
            options = dict(self.settings.options, timeout=min(left, self.settings.timeout))
            try:
                if self.settings.protocol == "responses":
                    if "max_completion_tokens" in options:
                        options["max_output_tokens"] = options.pop("max_completion_tokens")
                    if "reasoning_effort" in options:
                        if (
                            options["reasoning_effort"] not in (None, "none")
                            and urlsplit(self.settings.endpoint).hostname == "api.openai.com"
                        ):
                            options["include"] = ["reasoning.encrypted_content"]
                        options["reasoning"] = {"effort": options.pop("reasoning_effort")}
                    result = self.client.responses.create(
                        model=model,
                        input=history,
                        store=False,
                        tools=[dict(type="function", **t) for t in tools],
                        **options,
                    )
                    if not getattr(result, "output", None):
                        raise PredictionValidationError("Agent response has no output items")
                    record = self._response_metadata(result, "input", "output")
                    calls = []
                    for item in result.output:
                        history.append(item.model_dump(exclude_none=True))
                        if item.type == "function_call":
                            calls.append((item.call_id, item.name, item.arguments))
                else:
                    result = self.client.chat.completions.create(
                        model=model,
                        messages=history,
                        tools=[{"type": "function", "function": t} for t in tools],
                        **options,
                    )
                    if not getattr(result, "choices", None):
                        raise PredictionValidationError("Agent response has no chat choices")
                    record = self._response_metadata(result, "prompt", "completion")
                    message = result.choices[0].message
                    history.append(
                        message.model_dump(
                            exclude_none=True,
                            include={"role", "content", "tool_calls", "reasoning_content"},
                        )
                    )
                    calls = [
                        (c.id, c.function.name, c.function.arguments)
                        for c in message.tool_calls or []
                    ]
                break
            except APIError as exc:
                safe = self._safe_error(exc)
                if attempt < self.settings.retries and is_request_blocked(safe.status, safe.message):
                    left = deadline - time.monotonic()
                    if left <= 0:
                        raise safe from None
                    time.sleep(min(float(2**attempt), 15.0, left))
                    continue
                raise safe from None
        if not record["model"] or expected and record["model"] != expected:
            raise PredictionValidationError("Missing or changed agent model identity")
        return calls, record
