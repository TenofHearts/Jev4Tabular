"""Shared episode budgets, tool exchanges and protocol handling for sandbox agents."""

import json
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, wait

from ..errors import PredictionValidationError


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise PredictionValidationError("Agent wall-clock budget exhausted")
    return left


def timed_turn(backend, history, tools, deadline, stop=None):
    # SDK retries and backoff may exceed the HTTP timeout. Only this thread owns Docker.
    future = Future()

    def request():
        try:
            future.set_result(backend.turn(history, tools, remaining(deadline)))
        except BaseException as exc:  # noqa: BLE001 - relay to the caller
            future.set_exception(exc)

    if stop is not None and stop.done():
        raise CancelledError
    threading.Thread(target=request, daemon=True).start()
    if stop is not None:
        wait((future, stop), timeout=remaining(deadline), return_when=FIRST_COMPLETED)
        if stop.done():
            raise CancelledError
    return future.result(timeout=remaining(deadline))


def run_episode(
    backend, box, trace, deadline, progress, history, tools, dispatch, submission, finish
):
    cfg = box.config
    initial = len(history)
    exchanges = deque()
    size = len(json.dumps([history, tools]))
    budget = backend.max_input_tokens * 4
    for turn in range(1, cfg.max_turns + 1):
        if progress:
            progress(f"agent turn {turn}/{cfg.max_turns}")
        # Discard complete exchanges so tool arguments, reasoning and paired
        # responses remain intact for both protocols.
        while size > budget and exchanges:
            count, cost = exchanges.popleft()
            del history[initial : initial + count]
            size -= cost
        if size > budget:
            raise PredictionValidationError("Agent context limit reached")
        start = len(history)
        entry = {"turn": turn, "tools": []}
        trace.append(entry)
        calls, entry["request"] = timed_turn(backend, history, tools, deadline, getattr(box, "stop", None))
        if not calls:
            history.append({"role": "user", "content": f"Use a tool. Finish with {submission}."})
        for call_id, name, args in calls:
            log = {"name": name, "arguments": args}
            entry["tools"].append(log)
            ok, output = dispatch(
                box, tools, name, args, min(cfg.tool_timeout_seconds, remaining(deadline))
            )
            log.update(success=ok, output=output)
            left = remaining(deadline)
            if name == submission and ok:
                return finish(output, left)
            response = json.dumps(
                {
                    "success": ok,
                    "result": output,
                    "seconds_left": int(left),
                    "turns_left": cfg.max_turns - turn,
                }
            )
            if backend.settings.protocol == "responses":
                history.append(
                    {"type": "function_call_output", "call_id": call_id, "output": response}
                )
            else:
                history.append({"role": "tool", "tool_call_id": call_id, "content": response})
        cost = len(json.dumps(history[start:]))
        exchanges.append((len(history) - start, cost))
        size += cost
    raise PredictionValidationError(f"Agent turn budget exhausted without {submission}")
