"""Conservative sizing of Jev's shared-state, row-specific questions.

The SDK does not expose Jev's tokenizer. Count UTF-8 JSON bytes as a conservative
local token estimate, plus framing headroom; the API remains authoritative.
"""
import json

MAX_BATCH_ROWS = 50


def row_question(request):
    return {'type': request.get('question_type', 'choice'), 'instructions': {
        'task': request['question']['instructions'], 'features': request['state']['features']},
        'criteria': request['question']['criteria']}


def estimated_question_tokens(request):
    wire = json.dumps(row_question(request), ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return len(wire.encode('utf-8')) + 256


def shared_state(request):
    return {k: v for k, v in request["state"].items() if k != "features"}


def batch_state(requests):
    state = shared_state(requests[0])
    if any(shared_state(request) != state for request in requests[1:]):
        raise ValueError("A batch must share the same target and shared state")
    return state


def estimated_state_tokens(state):
    return len(json.dumps(state, ensure_ascii=False).encode('utf-8')) + 1024


def partition_rows(entries, max_input_tokens, max_question_tokens):
    """Pack (context, request, cache_key) entries, without exceeding 50 rows.

    A row whose estimate alone exceeds a budget is isolated, not discarded:
    conservative estimates can exceed actual tokens. Its real API result decides
    whether it fits; an actual oversized single row is reported as unprocessable.
    """
    current = []
    total = 0
    for entry in entries:
        request = entry[1]
        shared = estimated_state_tokens(shared_state(request))
        question = estimated_question_tokens(request)
        if current and (len(current) == MAX_BATCH_ROWS or total + question > max_input_tokens
                        or shared + question > max_question_tokens):
            yield current
            current = []
        if not current:
            total = shared
        current.append(entry)
        total += question
        if total > max_input_tokens or shared + question > max_question_tokens:
            yield current
            current = []
    if current:
        yield current
