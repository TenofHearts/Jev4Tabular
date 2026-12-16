"""Useful persisted diagnostics without copying SDK request bodies or credentials."""
import json
import math
import os
import re


class PredictionValidationError(ValueError):
    """An application-generated validation message safe to show in run outputs."""


class SandboxTimeoutError(TimeoutError):
    """A host-generated sandbox deadline message safe to persist."""


class RowPredictionError(ValueError):
    """Some rows failed after every row in the prediction batch was attempted."""

    def __init__(self, probabilities, failures):
        self.probabilities = probabilities
        self.failures = failures
        first = failures[0]
        super().__init__(f"{len(failures)} of {len(probabilities)} rows failed. "
                         f"First failure at row {first['row_position']}: {first['message']}")


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def response_details(response):
    """Retain validated answer fields and sanitized response diagnostics."""
    return {key: json_safe(response[key]) for key in
            ("model", "choice", "value", "ranked_classes", "class_scores", "lower_bound", "upper_bound",
             "confidence", "probabilities", "usage", "request_id",
             "finish_reason", "refusal", "output_error", "attempts") if key in response}


def blocks_run(error):
    # Account-wide errors cannot be fixed by advancing to another row or dataset.
    return (getattr(error, 'fatal', False)
            or getattr(error, 'status', getattr(error, 'status_code', None)) in {401, 402, 403})


def context_limit_error(error):
    """Split only the documented context error, never arbitrary HTTP 400s."""
    if getattr(error, 'status', None) != 400:
        return False
    body = getattr(error, 'body', None)
    if body is None:
        return False
    return 'max_tokens_exceeded' in json.dumps(json_safe(body), ensure_ascii=False).lower()


def server_error_details(body):
    text = json.dumps(json_safe(body), ensure_ascii=False)
    secret = os.environ.get('TYPESAFE_API_KEY', '').strip()
    if secret:
        text = text.replace(secret, '[REDACTED]')
    text = re.sub(r'Bearer\s+[A-Za-z0-9._~+/=-]+', 'Bearer [REDACTED]', text, flags=re.IGNORECASE)
    return json.loads(text) if len(text) <= 8192 else text[:8192] + ' [truncated]'


def error_details(error):
    kind = type(error).__name__
    status = getattr(error, 'status', None)
    cause = error.__cause__
    if isinstance(error, (PredictionValidationError, RowPredictionError, SandboxTimeoutError)):
        message = str(error)
    elif kind == 'TypeSafeAPITimeoutError' or isinstance(error, TimeoutError):
        message = 'API request timed out; the SDK retry policy has stopped retrying.'
    elif kind == 'TypeSafeAPIConnectionError' or isinstance(error, ConnectionError):
        message = 'Could not complete the API connection; the SDK retry policy has stopped retrying.'
    elif status == 402:
        message = ('API returned HTTP 402 (Payment Required). Check account credit, billing or quota; '
                   'the run has stopped to avoid repeatedly sending rejected requests.')
    elif status in (401, 403):
        message = f'API rejected authentication or access (HTTP {status}).'
    elif status == 429:
        message = 'API rate limit reached (HTTP 429) after SDK retries.'
    elif status is not None:
        message = f'API returned HTTP {status} after SDK retry handling.'
    elif isinstance(error, KeyError):
        message = 'A required field is missing from the response or input.'
    elif isinstance(error, OSError):
        message = f'Local I/O failed ({kind}, errno={error.errno}).'
    else:
        message = f'{kind} during prediction or evaluation; see the recorded stage and location.'
    if isinstance(error, BackendError):
        if error.message:
            message = f'{message} {error.message}' if status is not None else error.message
        if error.code:
            message += f' Code: {error.code}.'
        if error.param:
            message += f' Parameter: {error.param}.'
    result = {'error_type': kind, 'http_status': status, 'message': message}
    if isinstance(error, BackendError):
        for field in ('code', 'param'):
            value = getattr(error, field)
            if value:
                result[field] = value
    request_id = getattr(error, 'request_id', None)
    if isinstance(request_id, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,200}', request_id):
        result['request_id'] = request_id
    response = getattr(error, 'response', None)
    if isinstance(response, dict):
        result['response'] = response_details(response)
    body = getattr(error, 'body', None)
    if body is not None:
        result['server_error'] = server_error_details(body)
    if cause is not None:
        result['cause_type'] = type(cause).__name__
    traceback = error.__traceback__
    if traceback is not None:
        while traceback.tb_next is not None:
            traceback = traceback.tb_next
        result['location'] = f'{traceback.tb_frame.f_code.co_name}:{traceback.tb_lineno}'
    return result


class BackendError(Exception):
    """Sanitized transport failure with a status the shared harness can inspect."""
    def __init__(self, status=None, *, message=None, code=None, param=None, request_id=None, fatal=False):
        self.status = status
        self.message = message
        self.code = code
        self.param = param
        self.request_id = request_id
        self.fatal = fatal
        super().__init__(message or 'Inference request failed')
