"""Bounded HTTP batches with independent row validation and row-level caching."""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice

from ...errors import (
    PredictionValidationError,
    blocks_run,
    context_limit_error,
    error_details,
    json_safe,
)
from .token_limits import estimated_question_tokens, estimated_state_tokens, partition_rows


def predict_batches(classifier, X, output, failures):
    # Import lazily to avoid the classifier/batching import cycle.
    from .classifier import scalar

    def record_row(context, response, request, cached, started):
        try:
            values = classifier._validate(response)
        except PredictionValidationError as error:
            error.request_id = response.get('request_id')
            error.response = response
            raise
        if not cached:
            classifier.cache.put(request, dict(classifier.backend.identity), response)
        record = {**context, **classifier._diagnostics(response, values), 'cached': cached,
                  'seconds': time.monotonic() - started, 'model': response['model'],
                  'usage': None, 'usage_scope': 'batch', 'request_id': response.get('request_id')}
        with classifier._lock:
            classifier.records.append(record)
        return context['row_position'], values, None

    def batch(items):
        outcomes = []
        missing = []
        for position, index, values in items:
            context = {'row_position': position, 'row_index': None}
            started = time.monotonic()
            try:
                context['row_index'] = scalar(index)
                original = classifier.request(dict(zip(classifier.feature_names_in_, values)))
                # Match the actual question-scoped layout, independently of batch size.
                key = {'state': {'target_name': classifier.target_name}, 'question': {
                    'instructions': {'task': original['question']['instructions'],
                                     'features': original['state']['features']},
                    'criteria': original['question']['criteria']}}
                if original.get('question_type') == 'score':
                    key['regression_policy'] = original['regression_policy']
                    key['question_type'] = 'score'
                cached = classifier.cache.get(key, dict(classifier.backend.identity))
                if cached is not None:
                    outcomes.append(record_row(context, cached, key, True, started))
                else:
                    missing.append((context, original, key))
            except Exception as error:
                if blocks_run(error):
                    raise
                outcomes.append((position, None, {**context, **error_details(error)}))
        if not missing:
            return outcomes
        for group in partition_rows(missing, classifier.max_input_tokens, classifier.max_question_tokens):
            outcomes.extend(send(group))
        return outcomes

    def send(missing):
        outcomes = []
        began = time.monotonic()
        shared = estimated_state_tokens(classifier.target_name)
        sizes = [estimated_question_tokens(request) for _, request, _ in missing]
        ledger = {'row_positions': [c['row_position'] for c, _, _ in missing], 'rows': len(missing),
                  'estimated_input_tokens': shared + sum(sizes),
                  'estimated_largest_question_tokens': shared + max(sizes),
                  'token_estimate_method': 'utf8_json_bytes_plus_framing'}
        try:
            response = classifier.backend.predict_batch([request for _, request, _ in missing])
        except Exception as error:
            split = context_limit_error(error) and len(missing) > 1
            ledger.update(seconds=time.monotonic() - began, status='split' if split else 'failed',
                          **error_details(error))
            with classifier._lock:
                classifier.batch_records.append(ledger)
            if blocks_run(error):
                raise
            if split:
                middle = len(missing) // 2
                return send(missing[:middle]) + send(missing[middle:])
            detail = error_details(error)
            if context_limit_error(error):
                detail['message'] = ('A single row exceeds the API context limit; it cannot be '
                                     'split further without dropping features.')
            return [(context['row_position'], None, {**context, **detail})
                    for context, _, _ in missing]
        ledger.update(seconds=time.monotonic() - began, status='received', response=json_safe(response))
        with classifier._lock:
            classifier.batch_records.append(ledger)
        answers = response.get('answers', [])
        for offset, (context, _, key) in enumerate(missing):
            try:
                if offset >= len(answers) or answers[offset] is None:
                    raise PredictionValidationError(f'Batch response is missing answer row_{offset}')
                answer = {**answers[offset], 'request_id': response.get('request_id')}
                outcomes.append(record_row(context, answer, key, False, began))
            except Exception as error:
                if blocks_run(error):
                    raise
                outcomes.append((context['row_position'], None, {**context, **error_details(error)}))
        return outcomes

    rows = iter((position, index, values) for position, (index, values) in enumerate(
        zip(X.index, X.itertuples(index=False, name=None))))
    with ThreadPoolExecutor(max_workers=classifier.concurrency) as pool:
        pending = set()
        def submit():
            items = list(islice(rows, classifier.batch_size))
            if items:
                pending.add(pool.submit(batch, items))
        try:
            for _ in range(classifier.concurrency):
                submit()
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    for position, values, failure in future.result():
                        if failure is None:
                            output[position] = values
                        else:
                            failures.append(failure)
                for _ in done:
                    submit()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return output
