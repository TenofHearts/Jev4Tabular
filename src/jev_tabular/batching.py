"""Bounded HTTP batches with independent row validation and row-level caching."""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice

from .errors import PredictionValidationError, blocks_run, error_details, json_safe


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
        began = time.monotonic()
        ledger = {'row_positions': [c['row_position'] for c, _, _ in missing], 'rows': len(missing)}
        try:
            response = classifier.backend.predict_batch([request for _, request, _ in missing])
        except Exception as error:
            ledger.update(seconds=time.monotonic() - began, status='failed', **error_details(error))
            with classifier._lock:
                classifier.batch_records.append(ledger)
            if blocks_run(error):
                raise
            return outcomes + [(context['row_position'], None, {**context, **error_details(error)})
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
