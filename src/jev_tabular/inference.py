"""Harness-owned bounded row execution, validated caching, and recovery."""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .data import scalar
from .errors import blocks_run, error_details
from .storage import PredictionCache


def predict_rows(processor, X):
    cache = PredictionCache(processor.cache_dir)
    output = [None] * len(X)
    failures = []
    processor.records = []
    processor.failures = failures

    def attempt(position, index, values):
        context = {'row_position': position, 'row_index': scalar(index)}
        started = time.monotonic()
        response = None
        cached = False
        record = {**context, 'cached': False}
        try:
            request = processor.request(dict(zip(X.columns, values)))
            identity = dict(processor.backend.identity)
            response = cache.get(request, identity)
            cached = response is not None
            if not cached:
                response = processor.backend.predict(request)
            record = {**context, 'cached': cached, 'model': response.get('model'),
                      'choice': response.get('choice'), 'usage': response.get('usage'),
                      'request_id': response.get('request_id')}
            label = processor.parse(response)
            if not cached:
                cache.put(request, identity, response)
            return position, label, {**context, 'cached': cached,
                                     'seconds': time.monotonic() - started,
                                     'model': response.get('model'),
                                     'choice': response.get('choice'),
                                     'usage': response.get('usage'),
                                     'request_id': response.get('request_id')}, None
        except Exception as error:
            if blocks_run(error):
                raise
            record['seconds'] = time.monotonic() - started
            return position, None, record, {**context, **error_details(error)}

    rows = iter(enumerate(zip(X.index, X.itertuples(index=False, name=None))))
    with ThreadPoolExecutor(max_workers=processor.concurrency) as pool:
        pending = set()

        def submit():
            item = next(rows, None)
            if item is not None:
                position, (index, values) = item
                pending.add(pool.submit(attempt, position, index, values))

        for _ in range(min(len(X), processor.concurrency)):
            submit()
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    position, label, record, failure = future.result()
                    output[position] = label
                    processor.records.append(record)
                    if failure:
                        failures.append(failure)
                for _ in done:
                    submit()
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    return output
