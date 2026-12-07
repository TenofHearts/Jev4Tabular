"""Harness-owned bounded row execution, validated caching, and recovery."""
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from .data import scalar
from .errors import blocks_run, error_details, json_safe
from .storage import PredictionCache


def predict_rows(processor, X):
    cache = PredictionCache(processor.cache_dir)
    output = [None] * len(X)
    failures = []
    processor.records = []
    processor.failures = failures
    processor.stop_reason = None
    processor.unattempted_rows = 0
    failure_streak = 0
    limit = processor.max_consecutive_row_failures
    interval = processor.row_progress_seconds if processor.row_progress else None
    started = time.monotonic()
    next_update = started + interval if interval is not None else None

    def attempt(position, index, values):
        context = {'row_position': position, 'row_index': scalar(index)}
        started = time.monotonic()
        response = None
        diagnostics = None
        cached = False
        record = {**context, 'cached': False}
        try:
            request = processor.request(dict(zip(X.columns, values)))
            identity = dict(processor.backend.identity)
            response = cache.get(request, identity)
            cached = response is not None
            if not cached:
                response = processor.backend.predict(request)
            diagnostics = processor.diagnostics(response)
            record = {**context, 'cached': cached, **diagnostics}
            label = processor.parse(response)
            if not cached:
                cache.put(request, identity, json_safe(response))
            record['seconds'] = time.monotonic() - started
            return position, label, record, None
        except Exception as error:
            details = error_details(error)
            if not cached and response is None and 'response' in details:
                record.update(details['response'])
            record['seconds'] = time.monotonic() - started
            if blocks_run(error):
                processor.records.append(record)
                raise
            if diagnostics is not None:
                details['response'] = diagnostics
            return position, None, record, {**context, **details}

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
                timeout = max(0, next_update - time.monotonic()) if next_update is not None else None
                done, pending = wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
                for future in done:
                    position, label, record, failure = future.result()
                    output[position] = label
                    processor.records.append(record)
                    if failure:
                        failures.append(failure)
                    if limit is not None and not record['cached']:
                        failure_streak = failure_streak + 1 if failure else 0
                        if failure_streak >= limit and processor.stop_reason is None:
                            processor.stop_reason = f'Stopped after {limit} consecutive uncached row failures'
                if processor.stop_reason is None:
                    for _ in done:
                        submit()
                now = time.monotonic()
                if next_update is not None and now >= next_update:
                    processor.row_progress(row_progress(processor, len(X), now - started))
                    next_update = now + interval
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    if processor.stop_reason is not None:
        processor.unattempted_rows = len(X) - len(processor.records)
    return output


def row_progress(processor, total, seconds):
    done = len(processor.records)
    stats = processor.request_statistics()
    tokens = stats['tokens']
    eta = f'{seconds * (total - done) / done:.0f}s' if done else 'pending'
    return (f'rows {done}/{total} | cache hits {stats["cache_hits"]} | failures {len(processor.failures)} | '
            f'tokens {tokens["input_tokens"]} input / {tokens["output_tokens"]} output | ETA {eta}')
