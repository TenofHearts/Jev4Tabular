"""Live comparison of 10 and 50 row-specific questions per HTTP request."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import numpy as np

from ...errors import error_details
from ...runner import score_predictions
from ...storage import atomic_json
from ...tasks import load_task
from .classifier import JevClassifier


def benchmark_batches(config, job, backend, *, task_loader=load_task, scorer=score_predictions):
    root = Path(config.output_dir) / 'batch-benchmark' / job.dataset / job.split
    root.mkdir(parents=True, exist_ok=True)
    report = {'status': 'running', 'job': job.public(), 'concurrency': config.concurrency,
              'cache': 'bypassed', 'trials': [], 'selected_batch_size': None,
              'model_identity': dict(backend.identity), 'configuration': config.redacted(),
              'resolution_request': getattr(backend, 'resolution_record', None)}
    path = root / 'benchmark.json'
    atomic_json(path, report)
    try:
        backend.resolve()
        report['model_identity'] = dict(backend.identity)
        report['resolution_request'] = getattr(backend, 'resolution_record', None)
        atomic_json(path, report)
        task = task_loader(job)
        X_train, y_train, X, y = task.get_train_test_split(fold=job.fold, repeat=job.repeat)
        from .regressor import JevRegressor
        processor = JevRegressor if getattr(task, "problem_type", None) == "regression" else JevClassifier
        classifier = processor(backend, target_name=task.get_validation_metadata().get_target_name(),
                                   instructions=config.instructions.get(job.dataset, ''),
                                   label_descriptions=config.label_descriptions.get(job.dataset, {}))
        classifier.fit(X_train, y_train)
        if isinstance(classifier, JevRegressor) and classifier.minimum_ == classifier.maximum_:
            report.update(status="complete", rows=len(X), prediction_requests=0,
                          constant_prediction=classifier.minimum_)
            return root, report
        requests = [classifier.request(dict(zip(X.columns, row)))
                    for row in X.itertuples(index=False, name=None)]
        report['rows'] = len(X)
        # Alternate order to reduce warm-up/order effects. Every trial makes fresh calls.
        for trial, size in enumerate((10, 50, 50, 10, 10, 50), 1):
            chunks = [(start, requests[start:start+size]) for start in range(0, len(X), size)]
            def send(chunk):
                start, rows = chunk
                began = time.perf_counter()
                response = backend.predict_batch(rows)
                return {'start_row': start, 'rows': len(rows),
                        'seconds': time.perf_counter() - began, 'response': response}
            started = time.perf_counter()
            with ThreadPoolExecutor(max_workers=min(config.concurrency, len(chunks))) as pool:
                records = list(pool.map(send, chunks))
            seconds = time.perf_counter() - started
            # Preserve all returned confidence/probability data before validation.
            atomic_json(root / f'trial-{trial}-batch-{size}-responses.json', records)
            values = []
            failures = []
            for record in records:
                for offset, answer in enumerate(record['response']['answers']):
                    try:
                        if answer is None:
                            raise ValueError('Missing row answer')
                        values.append(classifier._validate(answer))
                    except (ValueError, TypeError) as error:
                        failures.append({'row_position': record['start_row'] + offset,
                                         **error_details(error)})
            metrics = None
            if not failures and len(values) == len(X):
                import pandas as pd
                probabilities = (np.array(values) if getattr(task, "problem_type", None) == "regression" else
                                 pd.DataFrame(np.array(values), index=X.index, columns=classifier.classes_))
                metrics = scorer(task, y, probabilities)
            result = {'trial': trial, 'batch_size': size, 'seconds': seconds,
                      'http_calls': len(records), 'successful_rows': len(values),
                      'row_failures': failures, 'metrics': metrics,
                      'usage': {key: sum(r['response']['usage'].get(key, 0) or 0 for r in records)
                                for key in ('input_tokens', 'output_tokens')}}
            report['trials'].append(result)
            atomic_json(path, report)
            print(f"Batch {size}: {seconds:.3f}s, {len(records)} calls, {len(failures)} invalid rows",
                  flush=True)
        complete = all(not trial['row_failures'] and trial['successful_rows'] == len(X)
                       for trial in report['trials'])
        report['status'] = 'complete' if complete else 'incomplete'
        if complete:
            timings = {size: median(t['seconds'] for t in report['trials'] if t['batch_size'] == size)
                       for size in (10, 50)}
            report['median_seconds'] = {str(k): v for k, v in timings.items()}
            report['selected_batch_size'] = min(timings, key=timings.get)
    except BaseException as error:
        report.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                      error=error_details(error))
        raise
    finally:
        atomic_json(path, report)
    return root, report
