import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from jev_tabular.classifier import JevClassifier
from jev_tabular.errors import RowPredictionError


class BatchBackend:
    def __init__(self):
        self.identity = {'endpoint': 'https://example.test', 'model': 'jev-1.14.0'}
        self.calls = []
        self.bad_rows = set()
        self.missing_rows = set()
        self.error = None
        self.lock = threading.Lock()

    def predict_batch(self, requests):
        with self.lock:
            self.calls.append(requests)
            request_id = f'batch-{len(self.calls)}'
        if self.error:
            raise self.error
        answers = []
        for request in requests:
            x = request['state']['features']['x']
            probabilities = {'class_0': 0.9, 'class_1': 0.1} if x % 2 == 0 else {'class_0': 0.1, 'class_1': 0.9}
            if x in self.bad_rows:
                probabilities = {'class_0': 0.2, 'class_1': 0.2}
            answers.append(None if x in self.missing_rows else {
                'model': self.identity['model'], 'choice': f'class_{x % 2}',
                'confidence': 0.75, 'probabilities': probabilities})
        return {'answers': answers, 'model': self.identity['model'], 'request_id': request_id,
                'usage': {'input_tokens': 100, 'output_tokens': len(requests) * 3}}


class BatchingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.X = pd.DataFrame({'x': range(103)}, index=range(1000, 1103))
        self.y = [x % 2 for x in range(103)]
        self.backend = BatchBackend()

    def classifier(self, batch_size=50):
        return JevClassifier(self.backend, cache_dir=self.tmp.name, concurrency=2,
                             batch_size=batch_size).fit(self.X, self.y)

    def test_50_rows_per_call_order_confidence_and_usage_counted_once(self):
        c = self.classifier()
        p = c.predict_proba(self.X)
        self.assertEqual(sorted(map(len, self.backend.calls)), [3, 50, 50])
        self.assertEqual(p.argmax(axis=1).tolist(), self.y)
        self.assertEqual(c.decision_details(103)['confidence'], [0.75] * 103)
        stats = c.request_statistics()
        self.assertEqual(stats['prediction_requests'], 3)
        self.assertEqual(stats['prediction_rows'], 103)
        self.assertEqual(stats['tokens'], {'input_tokens': 300, 'output_tokens': 309})
        self.assertTrue(all(r['usage'] is None for r in c.records))
        self.assertEqual(len(list(Path(self.tmp.name).glob('*.json'))), 103)

    def test_bad_and_missing_answers_do_not_discard_neighbors_resume_only_gaps(self):
        self.backend.bad_rows = {7}
        self.backend.missing_rows = {8}
        c = self.classifier()
        with self.assertRaises(RowPredictionError) as caught:
            c.predict_proba(self.X)
        self.assertEqual(sorted(f['row_position'] for f in caught.exception.failures), [7, 8])
        self.assertEqual(len(c.records), 101)
        self.assertTrue(np.isfinite(caught.exception.probabilities[9:]).all())
        self.backend.bad_rows.clear()
        self.backend.missing_rows.clear()
        self.backend.calls.clear()
        resumed = self.classifier()
        resumed.predict_proba(self.X)
        self.assertEqual(len(self.backend.calls), 1)
        self.assertEqual([r['state']['features']['x'] for r in self.backend.calls[0]], [7, 8])
        self.assertEqual(resumed.request_statistics()['cache_hits'], 101)
        self.assertEqual(resumed.request_statistics()['tokens']['input_tokens'], 100)
        # Changing batch size keeps the identical question-scoped cache layout.
        self.backend.calls.clear()
        self.classifier(batch_size=10).predict_proba(self.X)
        self.assertEqual(self.backend.calls, [])

    def test_failed_http_batch_marks_its_rows_incomplete(self):
        self.backend.error = TimeoutError('offline timeout')
        c = self.classifier()
        with self.assertRaises(RowPredictionError) as caught:
            c.predict_proba(self.X)
        self.assertEqual(len(caught.exception.failures), 103)
        self.assertEqual(c.request_statistics()['prediction_requests'], 3)
        self.assertEqual(c.request_statistics()['tokens']['input_tokens'], 0)
        self.assertEqual(len(c.batch_records), 3)

    def test_zero_rows_and_invalid_batch_size(self):
        c = self.classifier()
        self.assertEqual(c.predict_proba(self.X.iloc[:0]).shape, (0, 2))
        self.assertEqual(self.backend.calls, [])
        with self.assertRaises(ValueError):
            self.classifier(batch_size=0)

    def test_interruption_preserves_completed_batch_for_resume(self):
        class InterruptingBackend(BatchBackend):
            def predict_batch(self, requests):
                if self.calls:
                    raise KeyboardInterrupt()
                return super().predict_batch(requests)
        c = JevClassifier(InterruptingBackend(), cache_dir=self.tmp.name,
                          batch_size=50, concurrency=1).fit(self.X, self.y)
        with self.assertRaises(KeyboardInterrupt):
            c.predict_proba(self.X)
        self.assertEqual(len(list(Path(self.tmp.name).glob('*.json'))), 50)
        self.assertEqual(len(c.batch_records), 1)
        self.assertEqual(len(c.records), 50)
        resumed = self.classifier()
        resumed.predict_proba(self.X)
        self.assertEqual(sorted(map(len, self.backend.calls)), [3, 50])
        self.assertEqual(resumed.request_statistics()['cache_hits'], 50)

    def test_account_error_stops_batch_submission(self):
        class PaymentError(Exception):
            status = 402
        self.backend.error = PaymentError()
        c = JevClassifier(self.backend, cache_dir=self.tmp.name,
                          batch_size=50, concurrency=1).fit(self.X, self.y)
        with self.assertRaises(PaymentError):
            c.predict_proba(self.X)
        self.assertEqual(len(self.backend.calls), 1)
