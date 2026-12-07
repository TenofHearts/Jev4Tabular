import tempfile
import threading
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd

from jev_tabular.backends.jev.classifier import JevClassifier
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
        self.assertEqual(len(list(Path(self.tmp.name).rglob('*.json'))), 103)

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
        self.assertEqual(len(list(Path(self.tmp.name).rglob('*.json'))), 50)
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

    def test_wide_unicode_rows_shrink_batches_before_api_call(self):
        X = self.X.iloc[:7].copy()
        X["wide"] = ["测量" * 1000] * len(X)
        c = JevClassifier(self.backend, cache_dir=self.tmp.name, batch_size=50, concurrency=1,
                          max_input_tokens=15000, max_question_tokens=10000).fit(X, self.y[:7])
        p = c.predict_proba(X)
        self.assertEqual(p.argmax(axis=1).tolist(), self.y[:7])
        self.assertEqual(sorted(map(len, self.backend.calls)), [1, 2, 2, 2])
        self.assertTrue(all(b["estimated_input_tokens"] <= 15000 for b in c.batch_records))
        self.assertTrue(all(b["estimated_largest_question_tokens"] <= 10000 for b in c.batch_records))
        self.assertEqual(c.request_statistics()["tokens"]["input_tokens"], 400)

    def test_explicit_context_error_splits_without_discarding_rows_or_double_counting_usage(self):
        class ContextError(Exception):
            status = 400
            body: ClassVar[dict] = {"error": {"code": "max_tokens_exceeded", "message": "request too long"}}
        class LimitedBackend(BatchBackend):
            def predict_batch(self, requests):
                if len(requests) > 7:
                    self.calls.append(requests)
                    raise ContextError()
                return super().predict_batch(requests)
        backend = LimitedBackend()
        X = self.X.iloc[:20]
        c = JevClassifier(backend, cache_dir=self.tmp.name, batch_size=50, concurrency=1).fit(X, self.y[:20])
        self.assertEqual(c.predict_proba(X).argmax(axis=1).tolist(), self.y[:20])
        self.assertEqual(sorted(map(len, backend.calls)), [5, 5, 5, 5, 10, 10, 20])
        self.assertEqual(c.request_statistics()["prediction_requests"], 7)
        self.assertEqual(c.request_statistics()["tokens"]["input_tokens"], 400)
        self.assertEqual(sum(b["status"] == "split" for b in c.batch_records), 3)
        self.assertTrue(all(b["rows"] <= 50 for b in c.batch_records))
        self.assertIn("server_error", c.batch_records[0])
        backend.calls.clear()
        resumed = JevClassifier(backend, cache_dir=self.tmp.name).fit(X, self.y[:20])
        resumed.predict_proba(X)
        self.assertEqual(backend.calls, [])

    def test_unrelated_http_400_is_not_blindly_split(self):
        class BadRequest(Exception):
            status = 400
            body: ClassVar[dict] = {"error": {"code": "invalid_request", "message": "invalid JSON field"}}
        self.backend.error = BadRequest()
        c = self.classifier()
        with self.assertRaises(RowPredictionError):
            c.predict_proba(self.X)
        self.assertEqual(len(self.backend.calls), 3)
        self.assertTrue(all(b["status"] == "failed" for b in c.batch_records))
        self.assertEqual(c.failures[0]["server_error"]["error"]["code"], "invalid_request")

    def test_oversize_single_row_is_reported_once_and_neighbors_still_complete(self):
        class ContextError(Exception):
            status = 400
            body: ClassVar[dict] = {"detail": {"code": "max_tokens_exceeded"}}
        class SingleTooWide(BatchBackend):
            def predict_batch(self, requests):
                if any(r["state"]["features"]["x"] == 1 for r in requests):
                    self.calls.append(requests)
                    raise ContextError()
                return super().predict_batch(requests)
        backend = SingleTooWide()
        X = self.X.iloc[:3].copy()
        X["wide"] = ["x", "z" * 15000, "x"]
        c = JevClassifier(backend, cache_dir=self.tmp.name, concurrency=1,
                          max_input_tokens=5000, max_question_tokens=3000).fit(X, self.y[:3])
        with self.assertRaises(RowPredictionError) as caught:
            c.predict_proba(X)
        self.assertEqual([f["row_position"] for f in caught.exception.failures], [1])
        self.assertIn("single row exceeds", caught.exception.failures[0]["message"])
        self.assertEqual(len(backend.calls), 3)
        self.assertEqual(len(c.records), 2)
        self.assertEqual(c.decision_details(3)["confidence"], [0.75, None, 0.75])

    def test_configured_batch_size_cannot_exceed_50(self):
        with self.assertRaises(ValueError):
            self.classifier(batch_size=51)
