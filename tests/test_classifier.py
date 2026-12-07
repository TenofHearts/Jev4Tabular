import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from jev_tabular.backends.jev.classifier import JevClassifier
from jev_tabular.errors import RowPredictionError, error_details
from jev_tabular.storage import PredictionCache


class FakeBackend:
    def __init__(self, model="jev-2026-10-01", response=None):
        self.identity = {"endpoint": "https://example.test", "model": model}
        self.calls = []
        self.response = response
        self.fail_after = None

    def predict(self, request):
        self.calls.append(copy.deepcopy(request))
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise KeyboardInterrupt()
        if isinstance(self.response, BaseException):
            raise self.response
        if self.response is not None:
            return self.response
        keys = list(request["question"]["criteria"])
        p = [0.1 / (len(keys) - 1)] * (len(keys) - 1) + [0.9]
        return {"model": self.identity["model"], "choice": keys[-1],
                "probabilities": dict(zip(reversed(keys), reversed(p))),
                "usage": {"input_tokens": 10, "output_tokens": 2}, "request_id": "test"}

    def close(self):
        pass


class ClassifierTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.X = pd.DataFrame({"age": [20, 30], "city": ["Paris", "London"]})

    def classifier(self, backend=None, **kwargs):
        return JevClassifier(backend or FakeBackend(), cache_dir=self.tmp.name,
                             concurrency=1, target_name="outcome", batch_size=1, **kwargs)

    def test_binary_order_and_roundtrip(self):
        c = self.classifier().fit(self.X, ["yes", "no"])
        np.testing.assert_allclose(c.predict_proba(self.X), [[0.1, 0.9]] * 2)
        self.assertEqual(c.predict(self.X).tolist(), ["no", "no"])
        self.assertEqual(len(c.backend.calls), 2)
        for key, label in c.option_to_label_.items():
            self.assertEqual(c.label_to_option_[label], key)

    def test_multiclass_declared_order_and_mixed_label_types(self):
        c = self.classifier().fit(self.X, [1, "1"], classes=["1", 1, "third"])
        np.testing.assert_allclose(c.predict_proba(self.X)[0], [0.05, 0.05, 0.9])
        self.assertEqual(c.predict(self.X).tolist(), ["third", "third"])
        self.assertNotEqual(c.label_to_option_[1], c.label_to_option_["1"])

    def test_no_training_examples_schema_semantics_missing_and_target_exclusion(self):
        backend = FakeBackend()
        X = pd.DataFrame({"integer": pd.Series([5, 6], dtype="Int64"), "real": [1.2, np.nan],
                          "category": [None, "opaque"], "timestamp": [pd.NaT, pd.Timestamp("2026-01-01")]})
        c = self.classifier(backend, instructions="Use the clinical meaning.",
                            label_descriptions={0: "healthy", 1: "disease"}).fit(X, [0, 1])
        self.assertEqual(backend.calls, [])
        c.predict_proba(X)
        state = backend.calls[0]["state"]
        self.assertEqual(set(state), {"features", "target_name"})
        self.assertIsNone(state["features"]["timestamp"])
        self.assertIsNone(state["features"]["category"])
        self.assertIs(type(state["features"]["integer"]), int)
        self.assertIsNone(backend.calls[1]["state"]["features"]["real"])
        self.assertEqual(backend.calls[0]["question"]["criteria"]["class_0"]["meaning"], "healthy")
        self.assertNotIn('"outcome":', json.dumps(backend.calls))
        with self.assertRaises(ValueError):
            c.fit(X.assign(outcome=[0, 1]), [0, 1])
        with self.assertRaises(ValueError):
            c.predict_proba(X.assign(outcome=[0, 1]))

    def test_malformed_responses_are_not_cached(self):
        valid = FakeBackend().predict({"question": {"criteria": {"class_0": None, "class_1": None}}})
        invalids = [{}, {"class_0": 1}, {"class_0": -0.1, "class_1": 1.1},
                    {"class_0": float("nan"), "class_1": 0.9}, {"class_0": 0.2, "class_1": 0.2}]
        for probabilities in invalids:
            with self.subTest(probabilities=probabilities):
                response = dict(valid, probabilities=probabilities)
                c = self.classifier(FakeBackend(response=response)).fit(self.X, [0, 1])
                with self.assertRaises(ValueError):
                    c.predict_proba(self.X)
                self.assertEqual(list(Path(self.tmp.name).rglob("*.json")), [])
        for updates in ({"choice": "unknown"}, {"model": "different"}):
            c = self.classifier(FakeBackend(response=dict(valid, **updates))).fit(self.X, [0, 1])
            with self.assertRaises(ValueError):
                c.predict_proba(self.X)

    def test_authentication_failure_propagates_without_cache(self):
        c = self.classifier(FakeBackend(response=PermissionError("auth"))).fit(self.X, [0, 1])
        with self.assertRaises(RowPredictionError) as failure:
            c.predict(self.X)
        self.assertEqual(len(failure.exception.failures), 2)
        self.assertEqual(failure.exception.failures[0]["error_type"], "PermissionError")
        self.assertEqual(list(Path(self.tmp.name).rglob("*.json")), [])

    def test_cache_survives_interruption_and_separates_models_and_prompts(self):
        backend = FakeBackend()
        backend.fail_after = 1
        c = self.classifier(backend).fit(self.X, [0, 1])
        with self.assertRaises(KeyboardInterrupt):
            c.predict_proba(self.X)
        resumed = self.classifier().fit(self.X, [0, 1])
        resumed.predict_proba(self.X)
        self.assertEqual(len(resumed.backend.calls), 1)
        other = self.classifier(FakeBackend("jev-other-version")).fit(self.X, [0, 1])
        other.predict_proba(self.X)
        self.assertEqual(len(other.backend.calls), 2)
        changed = self.classifier(instructions="A different task instruction").fit(self.X, [0, 1])
        changed.predict_proba(self.X)
        self.assertEqual(len(changed.backend.calls), 2)

    def test_empty_predict_and_schema_errors(self):
        c = self.classifier()
        with self.assertRaises(ValueError):
            c.predict(self.X)
        c.fit(self.X, [1, 2])
        self.assertEqual(c.predict_proba(self.X.iloc[:0]).shape, (0, 2))
        with self.assertRaises(ValueError):
            c.predict(self.X[["city", "age"]])
        with self.assertRaises(ValueError):
            c.fit(self.X, [1, 1])
        with self.assertRaises(ValueError):
            c.fit(self.X, [1, None])

    def test_concurrency_is_bounded(self):
        import threading
        import time
        class CountingBackend(FakeBackend):
            active = 0
            maximum = 0
            lock = threading.Lock()
            def predict(self, request):
                with self.lock:
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                time.sleep(0.01)
                result = super().predict(request)
                with self.lock:
                    self.active -= 1
                return result
        backend = CountingBackend()
        c = JevClassifier(backend, cache_dir=self.tmp.name, concurrency=2, batch_size=1)
        X = pd.DataFrame({"x": range(6)})
        c.fit(X, [0, 1, 0, 1, 0, 1]).predict(X)
        self.assertEqual(backend.maximum, 2)

    def test_failed_row_does_not_stop_later_rows_and_resume_only_requests_gap(self):
        class OneBadRow(FakeBackend):
            bad = True
            def predict(self, request):
                if request["state"]["features"]["x"] == 1 and self.bad:
                    self.calls.append(copy.deepcopy(request))
                    raise TimeoutError("unsafe raw exception body")
                return super().predict(request)
        backend = OneBadRow()
        X = pd.DataFrame({"x": [0, 1, 2, 3]}, index=[10, 20, 30, 40])
        c = JevClassifier(backend, cache_dir=self.tmp.name, concurrency=2, batch_size=1).fit(X, [0, 1, 0, 1])
        with self.assertRaises(RowPredictionError) as raised:
            c.predict_proba(X)
        failure = raised.exception
        self.assertEqual(len(backend.calls), 4)
        self.assertEqual(failure.failures[0]["row_position"], 1)
        self.assertEqual(failure.failures[0]["row_index"], 20)
        self.assertTrue(np.isnan(failure.probabilities[1]).all())
        np.testing.assert_allclose(failure.probabilities[[0, 2, 3]], [[0.1, 0.9]] * 3)
        self.assertEqual(len(c.records), 3)
        self.assertNotIn("unsafe raw", json.dumps(failure.failures))
        backend.bad = False
        c.predict_proba(X)
        self.assertEqual(len(backend.calls), 5)

    def test_validation_reason_is_specific_and_safe(self):
        response = {"model": "jev-2026-10-01", "choice": "class_1",
                    "probabilities": {"class_0": 0.33, "class_1": 0.55}}
        c = self.classifier(FakeBackend(response=response)).fit(self.X, [0, 1])
        with self.assertRaises(RowPredictionError) as raised:
            c.predict_proba(self.X)
        self.assertIn("sum to 0.88", raised.exception.failures[0]["message"])
        self.assertIn("expected 1", raised.exception.failures[0]["message"])
        error = ConnectionError("Bearer PRIVATE-KEY")
        self.assertNotIn("PRIVATE-KEY", json.dumps(error_details(error)))

    def test_rounded_probabilities_and_disagreeing_choice_are_usable_and_auditable(self):
        response = {"model": "jev-2026-10-01", "choice": "class_0", "confidence": 0.81,
                    "probabilities": {"class_0": 0.33, "class_1": 0.66},
                    "usage": {"input_tokens": 11}, "request_id": "test-rounded"}
        backend = FakeBackend(response=response)
        c = self.classifier(backend).fit(self.X, [0, 1])
        p = c.predict_proba(self.X)
        np.testing.assert_allclose(p, [[1/3, 2/3]] * 2)
        self.assertEqual(c.predict(self.X).tolist(), [1, 1])
        self.assertEqual(c.records[0]["confidence"], 0.81)
        self.assertEqual(c.records[0]["api_choice"], "class_0")
        self.assertEqual(c.records[0]["evaluated_choice"], "class_1")
        self.assertEqual(c.records[0]["raw_probabilities"], response["probabilities"])
        self.assertEqual(len(c.records[0]["warnings"]), 2)
        self.assertEqual(c.decision_details(2)["confidence"], [0.81, 0.81])
        cached = next(Path(self.tmp.name).rglob("*.json"))
        self.assertEqual(json.loads(cached.read_text())["confidence"], 0.81)
        self.assertEqual(json.loads(cached.read_text())["probabilities"], response["probabilities"])

    def test_legacy_cache_has_no_invented_confidence(self):
        c = self.classifier().fit(self.X, [0, 1])
        c.predict_proba(self.X)
        self.assertEqual(c.decision_details(2)["confidence"], [None, None])
        self.assertTrue(all("confidence" in r for r in c.records))

    def test_sharded_cache_reads_existing_flat_entries(self):
        cache = PredictionCache(self.tmp.name)
        request = {'row': 1}
        identity = {'model': 'example'}
        shard_path = cache.path(request, identity)
        flat_path = cache.directory / shard_path.name
        flat_path.write_text(json.dumps({'choice': 'old'}))
        self.assertEqual(cache.get(request, identity), {'choice': 'old'})
        self.assertFalse(shard_path.exists())
        cache.put(request, identity, {'choice': 'new'})
        self.assertEqual(shard_path.parent.name, flat_path.name[:2])
        self.assertEqual(cache.get(request, identity), {'choice': 'new'})

    def test_invalid_response_retains_answer_and_usage_for_diagnosis(self):
        response = {"model": "jev-2026-10-01", "choice": "class_1", "confidence": 0.8,
                    "probabilities": {"class_0": 0.2, "class_1": 0.2},
                    "usage": {"input_tokens": 10}, "request_id": "rejected-response"}
        c = self.classifier(FakeBackend(response=response)).fit(self.X, [0, 1])
        with self.assertRaises(RowPredictionError) as raised:
            c.predict_proba(self.X)
        self.assertEqual(raised.exception.failures[0]["response"], response)
        self.assertEqual(list(Path(self.tmp.name).rglob("*.json")), [])

    def test_payment_error_stops_further_rows(self):
        class PaymentError(Exception):
            status = 402
        backend = FakeBackend(response=PaymentError())
        c = self.classifier(backend).fit(self.X, [0, 1])
        with self.assertRaises(PaymentError):
            c.predict_proba(self.X)
        self.assertEqual(len(backend.calls), 1)
        self.assertIn("Payment Required", error_details(PaymentError())["message"])

    def test_slow_request_does_not_hold_other_worker_idle(self):
        import threading
        third_started = threading.Event()
        class Backend(FakeBackend):
            def predict(self, request):
                x = request['state']['features']['x']
                if x == 0 and not third_started.wait(2):
                    raise AssertionError('The free worker did not start row three')
                if x == 2:
                    third_started.set()
                result = super().predict(request)
                if x == 0:
                    result['probabilities'] = {'class_0': 0.9, 'class_1': 0.1}
                    result['choice'] = 'class_0'
                return result
        with tempfile.TemporaryDirectory() as directory:
            X = pd.DataFrame({'x': [0, 1, 2, 3]})
            c = JevClassifier(Backend(), cache_dir=directory, concurrency=2, batch_size=1).fit(X, [0, 1, 0, 1])
            np.testing.assert_allclose(c.predict_proba(X), [[0.9, 0.1]] + [[0.1, 0.9]] * 3)
