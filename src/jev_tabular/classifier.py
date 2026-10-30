"""A zero-shot estimator: fit records only schema and the label vocabulary."""
import datetime
import math
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import numpy as np
import pandas as pd

from .errors import PredictionValidationError, RowPredictionError, blocks_run, error_details
from .storage import PredictionCache


def scalar(value):
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            return {"nonfinite": str(value)}
    if isinstance(value, (datetime.datetime, datetime.date, pd.Timestamp)):
        return value.isoformat()
    if isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported cell type: {type(value).__name__}")


class JevClassifier:
    def __init__(self, backend, *, cache_dir="cache/predictions", concurrency=24,
                 target_name="target", instructions="", label_descriptions=None, batch_size=50,
                 max_input_tokens=60000, max_question_tokens=30000):
        if type(concurrency) is not int or concurrency < 1:
            raise PredictionValidationError("concurrency must be positive")
        if type(batch_size) is not int or not 1 <= batch_size <= 50:
            raise PredictionValidationError("batch_size must be between 1 and 50")
        for name, value, ceiling in (("max_input_tokens", max_input_tokens, 64000),
                                     ("max_question_tokens", max_question_tokens, 32000)):
            if type(value) is not int or not 1 <= value <= ceiling:
                raise PredictionValidationError(f"{name} must be between 1 and {ceiling}")
            setattr(self, name, value)
        if max_question_tokens > max_input_tokens:
            raise PredictionValidationError("max_question_tokens must not exceed max_input_tokens")
        self.batch_size = batch_size
        self.batch_records = []
        self.backend = backend
        self.cache = PredictionCache(cache_dir)
        self.concurrency = concurrency
        self.target_name = target_name
        self.instructions = instructions
        self.label_descriptions = label_descriptions or {}
        self.records = []
        self._lock = threading.Lock()

    def fit(self, X, y, *, classes=None):
        self._check_frame(X)
        if len(X) != len(y):
            raise PredictionValidationError("X and y lengths differ")
        self.feature_names_in_ = list(X.columns)
        observed = list(pd.unique(pd.Series(y, dtype=object)))
        values = list(classes) if classes is not None else observed
        if len(values) < 2 or any(pd.isna(v) for v in values):
            raise PredictionValidationError("At least two nonmissing classes are required")
        if len(set(values)) != len(values) or not set(observed).issubset(set(values)):
            raise PredictionValidationError("Invalid or incomplete class vocabulary")
        # Object dtype preserves labels such as integer 1 and string '1' independently.
        self.classes_ = np.array(values, dtype=object)
        self.option_to_label_ = {f"class_{i}": scalar(v) for i, v in enumerate(values)}
        self.label_to_option_ = {v: k for k, v in self.option_to_label_.items()}
        return self

    def _check_frame(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise PredictionValidationError("X must be a DataFrame with unique feature names")
        if any(not isinstance(name, str) for name in X.columns):
            raise PredictionValidationError("Original feature names must be strings")
        if self.target_name in X.columns:
            raise PredictionValidationError("Target column must not appear in features")

    def request(self, row):
        criteria = {}
        for key, label in self.option_to_label_.items():
            criteria[key] = {"label": label, "meaning": self.label_descriptions.get(label)}
        return {
            "state": {"features": {name: scalar(row[name]) for name in self.feature_names_in_},
                      "target_name": self.target_name},
            "question": {"instructions": f"Predict {self.target_name} from this row. "
                         "Select exactly one available class. " + self.instructions,
                         "criteria": criteria},
        }

    def _validate(self, response):
        if not isinstance(response.get("model"), str) or not response["model"]:
            raise PredictionValidationError("Missing resolved model identity")
        expected_model = self.backend.identity.get("model")
        if expected_model and response["model"] != expected_model:
            raise PredictionValidationError("Response model differs from cache model identity")
        probabilities = response.get("probabilities")
        if not isinstance(probabilities, dict):
            raise PredictionValidationError("Missing probability mapping")
        if set(probabilities) != set(self.option_to_label_):
            raise PredictionValidationError(
                f"Incomplete or unexpected probability keys: expected {len(self.option_to_label_)}, "
                f"received {len(probabilities)} (class keys must match exactly)")
        try:
            values = np.array([probabilities[k] for k in self.option_to_label_], dtype=float)
        except (ValueError, TypeError) as error:
            raise PredictionValidationError("Probability values must be numeric") from error
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise PredictionValidationError("Invalid probabilities")
        total = values.sum()
        # Responses are often rounded to two decimals. Bound the rounding error
        # by half a last-place unit per class, capped at 5 percentage points.
        rounded = np.allclose(values, np.round(values, 2), atol=1e-12, rtol=0)
        tolerance = min(0.05, 0.005 * len(values)) if rounded else 1e-5
        if total <= 0 or abs(total - 1) > tolerance + 1e-12:
            raise PredictionValidationError(
                f"Probabilities sum to {total:.12g}; expected 1 within {tolerance:.6g}")
        if response.get("choice") not in self.option_to_label_:
            raise PredictionValidationError("Unknown choice")
        confidence = response.get("confidence")
        if confidence is not None and (not isinstance(confidence, (int, float))
                                       or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise PredictionValidationError("API confidence must be finite and between 0 and 1")
        # Probabilities determine evaluated predictions. Preserve a conflicting API
        # choice as a diagnostic rather than discarding the whole response.
        return values / total

    def _diagnostics(self, response, values):
        warnings = []
        total = sum(response["probabilities"].values())
        if not math.isclose(total, 1, abs_tol=1e-12):
            warnings.append(f"normalized_probability_sum:{total:.12g}")
        best = list(self.option_to_label_)[int(values.argmax())]
        if response["probabilities"][response["choice"]] < max(response["probabilities"].values()):
            warnings.append("api_choice_differs_from_probability_argmax")
        return {"confidence": response.get("confidence"), "api_choice": response["choice"],
                "evaluated_choice": best, "raw_probabilities": response["probabilities"],
                "warnings": warnings}

    def _one(self, row, context=None):
        request = self.request(row)
        start = time.monotonic()
        identity = dict(self.backend.identity)
        response = self.cache.get(request, identity)
        cached = response is not None
        if response is None:
            response = self.backend.predict(request)
        try:
            values = self._validate(response)
        except PredictionValidationError as error:
            error.request_id = response.get("request_id")
            error.response = response
            raise
        if not cached:
            # Re-read after prediction, when an alias may have resolved.
            self.cache.put(request, dict(self.backend.identity), response)
        with self._lock:
            self.records.append({**(context or {}), **self._diagnostics(response, values),
                                 "cached": cached, "seconds": time.monotonic() - start,
                                 "model": response["model"], "usage": response.get("usage"),
                                 "request_id": response.get("request_id")})
        return values

    def request_statistics(self):
        sources = ([record.get("response", {}) for record in self.batch_records]
                   if self.batch_size > 1 else [r for r in self.records if not r["cached"]])
        return {"prediction_requests": len(sources), "batch_size": self.batch_size,
                "prediction_rows": sum(not r["cached"] for r in self.records),
                "cache_hits": sum(r["cached"] for r in self.records),
                "tokens": {key: sum((r.get("usage") or {}).get(key, 0) or 0 for r in sources)
                           for key in ("input_tokens", "output_tokens")}}

    def decision_details(self, size):
        # Old cached responses have no confidence. Keep that absence explicit.
        result = {key: [None] * size for key in ("confidence", "api_choice", "evaluated_choice")}
        for record in self.records:
            position = record.get("row_position")
            if position is not None and position < size:
                for key, values in result.items():
                    values[position] = record.get(key)
        return result

    def predict_proba(self, X):
        if not hasattr(self, "classes_"):
            raise PredictionValidationError("Call fit before prediction")
        self._check_frame(X)
        if list(X.columns) != self.feature_names_in_:
            raise PredictionValidationError("Prediction schema differs from fit schema")
        # Keep successes in position and attempt every row, even if a neighbor fails.
        output = np.full((len(X), len(self.classes_)), np.nan)
        failures = []
        self.failures = failures
        self.partial_probabilities_ = output
        if self.batch_size > 1:
            from .batching import predict_batches
            predict_batches(self, X, output, failures)
            if failures:
                raise RowPredictionError(output, failures)
            return output

        def attempt(item):
            position, index, values = item
            context = {"row_position": position, "row_index": None}
            try:
                context["row_index"] = scalar(index)
                row = dict(zip(self.feature_names_in_, values))
                return position, self._one(row, context), None
            except Exception as error:
                if blocks_run(error):
                    raise
                return position, None, {**context, **error_details(error)}

        # A continuously refilled pool avoids waiting for a whole batch when one
        # request is slow. At most concurrency futures exist at any time.
        rows = iter(enumerate(zip(X.index, X.itertuples(index=False, name=None))))
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            pending = set()

            def submit_next():
                try:
                    position, (index, values) = next(rows)
                except StopIteration:
                    return
                pending.add(pool.submit(attempt, (position, index, values)))

            try:
                for _ in range(min(self.concurrency, len(X))):
                    submit_next()
                while pending:
                    done, unfinished = wait(pending, return_when=FIRST_COMPLETED)
                    pending = unfinished
                    for future in done:
                        position, values, failure = future.result()
                        if failure is None:
                            output[position] = values
                        else:
                            failures.append(failure)
                    for _ in done:
                        submit_next()
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
        if failures:
            raise RowPredictionError(output, failures)
        return output

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
