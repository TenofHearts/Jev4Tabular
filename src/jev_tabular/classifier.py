"""A zero-shot estimator: fit records only schema and the label vocabulary."""
from concurrent.futures import ThreadPoolExecutor
import datetime
import math
import threading
import time

import numpy as np
import pandas as pd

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
    def __init__(self, backend, *, cache_dir="cache/predictions", concurrency=2,
                 target_name="target", instructions="", label_descriptions=None):
        if type(concurrency) is not int or concurrency < 1:
            raise ValueError("concurrency must be positive")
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
            raise ValueError("X and y lengths differ")
        self.feature_names_in_ = list(X.columns)
        observed = list(pd.unique(pd.Series(y, dtype=object)))
        values = list(classes) if classes is not None else observed
        if len(values) < 2 or any(pd.isna(v) for v in values):
            raise ValueError("At least two nonmissing classes are required")
        if len(set(values)) != len(values) or not set(observed).issubset(set(values)):
            raise ValueError("Invalid or incomplete class vocabulary")
        # Object dtype preserves labels such as integer 1 and string '1' independently.
        self.classes_ = np.array(values, dtype=object)
        self.option_to_label_ = {f"class_{i}": scalar(v) for i, v in enumerate(values)}
        self.label_to_option_ = {v: k for k, v in self.option_to_label_.items()}
        return self

    def _check_frame(self, X):
        if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
            raise ValueError("X must be a DataFrame with unique feature names")
        if any(not isinstance(name, str) for name in X.columns):
            raise ValueError("Original feature names must be strings")
        if self.target_name in X.columns:
            raise ValueError("Target column must not appear in features")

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
            raise ValueError("Missing resolved model identity")
        expected_model = self.backend.identity.get("model")
        if expected_model and response["model"] != expected_model:
            raise ValueError("Response model differs from cache model identity")
        probabilities = response["probabilities"]
        if set(probabilities) != set(self.option_to_label_):
            raise ValueError("Incomplete or unexpected probability keys")
        values = np.array([probabilities[k] for k in self.option_to_label_], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("Invalid probabilities")
        if not np.isclose(values.sum(), 1, atol=1e-5, rtol=0):
            raise ValueError("Probabilities do not sum to one")
        if response["choice"] not in self.option_to_label_:
            raise ValueError("Unknown choice")
        if probabilities[response["choice"]] < values.max():
            raise ValueError("Choice disagrees with probabilities")
        return values

    def _one(self, row):
        request = self.request(row)
        start = time.monotonic()
        identity = dict(self.backend.identity)
        response = self.cache.get(request, identity)
        cached = response is not None
        if response is None:
            response = self.backend.predict(request)
            values = self._validate(response)
            # Re-read after prediction, when an alias may have resolved.
            self.cache.put(request, dict(self.backend.identity), response)
        else:
            values = self._validate(response)
        with self._lock:
            self.records.append({"cached": cached, "seconds": time.monotonic() - start,
                                 "model": response["model"], "usage": response.get("usage"),
                                 "request_id": response.get("request_id")})
        return values

    def predict_proba(self, X):
        if not hasattr(self, "classes_"):
            raise ValueError("Call fit before prediction")
        self._check_frame(X)
        if list(X.columns) != self.feature_names_in_:
            raise ValueError("Prediction schema differs from fit schema")
        # Submit at most concurrency rows at a time, retaining successful rows on failure.
        output = []
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            for start in range(0, len(X), self.concurrency):
                rows = [dict(zip(self.feature_names_in_, values)) for values in
                        X.iloc[start:start+self.concurrency].itertuples(index=False, name=None)]
                output.extend(pool.map(self._one, rows))
        return np.asarray(output, dtype=float).reshape(len(X), len(self.classes_))

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]
