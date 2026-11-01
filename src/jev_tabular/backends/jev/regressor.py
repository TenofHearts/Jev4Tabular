"""Bounded regression using a training-range Score rubric, without examples."""
import math

import numpy as np

from ...data import scalar
from ...errors import PredictionValidationError, RowPredictionError
from ...prediction import PredictionResult
from ...regression import JEV_SCORE_ANCHORS, REGRESSION_POLICY, fit_regression
from .classifier import JevClassifier


class JevRegressor(JevClassifier):
    def fit(self, X, y):
        return fit_regression(self, X, y)

    def request(self, row):
        anchors = np.linspace(self.minimum_, self.maximum_, JEV_SCORE_ANCHORS)
        return {"question_type": "score", "regression_policy": REGRESSION_POLICY,
                "state": {"features": {name: scalar(row[name]) for name in self.feature_names_in_},
                          "target_name": self.target_name},
                "question": {"instructions": f"Predict {self.target_name} in its original units. "
                             "Rate the row using the ordered target-value anchors. " + self.instructions,
                             "criteria": [{"target_value": float(value)} for value in anchors]}}

    def _validate(self, response):
        model = response.get("model")
        if not isinstance(model, str) or not model or (
            self.backend.identity.get("model") and model != self.backend.identity["model"]
        ):
            raise PredictionValidationError("Missing or mismatched model identity")
        score = response.get("score")
        maximum_score = JEV_SCORE_ANCHORS - 1
        if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= maximum_score:
            raise PredictionValidationError(f"Expected a finite score between 0 and {maximum_score}")
        return self.minimum_ + (score / maximum_score) * (self.maximum_ - self.minimum_)

    def _diagnostics(self, response, values):
        return {"score": response.get("score"), "prediction": float(values)}

    def decision_details(self, size):
        return {"regression_policy": REGRESSION_POLICY,
                "training_target_range": [self.minimum_, self.maximum_]}

    def _prediction_width(self):
        return 1

    def predict_result(self, X):
        self._check_frame(X)
        if list(X.columns) != self.feature_names_in_:
            raise PredictionValidationError("Prediction schema differs from fit schema")
        # A scalar column uses the shared executor and row recovery.
        if self.minimum_ == self.maximum_:
            values = np.full(len(X), self.minimum_)
            self.failures = []
        else:
            try:
                values = super().predict_proba(X)[:, 0]
            except RowPredictionError as error:
                values = np.asarray(error.probabilities)[:, 0]
        return PredictionResult([], {}, [float(v) if np.isfinite(v) else None for v in values],
                                failures=self.failures, records=self.records,
                                batch_records=self.batch_records, statistics=self.request_statistics(),
                                details=self.decision_details(len(X)))

    def predict(self, X):
        result = self.predict_result(X)
        if result.failures:
            raise RowPredictionError(np.array(result.predictions, dtype=float), result.failures)
        return np.array(result.predictions, dtype=float)
