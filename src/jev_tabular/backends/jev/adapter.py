"""Hosted-system adapter for the pinned TabArena ExternalSystemModel contract."""
import numpy as np
import pandas as pd
from tabarena.benchmark.exec_models import ExternalSystemModel

from ...errors import RowPredictionError
from ...prediction import PredictionResult
from .classifier import JevClassifier


class JevSystemModel(ExternalSystemModel):
    # Raw names and labels are essential prompt semantics. The parent establishes these
    # defaults too; make the requirement explicit so framework encodings cannot leak in.
    preprocess_data = False
    preprocess_label = False
    uses_ray = False

    def __init__(self, *, backend, classifier_options=None, **kwargs):
        super().__init__(**kwargs)
        self.backend = backend
        self.classifier_options = classifier_options or {}

    def _fit_system(self, X, y, *, target_name, problem_type, **kwargs):
        from .regressor import JevRegressor
        processor = JevRegressor if problem_type == "regression" else JevClassifier
        self.classifier = processor(
            self.backend, target_name=target_name, **self.classifier_options,
        ).fit(X, y)
        return self

    def predict_result(self, X):
        from .regressor import JevRegressor
        if isinstance(self.classifier, JevRegressor):
            return self.classifier.predict_result(X)
        try:
            probabilities = self.predict_proba(X)
        except RowPredictionError as error:
            probabilities = pd.DataFrame(error.probabilities, index=X.index,
                                         columns=self.classifier.classes_)
        valid = np.isfinite(probabilities.to_numpy()).all(axis=1)
        predictions = [self.classifier.classes_[row.argmax()] if ok else None
                       for row, ok in zip(probabilities.to_numpy(), valid)]
        return PredictionResult(list(self.classifier.classes_), self.classifier.option_to_label_,
                                predictions, probabilities,
                                getattr(self.classifier, 'failures', []), self.classifier.records,
                                self.classifier.batch_records, self.classifier.request_statistics(),
                                self.classifier.decision_details(len(X)))

    @property
    def prediction_processor(self):
        return self.classifier

    def _predict_proba(self, X):
        return pd.DataFrame(self.classifier.predict_proba(X), index=X.index,
                            columns=self.classifier.classes_)

    def _predict(self, X):
        return pd.Series(self.classifier.predict(X), index=X.index)
