"""The model-neutral result consumed by evaluation and persistence."""
from dataclasses import dataclass, field
from math import isfinite

from .data import scalar


@dataclass
class PredictionResult:
    classes: list
    option_to_label: dict
    predictions: list
    probabilities: object = None
    failures: list = field(default_factory=list)
    records: list = field(default_factory=list)
    batch_records: list = field(default_factory=list)
    statistics: dict = field(default_factory=dict)
    details: dict = field(default_factory=dict)

    def payload(self, index):
        return {"status": "incomplete" if self.failures else "complete",
                "classes": [scalar(c) for c in self.classes],
                "option_to_label": self.option_to_label,
                "index": [scalar(i) for i in index],
                "predictions": [scalar(v) for v in self.predictions],
                "probabilities": ([row.tolist() if all(isfinite(value) for value in row) else None
                                   for row in self.probabilities.to_numpy()]
                                  if self.probabilities is not None else None), **self.details}
