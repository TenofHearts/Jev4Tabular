"""Guard the AutoGluon boundary where transform_proba renames without reordering."""
import sys
import unittest
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pandas as pd

from jev_tabular.runner import score_predictions


class ScoringTests(unittest.TestCase):
    def test_original_columns_align_to_official_class_order(self):
        cleaner_module = ModuleType("autogluon.core.data.label_cleaner")
        metrics_module = ModuleType("autogluon.core.metrics")
        captured = []
        class Cleaner:
            def __init__(self, labels):
                self.ordered_class_labels = sorted(labels)
                self.mapping = {label: i for i, label in enumerate(self.ordered_class_labels)}
            def transform(self, values):
                return values.map(self.mapping)
            def transform_proba(self, frame, **kwargs):
                result = frame.copy()
                result.columns = range(len(result.columns))
                return result
        cleaner_module.LabelCleaner = NS(construct=lambda *, problem_type, y: Cleaner(y))
        class Scorer:
            needs_pred = False
            def __call__(self, y, pred):
                captured.append((list(y), np.asarray(pred)))
                return 0.5
            def error(self, y, pred):
                return 0.5
        metrics_module.get_metric = lambda *args, **kwargs: Scorer()
        with patch.dict(sys.modules, {"autogluon.core.data.label_cleaner": cleaner_module,
                                      "autogluon.core.metrics": metrics_module}):
            probabilities = pd.DataFrame([[0.8, 0.2], [0.1, 0.9]], columns=["yes", "no"])
            score_predictions(NS(problem_type="binary", eval_metric="roc_auc"),
                              pd.Series(["yes", "no"]), probabilities)
            self.assertEqual(captured[-1][0], [1, 0])
            np.testing.assert_allclose(captured[-1][1], [0.8, 0.1])
            probabilities = pd.DataFrame([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]], columns=["C", "A", "B"])
            score_predictions(NS(problem_type="multiclass", eval_metric="log_loss"),
                              pd.Series(["C", "A"]), probabilities)
            self.assertEqual(captured[-1][0], [2, 0])
            np.testing.assert_allclose(captured[-1][1], [[0.1, 0.1, 0.8], [0.8, 0.1, 0.1]])
