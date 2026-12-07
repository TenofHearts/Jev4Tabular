"""Guard the AutoGluon boundary where transform_proba renames without reordering."""
import sys
import unittest
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pandas as pd

from jev_tabular.data import sample_test_rows
from jev_tabular.evaluation import classification_metrics, evaluate, regression_metrics
from jev_tabular.prediction import PredictionResult
from jev_tabular.runner import score_predictions


class ScoringTests(unittest.TestCase):
    def test_supplementary_metrics_and_constant_splits(self):
        scores = classification_metrics(pd.Series([0, 0, 0, 1]), [0, 0, 0, 0])
        self.assertAlmostEqual(scores['macro_f1'], 3 / 7)
        self.assertEqual(scores['mcc'], 0)
        self.assertEqual(scores['adjusted_balanced_accuracy'], 0)
        self.assertIsNone(classification_metrics(pd.Series([0]), [0])['adjusted_balanced_accuracy'])
        self.assertEqual(regression_metrics(pd.Series([1, 1]), np.array([0., 2.])),
                         {'nrmse': None, 'nmae': None, 'spearman_rho': None,
                          'interval_coverage': None, 'normalized_interval_width': None,
                          'interval_valid_rate': None})

    def test_macro_mrr_weights_classes_equally_and_skips_invalid_rankings(self):
        y = pd.Series(['a', 'a', 'b', 'c'])
        options = {'class_0': 'a', 'class_1': 'b', 'class_2': 'c'}
        rankings = [['class_0', 'class_1', 'class_2'], ['class_1', 'class_0', 'class_2'],
                    ['class_0', 'class_1', 'class_2'], ['class_0', 'class_1', 'class_2']]
        result = PredictionResult(list(options.values()), options, list(y), details={'ranked_classes': rankings})
        task = NS(problem_type='multiclass')
        metrics = evaluate(task, y, result)
        macro_mrr = (0.75 + 0.5 + 1 / 3) / 3
        baseline = (1 + 1 / 2 + 1 / 3) / 3
        self.assertEqual(metrics['mcc'], 1)
        self.assertAlmostEqual(metrics['macro_mrr'], macro_mrr)
        self.assertAlmostEqual(metrics['adjusted_macro_mrr'], (macro_mrr - baseline) / (1 - baseline))
        self.assertEqual(metrics['ranking_valid_rate'], 1.0)
        rankings[0] = ['class_0', 'class_0', 'class_2']
        metrics = evaluate(task, y, result)
        self.assertEqual(metrics['mcc'], 1)
        partial_macro_mrr = (0.5 + 0.5 + 1 / 3) / 3
        self.assertAlmostEqual(metrics['macro_mrr'], partial_macro_mrr)
        self.assertAlmostEqual(metrics['adjusted_macro_mrr'], (partial_macro_mrr - baseline) / (1 - baseline))
        self.assertEqual(metrics['ranking_valid_rate'], 0.75)
        rankings[3] = None
        self.assertAlmostEqual(evaluate(task, y, result)['macro_mrr'], 0.5)
        rankings[:] = [None] * len(y)
        metrics = evaluate(task, y, result)
        self.assertIsNone(metrics['macro_mrr'])
        self.assertIsNone(metrics['adjusted_macro_mrr'])
        self.assertEqual(metrics['ranking_valid_rate'], 0.0)

    def test_classification_cap_is_seeded_stratified_and_keeps_indices_aligned(self):
        y = pd.Series(['majority'] * 87 + ['middle'] * 12 + ['rare'], index=range(100, 200))
        X = pd.DataFrame({'value': y.index}, index=y.index)
        first, labels = sample_test_rows(X, y, 20, 'multiclass')
        second, _ = sample_test_rows(X, y, 20, 'multiclass')
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_index_equal(first.index, labels.index)
        self.assertEqual(labels.value_counts().to_dict(), {'majority': 17, 'middle': 2, 'rare': 1})
        self.assertEqual(len(sample_test_rows(X, y, 2, 'multiclass')[0]), 2)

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
