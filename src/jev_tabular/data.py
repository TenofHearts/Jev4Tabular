"""Shared raw-table schema and label preparation; no training examples are retained."""
import datetime
import math

import numpy as np
import pandas as pd

from .errors import PredictionValidationError

ROW_SAMPLING = {'method': 'stratified-v1', 'seed': 0}


def sample_test_rows(X, y, max_rows, problem_type):
    """Choose seeded test positions within class or empirical-quantile strata."""
    if max_rows is None or len(X) <= max_rows:
        return X, y
    if problem_type == 'regression':
        ordered = np.argsort(y.to_numpy(), kind='stable')
        groups = np.array_split(ordered, min(10, max_rows))
    else:
        groups = list(y.groupby(y, sort=False, observed=True, dropna=False).indices.values())

    sizes = np.array([len(group) for group in groups])
    quotas = max_rows * sizes / len(X)
    # Give each stratum a row when feasible, then minimize departures from its quota.
    minimum = int(max_rows >= len(groups))
    counts = np.maximum(quotas.astype(int), minimum)
    while counts.sum() < max_rows:
        group = np.argmax(np.where(counts < sizes, quotas - counts, -np.inf))
        counts[group] += 1
    while counts.sum() > max_rows:
        group = np.argmax(np.where(counts > minimum, counts - quotas, -np.inf))
        counts[group] -= 1

    rng = np.random.default_rng(ROW_SAMPLING['seed'])
    positions = np.sort(np.concatenate([rng.choice(group, count, replace=False)
                                        for group, count in zip(groups, counts)]))
    return X.iloc[positions], y.iloc[positions]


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


class TabularSchema:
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

