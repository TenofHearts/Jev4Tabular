"""Shared raw-table schema, label preparation, and row sampling."""
import datetime
import math
from collections import deque

import numpy as np
import pandas as pd

from .errors import PredictionValidationError

ROW_SAMPLING = {'method': 'stratified-v1', 'seed': 0}
FEW_SHOT_STRATEGIES = ('balanced-v1', 'stratified-v1')


def sample_test_rows(X, y, max_rows, problem_type):
    """Choose seeded test positions within class or empirical-quantile strata."""
    if max_rows is None or len(X) <= max_rows:
        return X, y
    groups = _sampling_groups(y, max_rows, problem_type)
    sizes = np.array([len(group) for group in groups])
    counts = _stratified_counts(sizes, max_rows, len(X))
    rng = np.random.default_rng(ROW_SAMPLING['seed'])
    positions = np.sort(np.concatenate([rng.choice(group, count, replace=False)
                                        for group, count in zip(groups, counts)]))
    return X.iloc[positions], y.iloc[positions]


def _sampling_groups(y, count, problem_type):
    if problem_type == 'regression':
        ordered = np.argsort(y.to_numpy(), kind='stable')
        return np.array_split(ordered, min(10, count))
    return list(y.groupby(y, sort=False, observed=True, dropna=False).indices.values())


def _balanced_counts(sizes, count):
    counts = np.zeros_like(sizes)
    while count:
        available = np.flatnonzero(counts < sizes)
        step, remainder = divmod(count, len(available))
        if not step:
            counts[available[:remainder]] += 1
            break
        added = np.minimum(sizes[available] - counts[available], step)
        counts[available] += added
        count -= added.sum()
    return counts


def _stratified_counts(sizes, count, population):
    quotas = count * sizes / population
    # Give each stratum a row when feasible, then minimize departures from its quota.
    minimum = int(count >= len(sizes))
    counts = np.maximum(quotas.astype(int), minimum)
    allocated = counts.sum()
    while allocated < count:
        group = np.argmax(np.where(counts < sizes, quotas - counts, -np.inf))
        counts[group] += 1
        allocated += 1
    while allocated > count:
        group = np.argmax(np.where(counts > minimum, counts - quotas, -np.inf))
        counts[group] -= 1
        allocated -= 1
    return counts


def validate_few_shot_options(count, strategy, seed):
    if type(count) is not int or count < 0:
        raise ValueError('few_shot_examples must be a nonnegative integer')
    if not isinstance(strategy, str) or strategy not in FEW_SHOT_STRATEGIES:
        raise ValueError('few_shot_strategy must be balanced-v1 or stratified-v1')
    if type(seed) is not int or seed < 0:
        raise ValueError('few_shot_seed must be a nonnegative integer')


def sample_few_shot_examples(X, y, count, problem_type, *, strategy='balanced-v1', seed=0):
    """Return aligned training rows and targets in seeded round-robin prompt order.

    Balanced allocation fills strata equally until they run out of rows. Stratified
    allocation follows training frequencies and covers every stratum when feasible.
    The seed determines tie priority, row draws, and the order within each round.
    """
    validate_few_shot_options(count, strategy, seed)
    if problem_type not in ('binary', 'multiclass', 'regression'):
        raise ValueError(f'Unknown problem type: {problem_type}')
    if len(X) != len(y):
        raise ValueError('X and y lengths differ')
    if not isinstance(y, pd.Series):
        y = pd.Series(y, index=X.index, dtype=object)
    count = min(count, len(X))
    if count == 0:
        return X.iloc[:0], y.iloc[:0]

    groups = _sampling_groups(y, count, problem_type)
    rng = np.random.default_rng(seed)
    groups = [groups[i] for i in rng.permutation(len(groups))]
    sizes = np.array([len(group) for group in groups])
    counts = (_balanced_counts(sizes, count) if strategy == 'balanced-v1'
              else _stratified_counts(sizes, count, len(X)))
    pending = deque(deque(rng.choice(group, size, replace=False))
                    for group, size in zip(groups, counts) if size)
    positions = []
    while pending:
        group = pending.popleft()
        positions.append(group.popleft())
        if group:
            pending.append(group)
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

