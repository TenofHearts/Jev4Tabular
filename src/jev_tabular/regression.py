"""Regression semantics shared by the raw-table processors."""
import math
import numbers
import re

import numpy as np

from .errors import PredictionValidationError

JEV_SCORE_ANCHORS = 10

REGRESSION_POLICY = {"version": "regression-v2", "anchors": JEV_SCORE_ANCHORS,
                     "jev_mapping": "expected_level_0_to_9_linear_training_range",
                     "llm_parsing": "complete_finite_decimal_v1"}


def fit_regression(processor, X, y):
    processor._check_frame(X)
    values = list(y)
    if len(X) != len(values) or not values or any(
        isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real)
        or not math.isfinite(v) for v in values
    ):
        raise PredictionValidationError("Regression targets must be nonempty, numeric and finite")
    processor.feature_names_in_ = list(X.columns)
    processor.minimum_ = float(min(values))
    processor.maximum_ = float(max(values))
    if not math.isfinite(processor.maximum_ - processor.minimum_):
        raise PredictionValidationError("Regression target range must be finite")
    processor.classes_ = np.array([], dtype=object)
    processor.option_to_label_ = {}
    return processor


def parse_numeric(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value.strip()
    ):
        raise PredictionValidationError("Expected one complete numeric response")
    number = float(value)
    if not math.isfinite(number):
        raise PredictionValidationError("Numeric response must be finite")
    return number
