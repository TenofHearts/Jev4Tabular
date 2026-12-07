"""Shared evaluation for hard labels and optional probability predictions."""
import numpy as np
import pandas as pd

from .data import scalar
from .prediction import complete_class_ranking


def score_predictions(task, y, probabilities):
    """Use the task's official scorer and its framework label ordering."""
    from autogluon.core.data.label_cleaner import LabelCleaner
    from autogluon.core.metrics import get_metric
    scorer = get_metric(task.eval_metric, problem_type=task.problem_type)
    if task.problem_type == "regression":
        return {"metric": task.eval_metric, "score": float(scorer(y, probabilities)),
                "error": float(scorer.error(y, probabilities))}
    # Encoding is confined to evaluation; Jev always sees original semantic labels.
    cleaner = LabelCleaner.construct(problem_type=task.problem_type, y=pd.Series(probabilities.columns))
    encoded_y = cleaner.transform(y)
    # LabelCleaner's transform_proba renames columns in place; it does not sort
    # them. Align the original-label frame first, including binary positive class.
    ordered = probabilities.reindex(columns=cleaner.ordered_class_labels)
    encoded_p = cleaner.transform_proba(ordered, as_pandas=True)
    if scorer.needs_pred:
        values = probabilities.idxmax(axis=1)
        pred = cleaner.transform(values)
    elif task.problem_type == "binary":
        pred = encoded_p.iloc[:, 1].to_numpy() if getattr(encoded_p, "ndim", 1) == 2 else np.asarray(encoded_p)
    else:
        pred = np.asarray(encoded_p)
    return {"metric": task.eval_metric, "score": float(scorer(encoded_y, pred)),
            "error": float(scorer.error(encoded_y, pred))}


def evaluate(task, y, result, scorer=score_predictions):
    problem_type = getattr(task, 'problem_type', None)
    if problem_type == 'regression':
        predictions = np.asarray(result.predictions, dtype=float)
        return {**scorer(task, y, predictions), **regression_metrics(y, predictions, result.details)}
    hard_metrics = classification_metrics(y, result.predictions)
    mcc = hard_metrics['mcc']
    metrics = (scorer(task, y, result.probabilities) if result.probabilities is not None
               else {'metric': 'mcc', 'score': mcc, 'error': 1 - mcc})
    if problem_type == 'multiclass':
        hard_metrics.update(ranking_metrics(y, result.option_to_label, result.details.get('ranked_classes')))
    return {**metrics, **hard_metrics}


def classification_metrics(y, predictions):
    """Compute class-aware metrics with the original label types preserved."""
    codes, labels = pd.factorize(pd.Series([*y, *predictions], dtype=object))
    truth, predicted = codes[:len(y)], codes[len(y):]
    size = len(labels)
    counts = np.bincount(truth * size + predicted, minlength=size * size)
    confusion = counts.reshape(size, size).astype(float)
    support = confusion.sum(axis=1)
    selected = confusion.sum(axis=0)
    correct = confusion.diagonal()
    total = float(len(y))
    observed = support > 0
    balanced = float(np.mean(correct[observed] / support[observed]))
    chance = 1 / int(observed.sum())
    denominator = np.sqrt((total**2 - selected @ selected) * (total**2 - support @ support))
    return {'accuracy': float(correct.sum() / total),
            'mcc': float((correct.sum() * total - selected @ support) / denominator) if denominator else 0.0,
            'adjusted_balanced_accuracy': (balanced - chance) / (1 - chance) if chance < 1 else None,
            'macro_f1': float(np.mean(2 * correct / (support + selected)))}


def ranking_metrics(y, option_to_label, rankings):
    metrics = {'macro_mrr': None, 'adjusted_macro_mrr': None, 'ranking_valid_rate': None}
    k = len(option_to_label)
    if k < 2 or rankings is None or len(rankings) != len(y) or not len(y):
        return metrics
    label_to_option = {label: option for option, label in option_to_label.items()}
    by_class = {}
    for target, ranking in zip(y, rankings):
        option = label_to_option.get(scalar(target))
        if option is not None and complete_class_ranking(ranking, option_to_label):
            by_class.setdefault(option, []).append(1 / (ranking.index(option) + 1))
    metrics['ranking_valid_rate'] = sum(map(len, by_class.values())) / len(y)
    if not by_class:
        return metrics
    macro_mrr = float(np.mean([np.mean(values) for values in by_class.values()]))
    chance = sum(1 / rank for rank in range(1, k + 1)) / k
    return {**metrics, 'macro_mrr': macro_mrr, 'adjusted_macro_mrr': (macro_mrr - chance) / (1 - chance)}


def regression_metrics(y, predictions, details=None):
    targets = np.asarray(y, dtype=float)
    scale = targets.std()
    median_baseline = np.mean(np.abs(targets - np.median(targets)))
    errors = predictions - targets
    target_ranks = pd.Series(targets).rank()
    prediction_ranks = pd.Series(predictions).rank()
    rho = (target_ranks.corr(prediction_ranks)
           if target_ranks.nunique() > 1 and prediction_ranks.nunique() > 1 else None)
    return {'nrmse': float(np.sqrt(np.mean(errors**2)) / scale) if scale else None,
            'nmae': float(np.mean(np.abs(errors)) / median_baseline) if median_baseline else None,
            'spearman_rho': float(rho) if rho is not None else None,
            **interval_metrics(targets, scale, details or {})}


def interval_metrics(targets, scale, details):
    metrics = {'interval_coverage': None, 'normalized_interval_width': None, 'interval_valid_rate': None}
    lower, upper = details.get('lower_bound'), details.get('upper_bound')
    if (lower is None or upper is None or not len(targets)
            or len(lower) != len(targets) or len(upper) != len(targets)):
        return metrics
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    valid = np.isfinite(lower) & np.isfinite(upper) & (lower <= upper)
    metrics['interval_valid_rate'] = float(valid.mean())
    if valid.any():
        low, high, observed = lower[valid], upper[valid], targets[valid]
        metrics['interval_coverage'] = float(np.mean((low <= observed) & (observed <= high)))
        if scale:
            with np.errstate(over='ignore', invalid='ignore'):
                width = np.mean((high - low) / scale)
            metrics['normalized_interval_width'] = float(width) if np.isfinite(width) else None
    return metrics
