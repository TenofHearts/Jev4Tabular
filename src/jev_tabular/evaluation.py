"""Shared evaluation for hard labels and optional probability predictions."""
import numpy as np
import pandas as pd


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
    if getattr(task, "problem_type", None) == "regression":
        return scorer(task, y, np.asarray(result.predictions, dtype=float))
    accuracy = float(np.mean(np.asarray(result.predictions, dtype=object) == y.to_numpy()))
    metrics = (scorer(task, y, result.probabilities) if result.probabilities is not None
               else {"metric": "accuracy", "score": accuracy, "error": 1 - accuracy})
    return {**metrics, "accuracy": accuracy}
