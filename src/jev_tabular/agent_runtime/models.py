"""Persist fitted models alongside recipes so CV always refits from scratch."""

import importlib
import json
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn import ensemble, tree
from sklearn.metrics import log_loss, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import OrdinalEncoder

from .editable_tree import convert


def estimator(family, classification, params):
    suffix = "Classifier" if classification else "Regressor"
    if family == "lightgbm":
        import lightgbm

        return getattr(lightgbm, "LGBM" + suffix)(**{"verbosity": -1, **params})
    if family == "catboost":
        import catboost

        return getattr(catboost, "CatBoost" + suffix)(
            **{"verbose": False, "allow_writing_files": False, **params}
        )
    if family == "xgboost":
        import xgboost

        return getattr(xgboost, "XGB" + suffix)(**params)
    prefix = {
        "dt": "DecisionTree",
        "rf": "RandomForest",
        "et": "ExtraTrees",
        "gb": "GradientBoosting",
        "hgb": "HistGradientBoosting",
    }[family]
    return getattr(tree if family == "dt" else ensemble, prefix + suffix)(**params)


class TreeModel:
    def __init__(self, X, y, meta, family, params, preprocessing="auto"):
        if preprocessing not in ("auto", "median", "ordinal"):
            raise ValueError("Use auto, median or ordinal preprocessing")
        self.classes_ = meta["classes"]
        self.features = list(X.columns)
        self.cat = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]
        self.encoder = None
        if self.cat:
            self.encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=np.nan
            )
            self.encoder.fit(self.categories(X))
        self.medians = None
        matrix = self.transform(X)
        if preprocessing == "median" or (
            preprocessing == "auto" and family in ("dt", "rf", "et", "gb")
        ):
            self.medians = pd.DataFrame(matrix).median().fillna(0).to_numpy()
        params = params.copy()
        if family == "catboost" and "random_seed" in params:
            params.pop("random_state", None)
        else:
            params.setdefault("random_state", meta["seed"])
        self.model = estimator(family, bool(self.classes_), params)
        if self.classes_:
            codes = pd.Categorical(y, categories=self.classes_).codes
            if (codes < 0).any():
                raise ValueError("Unknown or missing class label")
            # Some folds omit a class. XGBoost requires contiguous local labels.
            self.columns, target = np.unique(codes, return_inverse=True)
            if len(self.columns) == 1:
                self.model = None
                return
        else:
            target = y.to_numpy(float)
        self.model.fit(self.transform(X), target)

    def categories(self, X):
        return X[self.cat].astype("string").to_numpy(dtype=object, na_value=np.nan)

    def transform(self, X):
        X = X[self.features].copy()
        if self.encoder:
            values = self.categories(X)
            encoded = self.encoder.transform(values)
            # Preserve NaNs even when training had no missing values in this column.
            encoded[pd.isna(values)] = np.nan
            X[self.cat] = encoded
        a = X.to_numpy(dtype=float, na_value=np.nan)
        return np.where(np.isnan(a), self.medians, a) if self.medians is not None else a

    def _predict(self, X):
        matrix = self.transform(X)
        predict = self.model.predict_proba if self.classes_ else self.model.predict
        # LightGBM invents feature names even though fit and predict both use arrays.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"^X does not have valid feature names, but LGBM(?:Classifier|Regressor) "
                r"was fitted with feature names$",
                category=UserWarning,
            )
            return predict(matrix)

    def predict_proba(self, X):
        local = self._predict(X) if self.model is not None else 1.0
        probabilities = np.zeros((len(X), len(self.classes_)))
        probabilities[:, self.columns] = local
        return probabilities

    def predict(self, X):
        if self.classes_:
            return np.asarray(self.classes_)[self.predict_proba(X).argmax(1)]
        return self._predict(X)


def parse_factory(factory):
    module, name = factory.split(":")
    parts = module.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError("Invalid factory module")
    if parts[0] == "model":
        raise ValueError(
            "The module name 'model' is reserved for the submission loader. Use factory.py instead."
        )
    return module, name


def fit(recipe, X, y, meta):
    if "members" in recipe:
        from .ensemble import Blend

        return Blend(recipe, X, y, meta)
    if "factory" in recipe:
        module, name = parse_factory(recipe["factory"])
        return getattr(importlib.import_module(module), name)().fit(X, y)
    obj = TreeModel(
        X, y, meta, recipe["family"], recipe.get("params", {}), recipe.get("preprocessing", "auto")
    )
    if "edits" in recipe:
        make_editable(obj, recipe["edits"])
    return obj


def make_editable(obj, edits):
    matrix_model = obj.model
    if matrix_model is None:
        if edits:
            raise ValueError("Cannot edit a constant one-class fold")
        return
    labels = [obj.classes_[i] for i in obj.columns] if obj.classes_ else []
    obj.model = convert(matrix_model, obj.features, labels)
    for edit in edits:
        obj.model.edit(**edit)


def cv_count(y, meta):
    if meta["cv_metric"] == "roc_auc":
        support = y.value_counts()
        return min(meta["cv_folds"], int(support.min())) if len(support) == 2 else 0
    return meta["cv_folds"]


def folds(X, y, meta):
    cls = StratifiedKFold if meta["classes"] else KFold
    # Inner stacking folds generate features and do not score individual folds.
    count = max(2, cv_count(y, meta))
    return cls(count, shuffle=True, random_state=meta["seed"]).split(X, y)


def score(model, X, y, meta):
    from .submission import predict

    p = predict(model, X, meta["classes"])
    if meta["cv_metric"] == "roc_auc":
        if y.nunique() < 2:
            return None
        return float(roc_auc_score(y, p[:, 1]))
    if meta["cv_metric"] == "log_loss":
        return float(log_loss(y, p, labels=meta["classes"]))
    return float(root_mean_squared_error(y, p))


def has_node_edits(recipe):
    return any(
        e["op"] in {"prune_node", "set_leaf_values", "set_split"} for e in recipe.get("edits", [])
    ) or any(has_node_edits(member) for member in recipe.get("members", []))


def evaluate(recipe, X, y, meta):
    if has_node_edits(recipe):
        raise ValueError("Node edits apply only to fitted trees. CV refits change node identities.")
    if cv_count(y, meta) < 2:
        return {
            "cv_score": None,
            "fold_scores": [],
            "notes": "ROC AUC CV requires at least two examples per class.",
        }
    scores = []
    for train, test in folds(X, y, meta):
        model = fit(recipe, X.iloc[train], y.iloc[train], meta)
        scores.append(score(model, X.iloc[test], y.iloc[test], meta))
    return {"cv_score": float(np.mean(scores)), "fold_scores": scores}


def tune(recipe, X, y, meta, n_trials=10, timeout_seconds=90, space=None):
    if cv_count(y, meta) < 2:
        return []  # No valid objective. Train the original recipe without tuning.
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    key = "max_leaf_nodes" if recipe["family"] == "hgb" else "max_depth"
    space = space or {key: [3, 5, 7, 9, 12]}

    def objective(trial):
        params = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
        candidate = {**recipe, "params": {**recipe.get("params", {}), **params}}
        return evaluate(candidate, X, y, meta)["cv_score"]

    direction = "maximize" if meta["cv_metric"] == "roc_auc" else "minimize"
    study = optuna.create_study(
        direction=direction, sampler=optuna.samplers.TPESampler(seed=meta["seed"])
    )
    study.optimize(objective, n_trials=min(100, n_trials), timeout=timeout_seconds)
    recipe["params"] = {**recipe.get("params", {}), **study.best_params}
    return sorted(
        [{"score": t.value, "params": t.params} for t in study.trials],
        key=lambda t: t["score"],
        reverse=direction == "maximize",
    )


def read(handle):
    if not re.fullmatch("[me]_[0-9]+", handle):
        raise ValueError("Invalid model handle")
    return joblib.load(handle + ".joblib"), json.loads(Path(handle + ".json").read_text())


def save(model, recipe, stats):
    prefix = "e" if "edits" in recipe else "m"
    i = 1
    while Path(f"{prefix}_{i:03}.json").exists():
        i += 1
    handle = f"{prefix}_{i:03}"
    joblib.dump(model, handle + ".joblib")
    priority = ("cv_score", "train_score", "fold_scores", "n_trials_completed")
    record = {"handle": handle, **{k: stats[k] for k in priority if k in stats}}
    record.update(recipe=recipe, **stats)
    Path(handle + ".json").write_text(json.dumps(record, separators=(",", ":")))
    return record


def train(recipe, X, y, meta, stats):
    stats.update(evaluate(recipe, X, y, meta))
    model = fit(recipe, X, y, meta)
    stats["train_score"] = score(model, X, y, meta)
    imp = getattr(getattr(model, "model", None), "feature_importances_", None)
    if imp is not None:
        stats["importances"] = sorted(zip(X.columns, map(float, imp)), key=lambda x: -x[1])[:20]
    return save(model, recipe, stats)
