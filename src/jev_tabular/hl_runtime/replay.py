"""Fold-local fitting and row-level diagnostics. Scores use native metric direction."""

import hashlib
import importlib
import json
import random
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from jev_tabular.agent_runtime.submission import predict

from .audit import check_factory, fingerprint

START = Path("/start/handoff")
LOG = Path("trials.jsonl")


def folds(y, meta):
    rng = np.random.default_rng(meta["seed"])
    k = meta["cv_folds"]
    if len(y) < k:
        raise ValueError("Too few rows")
    groups = [np.flatnonzero(np.asarray(y) == c) for c in meta["classes"]] or [np.arange(len(y))]
    order = np.concatenate([rng.permutation(g) for g in groups])
    for i in range(k):
        valid = np.sort(order[i::k])  # Never expose class-grouped validation order.
        yield np.setdiff1d(order, valid), valid


def targets(y, classes):
    if not classes:
        return np.asarray(y, float)
    idx = pd.Index(classes).get_indexer(y)
    if (idx < 0).any() or pd.isna(y).any():
        raise ValueError("Unknown or missing class label")
    return idx


def loss(y, p):
    if p.ndim == 1:
        return abs(p - y)
    return -np.log(p[np.arange(len(y)), y].clip(np.finfo(float).eps, 1))


def score(metric, y, p):
    if metric == "rmse":
        return float(np.sqrt(np.mean((y - p) ** 2)))
    if metric == "log_loss":
        return float(loss(y, p).mean())
    if metric != "roc_auc":
        raise ValueError(f"Unsupported metric: {metric}")
    positive = y == 1
    n = int(positive.sum())
    if n in (0, len(y)):
        raise ValueError("AUC requires both classes in each fold")
    _, inverse, counts = np.unique(p[:, 1], return_inverse=True, return_counts=True)
    ranks = (counts.cumsum() - (counts - 1) / 2)[inverse]
    return float((ranks[positive].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


def errors(y, p, threshold):
    return p.argmax(1) != y if p.ndim == 2 else loss(y, p) > threshold


def replay(X, y, p):
    costs = loss(y, p)
    wrong = errors(y, p, np.median(costs))
    good = np.flatnonzero(~wrong)
    worst = np.flatnonzero(wrong)
    pairs = []
    if len(good) and len(worst):
        numeric = X.select_dtypes(include="number").replace([np.inf, -np.inf], np.nan)
        z = ((numeric - numeric.mean()) / numeric.std().replace(0, 1)).fillna(0).to_numpy(float)
        cat = pd.DataFrame(
            {c: pd.factorize(X[c])[0] for c in X if c not in numeric}, index=X.index
        ).to_numpy()
        for i in worst[costs[worst].argsort()[::-1][:5]]:
            d = ((z[good] - z[i]) ** 2).sum(1) + (cat[good] != cat[i]).sum(1)
            j = good[d.argmin()]
            pairs.append(
                {
                    "failure": int(i),
                    "success": int(j),
                    "loss": float(costs[i]),
                    "success_loss": float(costs[j]),
                }
            )
    if p.ndim == 1:
        return {
            "pairs": pairs,
            "residual_quantiles": np.quantile(y - p, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        }
    matrix = np.zeros((p.shape[1],) * 2, int)
    np.add.at(matrix, (y, p.argmax(1)), 1)
    return {"pairs": pairs, "confusion": matrix.tolist()}


def contrast(y, p, old, delta, path):
    threshold = np.median(loss(y, old))
    a, b = errors(y, old, threshold), errors(y, p, threshold)
    diff = loss(y, old) - loss(y, p)
    fixed, regressed = a & ~b, b & ~a
    np.savez_compressed(
        path, fixed=fixed, regressed=regressed, both_wrong=a & b, loss_improvement=diff
    )

    def top(mask, values):
        idx = np.flatnonzero(mask)
        return idx[values[idx].argsort()[::-1][:5]].tolist()

    return {
        "score_delta": delta,
        "fixed_count": int(fixed.sum()),
        "regressed_count": int(regressed.sum()),
        "both_wrong_count": int((a & b).sum()),
        "fixed": top(fixed, diff),
        "regressed": top(regressed, -diff),
    }


def freeze_factory(root, factory):
    module, _ = check_factory(factory)
    top = module.split(".")[0]
    package = Path(top)
    if package.is_dir():
        if package.is_symlink() or not (package / "__init__.py").is_file():
            raise ValueError("Factory package requires a regular __init__.py")
        sources = package.rglob("*.py")
    else:
        sources = [Path(f"{top}.py")]
    for src in sources:
        if src.is_symlink() or not src.is_file():
            continue
        dest = root / src
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
    if not ((root / top / "__init__.py").is_file() or (root / f"{top}.py").is_file()):
        raise ValueError("Missing factory module or package")
    return fingerprint(root, factory)


@contextmanager
def fitted(root, factory, X, y, seed):
    """Keep the fresh package importable through prediction or joblib serialization."""
    module, fn = check_factory(factory)
    top = module.split(".")[0]

    def unload():
        return {
            k: sys.modules.pop(k) for k in tuple(sys.modules) if k == top or k.startswith(top + ".")
        }

    saved = unload()
    previous = sys.path[:]
    try:
        random.seed(seed)
        np.random.seed(seed)
        sys.path.insert(0, str(root.resolve()))
        source = importlib.import_module(module)
        origin = getattr(source, "__file__", None)
        if not origin or not Path(origin).resolve().is_relative_to(root.resolve()):
            raise ValueError("Factory must be defined in a frozen Python module or regular package")
        model = getattr(source, fn)()
        model.fit(X, y)
        yield model
    finally:
        sys.path[:] = previous
        unload()
        sys.modules.update(saved)


def evaluate_policy(X, y, meta, records, factory, name, baseline=None, notes=""):
    check_factory(factory)
    trial = f"t_{len(records) + 1:03d}"
    root = Path("trials") / trial
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    digest = freeze_factory(root, factory)
    metric, classes = meta["cv_metric"], meta["classes"]
    truth = targets(y, classes)
    oof = np.empty((len(y), len(classes)) if classes else len(y))
    scores = []
    fit_time = pred_time = 0.0
    for i, (train, valid) in enumerate(folds(y, meta)):
        start = time.monotonic()
        with fitted(
            root,
            factory,
            X.iloc[train].reset_index(drop=True),
            y.iloc[train].reset_index(drop=True),
            (meta["seed"] + i) % 2**32,
        ) as model:
            mid = time.monotonic()
            oof[valid] = predict(model, X.iloc[valid].reset_index(drop=True), classes)
        fit_time += mid - start
        pred_time += time.monotonic() - mid
        scores.append(score(metric, truth[valid], oof[valid]))
    cv = float(np.mean(scores))
    np.savez(root / "oof.npz", predictions=oof)
    record = {
        "oof_digest": hashlib.sha256((root / "oof.npz").read_bytes()).hexdigest(),
        "trial": trial,
        "cv_score": cv,
        "source_digest": digest,
        "factory": factory,
        "fold_scores": scores,
        "fit_seconds": fit_time,
        "predict_seconds": pred_time,
        "name": name,
        "notes": notes,
    }
    info = replay(X, truth, oof)
    if baseline is None and START.exists():
        baseline = "starter"
    if baseline is None and records:
        best = max if metric == "roc_auc" else min
        baseline = best(records, key=lambda t: records[t]["cv_score"])
    if baseline:
        if baseline == "starter":
            base = START
            old = json.loads((START.parent / "submission/manifest.json").read_text())
        else:
            old = records[baseline]
            base = Path("trials") / baseline
        with np.load(base / "oof.npz") as data:
            info["contrast"] = contrast(
                truth,
                oof,
                data["predictions"],
                cv - old["cv_score"],
                root / f"contrast_{trial}_vs_{baseline}.npz",
            )
    LOG.write_text("".join(json.dumps(r) + "\n" for r in [*records.values(), record]))
    (root / "trial.json").write_text(json.dumps(record))
    return {**record, **info}
