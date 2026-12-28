"""Bundle format and prediction validation shared by the two containers."""

import json
import math
import shutil
import sys

import numpy as np

FIELDS = ("problem_type", "target_name", "feature_names", "classes", "cv_metric")
CONTRACT = {"format_version": "tree-agent-bundle-v1", "entrypoint": "model.py:load_model"}


def validate_manifest(root, meta, contract=CONTRACT):
    path = root / "manifest.json"
    if path.stat().st_size > 1048576:
        raise ValueError("Manifest too large")
    manifest = json.loads(path.read_text())
    for key, value in {**contract, **{k: meta[k] for k in FIELDS}}.items():
        if json.dumps(manifest.get(key)) != json.dumps(value):
            raise ValueError(f"Manifest mismatch: {key}")
    if not isinstance(manifest["model_family"], str) or not isinstance(manifest["notes"], str):
        raise TypeError("Invalid model metadata")
    score = manifest["cv_score"]
    if score is not None and (type(score) not in (int, float) or not math.isfinite(score)):
        raise ValueError("Invalid CV score")
    return manifest


def files(root, limit):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a regular submission directory")
    entries = []
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("Submission contains link or special file")
        if path.is_file():
            size = path.stat().st_size
            limit -= size
            if limit < 0 or len(entries) >= 4096:
                raise ValueError("Bundle too large")
            entries.append((str(path.relative_to(root)), size))
    return entries


def export(root, meta):
    entries = files(root, meta["max_bundle_mb"] * 1024**2)
    header = json.dumps(entries).encode()
    stream = sys.stdout.buffer
    stream.write(len(header).to_bytes(4, "big") + header)
    for name, _ in entries:
        with (root / name).open("rb") as f:
            shutil.copyfileobj(f, stream)


def validate(values, n, classes):
    a = np.asarray(values, dtype=float)
    expected = (n, len(classes)) if classes else (n,)
    if a.shape != expected or not np.isfinite(a).all():
        raise ValueError(f"Expected finite predictions of shape {expected}")
    if classes:
        total = a.sum(axis=1, keepdims=True)
        if (a < 0).any() or (a > 1).any() or (abs(total - 1) > 1e-4).any():
            raise ValueError("Invalid probabilities")
        a = a / total
    return a


def predict(model, X, classes):
    if classes and json.dumps(
        np.asarray(model.classes_, dtype=object).tolist(), default=lambda v: v.item()
    ) != json.dumps(classes):
        raise ValueError("classes_ must match task order and types")
    return validate(model.predict_proba(X) if classes else model.predict(X), len(X), classes)


def load(root):
    sys.path.insert(0, str(root))
    from model import load_model

    return load_model(root)


def verify(root, meta, X, contract=CONTRACT):
    import pandas as pd

    files(root, meta["max_bundle_mb"] * 1024**2)
    validate_manifest(root, meta, contract)
    model = load(root)
    sample = X.sample(min(128, len(X)), random_state=meta["seed"])
    predict(model, sample, meta["classes"])
    probe = sample.iloc[[0, 0]].copy()
    for col in probe:
        if not pd.api.types.is_numeric_dtype(probe[col]):
            probe[col] = probe[col].astype(object)
            probe.iloc[1, probe.columns.get_loc(col)] = "__unseen__"
        elif pd.api.types.is_bool_dtype(probe[col]):
            probe[col] = probe[col].astype(float)
    probe.iloc[0] = np.nan
    predict(model, probe, meta["classes"])
    return model
