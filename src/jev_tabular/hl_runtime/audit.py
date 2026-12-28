"""Static policy checks and bundle invariants. Docker remains the security boundary."""

import ast
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from jev_tabular.agent_runtime.submission import files, predict

BLOCKED = {
    "torch",
    "tensorflow",
    "jax",
    "sklearn",
    "lightgbm",
    "xgboost",
    "catboost",
    "optuna",
    "keras",
    "pytorch_lightning",
}
GRADIENT = {
    "fmin_bfgs",
    "fmin_l_bfgs_b",
    "fmin_cg",
    "fmin_ncg",
    "fmin_tnc",
    "fmin_slsqp",
    "least_squares",
    "leastsq",
    "curve_fit",
    "basinhopping",
    "dual_annealing",
    "shgo",
}
ARTIFACTS = ("ideas.md", "freeze.md", "report.md")


def audit_source(source):
    tree = ast.parse(source)
    aliases = defaultdict(set)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            base = node.module if isinstance(node, ast.ImportFrom) else ""
            for item in node.names:
                path = f"{base}.{item.name}" if base else item.name
                if path.startswith("scipy.optimize.") and item.name in GRADIENT:
                    raise ValueError(f"Gradient optimizer forbidden: {item.name}")
                if path.split(".")[0] in BLOCKED or item.name == "*":
                    raise ValueError(f"Disallowed import: {path}")
                aliases[item.asname or item.name.split(".")[0]].add(
                    path if item.asname or base else item.name.split(".")[0]
                )

    def resolve(node):
        if isinstance(node, ast.Attribute):
            return {f"{base}.{node.attr}" for base in resolve(node.value)}
        if isinstance(node, ast.Name):
            return aliases.get(node.id, set()) | {node.id}
        return set()

    calls = {n.func: n for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        for name in resolve(node):
            if name in {
                "exec",
                "eval",
                "__import__",
                "builtins.exec",
                "builtins.eval",
                "builtins.__import__",
                "importlib.import_module",
            }:
                raise ValueError("Dynamic imports and code execution are forbidden")
            call = calls.get(node)
            if (
                name in {"getattr", "builtins.getattr"}
                and call
                and call.args
                and any(
                    p.split(".")[0] in {"scipy", "importlib", "builtins"}
                    for p in resolve(call.args[0])
                )
            ):
                raise ValueError("Dynamic policy lookup is forbidden")
            if not name.startswith("scipy.optimize."):
                continue
            fn = name.split(".")[-1]
            if fn in GRADIENT:
                raise ValueError(f"Gradient optimizer forbidden: {fn}")
            if fn == "differential_evolution" and not (
                call
                and any(
                    k.arg == "polish"
                    and isinstance(k.value, ast.Constant)
                    and k.value.value is False
                    for k in call.keywords
                )
            ):
                raise ValueError("differential_evolution requires polish=False")
            if fn != "minimize":
                continue
            method = None
            if call:
                method = (
                    call.args[3]
                    if len(call.args) > 3
                    else next((k.value for k in call.keywords if k.arg == "method"), None)
                )
            if not isinstance(method, ast.Constant) or str(method.value).lower() not in {
                "nelder-mead",
                "powell",
                "cobyla",
                "cobyqa",
            }:
                raise ValueError("minimize requires an explicit derivative-free method")


RESERVED = sys.stdlib_module_names | {
    "model",
    "trials",
    "submission",
    "handoff",
    "numpy",
    "pandas",
    "scipy",
    "joblib",
    "pyarrow",
    "jev_tabular",
    "jev_hl_tools",
}


def check_factory(factory):
    module, _, fn = factory.partition(":")
    if (
        not re.fullmatch(r"[a-zA-Z_]\w*(?:\.\w+)*:[a-zA-Z_]\w*", factory)
        or module.split(".")[0] in RESERVED
    ):
        raise ValueError("Expected module:fn with a non-reserved module name")
    return module, fn


def fingerprint(root, factory):
    check_factory(factory)
    h = hashlib.sha256(factory.encode())
    for path in sorted(Path(root).rglob("*.py")):
        if path == root / "model.py":
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid frozen source")
        data = path.read_bytes()
        audit_source(data)
        h.update(json.dumps([str(path.relative_to(root)), len(data)]).encode())
        h.update(data)
    return h.hexdigest()


def audit_bundle(root, meta):
    entries = files(root, meta["max_bundle_mb"] * 1024**2)
    audit_source((root / "model.py").read_bytes())
    manifest = json.loads((root / "manifest.json").read_text())
    if fingerprint(root, manifest["factory"]) != manifest["source_digest"]:
        raise ValueError("Frozen factory changed")
    return sum(size for _, size in entries)


def independence(model, X, classes):
    batch = predict(model, X.iloc[:2], classes)
    single = np.concatenate([predict(model, X.iloc[i : i + 1], classes) for i in range(2)])
    if not np.allclose(batch, single, atol=1e-6, rtol=0):
        raise ValueError("Batch-dependent inference")
