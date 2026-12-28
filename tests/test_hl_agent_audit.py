import numpy as np
import pandas as pd
import pytest

from jev_tabular.hl_runtime.audit import (
    BLOCKED,
    GRADIENT,
    audit_source,
    check_factory,
    files,
    independence,
)
from jev_tabular.hl_runtime.submission import archive


@pytest.mark.parametrize(
    "code",
    [f"import {m} as other" for m in sorted(BLOCKED)]
    + [f"from scipy.optimize import {f} as solve" for f in sorted(GRADIENT)]
    + [
        "import scipy as s; s.optimize.minimize(f,x)",
        "from scipy import optimize as o; o.minimize(f,x,method='BFGS')",
        "from scipy.optimize import minimize as m; m(f,x,method=method)",
    ],
)
def test_reject(code):
    with pytest.raises(ValueError):
        audit_source(code)


def test_allow():
    audit_source("""import numpy.linalg
from scipy import stats, special, spatial, linalg
from scipy.sparse.linalg import spsolve
from scipy.optimize import minimize as solve, nnls, linprog, brentq, minimize_scalar
solve(f,x,method="Powell")
solve(f,x,(),"Nelder-Mead")
""")
    with pytest.raises(ValueError):
        check_factory("model:make")


def test_independence():
    class Coupled:
        def predict(self, X):
            return np.full(len(X), len(X))

    with pytest.raises(ValueError, match="Batch"):
        independence(Coupled(), pd.DataFrame({"x": [1, 2]}), [])


def test_artifacts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "handoff"
    dest.mkdir()
    (tmp_path / "ideas.md").write_text("abc")
    assert archive(dest) == {
        "present_artifacts": ["ideas.md"],
        "missing_artifacts": ["freeze.md", "report.md"],
    }
    with pytest.raises(ValueError, match="large"):
        files(dest, 2)
    (dest / "link").symlink_to(dest / "ideas.md")
    with pytest.raises(ValueError, match="link"):
        files(dest, 100)


@pytest.mark.parametrize(
    "code",
    [
        "from scipy.optimize import minimize as opt\nopt(f,x)\nimport math as opt",
        "def a():\n from scipy.optimize import minimize as opt\n opt(f,x)\ndef b():\n import math as opt",
        "from scipy.optimize import differential_evolution as de; de(f,bounds)",
        "import scipy.optimize as o; o.differential_evolution(f,bounds,polish=True)",
        "import importlib as i; i.import_module('scipy.optimize').minimize(f,x)",
        "from importlib import import_module as load; load('scipy.optimize')",
        "__import__('scipy')",
        "import scipy.optimize as o; getattr(o,'minimize')(f,x)",
        "eval(code)",
        "exec(code)",
    ],
)
def test_dynamic_and_gradient_bypasses(code):
    with pytest.raises(ValueError):
        audit_source(code)


def test_explicit_no_polish():
    audit_source("import scipy.optimize as o; o.differential_evolution(f,bounds,polish=False)")
