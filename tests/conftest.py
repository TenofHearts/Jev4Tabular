import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def harbor_split(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    from jev_harbor import cli_common, cli_hl, cli_ml
    from jev_harbor.generate_tasks import write_task
    from jev_tabular.tasks import Job

    X = pd.DataFrame(
        {
            "x": np.arange(50) % 2,
            "cat": pd.Categorical(["a", "b"] * 25, categories=["a", "b", "hidden"]),
        }
    )
    X.attrs["dataset"] = "secret"
    y = pd.Series([0, 1] * 25, name="label")
    job = Job("secret", "openml-123", "r0f0", 0, 0, 10, "binary", "roc_auc", None)
    split = X[:40], y[:40], X[40:], y[40:]
    task = write_task(tmp_path, "ml", job, split, ["api.example.org"], 600)
    data = task / "environment/data"
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(cli_common, "DATA", data)
    monkeypatch.setattr(cli_hl, "DATA", data)
    monkeypatch.setattr(cli_ml.cli, "ROOT", work / "submission")
    # Run the original submit subprocesses with the container module names
    # and the temporary training paths in place of /data and /work.
    for name, runtime in [("tree", "agent_runtime"), ("hl", "hl_runtime")]:
        package = tmp_path / f"jev_{name}_tools"
        package.mkdir()
        (package / "cli.py").write_text(f"""
from pathlib import Path
import pandas as pd
import json
from jev_tabular.{runtime} import submission
data = Path({str(data)!r})
meta = json.loads((data / "task_meta.json").read_text())
X = pd.read_parquet(data / "X_train.parquet")
submission.verify({"Path('submission'), " if name == "tree" else ""}meta, X)
""")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    return SimpleNamespace(
        data=data,
        work=work,
        task=task,
        tests=task / "tests",
        job=job,
        split=split,
        meta=json.loads((data / "task_meta.json").read_text()),
    )
