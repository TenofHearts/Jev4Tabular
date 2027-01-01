import json
from types import SimpleNamespace

import pandas as pd
import pytest

from jev_harbor import generate_tasks as gen


def test_task_layout(harbor_split, monkeypatch, tmp_path):
    TaskConfig = pytest.importorskip("harbor.models.task.config").TaskConfig
    c = harbor_split
    monkeypatch.setattr(gen, "discover", lambda selection: [c.job])
    monkeypatch.setattr(
        gen,
        "load_task",
        lambda job: SimpleNamespace(get_train_test_split=lambda fold, repeat: c.split),
    )
    hosts = ["api.example.org", "api.openai.com"]
    paths = list(gen.generate("both", "smoke", tmp_path, hosts))
    assert len(paths) == 2
    for task in paths:
        cfg = TaskConfig.model_validate_toml((task / "task.toml").read_text())
        ml = task.parent.name == "ml"
        assert cfg.schema_version == "1.4"
        assert cfg.agent.allowed_hosts == hosts
        assert cfg.agent.network_mode == "allowlist" and cfg.verifier.network_mode == "no-network"
        assert cfg.agent.user == "agent" and cfg.verifier.user == "root"
        assert cfg.agent.timeout_sec == (660 if ml else 12600)
        assert cfg.environment.memory_mb == (8192 if ml else 6144)
        instruction = (task / "instruction.md").read_text()
        assert ("ml-modeling" if ml else "hl-hypothesis") in instruction
        assert "12600 seconds" not in instruction and "660 seconds" not in instruction
        dockerfile = (task / "environment/Dockerfile").read_text()
        assert dockerfile.startswith("FROM jev-ml-harbor:v1" if ml else "FROM jev-hl-harbor:v2")
        assert (
            "root:agent" in dockerfile and "chmod 0550" in dockerfile and "chmod 0440" in dockerfile
        )
        assert not list((task / "environment").rglob("*test*"))
        data = task / "environment/data"
        assert "secret" not in (data / "task_meta.json").read_text()
        assert json.loads((data / "task_meta.json").read_text())["allowed_hosts"] == hosts
        X = pd.read_parquet(data / "X_train.parquet")
        assert not X.attrs and "hidden" not in X["cat"].cat.categories
        assert json.loads((task / "tests/task_meta.json").read_text())["index"] == list(
            range(40, 50)
        )
        assert (task / "tests/test.sh").stat().st_mode & 0o111
    with pytest.raises(ValueError):
        gen.task_config("hl", ["https://api.example.org/v1"], 300)
