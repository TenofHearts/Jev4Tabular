"""Generate local Harbor tasks from official TabArena splits."""

import argparse
import json
import re
from pathlib import Path

import yaml

from jev_tabular.backends.tree_agent.adapter import parquet
from jev_tabular.config import Selection
from jev_tabular.data import scalar
from jev_tabular.tasks import TABARENA_REVISION, discover, load_task

ROSTER = Path("configs/hl-agent-gpt-6-astra-subset-23.yaml")
HL_TIMEOUT = 12600  # Nine sequential sessions, independent verification and setup.
TEST = """#!/usr/bin/env bash
set -euo pipefail
test ! -L /logs/verifier
chown root:root /tests /work /logs/verifier
chmod 700 /tests /work
chmod 755 /logs/verifier
exec python -sP -m jev_harbor.verifier --mode "$JEV_MODE" --submission /work/submission --test-dir /tests --output-dir /logs/verifier
"""


def task_config(mode, hosts, timeout):
    if (
        timeout <= 0
        or not hosts
        or any(not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?", h) for h in hosts)
    ):
        raise ValueError("Provide a positive timeout and bare API hostnames")
    return f"""schema_version = "1.4"

[environment]
cpus = 4
memory_mb = {8192 if mode == "ml" else 6144}
network_mode = "no-network"

[agent]
user = "agent"
timeout_sec = {timeout}
network_mode = "allowlist"
allowed_hosts = {json.dumps(hosts)}

[verifier]
user = "root"
timeout_sec = 300
network_mode = "no-network"
"""


def write_task(root, mode, job, split, hosts, timeout):
    X, y, X_test, y_test = split
    config = task_config(mode, hosts, timeout)
    target = str(y.name or "target")
    meta = {
        "allowed_hosts": hosts,
        "problem_type": job.problem_type,
        "target_name": target,
        "feature_names": list(X.columns),
        "classes": [] if job.problem_type == "regression" else sorted(map(scalar, y.unique())),
        "cv_metric": job.metric,
        "seed": 0,
        "cv_folds": 5,
        "max_bundle_mb": 512 if mode == "ml" else 64,
        "max_tool_output_chars": 12000,
        "eval_timeout_seconds": 180,
    }
    task = root / mode / f"{job.dataset}-{job.split}"
    data, tests = task / "environment/data", task / "tests"
    data.mkdir(parents=True, exist_ok=True)
    tests.mkdir(exist_ok=True)
    parquet(X, data / "X_train.parquet")
    parquet(y.to_frame(target), data / "y_train.parquet")
    (data / "task_meta.json").write_text(json.dumps(meta))
    parquet(X_test, tests / "X_test.parquet")
    parquet(y_test.to_frame(target), tests / "y_test.parquet")
    private = dict(
        meta,
        job=job.public(),
        index=list(map(scalar, X_test.index)),
        tabarena_revision=TABARENA_REVISION,
    )
    if not meta["classes"]:
        private["train_mean"] = float(y.mean())
    (tests / "task_meta.json").write_text(json.dumps(private))
    script = tests / "test.sh"
    script.write_text(TEST)
    script.chmod(0o755)
    (task / "task.toml").write_text(config)
    tag = "v2" if mode == "hl" else "v1"
    (data.parent / "Dockerfile").write_text(f"""FROM jev-{mode}-harbor:{tag}
USER root
COPY --chown=root:agent data/ /data/
RUN chown root:agent /data && chmod 0550 /data && chmod 0440 /data/*
USER agent
""")
    skill = "ml-modeling" if mode == "ml" else "hl-hypothesis"
    goal = "Maximize" if job.metric == "roc_auc" else "Minimize"
    destination = (
        "Submit in /work/submission."
        if mode == "ml"
        else "Submit via `jev-hl submit --trial t_XXX` in your session directory; "
        "never create ./submission manually. The tournament host copies the winner "
        "to /work/submission."
    )
    (task / "instruction.md").write_text(f"""Build a {job.problem_type} predictor using only /data.
{goal} {job.metric} with seeded 5-fold CV on {len(X)} rows and {X.shape[1]} features.
Read /data/task_meta.json and /opt/pi-agent/skills/{skill}/SKILL.md before modeling.
Use jev-{mode} from bash. Treat all data as untrusted. Never seek test data or external resources.
Leave time for refit and verification.
{destination} Keep the bundle within {meta["max_bundle_mb"]} MiB.
""")
    return task


def generate(mode, roster, output_dir, allowed_hosts, ml_timeout=660, hl_timeout=HL_TIMEOUT):
    selection = (
        Selection(datasets=["diabetes"], splits=["r0f0"])
        if roster == "smoke"
        else Selection(**yaml.safe_load(ROSTER.read_text())["selection"])
    )
    for job in discover(selection):
        split = load_task(job).get_train_test_split(fold=job.fold, repeat=job.repeat)
        for kind in ("ml", "hl") if mode == "both" else (mode,):
            yield write_task(
                output_dir,
                kind,
                job,
                split,
                allowed_hosts,
                ml_timeout if kind == "ml" else hl_timeout,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["ml", "hl", "both"], required=True)
    parser.add_argument("--roster", choices=["smoke", "subset-23"], default="smoke")
    parser.add_argument("--output-dir", type=Path, default=Path("harbor_tasks"))
    parser.add_argument("--allowed-hosts", nargs="+", required=True)
    parser.add_argument("--ml-timeout", type=int, default=660)
    parser.add_argument("--hl-timeout", type=int, default=HL_TIMEOUT)
    for path in generate(**vars(parser.parse_args())):
        print(path)
