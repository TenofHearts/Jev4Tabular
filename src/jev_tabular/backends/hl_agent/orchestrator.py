"""Independent episodes with a barrier and deterministic selection after each round."""

import hashlib
import json
import shutil
import time
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from threading import Lock
from uuid import uuid4

import numpy as np
import pandas as pd

from ...agent_runtime.submission import validate, validate_manifest
from ...errors import PredictionValidationError, blocks_run, error_details
from ...hl_runtime.audit import ARTIFACTS, audit_bundle
from ...hl_runtime.replay import folds, score, targets
from ...hl_runtime.submission import CONTRACT, LOADER
from ...storage import atomic_json, digest
from ..agent_loop import remaining, run_episode
from ..tree_agent.docker_sandbox import TrainingSandbox, extract_bundle, prepare_mount
from .prompts import messages, portfolio
from .tools import dispatch, schemas

RUNTIME = "jev_hl_tools.cli"
PROBE = """import jev_hl_tools.cli, numpy, pandas, pyarrow, scipy, joblib, importlib.util
assert not any(importlib.util.find_spec(m) for m in 'torch sklearn lightgbm xgboost catboost optuna'.split())
"""


def verify_export(root, meta, y, record):
    submission = root / "submission"
    manifest = validate_manifest(submission, meta, CONTRACT)
    if (submission / "model.py").read_text() != LOADER:
        raise ValueError("Invalid model loader")
    size = audit_bundle(submission, meta)
    oof = root / "handoff/oof.npz"
    for key in ("factory", "source_digest", "cv_score", "oof_digest", "trial"):
        if manifest[key] != record[key]:
            raise ValueError("Trial mismatch")
    if hashlib.sha256(oof.read_bytes()).hexdigest() != record["oof_digest"]:
        raise ValueError("OOF changed")
    # Read only the expected uncompressed float array. Never deserialize the fitted model.
    classes = meta["classes"]
    shape = (len(y), len(classes)) if classes else (len(y),)
    with np.load(oof, allow_pickle=False) as archive:
        entry = archive.zip.getinfo("predictions.npy")
        if entry.compress_type or entry.file_size > 8 * np.prod(shape) + 1024:
            raise ValueError("Unexpected OOF size")
        p = archive["predictions"]
        validate(p, len(y), classes)  # Preserve exact OOF ties when recomputing AUC.
    truth = targets(y, classes)
    cv = float(np.mean([score(meta["cv_metric"], truth[v], p[v]) for _, v in folds(y, meta)]))
    if not np.isclose(cv, record["cv_score"], rtol=0, atol=1e-12):
        raise ValueError("Unverified CV score")
    present = [name for name in ARTIFACTS if (root / "handoff" / name).is_file()]
    missing = [name for name in ARTIFACTS if name not in present]
    if present != manifest["present_artifacts"] or missing != manifest["missing_artifacts"]:
        raise ValueError("Invalid artifact inventory")
    return {
        "cv_score": cv,
        "bundle_bytes": size,
        "present_artifacts": present,
        "missing_artifacts": missing,
    }


def verify_starter(starter, submission):
    def paths(root):
        return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}

    expected = paths(starter)
    if expected != paths(submission):
        raise ValueError("Starter file set changed")
    for path in expected:
        if (
            str(path) != "manifest.json"
            and (starter / path).read_bytes() != (submission / path).read_bytes()
        ):
            raise ValueError("Starter modified")
    record = json.loads((starter / "manifest.json").read_text())
    exported = json.loads((submission / "manifest.json").read_text())
    for field in ("present_artifacts", "missing_artifacts"):
        exported.pop(field, None)
        record.pop(field, None)
    if exported != record:
        raise ValueError("Starter manifest changed")
    return record


def run_session(model, meta, mounts, root, round_no, variant, trace, audit, progress, stop):
    cfg = model.config
    deadline = time.monotonic() + cfg.max_wall_seconds
    with TrainingSandbox(cfg, model.image, mounts, audit, RUNTIME) as box:
        box.stop = stop
        stop.add_done_callback(box.interrupt)
        box.deadline = deadline
        box.records = {}
        box.starter = "/start" in mounts

        def finish(output, left):
            return box.export(
                min(left, cfg.tool_timeout_seconds), max_bytes=2 * cfg.max_bundle_mb * 1024**2
            )

        payload = run_episode(
            model.backend,
            box,
            trace,
            deadline,
            progress,
            messages(meta, cfg, round_no, variant),
            schemas(),
            dispatch,
            "submit_model",
            finish,
        )
        remaining(deadline)
    extract_bundle(payload, root, meta, handoff=True)
    if box.selected == "starter":
        record = verify_starter(mounts["/start"] / "submission", root / "submission")
    else:
        record = box.records[box.selected]
    y = pd.read_parquet(mounts["/data"] / "y_train.parquet").iloc[:, 0]
    return verify_export(root, meta, y, record)


def statistics(trace):
    tokens = Counter()
    for turn in trace:
        tokens.update(turn.get("request", {}).get("usage", {}))
    return {"turns": len(trace), "tokens": dict(tokens)}


def complete_candidate(directory, result):
    required = (
        "trace.json",
        "audit.json",
        "bundle/submission/manifest.json",
        "bundle/handoff/oof.npz",
    )
    return "error" not in result and all((directory / name).is_file() for name in required)


def run_stage(
    model, meta, mounts, number, starter, signature, parents, valid_signatures=None
):
    if valid_signatures is None:
        valid_signatures = {signature}
    cfg = model.config
    stage = f"round_{number}" if number else "seed"
    count = cfg.hl_candidates_per_round if number else 1
    stop = Future()
    progress_lock = Lock()
    logs = [None] * count

    def candidate(index):
        cid = f"cand_{index}" if number else "seed"
        key = f"{stage}/{cid}"
        directory = model.job / "tournament" / key
        marker = directory / "checkpoint.json"
        root = directory / "bundle"
        variant = portfolio(number, index, count)

        def progress(message):
            with progress_lock:
                model.progress(f"{key} {message}")

        if model.resume and marker.is_file():
            result = json.loads(marker.read_text())
            if result["signature"] not in valid_signatures:
                raise PredictionValidationError("HL checkpoint configuration differs")
            if result.get("parents") == parents and complete_candidate(directory, result):
                if result["signature"] != signature:
                    result["signature"] = signature
                    atomic_json(marker, result)
                logs[index] = (
                    key,
                    json.loads((directory / "trace.json").read_text()),
                    json.loads((directory / "audit.json").read_text()),
                )
                return result
        directory.mkdir(parents=True, exist_ok=True)
        marker.unlink(missing_ok=True)
        if root.exists():
            shutil.rmtree(root)
        trace, audit = [], []
        logs[index] = (key, trace, audit)
        result = {
            "id": cid,
            "key": key,
            "variant": variant,
            "starter": starter,
            "signature": signature,
            "parents": parents,
            "attempt": uuid4().hex,
        }
        try:
            result.update(
                run_session(
                    model,
                    meta,
                    mounts,
                    root,
                    number,
                    variant,
                    trace,
                    audit,
                    progress if model.progress else None,
                    stop,
                )
            )
        except Exception as exc:
            if stop.done() or not number or blocks_run(exc):
                raise
            result["error"] = error_details(exc)
        finally:
            atomic_json(directory / "trace.json", trace)
            atomic_json(directory / "audit.json", audit)
        result.update(statistics(trace))
        atomic_json(marker, result)
        return result

    pool = ThreadPoolExecutor(max_workers=cfg.hl_candidate_concurrency)
    turns = []
    try:
        futures = [pool.submit(candidate, i) for i in range(count)]
        for future in as_completed(futures):
            future.result()
        results = [future.result() for future in futures]
    except BaseException:
        stop.set_result(None)
        raise
    finally:
        pool.shutdown(cancel_futures=True)
        for key, trace, audit in filter(None, logs):
            turns.extend(dict(t, episode=key) for t in trace)
            model.audit.extend(audit)
        model.trace.extend(turns)
        model.persist()
    return {"stage": stage, "candidates": results, **statistics(turns)}


def run_tournament(model, data, meta):
    base = model.job / "tournament"
    signature = digest(model.signature)
    valid_signatures = {signature}
    legacy_concurrency = getattr(model, "legacy_concurrency", None)
    if (
        legacy_concurrency is not None
        and isinstance(model.signature, list)
        and model.signature
        and isinstance(model.signature[0], dict)
        and isinstance(model.signature[0].get("agent"), dict)
    ):
        legacy_sig = [
            {
                **model.signature[0],
                "agent": {
                    **model.signature[0]["agent"],
                    "hl_candidate_concurrency": legacy_concurrency,
                },
            },
            *model.signature[1:],
        ]
        valid_signatures.add(digest(legacy_sig))
    summary = {"stages": []}
    winner = seed = None
    for number in range(model.config.hl_rounds + 1):
        mounts = {"/data": data}
        parents = {}
        for target, previous in (("/start", winner), ("/seed", seed if number >= 2 else None)):
            if previous:
                mounts[target] = base / previous["key"] / "bundle"
                parents[target] = previous["attempt"]
                prepare_mount(mounts[target])
        stage = run_stage(
            model,
            meta,
            mounts,
            number,
            winner["key"] if winner else None,
            signature,
            parents,
            valid_signatures,
        )
        # A starter competes only when explicitly submitted. All failures retain the incumbent.
        valid = [r for r in stage["candidates"] if "error" not in r]
        if valid:
            direction = -1 if meta["cv_metric"] == "roc_auc" else 1
            winner = min(
                valid, key=lambda r: (direction * r["cv_score"], r["bundle_bytes"], r["id"])
            )
        if number == 0:
            seed = winner
        stage["winner"] = summary["winner"] = winner["key"]
        summary["stages"].append(stage)
        atomic_json(model.job / "tournament.json", summary)
    return base / winner["key"] / "bundle/submission", summary
