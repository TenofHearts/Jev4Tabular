"""Candidate-local HL exploration and host-only independent verification."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from jev_tabular.agent_runtime.eda import inspect_dataset
from jev_tabular.hl_runtime import replay, submission

from . import HL_PROTOCOL
from .atomic import publish_pair, staged_verification
from .cli_common import DATA, Parser, run, training

LEDGER = Path("trials/ledger.json")


def parser():
    p = Parser(prog="jev-hl")
    p.add_argument("--protocol", action="version", version=HL_PROTOCOL)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("inspect").add_argument("--offset", type=int, default=0)
    commands.add_parser("list-trials")
    evaluate = commands.add_parser("eval-policy")
    evaluate.add_argument("--factory", required=True)
    evaluate.add_argument("--name", required=True)
    evaluate.add_argument("--baseline")
    evaluate.add_argument("--notes", default="")
    submit = commands.add_parser("submit")
    submit.add_argument("--trial", required=True)
    submit.add_argument("--notes", default="")
    check = commands.add_parser("_reverify-candidate")
    check.add_argument("--candidate-dir", type=Path, required=True)
    check.add_argument("--starter-dir", type=Path)
    check.add_argument("--verified-dir", type=Path)
    return p


def submit_trial(X, y, meta, records, trial, notes=""):
    work = Path.cwd()
    with TemporaryDirectory(prefix=".hl_submit_staging_", dir=work) as tmp:
        stage = Path(tmp).relative_to(work)
        root, handoff, starter = submission.ROOT, submission.HANDOFF, submission.START
        try:
            submission.ROOT = stage / "submission"
            submission.HANDOFF = stage / "handoff"
            if trial == "starter":
                from .isolation import snapshot

                # The runtime copies START.parent / ROOT and START, preserving
                # modes. Mirror its relative ROOT in a writable private copy.
                submission.START = stage / "starter" / "handoff"
                source = submission.START.parent / submission.ROOT
                source.parent.mkdir(parents=True)
                limit = meta["max_bundle_mb"] * 1024**2
                snapshot(starter.parent / "submission", source, limit)
                snapshot(starter, submission.START, limit)
            with staged_verification(submission, "hl", stage):
                result = submission.submit_model(X, y, meta, records, trial, notes)
        finally:
            submission.ROOT, submission.HANDOFF, submission.START = root, handoff, starter
        publish_pair(stage, work)
        return result


def dispatch(command, args, meta):
    if command == "_reverify-candidate":
        if os.geteuid() != 0:
            raise PermissionError("Only the host may reverify candidates")
        from .reverify import reverify

        return reverify(meta, DATA, **args)

    records = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    if command == "list-trials":
        return list(records.values())
    X, y = training()
    if command == "inspect":
        return inspect_dataset(X, y, meta, **args)
    if command == "submit":
        return submit_trial(X, y, meta, records, **args)
    baseline = args.get("baseline")
    if baseline == "starter" and not replay.START.exists():
        raise ValueError("No starter exists in the seed round; omit --baseline")
    if baseline not in (None, "starter") and baseline not in records:
        raise ValueError(f"Unknown baseline trial: {baseline}")
    result = replay.evaluate_policy(X, y, meta, records, **args)
    trial = result["trial"]
    records[trial] = json.loads((LEDGER.parent / trial / "trial.json").read_text())
    temporary = LEDGER.with_suffix(".tmp")
    temporary.write_text(json.dumps(records))
    temporary.replace(LEDGER)
    return result


if __name__ == "__main__":
    sys.exit(run(parser(), dispatch))
