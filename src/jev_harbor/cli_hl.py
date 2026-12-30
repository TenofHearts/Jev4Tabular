"""Candidate-local HL exploration and host-only independent verification."""

import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from jev_tabular.agent_runtime.eda import inspect_dataset
from jev_tabular.hl_runtime import replay, submission

from .cli_common import DATA, Parser, run, training

LEDGER = Path("trials/ledger.json")


def parser():
    p = Parser(prog="jev-hl")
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
    if command == "submit" and args["trial"] == "starter":
        # submit_model copies file modes and then updates the local inventory.
        # Give it writable copies without ever changing /start itself.
        from .isolation import snapshot

        starter = submission.START
        with TemporaryDirectory() as tmp:
            for directory in ("submission", "handoff"):
                snapshot(
                    starter.parent / directory,
                    Path(tmp) / directory,
                    meta["max_bundle_mb"] * 1024**2,
                )
            submission.START = Path(tmp) / "handoff"
            try:
                return submission.submit_model(X, y, meta, records, **args)
            finally:
                submission.START = starter
    if command == "submit":
        return submission.submit_model(X, y, meta, records, **args)
    result = replay.evaluate_policy(X, y, meta, records, **args)
    trial = result["trial"]
    records[trial] = json.loads((LEDGER.parent / trial / "trial.json").read_text())
    temporary = LEDGER.with_suffix(".tmp")
    temporary.write_text(json.dumps(records))
    temporary.replace(LEDGER)
    return result


if __name__ == "__main__":
    sys.exit(run(parser(), dispatch))
