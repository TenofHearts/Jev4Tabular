"""Tree and hybrid modeling CLI."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from jev_tabular.agent_runtime import cli, submission

from .atomic import staged_verification, swap
from .cli_common import Parser, run, training

TOOLS = {
    "inspect": "inspect_dataset",
    "train": "train_tree_model",
    "tune": "tune_tree_model",
    "eval-cv": "evaluate_cv",
    "export-editable": "export_to_editable_tree",
    "inspect-trees": "inspect_trees",
    "edit-trees": "edit_tree_weights",
    "ensemble": "build_ensemble",
    "list-models": "list_models",
    "submit": "submit_model",
}
FAMILIES = ["dt", "rf", "et", "gb", "hgb", "lightgbm", "xgboost", "catboost"]


def parser():
    p = Parser(prog="jev-ml")
    commands = p.add_subparsers(dest="command", required=True)
    sub = {
        key: commands.add_parser(key, argument_default=argparse.SUPPRESS)
        for key in [*TOOLS, "verify"]
    }
    for name in ("inspect", "list-models"):
        sub[name].add_argument("--offset", type=int)
    for name in ("train", "tune"):
        sub[name].add_argument("--family", choices=FAMILIES, required=True)
        sub[name].add_argument("--preprocessing", choices=["auto", "median", "ordinal"])
        sub[name].add_argument("--params", type=json.loads)
    sub["tune"].add_argument("--space", type=json.loads)
    sub["tune"].add_argument("--n-trials", type=int)
    sub["tune"].add_argument("--timeout", dest="timeout_seconds", type=float)
    source = sub["eval-cv"].add_mutually_exclusive_group(required=True)
    source.add_argument("--handle")
    source.add_argument("--factory")
    for name in ("export-editable", "inspect-trees", "edit-trees"):
        sub[name].add_argument("--handle", required=True)
    view = sub["inspect-trees"].add_mutually_exclusive_group()
    view.add_argument("--tree", type=int)
    view.add_argument("--row", type=int)
    sub["edit-trees"].add_argument("--edits", type=json.loads, required=True)
    sub["edit-trees"].add_argument("--cv", action="store_true")
    sub["ensemble"].add_argument("--handles", type=lambda s: s.split(","), required=True)
    sub["ensemble"].add_argument("--weights", type=lambda s: list(map(float, s.split(","))))
    sub["ensemble"].add_argument("--method", choices=["average", "logit", "rank", "stack"])
    sub["submit"].add_argument("--handle")
    sub["submit"].add_argument("--notes")
    return p


def submit_handle(handle, meta, notes=""):
    current = cli.ROOT
    with TemporaryDirectory(prefix=".submission_staging_", dir=current.parent) as tmp:
        stage = Path(tmp)
        try:
            cli.ROOT = stage / "submission"
            with staged_verification(cli, "ml", stage):
                result = cli.submit(handle, notes, meta)
        finally:
            cli.ROOT = current
        swap(stage / "submission", current)
        return result


def dispatch(command, args, meta):
    X, y = training()
    if command == "verify":
        submission.verify(cli.ROOT, meta, X)
        return {"verified": True}
    sys.path.append(str(Path.cwd()))
    if command == "submit" and args.get("handle"):
        return submit_handle(meta=meta, **args)
    return cli.dispatch(TOOLS[command], args, meta, X, y)


if __name__ == "__main__":
    sys.exit(run(parser(), dispatch))
