"""Shared single-command JSON interface for the two container CLIs."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import pandas as pd

from jev_tabular.agent_runtime.output import bounded_json

DATA = Path("/data")


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def run(parser, dispatch, argv=None):
    limit = 12000
    status = 0
    try:
        args = vars(parser.parse_args(argv))
        command = args.pop("command")
        meta = json.loads((DATA / "task_meta.json").read_text())
        limit = meta["max_tool_output_chars"]
        # Suppress estimator/native library chatter on stdout.
        with tempfile.TemporaryFile() as log, os.fdopen(os.dup(1), "wb") as out:
            sys.stdout.flush()
            os.dup2(log.fileno(), 1)
            try:
                result = dispatch(command, args, meta)
                text = bounded_json(result, limit)
            finally:
                sys.stdout.flush()
                os.dup2(out.fileno(), 1)
    except Exception as exc:  # noqa: BLE001 - report failures at the process boundary
        status = 1
        text = bounded_json({"error": f"{type(exc).__name__}: {exc}"[: limit // 2]}, limit)
    print(text)
    return status


def training():
    X = pd.read_parquet(DATA / "X_train.parquet")
    y = pd.read_parquet(DATA / "y_train.parquet").iloc[:, 0]
    return X, y
