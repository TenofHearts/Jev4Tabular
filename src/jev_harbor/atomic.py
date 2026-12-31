"""Stage and verify Harbor submissions before replacing the previous result."""

import ctypes
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


def swap(new, current):
    """Move into an empty slot or exchange two directories without a gap."""
    if not current.exists():
        new.rename(current)
        return
    # Linux renameat2(RENAME_EXCHANGE) leaves the previous tree at new.
    libc = ctypes.CDLL(None, use_errno=True)
    at_fdcwd, exchange = -100, 2
    if libc.renameat2(at_fdcwd, os.fsencode(new), at_fdcwd, os.fsencode(current), exchange):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def publish_pair(stage, work):
    """Keep both old trees in stage until the submission exchange commits."""
    handoff, current = stage / "handoff", work / "handoff"
    swap(handoff, current)
    try:
        swap(stage / "submission", work / "submission")
    except BaseException:
        swap(current, handoff)
        raise


@contextmanager
def staged_verification(runtime, mode, stage):
    """Redirect the single-use runtime's fixed-path _verify to the staged tree."""
    from .cli_common import DATA

    verified = False

    def verify(command, *, check):
        nonlocal verified
        if not check or command[-1] != "_verify":
            raise ValueError("Unexpected submit subprocess")
        result = subprocess.run(
            [sys.executable, "-sP", "-m", "jev_harbor.atomic", mode, str(DATA.resolve())],
            cwd=stage,
            check=True,
        )
        verified = True
        return result

    # Rebind only this runtime module's subprocess reference, never subprocess.run
    # itself. Factories and other libraries can still start their own processes.
    original = runtime.subprocess
    try:
        runtime.subprocess = SimpleNamespace(run=verify)
        yield
        if not verified:
            raise RuntimeError("Submission was not verified")
    finally:
        runtime.subprocess = original


if __name__ == "__main__":
    import pandas as pd

    data = Path(sys.argv[2])
    meta = json.loads((data / "task_meta.json").read_text())
    X = pd.read_parquet(data / "X_train.parquet")
    if sys.argv[1] == "hl":
        from jev_tabular.hl_runtime import submission

        submission.verify(meta, X)
    else:
        from jev_tabular.agent_runtime import submission

        submission.verify(Path("submission"), meta, X)
