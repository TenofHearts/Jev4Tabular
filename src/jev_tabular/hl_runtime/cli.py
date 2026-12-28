import json
import os
import sys
from pathlib import Path

import pandas as pd

from jev_tabular.agent_runtime import submission as bundle
from jev_tabular.agent_runtime.eda import inspect_dataset
from jev_tabular.agent_runtime.output import bounded_json, structured_call

from . import submission
from .replay import evaluate_policy


def main(name):
    if name == "_predict":
        root = Path("/submission")
        X = pd.read_parquet("/test_data/X_test.parquet")
        classes = json.loads((root / "manifest.json").read_text())["classes"]
        with os.fdopen(os.dup(1), "wb") as stream:
            os.dup2(2, 1)
            values = bundle.predict(bundle.load(root), X, classes)
            stream.write(values.astype("<f8").tobytes())
        return
    meta = json.loads(Path("/data/task_meta.json").read_text())
    if name == "_export":
        return submission.export(meta)
    X = pd.read_parquet("/data/X_train.parquet")
    if name == "_verify":
        return submission.verify(meta, X)
    y = pd.read_parquet("/data/y_train.parquet").iloc[:, 0]
    args = json.load(sys.stdin)
    records = args.pop("_records", {})
    if name == "run_python":
        sys.path.append("/work")
        exec(args["code"], {"X": X, "y": y, "meta": meta, "__name__": "__main__"})  # noqa: S102 - isolated training container
        return json.dumps({"done": True})
    if name == "inspect_dataset":
        result = inspect_dataset(X, y, meta, **args)
    elif name == "list_trials":
        result = list(records.values())
    elif name == "evaluate_policy":
        result = evaluate_policy(X, y, meta, records, **args)
    elif name == "submit_model":
        result = submission.submit_model(X, y, meta, records, **args)
    else:
        raise ValueError("Unknown tool")
    return bounded_json(result, meta["max_tool_output_chars"])


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "run_python":
        os.dup2(1, 2)
        print(main(name))
    elif name.startswith("_"):
        main(name)
    else:
        sys.exit(structured_call(lambda: main(name)))
