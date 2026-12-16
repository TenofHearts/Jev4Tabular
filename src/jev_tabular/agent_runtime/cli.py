"""Single-use entrypoints for docker exec. State lives only under /work."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import submission
from .eda import inspect_dataset
from .output import bounded_json, list_models, structured_call

DATA = Path("/data")
ROOT = Path("/work/submission")


def submit(handle, notes, meta):
    if handle:
        from .models import parse_factory, read

        _, record = read(handle)
        if ROOT.exists():
            shutil.rmtree(ROOT)
        (ROOT / "artifacts").mkdir(parents=True)
        shutil.copyfile(handle + ".joblib", ROOT / "artifacts/model.joblib")

        def include_factories(recipe):
            if "factory" in recipe:
                module, _ = parse_factory(recipe["factory"])
                source = Path(module.split(".")[0])
                if source.is_dir() and not source.is_symlink():
                    shutil.copytree(
                        source,
                        ROOT / source,
                        dirs_exist_ok=True,
                        symlinks=True,
                        ignore=shutil.ignore_patterns("__pycache__"),
                    )
                elif "." not in module and source.with_suffix(".py").is_file():
                    shutil.copyfile(module + ".py", ROOT / (module + ".py"))
            for member in recipe.get("members", []):
                include_factories(member)

        include_factories(record["recipe"])
        (ROOT / "model.py").write_text(
            'import joblib\ndef load_model(bundle_dir):\n    return joblib.load(bundle_dir / "artifacts/model.joblib")\n'
        )
        recipe = record["recipe"]
        manifest = {
            **submission.CONTRACT,
            **{k: meta[k] for k in submission.FIELDS},
            "model_family": "editable_tree"
            if "edits" in recipe
            else recipe.get("family", "custom_hybrid" if "factory" in recipe else "ensemble"),
            "cv_score": record.get("cv_score"),
            "notes": notes,
        }
        (ROOT / "manifest.json").write_text(json.dumps(manifest))
    subprocess.run([sys.executable, "-P", "-m", "jev_tree_tools.cli", "_verify"], check=True)
    return {"submitted": True}


def dispatch(name, args, meta, X, y):
    from . import models

    if name == "inspect_dataset":
        return inspect_dataset(X, y, meta, **args)
    if name == "list_models":
        return list_models(meta.get("max_tool_output_chars", 12000), **args)
    if name == "submit_model":
        return submit(args.get("handle"), args.get("notes", ""), meta)
    if name == "run_python":
        exec(args["code"], {"__name__": "__main__", "X": X, "y": y, "meta": meta})  # noqa: S102 - isolated Docker tool
        return {"done": True}
    if name in ("train_tree_model", "tune_tree_model"):
        stats = {}
        if name == "tune_tree_model":
            search = {
                key: args.pop(key)
                for key in ("n_trials", "timeout_seconds", "space")
                if key in args
            }
            trials = models.tune(args, X, y, meta, **search)
            stats.update(n_trials_completed=len(trials), leaderboard=trials[:10])
        return models.train(args, X, y, meta, stats)
    if name == "build_ensemble":
        members = [models.read(h) for h in args.pop("handles")]
        args["members"] = [record["recipe"] for _, record in members]
        if models.has_node_edits(args):
            from .ensemble import Blend

            if args.get("method") == "stack":
                raise ValueError(
                    "Stacking requires CV. Use average, rank or logit with node edits."
                )
            blend = Blend(args, X, y, meta, fitted=[m for m, _ in members])
            return models.save(
                blend,
                args,
                {"cv_score": None, "notes": "Fitted node edits cannot be cross-validated."},
            )
        return models.train(args, X, y, meta, {})
    if name == "evaluate_cv" and "factory" in args:
        return models.train({"factory": args["factory"]}, X, y, meta, {})
    model, record = models.read(args["handle"])
    recipe = record["recipe"]
    if name == "evaluate_cv":
        return models.evaluate(recipe, X, y, meta)
    if name in ("inspect_trees", "edit_tree_weights") and "edits" not in recipe:
        raise ValueError("Call export_to_editable_tree first and use its editable handle")
    if name == "inspect_trees":
        if "row" in args:
            paths = []
            model.model.raw(model.transform(X.iloc[[args["row"]]]), paths)
            return paths
        return model.model.inspect(args.get("tree"))
    if name == "export_to_editable_tree":
        # Nonstandard objectives, native categorical splits or boosting variants
        # must never silently produce a different model on export.
        sample = X.sample(min(512, len(X)), random_state=meta["seed"])
        before = submission.predict(model, sample, meta["classes"])
        models.make_editable(model, [])
        import numpy as np

        after = submission.predict(model, sample, meta["classes"])
        if not np.allclose(before, after, atol=1e-6, rtol=1e-5):
            raise ValueError("Unsupported conversion: predictions differ from native model")
        recipe["edits"] = []
        return models.save(model, recipe, {"cv_score": record.get("cv_score")})
    if name == "edit_tree_weights":
        for edit in args["edits"]:
            model.model.edit(**edit)
            recipe["edits"].append(edit)
        stats = models.evaluate(recipe, X, y, meta) if args.get("cv") else {}
        if stats and record.get("cv_score") is not None:
            stats["delta"] = stats["cv_score"] - record["cv_score"]
        return models.save(model, recipe, stats)
    raise ValueError("Unknown tool")


def main(name):
    if name == "_predict":
        root = Path("/submission")
        X = pd.read_parquet("/test_data/X_test.parquet")
        classes = json.loads((root / "manifest.json").read_text())["classes"]
        fd = os.dup(1)
        os.dup2(2, 1)
        p = submission.predict(submission.load(root), X, classes)
        with os.fdopen(fd, "wb") as stream:
            stream.write(p.astype("<f8").tobytes())
        return
    meta = json.loads((DATA / "task_meta.json").read_text())
    if name == "_export":
        return submission.export(ROOT, meta)
    X = pd.read_parquet(DATA / "X_train.parquet")
    if name == "_verify":
        return submission.verify(ROOT, meta, X)
    sys.path.append("/work")
    y = pd.read_parquet(DATA / "y_train.parquet").iloc[:, 0]
    result = dispatch(name, json.load(sys.stdin), meta, X, y)
    return bounded_json(result, meta["max_tool_output_chars"])


if __name__ == "__main__":
    tool = sys.argv[1]
    if tool in ("_predict", "_export", "_verify"):
        main(tool)
    elif tool == "run_python":
        # Preserve write order before Docker multiplexes stdout and stderr.
        os.dup2(1, 2)
        print(main(tool))
    else:
        sys.exit(structured_call(lambda: main(tool)))
