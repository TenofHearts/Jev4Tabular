import json
import shutil
import subprocess
import sys
from pathlib import Path

from jev_tabular.agent_runtime import submission as bundle

from .audit import ARTIFACTS, audit_bundle, fingerprint, independence
from .replay import LOG, START, fitted

ROOT = Path("submission")
HANDOFF = Path("handoff")
CONTRACT = {**bundle.CONTRACT, "format_version": "hl-agent-bundle-v1"}
LOADER = """import joblib

def load_model(bundle_dir):
    return joblib.load(bundle_dir / "artifacts/model.joblib")
"""


def archive(dest):
    present = []
    for name in ARTIFACTS:
        path = Path(name)
        if path.is_file() and not path.is_symlink():
            shutil.copyfile(path, dest / name)
        if (dest / name).is_file():
            present.append(name)
    return {
        "present_artifacts": present,
        "missing_artifacts": [n for n in ARTIFACTS if n not in present],
    }


def verify(meta, X):
    audit_bundle(ROOT, meta)
    model = bundle.verify(ROOT, meta, X, CONTRACT)
    independence(model, X, meta["classes"])


def copy_sources(src, dest):
    for path in src.rglob("*.py"):
        target = dest / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def submit_model(X, y, meta, records, trial, notes=""):
    import joblib

    for path in ROOT, HANDOFF:
        if path.exists():
            shutil.rmtree(path)
    if trial == "starter":
        shutil.copytree(START.parent / ROOT, ROOT)
        shutil.copytree(START, HANDOFF, ignore=shutil.ignore_patterns("contrast_*.npz"))
        manifest = json.loads((ROOT / "manifest.json").read_text())
    else:
        record = records[trial]
        source = Path("trials") / trial
        factory = record["factory"]
        if fingerprint(source, factory) != record["source_digest"]:
            raise ValueError("Trial sources changed")
        (ROOT / "artifacts").mkdir(parents=True)
        HANDOFF.mkdir()
        copy_sources(source, ROOT)
        copy_sources(source, HANDOFF)
        with fitted(ROOT, factory, X, y, 0) as model:
            joblib.dump(model, ROOT / "artifacts/model.joblib")
        for path in source.glob("contrast_*.npz"):
            if path.is_file() and not path.is_symlink():
                shutil.copyfile(path, HANDOFF / path.name)
        (ROOT / "model.py").write_text(LOADER)
        shutil.copyfile(source / "oof.npz", HANDOFF / "oof.npz")
        manifest = {
            **CONTRACT,
            **{k: meta[k] for k in bundle.FIELDS},
            # Timing noise must not affect the bundle-size tie break.
            **{k: v for k, v in record.items() if k not in ("fit_seconds", "predict_seconds")},
            "model_family": "hl",
            "notes": notes,
        }
    if records:
        (HANDOFF / LOG).write_text("".join(json.dumps(r) + "\n" for r in records.values()))
    manifest.update(archive(HANDOFF))
    (ROOT / "manifest.json").write_text(json.dumps(manifest))
    bundle.files(HANDOFF, meta["max_bundle_mb"] * 1024**2)
    subprocess.run([sys.executable, "-P", "-m", "jev_hl_tools.cli", "_verify"], check=True)
    return manifest


def export(meta):
    entries = []
    for root in (ROOT, HANDOFF):
        entries.extend(
            (str(root / name), size)
            for name, size in bundle.files(root, meta["max_bundle_mb"] * 1024**2)
        )
    stream = sys.stdout.buffer
    header = json.dumps(entries).encode()
    stream.write(len(header).to_bytes(4, "big") + header)
    for path, _ in entries:
        with open(path, "rb") as f:
            shutil.copyfileobj(f, stream)
