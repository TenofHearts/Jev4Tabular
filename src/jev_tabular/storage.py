"""Content-addressed prediction cache and atomic, interruption-safe JSON files."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def atomic_json(path, value):
    atomic_text(path, canonical(value))


def atomic_text(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class PredictionCache:
    def __init__(self, directory):
        self.directory = Path(directory)

    def path(self, request, identity):
        key = digest({"format": 1, "identity": identity, "request": request})
        return self.directory / key[:2] / (key + ".json")

    def get(self, request, identity):
        path = self.path(request, identity)
        try:
            return json.loads(path.read_text())
        except FileNotFoundError:
            try:
                return json.loads((self.directory / path.name).read_text())
            except FileNotFoundError:
                return None

    def put(self, request, identity, response):
        atomic_json(self.path(request, identity), response)
