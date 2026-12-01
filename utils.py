"""Config and metadata readers for generation evaluation."""

import hashlib
import json

import yaml


class DotDict(dict):
    """A dict that also supports attribute access (``cfg.data.path``)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc


def to_dot(obj):
    """Recursively convert nested dicts/lists into DotDict structures."""
    if isinstance(obj, dict):
        return DotDict({k: to_dot(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_dot(v) for v in obj]
    return obj


def load_config(path):
    """Load a YAML config file into a nested DotDict."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return to_dot(raw)


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def file_sha256(path):
    """SHA-256 of a file, used to fingerprint checkpoints."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
