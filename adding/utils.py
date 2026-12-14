"""Portable paths and machine-readable experiment outputs."""
import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def resolve_path(value):
    """Resolve a relative path from this experiment folder, regardless of cwd."""
    path = Path(value).expanduser()
    return (ROOT_DIR / path).resolve() if not path.is_absolute() else path.resolve()


def output_path(value):
    """Keep generated outputs inside this experiment folder."""
    path = resolve_path(value)
    if ROOT_DIR not in path.parents:
        raise ValueError('Output paths must be inside the adding folder')
    return path


def write_json(path, value):
    """Atomically replace one JSON output, rejecting nonfinite values."""
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)
