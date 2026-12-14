"""Paths for generated simulation files."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def resolve_output_path(value):
    path = Path(value).expanduser()
    path = (ROOT_DIR / path).resolve() if not path.is_absolute() else path.resolve()
    if path != ROOT_DIR and ROOT_DIR not in path.parents:
        raise ValueError('Output paths must be inside the simulation folder')
    return path
