"""Loads the .env file from the repository root (if there is one) before anything else is imported.
Values that are already set in the environment are not overwritten."""
import os
from pathlib import Path


def load_env(path=None):
    path = Path(path) if path else Path(__file__).resolve().parents[2] / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        if value:
            os.environ.setdefault(key.strip(), value)


load_env()
