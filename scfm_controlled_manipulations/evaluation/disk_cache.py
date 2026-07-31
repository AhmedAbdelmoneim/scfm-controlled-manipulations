"""Atomic pickle read/write for evaluation worker bootstrap snapshots."""

from __future__ import annotations

import os
from pathlib import Path
import pickle
import tempfile
from typing import TypeVar

T = TypeVar("T")


def read_pickle_cache(path: Path) -> T:
    """Load a pickle written by :func:`write_pickle_cache`."""
    with open(path, "rb") as handle:
        return pickle.load(handle)


def write_pickle_cache(path: Path, value: T) -> None:
    """Atomically write a pickle (e.g. worker bootstrap snapshots)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as tmp_handle:
            pickle.dump(value, tmp_handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
