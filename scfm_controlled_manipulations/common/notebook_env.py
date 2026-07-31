"""Resolve notebook data roots from the repo-root ``.env`` file.

External trees (analysis, embeddings, raw datasets, …) must be set explicitly
via ``SCFM_*`` environment variables. There are no host-path defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_ENV_LOADED = False


def repo_root() -> Path:
    """Locate the repository root via ``data/test-datasets.csv``, else cwd walk-up."""
    try:
        start = Path(__file__).resolve().parents[2]
        if (start / "data" / "test-datasets.csv").is_file():
            return start
    except (IndexError, OSError):
        pass

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "data" / "test-datasets.csv").is_file():
            return candidate
    return cwd


def load_notebook_env(*, override: bool = True) -> Path:
    """Load repo-root ``.env`` into ``os.environ``.

    Defaults to ``override=True`` so values in ``.env`` win over a stale process
    environment (otherwise a wrong ``SCFM_*`` export silently sticks forever).
    """
    global _ENV_LOADED
    root = repo_root()
    env_file = root / ".env"
    load_dotenv(env_file, override=override)
    _ENV_LOADED = True
    return root


def _missing(name: str) -> ValueError:
    return ValueError(
        f"{name} is not set. Copy .env.example to .env at the repo root and set {name}."
    )


def env_path(name: str, *, required: bool = True) -> Path | None:
    """Return an absolute path from env var ``name``, or None/raise if unset."""
    load_notebook_env()
    raw = os.environ.get(name, "").strip()
    if not raw:
        if required:
            raise _missing(name)
        return None
    return Path(raw).expanduser().resolve()


def require_path(name: str) -> Path:
    """Required absolute path from env var ``name`` (must exist on disk)."""
    path = env_path(name, required=True)
    assert path is not None
    try:
        exists = path.exists()
    except OSError as exc:
        raise FileNotFoundError(
            f"{name}={path} is not accessible ({exc}). "
            "Fix the path or vault mount, then retry."
        ) from exc
    if not exists:
        raise FileNotFoundError(
            f"{name}={path} does not exist. Fix the path in the repo-root .env."
        )
    return path


def analysis_root() -> Path:
    return require_path("SCFM_ANALYSIS_ROOT")


def reference_root() -> Path:
    return require_path("SCFM_REFERENCE_ROOT")


def man_emb_root() -> Path:
    return require_path("SCFM_MAN_EMB_ROOT")


def umap_root() -> Path:
    return require_path("SCFM_UMAP_ROOT")


def raw_datasets_dir() -> Path:
    return require_path("SCFM_RAW_DATASETS_DIR")


def preprocessed_dir() -> Path:
    return require_path("SCFM_PREPROCESSED_DIR")


def downsampled_dir() -> Path:
    return require_path("SCFM_DOWNSAMPLED_DIR")


def size_sweep_root() -> Path:
    return require_path("SCFM_SIZE_SWEEP_ROOT")


def curated_datasets_path() -> Path:
    return repo_root() / "data" / "test-datasets.csv"


def default_config_path() -> Path:
    return repo_root() / "configs" / "default.yaml"
