"""Resolve configured obs column names (exact, then case-insensitive)."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def resolve_obs_column(
    columns: Iterable[str],
    configured: str | None,
) -> str | None:
    if not configured:
        return None
    key = str(configured).strip()
    if not key:
        return None
    col_list = [str(c) for c in columns]
    if key in col_list:
        return key
    by_lower = {c.lower(): c for c in col_list}
    return by_lower.get(key.lower())


def resolve_cell_type_column(
    obs: pd.DataFrame | Iterable[str],
    configured: str | None = "cell_type",
) -> str | None:
    cols = obs.columns if isinstance(obs, pd.DataFrame) else obs
    return resolve_obs_column(cols, configured)


def resolve_batch_column(
    obs: pd.DataFrame | Iterable[str],
    configured: str | None = "batch",
) -> str | None:
    cols = obs.columns if isinstance(obs, pd.DataFrame) else obs
    return resolve_obs_column(cols, configured)
