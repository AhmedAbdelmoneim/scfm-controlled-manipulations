"""Friendly display labels for datasets, manipulations, and parameters."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from metrics_dashboard.config import bundle_root

_DATASET_ID_RE = {
    "dynverse": re.compile(r"dynverse__(D\d+a?)__(.+)"),
    "cellxgene": re.compile(r"cellxgene__(D\d+a?)__(?:.+__)?(.+)"),
}

MANIPULATION_LABELS: dict[str, str] = {
    "downsample": "Downsampling",
    "gene_dropout": "Gene dropout",
    "poisson_resampling": "Poisson resampling",
    "local_smoothing": "Local smoothing",
}

PARAM_AXIS_LABELS: dict[str, str] = {
    "downsample": "Fraction",
    "gene_dropout": "Dropout rate",
    "poisson_resampling": "Iterations",
    "local_smoothing": "k",
}

PARAM_KEY_LABELS: dict[str, str] = {
    "fraction": "Fraction",
    "dropout_rate": "Dropout rate",
    "iterations": "Iterations",
    "k": "k",
}

RNX_HTML = "R<sub>NX</sub>"


def manipulation_label(name: str) -> str:
    return MANIPULATION_LABELS.get(name, name.replace("_", " "))


def param_axis_label(intervention_name: str | None = None, param_key: str | None = None) -> str:
    if intervention_name and intervention_name in PARAM_AXIS_LABELS:
        return PARAM_AXIS_LABELS[intervention_name]
    if param_key and param_key in PARAM_KEY_LABELS:
        return PARAM_KEY_LABELS[param_key]
    if param_key:
        return param_key.replace("_", " ")
    return "Parameter"


def derive_dataset_label(dataset_id: str) -> str:
    """Readable fallback when Friendly Name is unavailable."""
    dynverse_match = _DATASET_ID_RE["dynverse"].match(dataset_id)
    if dynverse_match:
        slug = dynverse_match.group(2).replace("_", " ")
        return f"Dynverse {dynverse_match.group(1)} · {slug}"

    cellxgene_match = _DATASET_ID_RE["cellxgene"].match(dataset_id)
    if cellxgene_match:
        slug = cellxgene_match.group(2).replace("_", " ")
        return f"scFM-eval {cellxgene_match.group(1)} · {slug}"

    if dataset_id.isdigit() and len(dataset_id) == 6:
        return f"Visium {dataset_id}"

    if len(dataset_id) == 1 and dataset_id.isalpha():
        return f"HER2ST {dataset_id}"

    return dataset_id.replace("_", " ")


def assign_dataset_labels(datasets: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``dataset`` and ``dataset_label`` from ``test-datasets.csv`` schema."""
    frame = datasets.copy()
    if "Dataset Name" in frame.columns and "dataset" not in frame.columns:
        frame = frame.rename(columns={"Dataset Name": "dataset"})

    if "Friendly Name" in frame.columns:
        friendly = frame["Friendly Name"].fillna("").astype(str).str.strip()
        friendly = friendly.mask(friendly.eq("nan"), "")
    else:
        friendly = pd.Series([""] * len(frame), index=frame.index)
    derived = frame["dataset"].astype(str).map(derive_dataset_label)
    frame["dataset_label"] = friendly.where(friendly.ne(""), derived)
    return frame


def _test_datasets_csv() -> Path | None:
    root = bundle_root().parent.parent
    candidate = root / "data" / "test-datasets.csv"
    return candidate if candidate.is_file() else None


@lru_cache(maxsize=1)
def dataset_label_map() -> dict[str, str]:
    path = _test_datasets_csv()
    if path is None:
        return {}
    labeled = assign_dataset_labels(pd.read_csv(path))
    return labeled.set_index("dataset")["dataset_label"].astype(str).to_dict()


def dataset_label(dataset_id: str) -> str:
    return dataset_label_map().get(dataset_id, derive_dataset_label(dataset_id))
