"""Display labels for curated test datasets."""

from __future__ import annotations

from pathlib import Path
import re

import pandas as pd

_DATASET_ID_RE = {
    "dynverse": re.compile(r"dynverse__(D\d+a?)__(.+)"),
    "cellxgene": re.compile(r"cellxgene__(D\d+a?)__(?:.+__)?(.+)"),
}


def derive_dataset_label(dataset_id: str) -> str:
    """Readable fallback when ``Friendly Name`` is empty in ``test-datasets.csv``."""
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
    """Return a copy with ``dataset`` and ``dataset_label`` columns."""
    frame = datasets.copy()
    if "Dataset Name" in frame.columns and "dataset" not in frame.columns:
        frame = frame.rename(columns={"Dataset Name": "dataset"})

    friendly = frame["Friendly Name"].fillna("").astype(str).str.strip()
    friendly = friendly.mask(friendly.eq("nan"), "")
    derived = frame["dataset"].astype(str).map(derive_dataset_label)
    frame["dataset_label"] = friendly.where(friendly.ne(""), derived)
    return frame


def dataset_label_map_from_frame(datasets: pd.DataFrame) -> dict[str, str]:
    labeled = assign_dataset_labels(datasets)
    return labeled.set_index("dataset")["dataset_label"].to_dict()


def load_curated_dataset_labels(csv_path: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    labeled = assign_dataset_labels(pd.read_csv(csv_path))
    label_map = labeled.set_index("dataset")["dataset_label"].to_dict()
    return labeled, label_map


def dataset_picker_options(dataset_ids: list[str], label_map: dict[str, str]) -> dict[str, str]:
    """Marimo dropdown options: display label -> technical dataset id."""
    options: dict[str, str] = {}
    for dataset_id in dataset_ids:
        label = label_map[dataset_id]
        option_key = label
        if option_key in options:
            option_key = f"{label} ({dataset_id})"
        options[option_key] = dataset_id
    return options


def default_picker_key(dataset_ids: list[str], label_map: dict[str, str]) -> str | None:
    if not dataset_ids:
        return None
    options = dataset_picker_options(dataset_ids[:1], label_map)
    return next(iter(options))
