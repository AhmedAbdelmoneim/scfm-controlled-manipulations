"""Helpers mirrored from scripts/experiments/run_reference_benchmarks.py for unit tests.

Kept under tests/ so CI does not depend on the gitignored experiments tree.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scfm_controlled_manipulations.common.io import (
    evaluation_scib_metrics_csv_path,
    evaluation_trajectory_metrics_csv_path,
)


@dataclass(frozen=True)
class DatasetBenchmarkTask:
    dataset_name: str
    cell_type_task: bool
    batch_task: bool
    trajectory_task: bool

    @property
    def scib_task(self) -> bool:
        return self.cell_type_task or self.batch_task


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def _replace_dataset_name(value: Any, dataset_name: str) -> Any:
    if isinstance(value, str):
        return value.replace("<dataset_name>", dataset_name)
    if isinstance(value, list):
        return [_replace_dataset_name(item, dataset_name) for item in value]
    if isinstance(value, dict):
        return {key: _replace_dataset_name(item, dataset_name) for key, item in value.items()}
    return value


def load_dataset_tasks(path: Path) -> list[DatasetBenchmarkTask]:
    table = pd.read_csv(path)
    tasks: list[DatasetBenchmarkTask] = []
    for _, row in table.iterrows():
        task = DatasetBenchmarkTask(
            dataset_name=str(row["Dataset Name"]),
            cell_type_task=_parse_bool(row["Cell type task"]),
            batch_task=_parse_bool(row["Batch task"]),
            trajectory_task=_parse_bool(row["Trajectory task"]),
        )
        if task.scib_task or task.trajectory_task:
            tasks.append(task)
    return tasks


def build_dataset_config(
    template: dict[str, Any],
    task: DatasetBenchmarkTask,
    *,
    embeddings_root: Path,
    manipulations_root: Path,
    results_root: Path,
    models: list[str] | None,
) -> dict[str, Any]:
    cfg = _replace_dataset_name(deepcopy(template), task.dataset_name)
    cfg["embeddings_root"] = str(embeddings_root / task.dataset_name)
    cfg["manipulations_dir"] = str(manipulations_root / task.dataset_name)
    cfg["results_dir"] = str(results_root / task.dataset_name)
    if models is not None:
        cfg["models"] = models

    ev = dict(cfg.get("evaluation") or {})
    ev["dataset_id"] = task.dataset_name
    ev["scib_enable_bio"] = task.cell_type_task
    ev["scib_enable_batch"] = task.batch_task
    cfg["evaluation"] = ev
    return cfg


def _nonempty_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def missing_reference_outputs(
    *,
    results_dir: Path,
    models: list[str],
    task: DatasetBenchmarkTask,
) -> tuple[list[str], list[str]]:
    scib_models = (
        [
            model
            for model in models
            if not _nonempty_file(evaluation_scib_metrics_csv_path(results_dir, model))
        ]
        if task.scib_task
        else []
    )
    trajectory_models = (
        [
            model
            for model in models
            if not _nonempty_file(evaluation_trajectory_metrics_csv_path(results_dir, model))
        ]
        if task.trajectory_task
        else []
    )
    return scib_models, trajectory_models
