"""Evaluate a single intervention against cached reference context."""

from __future__ import annotations

import logging
from pathlib import Path
import time

import pandas as pd

from scfm_controlled_manipulations.evaluation.context import (
    DatasetEvaluateContext,
    ModelEvaluateContext,
    load_intervention_bundle,
)
from scfm_controlled_manipulations.evaluation.metrics_clustering import compute_clustering_metrics
from scfm_controlled_manipulations.evaluation.metrics_structure import compute_structure_metrics

logger = logging.getLogger(__name__)


def evaluate_intervention(
    *,
    name: str,
    iid: str,
    int_index: int,
    n_planned: int,
    dataset_ctx: DatasetEvaluateContext,
    model_ctx: ModelEvaluateContext,
    embeddings_root: Path,
    model: str,
    dataset_id: str,
    seed: int,
    leiden_k: int,
    distance_metrics: list[str],
    leiden_resolutions: list[float],
    structure_n_permutations: int = 0,
) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    job_started = time.perf_counter()
    logger.info("  [%d/%d] %s (%s)", int_index, n_planned, iid, name)

    try:
        bundle = load_intervention_bundle(
            dataset_ctx=dataset_ctx,
            model_ctx=model_ctx,
            embeddings_root=embeddings_root,
            model=model,
            intervention_id=iid,
        )
    except FileNotFoundError as err:
        logger.warning("  [%d/%d] %s skipped: %s", int_index, n_planned, iid, err)
        return [], []
    except ValueError as err:
        logger.error("Alignment failed for %s: %s", iid, err)
        raise

    metric_frames: list[pd.DataFrame] = []
    null_frames: list[pd.DataFrame] = []

    structure_metrics, structure_nulls = compute_structure_metrics(
        bundle=bundle,
        dataset_id=dataset_id,
        model=model,
        intervention_id=iid,
        intervention_name=name,
        seed=seed,
        structure_n_permutations=structure_n_permutations,
    )
    metric_frames.append(structure_metrics)
    if not structure_nulls.empty:
        null_frames.append(structure_nulls)

    clustering_metrics = compute_clustering_metrics(
        bundle=bundle,
        dataset_id=dataset_id,
        model=model,
        intervention_id=iid,
        intervention_name=name,
        seed=seed,
        distance_metrics=distance_metrics,
        leiden_k=leiden_k,
        leiden_resolutions=leiden_resolutions,
        leiden_cache=model_ctx.leiden_cache,
    )
    metric_frames.append(clustering_metrics)

    logger.info(
        "  [%d/%d] %s done (%.1fs, n_cells=%d)",
        int_index,
        n_planned,
        iid,
        time.perf_counter() - job_started,
        bundle.emb_ref.shape[0],
    )
    return metric_frames, null_frames
