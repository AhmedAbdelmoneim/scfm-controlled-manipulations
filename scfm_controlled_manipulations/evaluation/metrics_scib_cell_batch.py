"""Cell-type and batch integration metrics via scib-metrics Benchmarker."""

from __future__ import annotations

import logging
from typing import Any
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation

from scfm_controlled_manipulations.evaluation.data import _as_dense_embedding
from scfm_controlled_manipulations.evaluation.metrics_common import (
    make_metric_row,
    scalar_summary,
)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*value_counts is deprecated.*",
    module=r"scib_metrics\..*",
)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

BIO_CATEGORY = "bio_conservation_metrics"
BATCH_CATEGORY = "batch_correction_metrics"
_METRIC_TYPE_TO_CATEGORY = {
    "Bio conservation": BIO_CATEGORY,
    "Batch correction": BATCH_CATEGORY,
}
_EMBEDDING_KEY = "embedding"
_METRIC_TYPE_ROW = "Metric Type"


def _default_bio_conservation() -> BioConservation:
    return BioConservation(
        isolated_labels=False,
        nmi_ari_cluster_labels_kmeans=False,
        nmi_ari_cluster_labels_leiden=True,
        silhouette_label=True,
        clisi_knn=True,
    )


def _default_batch_correction() -> BatchCorrection:
    return BatchCorrection(
        bras=True,
        ilisi_knn=True,
        kbet_per_label=True,
        graph_connectivity=True,
        pcr_comparison=False,
    )


def _obs_col_present(obs_df: pd.DataFrame, col: str | None) -> bool:
    return col is not None and col in obs_df.columns


def log_cell_batch_obs_columns(
    obs_df: pd.DataFrame,
    *,
    cell_type_col: str | None,
    batch_col: str | None,
) -> None:
    """Log whether configured cell-type / batch columns exist in reference ``obs``."""
    if cell_type_col is None and batch_col is None:
        logger.info("scib_benchmark: disabled in config (no column names)")
        return
    if cell_type_col is not None:
        if _obs_col_present(obs_df, cell_type_col):
            logger.info(
                "scib_benchmark: cell_type column %r found in reference obs", cell_type_col
            )
        else:
            logger.info(
                "scib_benchmark: cell_type column %r not in reference obs (bio metrics skipped)",
                cell_type_col,
            )
    if batch_col is not None:
        if _obs_col_present(obs_df, batch_col):
            logger.info("scib_benchmark: batch column %r found in reference obs", batch_col)
        else:
            logger.info(
                "scib_benchmark: batch column %r not in reference obs (batch metrics skipped)",
                batch_col,
            )


def _build_adata(
    *,
    embedding: Any,
    obs_df: pd.DataFrame,
    cell_type_col: str,
    batch_col: str,
) -> ad.AnnData:
    """AnnData whose ``X`` and ``obsm[embedding]`` are the same embedding matrix.

    Enabled scIB metrics here operate on the embedding (kNN / clustering). We still set
    ``X`` because Benchmarker requires an AnnData, and we pass
    ``pre_integrated_embedding_obsm_key`` so ``prepare()`` does not run PCA on gene counts.
    """
    emb = _as_dense_embedding(embedding).astype(np.float64, copy=False)
    obs = obs_df[[cell_type_col, batch_col]].copy()
    adata = ad.AnnData(X=emb, obs=obs)
    adata.obsm[_EMBEDDING_KEY] = emb
    return adata


def _metadata_for_enabled_metrics(
    obs_df: pd.DataFrame,
    *,
    cell_type_col: str | None,
    batch_col: str | None,
    enable_bio: bool,
    enable_batch: bool,
) -> tuple[pd.DataFrame, str | None, str | None, bool, bool]:
    """Resolve obs keys for Benchmarker (always needs both label and batch columns)."""
    obs = obs_df.copy()
    label_key = cell_type_col if _obs_col_present(obs, cell_type_col) else None
    batch_key = batch_col if _obs_col_present(obs, batch_col) else None

    if enable_bio and label_key is None:
        logger.warning("scib_benchmark: bio metrics requested but cell_type column is missing")
        enable_bio = False
    if enable_batch and batch_key is None:
        logger.warning("scib_benchmark: batch metrics requested but batch column is missing")
        enable_batch = False
    if not enable_bio and not enable_batch:
        return obs, None, None, False, False

    # Benchmarker requires both keys even when one metric pack is None; fill a constant
    # dummy for the unused side (that pack is disabled, so metrics never score it).
    if label_key is None:
        label_key = "__scfm_dummy_label"
        obs[label_key] = "all_cells"
    if batch_key is None:
        batch_key = "__scfm_dummy_batch"
        obs[batch_key] = "all_batches"
    return obs, label_key, batch_key, enable_bio, enable_batch


def _benchmarker_to_rows(
    results: pd.DataFrame,
    *,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    space_label: str,
    seed: int,
    n_cells: int,
) -> list[dict[str, Any]]:
    """Flatten ``Benchmarker.get_results()`` into long-form metric rows."""
    if _METRIC_TYPE_ROW not in results.index:
        raise ValueError(f"Expected Benchmarker.get_results() frame with {_METRIC_TYPE_ROW!r} row")
    emb_rows = results.index.difference([_METRIC_TYPE_ROW])
    if len(emb_rows) != 1:
        raise ValueError(
            f"Expected exactly one embedding row in Benchmarker results, got {list(emb_rows)}"
        )
    values = results.loc[emb_rows[0]]
    metric_types = results.loc[_METRIC_TYPE_ROW]

    rows: list[dict[str, Any]] = []
    for metric_name in results.columns:
        # Skip aggregate/summary columns (Batch correction / Bio conservation / Total).
        category = _METRIC_TYPE_TO_CATEGORY.get(str(metric_types[metric_name]))
        if category is None:
            continue
        try:
            value_f = float(values[metric_name])
        except (TypeError, ValueError):
            value_f = float("nan")
        rows.append(
            make_metric_row(
                dataset_id=dataset_id,
                model=model,
                intervention_id=intervention_id,
                intervention_name=intervention_name,
                metric_category=category,
                metric_name=str(metric_name),
                space=space_label,
                summary=scalar_summary(value_f),
                n_cells=n_cells,
                seed=seed,
            )
        )
    return rows


def _run_benchmarker_rows(
    *,
    embedding: Any,
    obs_df: pd.DataFrame,
    cell_type_col: str,
    batch_col: str,
    space_label: str,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    n_cells: int,
    n_jobs: int,
    enable_bio: bool = True,
    enable_batch: bool = True,
) -> list[dict[str, Any]]:
    if not enable_bio and not enable_batch:
        return []
    adata = _build_adata(
        embedding=embedding,
        obs_df=obs_df,
        cell_type_col=cell_type_col,
        batch_col=batch_col,
    )
    bm = Benchmarker(
        adata,
        batch_key=batch_col,
        label_key=cell_type_col,
        embedding_obsm_keys=[_EMBEDDING_KEY],
        bio_conservation_metrics=(_default_bio_conservation() if enable_bio else None),
        batch_correction_metrics=(_default_batch_correction() if enable_batch else None),
        pre_integrated_embedding_obsm_key=_EMBEDDING_KEY,
        n_jobs=max(1, int(n_jobs)),
        progress_bar=False,
    )
    bm.benchmark()
    results = bm.get_results(min_max_scale=False, clean_names=False)
    return _benchmarker_to_rows(
        results,
        dataset_id=dataset_id,
        model=model,
        intervention_id=intervention_id,
        intervention_name=intervention_name,
        space_label=space_label,
        seed=seed,
        n_cells=n_cells,
    )


def compute_cell_batch_reference_rows(
    *,
    mat: Any,
    obs_df: pd.DataFrame,
    space_label: str,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    cell_type_col: str | None,
    batch_col: str | None,
    n_cells: int,
    n_jobs: int = 1,
    enable_bio: bool = True,
    enable_batch: bool = True,
) -> list[dict[str, Any]]:
    """Benchmarker metrics for reference embedding only."""
    (
        obs_for_metrics,
        metric_cell_type_col,
        metric_batch_col,
        metric_enable_bio,
        metric_enable_batch,
    ) = _metadata_for_enabled_metrics(
        obs_df,
        cell_type_col=cell_type_col,
        batch_col=batch_col,
        enable_bio=enable_bio,
        enable_batch=enable_batch,
    )
    if metric_cell_type_col is None or metric_batch_col is None:
        return []
    logger.info(
        "scib_benchmark: reference=%s model=%s space=%s n_cells=%d bio=%s batch=%s",
        intervention_id,
        model,
        space_label,
        n_cells,
        metric_enable_bio,
        metric_enable_batch,
    )
    return _run_benchmarker_rows(
        embedding=mat,
        obs_df=obs_for_metrics,
        cell_type_col=metric_cell_type_col,
        batch_col=metric_batch_col,
        space_label=space_label,
        dataset_id=dataset_id,
        model=model,
        intervention_id=intervention_id,
        intervention_name=intervention_name,
        seed=seed,
        n_cells=n_cells,
        n_jobs=n_jobs,
        enable_bio=metric_enable_bio,
        enable_batch=metric_enable_batch,
    )
