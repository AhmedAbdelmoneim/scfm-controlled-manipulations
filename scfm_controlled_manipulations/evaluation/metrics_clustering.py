"""Leiden clustering stability on embeddings: independent clustering on ref vs manip, ARI."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from scfm_controlled_manipulations.evaluation.disk_cache import load_or_build_pickle
from scfm_controlled_manipulations.evaluation.leiden_cache import LeidenCache
from scfm_controlled_manipulations.evaluation.metrics_common import (
    DistributionSummary,
    empty_structure_nulls_frame,
    make_metric_row,
    make_structure_null_row,
    scalar_summary,
)

logger = logging.getLogger(__name__)


def run_leiden_labels(
    mat: np.ndarray,
    *,
    k: int,
    metric: str,
    resolution: float,
    seed: int,
    leiden_cache: LeidenCache | None = None,
) -> np.ndarray:
    if leiden_cache is not None:
        return leiden_cache.labels(mat, k=k, metric=metric, resolution=resolution, seed=seed)
    return LeidenCache().labels(mat, k=k, metric=metric, resolution=resolution, seed=seed)


def _leiden_pair_labels(
    ref_mat: np.ndarray,
    man_mat: np.ndarray,
    *,
    k: int,
    metric: str,
    resolution: float,
    seed: int,
    cache_dir: Path | None = None,
    dataset_id: str | None = None,
    model: str | None = None,
    intervention_id: str | None = None,
    leiden_cache: LeidenCache | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    ref_clusters = run_leiden_labels(
        ref_mat,
        k=k,
        metric=metric,
        resolution=resolution,
        seed=seed,
        leiden_cache=leiden_cache,
    )
    if cache_dir is not None and dataset_id and model and intervention_id:
        payload = (
            f"{dataset_id}|{model}|{intervention_id}|{man_mat.shape[0]}|"
            f"{metric}|{k}|{resolution}|{seed}"
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()[:20]
        cache_path = cache_dir / f"leiden_man_{digest}.pkl"
        label = (
            f"leiden man intervention={intervention_id} metric={metric} "
            f"k={k} resolution={resolution}"
        )
        man_clusters = load_or_build_pickle(
            cache_path,
            lambda: run_leiden_labels(
                man_mat,
                k=k,
                metric=metric,
                resolution=resolution,
                seed=seed,
                leiden_cache=None,
            ),
            label=label,
        )
    else:
        man_clusters = run_leiden_labels(
            man_mat,
            k=k,
            metric=metric,
            resolution=resolution,
            seed=seed,
            leiden_cache=None,
        )
    return np.asarray(ref_clusters), np.asarray(man_clusters)


def clustering_stability(
    ref_mat: np.ndarray,
    man_mat: np.ndarray,
    *,
    k: int,
    metric: str,
    resolution: float,
    seed: int,
    cache_dir: Path | None = None,
    dataset_id: str | None = None,
    model: str | None = None,
    intervention_id: str | None = None,
    leiden_cache: LeidenCache | None = None,
) -> dict[str, float]:
    ref_clusters, man_clusters = _leiden_pair_labels(
        ref_mat,
        man_mat,
        k=k,
        metric=metric,
        resolution=resolution,
        seed=seed,
        cache_dir=cache_dir,
        dataset_id=dataset_id,
        model=model,
        intervention_id=intervention_id,
        leiden_cache=leiden_cache,
    )
    return {
        "ari": float(adjusted_rand_score(ref_clusters, man_clusters)),
        "n_ref_clusters": float(len(np.unique(ref_clusters))),
        "n_manip_clusters": float(len(np.unique(man_clusters))),
    }


def _leiden_ari_null_values(
    ref_labels: np.ndarray,
    man_labels: np.ndarray,
    *,
    n_permutations: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty(n_permutations, dtype=np.float32)
    for i in range(n_permutations):
        pi = rng.permutation(man_labels.shape[0])
        out[i] = float(adjusted_rand_score(ref_labels, man_labels[pi]))
    return out


def _row(
    *,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    distance_metric: str,
    k: int,
    resolution: float,
    metric_name: str,
    summary: DistributionSummary,
    n_cells: int,
    seed: int,
    n_ref_clusters: float,
    n_manip_clusters: float,
) -> dict[str, Any]:
    return make_metric_row(
        dataset_id=dataset_id,
        model=model,
        intervention_id=intervention_id,
        intervention_name=intervention_name,
        metric_category="clustering_metrics",
        metric_name=metric_name,
        space="embedding",
        summary=summary,
        n_cells=n_cells,
        seed=seed,
        extra={
            "distance_metric": distance_metric,
            "k": k,
            "resolution": resolution,
            "n_ref_clusters": n_ref_clusters,
            "n_manip_clusters": n_manip_clusters,
        },
    )


def compute_clustering_metrics(
    *,
    bundle: Any,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    distance_metrics: list[str],
    k_values: list[int],
    leiden_resolutions: list[float],
    cache_dir: Path | None = None,
    leiden_cache: LeidenCache | None = None,
    structure_n_permutations: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    null_rows: list[dict[str, Any]] = []
    n_cells = bundle.emb_ref.shape[0]
    ref, man = bundle.emb_ref, bundle.emb_man
    n_perms = int(structure_n_permutations)

    n_jobs = len(distance_metrics) * len(k_values) * len(leiden_resolutions)
    logger.info(
        "clustering_metrics: intervention=%s n_cells=%d (%d Leiden pairs; n_permutations=%d)",
        intervention_id,
        n_cells,
        n_jobs,
        n_perms,
    )

    job_i = 0
    for metric in distance_metrics:
        for k in k_values:
            for resolution in leiden_resolutions:
                job_i += 1
                t0 = time.perf_counter()
                ref_labels, man_labels = _leiden_pair_labels(
                    ref,
                    man,
                    k=k,
                    metric=metric,
                    resolution=resolution,
                    seed=seed,
                    cache_dir=cache_dir,
                    dataset_id=dataset_id,
                    model=model,
                    intervention_id=intervention_id,
                    leiden_cache=leiden_cache,
                )
                ari = float(adjusted_rand_score(ref_labels, man_labels))
                n_ref_clusters = float(len(np.unique(ref_labels)))
                n_manip_clusters = float(len(np.unique(man_labels)))
                logger.info(
                    "clustering_metrics: Leiden %d/%d done in %.1fs (ARI=%.4f)",
                    job_i,
                    n_jobs,
                    time.perf_counter() - t0,
                    ari,
                )
                rows.append(
                    _row(
                        dataset_id=dataset_id,
                        model=model,
                        intervention_id=intervention_id,
                        intervention_name=intervention_name,
                        distance_metric=metric,
                        k=k,
                        resolution=resolution,
                        metric_name="leiden_ari",
                        summary=scalar_summary(ari),
                        n_cells=n_cells,
                        seed=seed,
                        n_ref_clusters=n_ref_clusters,
                        n_manip_clusters=n_manip_clusters,
                    )
                )
                if n_perms > 0:
                    null_rows.append(
                        make_structure_null_row(
                            dataset_id=dataset_id,
                            model=model,
                            intervention_id=intervention_id,
                            intervention_name=intervention_name,
                            metric_name="leiden_ari",
                            space="embedding",
                            null_values=_leiden_ari_null_values(
                                ref_labels,
                                man_labels,
                                n_permutations=n_perms,
                                seed=seed,
                            ),
                            seed=seed,
                            n_permutations=n_perms,
                            n_cells_null=int(n_cells),
                            distance_metric=metric,
                            k=int(k),
                            resolution=float(resolution),
                        )
                    )

    metrics_df = pd.DataFrame(rows)
    if n_perms <= 0:
        return metrics_df, empty_structure_nulls_frame()
    return metrics_df, pd.DataFrame(null_rows)
