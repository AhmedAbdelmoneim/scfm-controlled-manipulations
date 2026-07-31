"""CLI entry for reference-fit UMAP coordinates across manipulations."""

from __future__ import annotations

from scfm_controlled_manipulations.common.compute_env import apply_thread_limits

apply_thread_limits(threads_per_process=1)

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
import logging
import multiprocessing as mp
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
import umap

from scfm_controlled_manipulations.common.io import (
    embedding_path,
    intervention_id,
    list_manipulation_ids,
    manipulations_dir,
    umap_coords_parquet_path,
    umap_dir,
)
from scfm_controlled_manipulations.evaluation.context import (
    DatasetEvaluateContext,
    ModelEvaluateContext,
    load_dataset_context,
    load_intervention_bundle,
    load_model_context,
)
from scfm_controlled_manipulations.evaluation.run import (
    _dataset_id,
    merge_evaluation_config,
)
from scfm_controlled_manipulations.interventions.sweep import (
    expand_intervention_specs,
    reference_intervention_id,
)

logger = logging.getLogger(__name__)

_HASH_SUFFIX = re.compile(r"_[0-9a-f]{12}$")

UMAP_COLUMNS = [
    "dataset_id",
    "model",
    "intervention_id",
    "intervention_name",
    "cell_id",
    "umap1",
    "umap2",
    "coord_source",
    "n_cells",
    "seed",
    "umap_n_neighbors",
    "umap_min_dist",
    "umap_metric",
    "umap_pca_dims",
    "procrustes_aligned",
]


@dataclass(frozen=True)
class UmapFit:
    """Reference-fit PCA + UMAP shared across manipulations for one model."""

    pca: PCA | None
    reducer: umap.UMAP
    coords: np.ndarray
    pca_dims: int
    n_neighbors: int


def intervention_name_map(cfg: dict[str, Any]) -> dict[str, str]:
    """Map ``intervention_id`` -> intervention ``name`` from expanded config specs."""
    mapping: dict[str, str] = {}
    for spec in expand_intervention_specs(cfg.get("interventions") or []):
        name = str(spec["name"])
        kwargs = dict(spec.get("kwargs") or {})
        mapping[intervention_id(name, kwargs)] = name
    return mapping


def infer_intervention_name(intervention_id_str: str, name_map: dict[str, str]) -> str:
    """Resolve intervention name from config map, else strip trailing 12-hex hash."""
    if intervention_id_str in name_map:
        return name_map[intervention_id_str]
    stripped = _HASH_SUFFIX.sub("", intervention_id_str)
    return stripped if stripped else intervention_id_str


def procrustes_align(emb_man: np.ndarray, emb_ref: np.ndarray) -> np.ndarray:
    """Rotate/reflect ``emb_man`` onto ``emb_ref`` via centered orthogonal Procrustes.

    ``scipy.linalg.orthogonal_procrustes`` has no translation term, so both clouds
    are centered before solving for ``R``. The result is returned in the reference
    frame (centered man rotated, then shifted by the reference centroid).
    """
    if emb_man.shape != emb_ref.shape:
        raise ValueError(
            f"Procrustes requires matching shapes; got man={emb_man.shape} ref={emb_ref.shape}"
        )
    if emb_man.shape[0] < 2:
        return np.asarray(emb_man, dtype=np.float64)
    man = np.asarray(emb_man, dtype=np.float64)
    ref = np.asarray(emb_ref, dtype=np.float64)
    man_mean = man.mean(axis=0)
    ref_mean = ref.mean(axis=0)
    rotation, _ = orthogonal_procrustes(man - man_mean, ref - ref_mean)
    return (man - man_mean) @ rotation + ref_mean


def fit_reference_umap(
    emb_ref: np.ndarray,
    *,
    seed: int,
    n_neighbors: int,
    min_dist: float,
    metric: str,
    n_components: int,
    pca_preprocess_dims: int,
) -> UmapFit:
    """Fit shared PCA (if needed) and UMAP on the reference embedding."""
    mat = np.asarray(emb_ref, dtype=np.float64)
    n_cells, n_features = mat.shape
    if n_cells < 5 or n_features < 1:
        raise ValueError(
            f"Reference embedding too small for UMAP: n_cells={n_cells} n_features={n_features}"
        )

    pca: PCA | None = None
    pca_dims = 0
    if n_features > pca_preprocess_dims:
        pca_dims = min(pca_preprocess_dims, n_cells - 1, n_features)
        if pca_dims >= 1:
            pca = PCA(n_components=pca_dims, random_state=seed)
            mat = pca.fit_transform(mat)
        else:
            pca_dims = 0

    nn = max(2, min(n_neighbors, n_cells - 1))
    reducer = umap.UMAP(
        n_neighbors=nn,
        min_dist=min_dist,
        n_components=n_components,
        metric=metric,
        random_state=seed,
        verbose=False,
    )
    coords = np.asarray(reducer.fit_transform(mat), dtype=np.float64)
    return UmapFit(
        pca=pca,
        reducer=reducer,
        coords=coords,
        pca_dims=pca_dims,
        n_neighbors=nn,
    )


def transform_with_fit(emb: np.ndarray, fit: UmapFit) -> np.ndarray:
    """Project ``emb`` through the shared PCA + UMAP fit."""
    mat = np.asarray(emb, dtype=np.float64)
    if fit.pca is not None:
        mat = fit.pca.transform(mat)
    return np.asarray(fit.reducer.transform(mat), dtype=np.float64)


def _coords_frame(
    *,
    coords: np.ndarray,
    cell_ids: pd.Index | list[str],
    dataset_id: str,
    model: str,
    intervention_id_str: str,
    intervention_name: str,
    coord_source: str,
    seed: int,
    n_neighbors: int,
    min_dist: float,
    metric: str,
    pca_dims: int,
    procrustes_aligned: bool,
) -> pd.DataFrame:
    n = len(coords)
    if n != len(cell_ids):
        raise ValueError(f"coords ({n}) and cell_ids ({len(cell_ids)}) length mismatch")
    n_components = coords.shape[1]
    umap1 = coords[:, 0]
    umap2 = coords[:, 1] if n_components > 1 else np.zeros(n, dtype=np.float64)
    return pd.DataFrame(
        {
            "dataset_id": dataset_id,
            "model": model,
            "intervention_id": intervention_id_str,
            "intervention_name": intervention_name,
            "cell_id": list(cell_ids),
            "umap1": umap1.astype(np.float64),
            "umap2": umap2.astype(np.float64),
            "coord_source": coord_source,
            "n_cells": n,
            "seed": seed,
            "umap_n_neighbors": n_neighbors,
            "umap_min_dist": min_dist,
            "umap_metric": metric,
            "umap_pca_dims": pca_dims,
            "procrustes_aligned": procrustes_aligned,
        }
    )


def compute_model_umap_frames(
    *,
    dataset_ctx: DatasetEvaluateContext,
    model_ctx: ModelEvaluateContext,
    embeddings_root: Path,
    model: str,
    ref_id: str,
    dataset_id: str,
    seed: int,
    manipulation_ids: list[str],
    name_map: dict[str, str],
    n_neighbors: int,
    min_dist: float,
    metric: str,
    n_components: int,
    pca_preprocess_dims: int,
    procrustes_align_enabled: bool,
) -> pd.DataFrame:
    """Fit reference UMAP and transform every manipulation; return long-form rows."""
    fit = fit_reference_umap(
        model_ctx.emb_ref,
        seed=seed,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        n_components=n_components,
        pca_preprocess_dims=pca_preprocess_dims,
    )
    cell_ids = model_ctx.effective_reference_obs(dataset_ctx)
    frames = [
        _coords_frame(
            coords=fit.coords,
            cell_ids=cell_ids,
            dataset_id=dataset_id,
            model=model,
            intervention_id_str=ref_id,
            intervention_name=ref_id,
            coord_source="reference_fit",
            seed=seed,
            n_neighbors=fit.n_neighbors,
            min_dist=min_dist,
            metric=metric,
            pca_dims=fit.pca_dims,
            procrustes_aligned=False,
        )
    ]

    for iid in manipulation_ids:
        emb_path = embedding_path(embeddings_root, model, iid)
        if not emb_path.is_file():
            logger.warning(
                "Model %s: missing embedding for %s at %s; skipping",
                model,
                iid,
                emb_path,
            )
            continue
        try:
            bundle = load_intervention_bundle(
                dataset_ctx=dataset_ctx,
                model_ctx=model_ctx,
                embeddings_root=embeddings_root,
                model=model,
                intervention_id=iid,
            )
        except Exception:
            logger.exception(
                "Model %s: failed to load intervention %s; skipping",
                model,
                iid,
            )
            continue

        emb_man = bundle.emb_man
        used_procrustes = False
        if procrustes_align_enabled:
            emb_man = procrustes_align(emb_man, bundle.emb_ref)
            used_procrustes = True

        try:
            coords = transform_with_fit(emb_man, fit)
        except Exception:
            logger.exception(
                "Model %s: UMAP.transform failed for %s; skipping",
                model,
                iid,
            )
            continue

        frames.append(
            _coords_frame(
                coords=coords,
                cell_ids=bundle.obs.index,
                dataset_id=dataset_id,
                model=model,
                intervention_id_str=iid,
                intervention_name=infer_intervention_name(iid, name_map),
                coord_source="reference_transform",
                seed=seed,
                n_neighbors=fit.n_neighbors,
                min_dist=min_dist,
                metric=metric,
                pca_dims=fit.pca_dims,
                procrustes_aligned=used_procrustes,
            )
        )

    if not frames:
        return pd.DataFrame(columns=UMAP_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def _run_umap_one_model(payload: dict[str, Any]) -> tuple[str, Path | None, str]:
    """Worker entry: compute and write one model's UMAP Parquet. Returns status message."""
    apply_thread_limits(threads_per_process=1)
    model = str(payload["model"])
    results_dir = Path(payload["results_dir"])
    embeddings_root = Path(payload["embeddings_root"])
    manip_dir = Path(payload["manipulations_dir"])
    ref_id = str(payload["ref_id"])
    dataset_id = str(payload["dataset_id"])
    seed = int(payload["seed"])
    min_cell_coverage = float(payload["min_cell_coverage"])
    max_missing_cells = int(payload["max_missing_cells"])

    ref_path = embedding_path(embeddings_root, model, ref_id)
    if not ref_path.is_file():
        return model, None, f"missing reference embedding at {ref_path}"

    dataset_ctx = load_dataset_context(results_dir, manip_dir)
    try:
        model_ctx = load_model_context(
            embeddings_root,
            model,
            ref_id,
            dataset_ctx.obs.index,
            min_cell_coverage=min_cell_coverage,
            max_missing_cells=max_missing_cells,
        )
    except Exception as exc:
        return model, None, f"failed to load reference context: {exc}"

    df = compute_model_umap_frames(
        dataset_ctx=dataset_ctx,
        model_ctx=model_ctx,
        embeddings_root=embeddings_root,
        model=model,
        ref_id=ref_id,
        dataset_id=dataset_id,
        seed=seed,
        manipulation_ids=list(payload["manipulation_ids"]),
        name_map=dict(payload["name_map"]),
        n_neighbors=int(payload["n_neighbors"]),
        min_dist=float(payload["min_dist"]),
        metric=str(payload["metric"]),
        n_components=int(payload["n_components"]),
        pca_preprocess_dims=int(payload["pca_preprocess_dims"]),
        procrustes_align_enabled=bool(payload["procrustes_align"]),
    )
    if df.empty:
        return model, None, "no UMAP rows produced"

    out_path = umap_coords_parquet_path(results_dir, model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return model, out_path, f"wrote {len(df)} rows"


def run_umap(cfg: dict[str, Any]) -> None:
    """Fit reference UMAP per model and transform every on-disk manipulation."""
    ev = merge_evaluation_config(cfg)
    run_started = time.perf_counter()

    results_dir = Path(cfg["results_dir"])
    manip_dir = manipulations_dir(results_dir, cfg.get("manipulations_dir"))
    embeddings_root = Path(cfg["embeddings_root"])
    ref_id = reference_intervention_id(cfg)
    seed = int(cfg.get("seed", 42))
    dataset_id = _dataset_id(cfg, ev)
    models = list(cfg["models"])
    name_map = intervention_name_map(cfg)
    manipulation_ids = list_manipulation_ids(results_dir, manip_dir)

    n_neighbors = int(ev["umap_n_neighbors"])
    min_dist = float(ev["umap_min_dist"])
    metric = str(ev["umap_metric"])
    n_components = int(ev["umap_n_components"])
    pca_preprocess_dims = int(ev["umap_pca_preprocess_dims"])
    procrustes_align_enabled = bool(ev["umap_procrustes_align"])
    umap_workers = max(1, int(ev["umap_workers"]))
    min_cell_coverage = float(ev["reference_min_cell_coverage"])
    max_missing_cells = int(ev["max_missing_reference_cells"])

    umap_dir(results_dir).mkdir(parents=True, exist_ok=True)

    logger.info(
        "Umap: dataset_id=%s results_dir=%s manipulations_dir=%s embeddings_root=%s "
        "ref_id=%s n_manipulations=%d models=%d workers=%d procrustes=%s",
        dataset_id,
        results_dir,
        manip_dir,
        embeddings_root,
        ref_id,
        len(manipulation_ids),
        len(models),
        umap_workers,
        procrustes_align_enabled,
    )

    if not (manip_dir / "reference.h5ad").is_file():
        logger.warning(
            "Missing reference.h5ad at %s; cannot run umap for dataset %s",
            manip_dir / "reference.h5ad",
            dataset_id,
        )
        return

    payloads = [
        {
            "model": model,
            "results_dir": str(results_dir),
            "embeddings_root": str(embeddings_root),
            "manipulations_dir": str(manip_dir),
            "ref_id": ref_id,
            "dataset_id": dataset_id,
            "seed": seed,
            "manipulation_ids": manipulation_ids,
            "name_map": name_map,
            "n_neighbors": n_neighbors,
            "min_dist": min_dist,
            "metric": metric,
            "n_components": n_components,
            "pca_preprocess_dims": pca_preprocess_dims,
            "procrustes_align": procrustes_align_enabled,
            "min_cell_coverage": min_cell_coverage,
            "max_missing_cells": max_missing_cells,
        }
        for model in models
    ]

    models_written = 0
    pool_workers = min(umap_workers, len(payloads)) if payloads else 1

    if pool_workers <= 1:
        for index, payload in enumerate(payloads, start=1):
            model = str(payload["model"])
            logger.info("Model %d/%d %s: fitting UMAP", index, len(payloads), model)
            t0 = time.perf_counter()
            try:
                model_name, out_path, message = _run_umap_one_model(payload)
            except Exception:
                logger.exception(
                    "Model %s failed for dataset %s; skipping",
                    model,
                    dataset_id,
                )
                continue
            if out_path is None:
                logger.warning("Model %s: %s", model_name, message)
                continue
            models_written += 1
            logger.info(
                "Model %s finished: %s -> %s (%.1fs)",
                model_name,
                message,
                out_path,
                time.perf_counter() - t0,
            )
    else:
        logger.info(
            "Running %d models with %d process workers (mp=spawn)",
            len(payloads),
            pool_workers,
        )
        with ProcessPoolExecutor(
            max_workers=pool_workers,
            mp_context=mp.get_context("spawn"),
        ) as pool:
            futures = {pool.submit(_run_umap_one_model, payload): payload for payload in payloads}
            for future in as_completed(futures):
                payload = futures[future]
                model = str(payload["model"])
                try:
                    model_name, out_path, message = future.result()
                except Exception:
                    logger.exception(
                        "Model %s failed for dataset %s; skipping",
                        model,
                        dataset_id,
                    )
                    continue
                if out_path is None:
                    logger.warning("Model %s: %s", model_name, message)
                    continue
                models_written += 1
                logger.info("Model %s finished: %s -> %s", model_name, message, out_path)

    logger.info(
        "Finished umap for dataset_id=%s (%d/%d models in %.1f min)",
        dataset_id,
        models_written,
        len(models),
        (time.perf_counter() - run_started) / 60.0,
    )
