"""CLI entry for reference-only scIB Benchmarker metrics."""

from __future__ import annotations

from scfm_controlled_manipulations.common.compute_env import apply_thread_limits

apply_thread_limits(threads_per_process=1)

import logging
from pathlib import Path
import time
from typing import Any

import pandas as pd

from scfm_controlled_manipulations.common.io import (
    embedding_path,
    evaluation_dir,
    evaluation_scib_metrics_csv_path,
    manipulations_dir,
)
from scfm_controlled_manipulations.evaluation.data import (
    _as_dense_embedding,
    read_h5ad_for_eval,
)
from scfm_controlled_manipulations.evaluation.metrics_scib_cell_batch import (
    compute_cell_batch_reference_rows,
    log_cell_batch_obs_columns,
)
from scfm_controlled_manipulations.evaluation.run import (
    _dataset_id,
    _optional_obs_column,
    merge_evaluation_config,
)
from scfm_controlled_manipulations.interventions.sweep import reference_intervention_id

logger = logging.getLogger(__name__)


def run_evaluate_scib(cfg: dict[str, Any]) -> None:
    ev = merge_evaluation_config(cfg)
    run_started = time.perf_counter()

    results_dir = Path(cfg["results_dir"])
    manip_dir = manipulations_dir(results_dir, cfg.get("manipulations_dir"))
    embeddings_root = Path(cfg["embeddings_root"])
    ref_id = reference_intervention_id(cfg)
    seed = int(cfg.get("seed", 42))
    dataset_id = _dataset_id(cfg, ev)
    models = list(cfg["models"])
    scib_benchmark_n_jobs = max(1, int(ev.get("scib_benchmark_n_jobs", 1)))
    enable_bio = bool(ev.get("scib_enable_bio", True))
    enable_batch = bool(ev.get("scib_enable_batch", True))
    cell_type_col_config = _optional_obs_column(ev.get("cell_type_col"))
    batch_col_config = _optional_obs_column(ev.get("batch_col"))

    evaluation_dir(results_dir).mkdir(parents=True, exist_ok=True)

    logger.info(
        "Evaluate-scib: dataset_id=%s results_dir=%s manipulations_dir=%s embeddings_root=%s "
        "ref_id=%s bio=%s batch=%s",
        dataset_id,
        results_dir,
        manip_dir,
        embeddings_root,
        ref_id,
        enable_bio,
        enable_batch,
    )

    models_written = 0
    for model_index, model in enumerate(models, start=1):
        emb_path = embedding_path(embeddings_root, model, ref_id)
        if not emb_path.is_file():
            logger.warning(
                "Model %d/%d %s: reference embedding missing at %s; skipping",
                model_index,
                len(models),
                model,
                emb_path,
            )
            continue

        logger.info(
            "Model %d/%d %s: running scIB benchmark on reference", model_index, len(models), model
        )
        t0 = time.perf_counter()
        ad_emb_ref = read_h5ad_for_eval(emb_path)
        obs_df = ad_emb_ref.obs.copy()
        obs_cols = obs_df.columns
        cell_type_col = cell_type_col_config
        batch_col = batch_col_config
        if cell_type_col is not None and cell_type_col not in obs_cols:
            logger.warning(
                "cell_type_col %r not found in %s embedding obs; scib bio/batch metrics skipped",
                cell_type_col,
                model,
            )
            cell_type_col = None
        if batch_col is not None and batch_col not in obs_cols:
            logger.warning(
                "batch_col %r not found in %s embedding obs",
                batch_col,
                model,
            )
            batch_col = None
        logger.info(
            "Model %s reference embedding loaded: n_cells=%d columns=%d",
            model,
            ad_emb_ref.n_obs,
            len(obs_cols),
        )
        log_cell_batch_obs_columns(
            obs_df,
            cell_type_col=cell_type_col,
            batch_col=batch_col,
        )
        emb_ref = _as_dense_embedding(ad_emb_ref.X)
        rows = compute_cell_batch_reference_rows(
            mat=emb_ref,
            obs_df=obs_df,
            space_label="embedding_reference",
            dataset_id=dataset_id,
            model=model,
            intervention_id=ref_id,
            intervention_name=ref_id,
            seed=seed,
            cell_type_col=cell_type_col,
            batch_col=batch_col,
            n_cells=ad_emb_ref.n_obs,
            n_jobs=scib_benchmark_n_jobs,
            enable_bio=enable_bio,
            enable_batch=enable_batch,
        )
        if not rows:
            logger.warning("Model %s: no scIB rows produced; skipping CSV write", model)
            continue

        out_df = pd.DataFrame(rows)
        out_path = evaluation_scib_metrics_csv_path(results_dir, model)
        out_df.to_csv(out_path, index=False)
        models_written += 1
        logger.info(
            "Model %s finished: wrote %d rows to %s (%.1fs)",
            model,
            len(out_df),
            out_path,
            time.perf_counter() - t0,
        )

    logger.info(
        "Finished evaluate-scib for dataset_id=%s (%d/%d models in %.1f min)",
        dataset_id,
        models_written,
        len(models),
        (time.perf_counter() - run_started) / 60.0,
    )
