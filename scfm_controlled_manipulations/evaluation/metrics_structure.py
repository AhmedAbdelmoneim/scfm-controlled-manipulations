"""ViScore structure preservation, Székely distance correlation, and intrinsic dimension."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import skdim
import viscore

from scfm_controlled_manipulations.evaluation.metrics_common import (
    NAN_SUMMARY,
    empty_structure_nulls_frame,
    make_metric_row,
    make_structure_null_row,
    scalar_summary,
)
from scfm_controlled_manipulations.evaluation.metrics_stats_shift import (
    _sample_pairwise_cell_indices,
)

logger = logging.getLogger(__name__)

_SPACE = "embedding"
_MIN_TWONN_CELLS = 20


def distcorr_from_distances(d_ref: np.ndarray, d_man: np.ndarray) -> float:
    """Székely distance correlation from two square distance matrices."""

    def _center(d: np.ndarray) -> np.ndarray:
        return d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + d.mean()

    a, b = _center(d_ref), _center(d_man)
    n = a.shape[0]
    norm_a = np.sqrt((a * a).sum()) / n
    norm_b = np.sqrt((b * b).sum()) / n
    den = norm_a * norm_b
    return float((a * b).sum() / (n * n) / den) if den > 0.0 else 0.0


def _rnx_curve_json(rnx: np.ndarray, *, n_cells: int) -> str:
    n_emb = int(n_cells)
    k = np.arange(1, len(rnx) + 1, dtype=int)
    u = np.arange(1, n_emb - 1, dtype=np.float64) / n_emb
    return json.dumps({"k": k.tolist(), "u": u.tolist(), "rnx": np.asarray(rnx).tolist()})


def _estimate_twonn(mat: np.ndarray) -> float:
    if mat.shape[0] < _MIN_TWONN_CELLS:
        return float("nan")
    try:
        est = skdim.id.TwoNN()
        est.fit(mat.astype(np.float64, copy=False))
        return float(est.dimension_)
    except Exception as err:
        logger.warning("TwoNN failed (n=%d, d=%d): %s", mat.shape[0], mat.shape[1], err)
        return float("nan")


def _estimate_participation_ratio(mat: np.ndarray) -> float:
    if mat.shape[0] < 2:
        return float("nan")
    try:
        est = skdim.id.lPCA(ver="participation_ratio", verbose=False)
        est.fit(mat.astype(np.float64, copy=False))
        return float(est.dimension_)
    except Exception as err:
        logger.warning(
            "Participation ratio failed (n=%d, d=%d): %s", mat.shape[0], mat.shape[1], err
        )
        return float("nan")


def _append_intrinsic_dim_rows(
    rows: list[dict[str, Any]],
    *,
    ref: np.ndarray,
    man: np.ndarray,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    n_cells: int,
) -> None:
    for side, mat in (("ref", ref), ("man", man)):
        twonn = _estimate_twonn(mat)
        pr = _estimate_participation_ratio(mat)
        for metric_name, value in (
            ("intrinsic_dim_twonn", twonn),
            ("intrinsic_dim_participation_ratio", pr),
        ):
            rows.append(
                make_metric_row(
                    dataset_id=dataset_id,
                    model=model,
                    intervention_id=intervention_id,
                    intervention_name=intervention_name,
                    metric_category="intrinsic_dimension",
                    metric_name=metric_name,
                    space=_SPACE,
                    summary=scalar_summary(value),
                    n_cells=n_cells,
                    seed=seed,
                    extra={"side": side},
                )
            )


def _structure_subsample_indices(
    n_cells: int,
    *,
    subsample_n: int | None,
    seed: int,
) -> np.ndarray:
    if subsample_n is None or int(subsample_n) >= int(n_cells):
        return np.arange(n_cells, dtype=np.int64)
    return _sample_pairwise_cell_indices(n_cells, int(subsample_n), seed=seed)


def _append_viscore_distcorr_observed(
    rows: list[dict[str, Any]],
    *,
    ref_sub: np.ndarray,
    man_sub: np.ndarray,
    d_ref: np.ndarray,
    d_man: np.ndarray,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    n_cells: int,
) -> None:
    """Append observed VisScore SP + distcorr (+ rnx_curve) from shared subsample geometry."""
    score = viscore.score(ref_sub, man_sub)
    sl = float(score["Sl"])
    sg = float(score["Sg"])
    rnx = np.asarray(score["RNX"], dtype=np.float64)
    distcorr = distcorr_from_distances(d_ref, d_man)
    n_sub = int(ref_sub.shape[0])

    for metric_name, value in (
        ("viscore_local_sp", sl),
        ("viscore_global_sp", sg),
        ("distcorr", distcorr),
    ):
        rows.append(
            make_metric_row(
                dataset_id=dataset_id,
                model=model,
                intervention_id=intervention_id,
                intervention_name=intervention_name,
                metric_category="structure_metrics",
                metric_name=metric_name,
                space=_SPACE,
                summary=scalar_summary(value),
                n_cells=n_cells,
                seed=seed,
            )
        )
    rows.append(
        make_metric_row(
            dataset_id=dataset_id,
            model=model,
            intervention_id=intervention_id,
            intervention_name=intervention_name,
            metric_category="structure_metrics",
            metric_name="rnx_curve",
            space=_SPACE,
            summary=NAN_SUMMARY,
            n_cells=n_cells,
            seed=seed,
            extra={"rnx_curve_json": _rnx_curve_json(rnx, n_cells=n_sub)},
        )
    )


def _structure_null_draws(
    *,
    ref_sub: np.ndarray,
    man_sub: np.ndarray,
    d_ref: np.ndarray,
    d_man: np.ndarray,
    n_permutations: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Cell-identity permutation nulls for distcorr + VisScore SP under shared geometry."""
    n = int(ref_sub.shape[0])
    rng = np.random.default_rng(seed)
    null_distcorr = np.empty(n_permutations, dtype=np.float32)
    null_sl = np.empty(n_permutations, dtype=np.float32)
    null_sg = np.empty(n_permutations, dtype=np.float32)
    for i in range(n_permutations):
        pi = rng.permutation(n)
        d_man_p = d_man[np.ix_(pi, pi)]
        null_distcorr[i] = distcorr_from_distances(d_ref, d_man_p)
        score = viscore.score(ref_sub, man_sub[pi])
        null_sl[i] = float(score["Sl"])
        null_sg[i] = float(score["Sg"])
    return {
        "distcorr": null_distcorr,
        "viscore_local_sp": null_sl,
        "viscore_global_sp": null_sg,
    }


def compute_structure_metrics(
    *,
    bundle: Any,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    distance_correlation_subsample_n: int | None = None,
    structure_n_permutations: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ViScore SP/RNX, Székely distcorr, and skdim TwoNN / participation ratio on embeddings.

    Returns ``(metrics_df, nulls_df)``. Nulls are wide rows with full permutation draws;
    empty when ``structure_n_permutations <= 0``.
    """
    rows: list[dict[str, Any]] = []
    n_cells = int(bundle.emb_ref.shape[0])
    ref = np.asarray(bundle.emb_ref, dtype=np.float64)
    man = np.asarray(bundle.emb_man, dtype=np.float64)

    logger.info(
        "structure_metrics: intervention=%s n_cells=%d subsample_n=%s n_permutations=%d",
        intervention_id,
        n_cells,
        distance_correlation_subsample_n,
        structure_n_permutations,
    )

    indices = _structure_subsample_indices(
        n_cells, subsample_n=distance_correlation_subsample_n, seed=seed
    )
    ref_sub = ref[indices]
    man_sub = man[indices]
    n_sub = int(ref_sub.shape[0])
    d_ref = squareform(pdist(ref_sub))
    d_man = squareform(pdist(man_sub))

    _append_viscore_distcorr_observed(
        rows,
        ref_sub=ref_sub,
        man_sub=man_sub,
        d_ref=d_ref,
        d_man=d_man,
        dataset_id=dataset_id,
        model=model,
        intervention_id=intervention_id,
        intervention_name=intervention_name,
        seed=seed,
        n_cells=n_cells,
    )
    _append_intrinsic_dim_rows(
        rows,
        ref=ref,
        man=man,
        dataset_id=dataset_id,
        model=model,
        intervention_id=intervention_id,
        intervention_name=intervention_name,
        seed=seed,
        n_cells=n_cells,
    )

    metrics_df = pd.DataFrame(rows)
    if structure_n_permutations <= 0:
        return metrics_df, empty_structure_nulls_frame()

    draws = _structure_null_draws(
        ref_sub=ref_sub,
        man_sub=man_sub,
        d_ref=d_ref,
        d_man=d_man,
        n_permutations=int(structure_n_permutations),
        seed=seed,
    )
    null_rows = [
        make_structure_null_row(
            dataset_id=dataset_id,
            model=model,
            intervention_id=intervention_id,
            intervention_name=intervention_name,
            metric_name=metric_name,
            space=_SPACE,
            null_values=values,
            seed=seed,
            n_permutations=int(structure_n_permutations),
            n_cells_null=n_sub,
        )
        for metric_name, values in draws.items()
    ]
    logger.info(
        "structure_metrics: wrote %d null rows (%d perms, n_cells_null=%d)",
        len(null_rows),
        structure_n_permutations,
        n_sub,
    )
    return metrics_df, pd.DataFrame(null_rows)
