"""ViScore structure preservation and Székely distance correlation."""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
import viscore

from scfm_controlled_manipulations.evaluation.metrics_common import (
    NAN_SUMMARY,
    empty_structure_nulls_frame,
    make_metric_row,
    make_structure_null_row,
    scalar_summary,
)

logger = logging.getLogger(__name__)


def _double_center(d: np.ndarray) -> np.ndarray:
    """Double-center a square distance matrix (Székely / DistCorr)."""
    return d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + d.mean()


def _distcorr_components(
    d_ref: np.ndarray,
    d_man: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Double-centered matrices and the shared denominator ``sqrt(SA * SB)``.

    The ``1/n**2`` factors in dCov^2 and dVar cancel, so they are omitted here:
    ``dCor**2 = SAB / sqrt(SA * SB)``.
    """
    a = _double_center(d_ref)
    b = _double_center(d_man)
    sa = float((a * a).sum())
    sb = float((b * b).sum())
    return a, b, float(np.sqrt(sa * sb))


def distcorr_from_distances(d_ref: np.ndarray, d_man: np.ndarray) -> float:
    """Székely distance correlation from two distance matrices."""
    a, b, den = _distcorr_components(d_ref, d_man)
    if den <= 0.0:
        return 0.0
    return float(np.sqrt(max(float((a * b).sum()) / den, 0.0)))


def _distcorr_from_centered(a: np.ndarray, b_perm: np.ndarray, *, den: float) -> float:
    """DistCorr from pre-centered matrices (``den`` = ``sqrt(SA * SB)``)."""
    if den <= 0.0:
        return 0.0
    return float(np.sqrt(max(float((a * b_perm).sum()) / den, 0.0)))


def _rnx_curve_json(rnx: np.ndarray, *, n_cells: int) -> str:
    n_emb = int(n_cells)
    k = np.arange(1, len(rnx) + 1, dtype=int)
    u = np.arange(1, n_emb - 1, dtype=np.float64) / n_emb
    return json.dumps({"k": k.tolist(), "u": u.tolist(), "rnx": np.asarray(rnx).tolist()})


def _append_structure_observed(
    rows: list[dict[str, Any]],
    *,
    ref: np.ndarray,
    man: np.ndarray,
    d_ref: np.ndarray,
    d_man: np.ndarray,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    n_cells: int,
) -> None:
    """Append observed ViScore SP, distcorr, and RNX curve."""
    score = viscore.score(ref, man)
    sl = float(score["Sl"])
    sg = float(score["Sg"])
    rnx = np.asarray(score["RNX"], dtype=np.float64)
    distcorr = distcorr_from_distances(d_ref, d_man)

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
            summary=NAN_SUMMARY,
            n_cells=n_cells,
            seed=seed,
            extra={"rnx_curve_json": _rnx_curve_json(rnx, n_cells=n_cells)},
        )
    )


def _distcorr_null_draws(
    *,
    a: np.ndarray,
    b: np.ndarray,
    den: float,
    n_permutations: int,
    seed: int,
) -> np.ndarray:
    """Cell-identity permutation nulls for DistCorr only.

    Uses pre-centered matrices so each draw is an inner product against
    ``b[pi][:, pi]`` (equivalent to re-centering the permuted distance matrix).
    """
    n = int(a.shape[0])
    rng = np.random.default_rng(seed)
    null_distcorr = np.empty(n_permutations, dtype=np.float32)
    for i in range(n_permutations):
        pi = rng.permutation(n)
        null_distcorr[i] = _distcorr_from_centered(a, b[np.ix_(pi, pi)], den=den)
    return null_distcorr


def compute_structure_metrics(
    *,
    bundle: Any,
    dataset_id: str,
    model: str,
    intervention_id: str,
    intervention_name: str,
    seed: int,
    structure_n_permutations: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ViScore local/global SP (+ RNX curve) and Székely distcorr on all cells.

    Returns ``(metrics_df, nulls_df)``. Permutation nulls are written for DistCorr
    only
    """
    rows: list[dict[str, Any]] = []
    ref = np.asarray(bundle.emb_ref, dtype=np.float64)
    man = np.asarray(bundle.emb_man, dtype=np.float64)
    if ref.shape[0] != man.shape[0]:
        raise ValueError(
            f"Cell count mismatch for {intervention_id} ({model}): "
            f"ref={ref.shape[0]} man={man.shape[0]}; metrics assume a 1:1 row mapping"
        )
    n_cells = int(ref.shape[0])

    logger.info(
        "structure_metrics: intervention=%s n_cells=%d n_permutations=%d",
        intervention_id,
        n_cells,
        structure_n_permutations,
    )

    d_ref = squareform(pdist(ref))
    d_man = squareform(pdist(man))

    _append_structure_observed(
        rows,
        ref=ref,
        man=man,
        d_ref=d_ref,
        d_man=d_man,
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

    a, b, den = _distcorr_components(d_ref, d_man)
    null_distcorr = _distcorr_null_draws(
        a=a,
        b=b,
        den=den,
        n_permutations=int(structure_n_permutations),
        seed=seed,
    )
    null_rows = [
        make_structure_null_row(
            dataset_id=dataset_id,
            model=model,
            intervention_id=intervention_id,
            intervention_name=intervention_name,
            metric_name="distcorr",
            null_values=null_distcorr,
            seed=seed,
            n_permutations=int(structure_n_permutations),
            n_cells_null=n_cells,
        )
    ]
    logger.info(
        "structure_metrics: wrote %d null rows (%d perms, n_cells_null=%d; DistCorr only)",
        len(null_rows),
        structure_n_permutations,
        n_cells,
    )
    return metrics_df, pd.DataFrame(null_rows)
