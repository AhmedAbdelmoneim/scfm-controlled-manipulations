"""Shared evaluation fixtures for unit tests (kept tracked; not under scripts/experiments)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp
import yaml

from scfm_controlled_manipulations.common.io import embedding_path, intervention_id
from scfm_controlled_manipulations.interventions.sweep import expand_intervention_specs


def _make_sparse_counts(rng: np.random.Generator, n_cells: int, n_genes: int) -> sp.csr_matrix:
    density = 0.08
    nnz = int(n_cells * n_genes * density)
    rows = rng.integers(0, n_cells, size=nnz)
    cols = rng.integers(0, n_genes, size=nnz)
    data = rng.poisson(2, size=nnz).astype(np.float64)
    mat = sp.csr_matrix((data, (rows, cols)), shape=(n_cells, n_genes))
    mat.eliminate_zeros()
    return mat


def _make_embedding(rng: np.random.Generator, n_cells: int, dim: int) -> np.ndarray:
    return rng.standard_normal((n_cells, dim)).astype(np.float32)


def setup_fixture(
    root: Path,
    *,
    n_cells: int,
    n_genes: int,
    emb_dim: int,
    n_cell_types: int,
    n_batches: int,
    config_path: Path,
    models: list[str] | None = None,
    max_interventions: int | None = None,
) -> dict:
    """Build a tiny manipulate/embed tree for evaluate-scib / evaluate-trajectory tests."""
    rng = np.random.default_rng(42)
    cell_types = np.array([f"type_{i % n_cell_types}" for i in range(n_cells)])
    batches = np.array([f"batch_{i % n_batches}" for i in range(n_cells)])
    obs = {
        "cell_type": cell_types,
        "batch": batches,
    }
    var = {"gene_name": [f"gene_{j}" for j in range(n_genes)]}

    manip_dir = root / "results" / "manipulations"
    manip_dir.mkdir(parents=True, exist_ok=True)

    ref_counts = _make_sparse_counts(rng, n_cells, n_genes)
    ad_ref = ad.AnnData(X=ref_counts, obs=obs, var=var)
    ad_ref.write_h5ad(manip_dir / "reference.h5ad")

    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    specs = expand_intervention_specs(cfg["interventions"])
    models = list(models or cfg["models"])

    if max_interventions is not None:
        kept: list[dict] = []
        count = 0
        ref_id = cfg.get("reference_intervention_id", "reference")
        for spec in specs:
            iid = intervention_id(str(spec["name"]), dict(spec.get("kwargs") or {}))
            if iid == ref_id:
                continue
            if count < max_interventions:
                kept.append(spec)
                count += 1
        specs = kept

    embeddings_root = root / "embeddings"
    ref_emb_by_model: dict[str, np.ndarray] = {}
    for model in models:
        ref_emb_by_model[model] = _make_embedding(rng, n_cells, emb_dim)
        emb_path = embedding_path(embeddings_root, model, "reference")
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        ad.AnnData(X=ref_emb_by_model[model], obs=obs).write_h5ad(emb_path)

    for spec in specs:
        name = str(spec["name"])
        kwargs = dict(spec.get("kwargs") or {})
        iid = intervention_id(name, kwargs)
        if iid == cfg.get("reference_intervention_id", "reference"):
            continue
        noise = _make_sparse_counts(rng, n_cells, n_genes)
        ad_man = ad.AnnData(X=ref_counts + 0.15 * noise, obs=obs, var=var)
        ad_man.write_h5ad(manip_dir / f"{iid}.h5ad")

        for model in models:
            man_emb = ref_emb_by_model[model] + 0.05 * _make_embedding(rng, n_cells, emb_dim)
            ad.AnnData(X=man_emb, obs=obs).write_h5ad(
                embedding_path(embeddings_root, model, iid)
            )

    eval_cfg = dict(cfg.get("evaluation") or {})
    run_cfg = {
        "input_h5ad": str(root / "input.h5ad"),
        "embeddings_root": str(root / "embeddings"),
        "results_dir": str(root / "results"),
        "seed": int(cfg.get("seed", 42)),
        "interventions": [
            {"name": s["name"], "kwargs": s.get("kwargs") or {}} for s in specs
        ],
        "reference_intervention_id": cfg.get("reference_intervention_id", "reference"),
        "models": models,
        "evaluation": eval_cfg,
    }
    Path(root / "input.h5ad").touch()
    return run_cfg
