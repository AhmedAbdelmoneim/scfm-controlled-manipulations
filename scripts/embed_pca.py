#!/usr/bin/env python3
"""Embed manipulation count matrices with a reference-fit PCA model.

Fits PCA on the reference manipulation (HVG genes from ``manipulations/hvg.txt``
when present, otherwise seurat_v3 HVGs), then transforms every manipulation
h5ad into ``{embeddings_root}/pca/pca_{intervention_id}.h5ad``.

Usage:
  uv run python scripts/embed_pca.py --config demo/demo.yaml
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import yaml
from sklearn.decomposition import PCA

from scfm_controlled_manipulations.common.io import embedding_path, manipulations_dir

logger = logging.getLogger(__name__)
_MODEL = "pca"


def _configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _as_dense(x) -> np.ndarray:
    if sp.issparse(x):
        return np.asarray(x.toarray(), dtype=np.float64)
    return np.asarray(x, dtype=np.float64)


def _normalize_log1p(adata: ad.AnnData) -> ad.AnnData:
    out = adata.copy()
    sc.pp.normalize_total(out, target_sum=1e4)
    sc.pp.log1p(out)
    return out


def _resolve_hvg_genes(
    reference: ad.AnnData,
    manip_dir: Path,
    *,
    gene_name_column: str,
    n_top_genes: int,
) -> list[str]:
    hvg_path = manip_dir / "hvg.txt"
    if hvg_path.is_file():
        genes = [line.strip() for line in hvg_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if genes:
            logger.info("Using %d HVGs from %s", len(genes), hvg_path)
            return genes

    n_top = min(int(n_top_genes), reference.n_vars)
    tmp = reference.copy()
    sc.pp.highly_variable_genes(tmp, flavor="seurat_v3", n_top_genes=n_top, inplace=True)
    hvg = tmp.var[tmp.var["highly_variable"]]
    if "highly_variable_rank" in hvg.columns:
        hvg = hvg.sort_values("highly_variable_rank")
    if gene_name_column in hvg.columns:
        genes = hvg[gene_name_column].astype(str).tolist()
    else:
        genes = hvg.index.astype(str).tolist()
    logger.info("Computed %d seurat_v3 HVGs (no hvg.txt)", len(genes))
    return genes


def _matrix_for_genes(adata: ad.AnnData, genes: list[str], gene_name_column: str) -> np.ndarray:
    """Dense log-normalized expression for ``genes`` (zeros for missing genes)."""
    normed = _normalize_log1p(adata)
    if gene_name_column in normed.var.columns:
        name_to_idx = {str(n): i for i, n in enumerate(normed.var[gene_name_column].astype(str))}
    else:
        name_to_idx = {str(n): i for i, n in enumerate(normed.var_names.astype(str))}

    dense = _as_dense(normed.X)
    out = np.zeros((normed.n_obs, len(genes)), dtype=np.float64)
    for j, gene in enumerate(genes):
        i = name_to_idx.get(gene)
        if i is not None:
            out[:, j] = dense[:, i]
    return out


def _write_embedding(path: Path, X: np.ndarray, obs) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ad.AnnData(X=np.asarray(X, dtype=np.float32), obs=obs.copy()).write_h5ad(path)


def embed_pca(config: dict) -> list[Path]:
    results_dir = Path(config["results_dir"])
    embeddings_root = Path(config["embeddings_root"])
    manip_dir = manipulations_dir(results_dir, config.get("manipulations_dir"))
    ref_id = str(config.get("reference_intervention_id", "reference"))
    gene_name_column = str(config.get("gene_name_column", "gene_name"))
    n_top_genes = int(config.get("hvg_n_top_genes", 2000))
    n_comps = int(config.get("pca_n_comps", 50))
    seed = config.get("seed", 42)
    seed_int = int(seed) if seed is not None else 42

    ref_path = manip_dir / f"{ref_id}.h5ad"
    if not ref_path.is_file():
        raise FileNotFoundError(
            f"Missing reference manipulation {ref_path}. Run `make manipulate` first."
        )

    reference = ad.read_h5ad(ref_path)
    genes = _resolve_hvg_genes(
        reference,
        manip_dir,
        gene_name_column=gene_name_column,
        n_top_genes=n_top_genes,
    )
    X_ref = _matrix_for_genes(reference, genes, gene_name_column)
    n_comps_fit = max(1, min(n_comps, X_ref.shape[0] - 1, X_ref.shape[1]))
    pca = PCA(n_components=n_comps_fit, random_state=seed_int)
    pca.fit(X_ref)
    logger.info(
        "Fitted PCA n_comps=%d on reference (%d cells × %d genes)",
        n_comps_fit,
        X_ref.shape[0],
        X_ref.shape[1],
    )

    written: list[Path] = []
    h5ads = sorted(manip_dir.glob("*.h5ad"))
    if not h5ads:
        raise FileNotFoundError(f"No manipulation h5ads under {manip_dir}")

    for path in h5ads:
        iid = path.stem
        adata = ad.read_h5ad(path)
        X = _matrix_for_genes(adata, genes, gene_name_column)
        emb = pca.transform(X)
        out = embedding_path(embeddings_root, _MODEL, iid)
        _write_embedding(out, emb, adata.obs)
        written.append(out)
        logger.info("Wrote %s (%d cells × %d dims)", out, emb.shape[0], emb.shape[1])

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Pipeline YAML config")
    args = parser.parse_args(argv)

    with args.config.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    _configure_logging(str(config.get("log_level", "INFO")))
    paths = embed_pca(config)
    print(f"Wrote {len(paths)} PCA embeddings under {config['embeddings_root']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
