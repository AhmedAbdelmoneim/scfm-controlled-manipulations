"""Tests for reference-fit UMAP coordinate storage."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scfm_controlled_manipulations.common.io import (
    embedding_path,
    intervention_id,
    umap_coords_parquet_path,
)


def _write_toy_umap_fixture(
    root: Path,
    *,
    n_cells: int = 60,
    emb_dim: int = 8,
    seed: int = 0,
) -> dict:
    """Create reference + two manipulation embeddings and count h5ads."""
    rng = np.random.default_rng(seed)
    results_dir = root / "results"
    manip_dir = results_dir / "manipulations"
    emb_root = root / "embeddings"
    manip_dir.mkdir(parents=True)
    (emb_root / "pca").mkdir(parents=True)

    obs_names = [f"cell_{i}" for i in range(n_cells)]
    obs = pd.DataFrame(index=obs_names)
    var = pd.DataFrame(index=[f"gene_{i}" for i in range(10)])
    counts = sp.csr_matrix(rng.poisson(1.0, size=(n_cells, 10)).astype(np.float32))
    ad.AnnData(X=counts, obs=obs.copy(), var=var.copy()).write_h5ad(manip_dir / "reference.h5ad")

    emb_ref = rng.standard_normal((n_cells, emb_dim)).astype(np.float32)
    ad.AnnData(X=emb_ref.copy(), obs=obs.copy()).write_h5ad(
        emb_root / "pca" / "pca_reference.h5ad"
    )

    specs = [
        {"name": "downsample", "kwargs": {"fraction": 0.5}},
        {"name": "gene_dropout", "kwargs": {"dropout_rate": 0.2}},
    ]
    for spec in specs:
        iid = intervention_id(str(spec["name"]), dict(spec["kwargs"]))
        ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy()).write_h5ad(
            manip_dir / f"{iid}.h5ad"
        )
        # Mild noise + shared orthogonal rotation so Procrustes can recover the frame.
        noise = 0.05 * rng.standard_normal((n_cells, emb_dim)).astype(np.float32)
        emb_man = emb_ref + noise
        ad.AnnData(X=emb_man, obs=obs.copy()).write_h5ad(
            emb_root / "pca" / f"pca_{iid}.h5ad"
        )

    # Extra on-disk manipulation not in the config sweep (directory-driven discovery).
    orphan_iid = "downsample_aaaaaaaaaaaa"
    ad.AnnData(X=counts.copy(), obs=obs.copy(), var=var.copy()).write_h5ad(
        manip_dir / f"{orphan_iid}.h5ad"
    )
    ad.AnnData(X=emb_ref + 0.02, obs=obs.copy()).write_h5ad(
        emb_root / "pca" / f"pca_{orphan_iid}.h5ad"
    )

    return {
        "results_dir": str(results_dir),
        "embeddings_root": str(emb_root),
        "manipulations_dir": str(manip_dir),
        "input_h5ad": str(manip_dir / "reference.h5ad"),
        "interventions": specs,
        "models": ["pca"],
        "reference_intervention_id": "reference",
        "seed": seed,
        "evaluation": {
            "dataset_id": "toy_umap",
            "umap_workers": 1,
            "umap_n_neighbors": 10,
            "umap_min_dist": 0.3,
            "umap_pca_preprocess_dims": 50,
            "umap_procrustes_align": True,
            "reference_min_cell_coverage": 0.99,
            "max_missing_reference_cells": 10,
        },
    }


class UmapPathHelpersTest(unittest.TestCase):
    def test_umap_parquet_path(self) -> None:
        from scfm_controlled_manipulations.common.io import umap_dir

        self.assertEqual(umap_dir("/data/results"), Path("/data/results/umap"))
        self.assertEqual(
            umap_coords_parquet_path("/data/results", "pca"),
            Path("/data/results/umap/pca_umap.parquet"),
        )


class UmapHelpersTest(unittest.TestCase):
    def test_infer_intervention_name_strips_hash(self) -> None:
        from scfm_controlled_manipulations.evaluation.run_umap import (
            infer_intervention_name,
            intervention_name_map,
        )

        cfg = {
            "interventions": [
                {"name": "downsample", "kwargs": {"fraction": 0.5}},
            ]
        }
        name_map = intervention_name_map(cfg)
        iid = intervention_id("downsample", {"fraction": 0.5})
        self.assertEqual(infer_intervention_name(iid, name_map), "downsample")
        self.assertEqual(
            infer_intervention_name("downsample_aaaaaaaaaaaa", name_map),
            "downsample",
        )

    def test_procrustes_align_recovers_rotation(self) -> None:
        from scipy.stats import special_ortho_group

        from scfm_controlled_manipulations.evaluation.run_umap import procrustes_align

        rng = np.random.default_rng(0)
        ref = rng.standard_normal((40, 6))
        rotation = special_ortho_group.rvs(6, random_state=0)
        man = ref @ rotation
        aligned = procrustes_align(man, ref)
        residual = np.linalg.norm(aligned - ref) / np.linalg.norm(ref)
        self.assertLess(residual, 1e-6)

    def test_procrustes_align_recovers_rotation_with_translation(self) -> None:
        from scipy.stats import special_ortho_group

        from scfm_controlled_manipulations.evaluation.run_umap import procrustes_align

        rng = np.random.default_rng(1)
        ref = rng.standard_normal((40, 6))
        rotation = special_ortho_group.rvs(6, random_state=1)
        shift = rng.standard_normal(6) * 3.0
        man = ref @ rotation + shift
        aligned = procrustes_align(man, ref)
        residual = np.linalg.norm(aligned - ref) / np.linalg.norm(ref)
        self.assertLess(residual, 1e-6)


class RunUmapTest(unittest.TestCase):
    def test_run_umap_writes_expected_schema_and_row_count(self) -> None:
        from scfm_controlled_manipulations.evaluation.run_umap import UMAP_COLUMNS, run_umap

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _write_toy_umap_fixture(Path(tmp), n_cells=60, emb_dim=8, seed=0)
            run_umap(cfg)
            out_path = umap_coords_parquet_path(cfg["results_dir"], "pca")
            self.assertTrue(out_path.is_file())
            df = pd.read_parquet(out_path)
            self.assertEqual(list(df.columns), UMAP_COLUMNS)
            # reference + 2 config manips + 1 orphan on-disk manip
            self.assertEqual(df["intervention_id"].nunique(), 4)
            self.assertEqual(len(df), 60 * 4)
            self.assertEqual(set(df["coord_source"]), {"reference_fit", "reference_transform"})
            ref_rows = df[df["intervention_id"] == "reference"]
            self.assertTrue((ref_rows["coord_source"] == "reference_fit").all())
            man_rows = df[df["intervention_id"] != "reference"]
            self.assertTrue((man_rows["coord_source"] == "reference_transform").all())
            self.assertTrue((man_rows["procrustes_aligned"]).all())
            orphan = df[df["intervention_id"] == "downsample_aaaaaaaaaaaa"]
            self.assertFalse(orphan.empty)
            self.assertEqual(orphan["intervention_name"].iloc[0], "downsample")

    def test_same_seed_reproduces_coordinates(self) -> None:
        from scfm_controlled_manipulations.evaluation.run_umap import run_umap

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_a = _write_toy_umap_fixture(root / "a", seed=7)
            cfg_b = _write_toy_umap_fixture(root / "b", seed=7)
            run_umap(cfg_a)
            run_umap(cfg_b)
            a = pd.read_parquet(umap_coords_parquet_path(cfg_a["results_dir"], "pca"))
            b = pd.read_parquet(umap_coords_parquet_path(cfg_b["results_dir"], "pca"))
            a = a.sort_values(["intervention_id", "cell_id"]).reset_index(drop=True)
            b = b.sort_values(["intervention_id", "cell_id"]).reset_index(drop=True)
            np.testing.assert_allclose(a["umap1"].to_numpy(), b["umap1"].to_numpy(), atol=1e-5)
            np.testing.assert_allclose(a["umap2"].to_numpy(), b["umap2"].to_numpy(), atol=1e-5)

    def test_procrustes_rotated_copy_lands_near_reference(self) -> None:
        from scipy.stats import special_ortho_group

        from scfm_controlled_manipulations.evaluation.run_umap import run_umap

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _write_toy_umap_fixture(Path(tmp), n_cells=80, emb_dim=8, seed=1)
            emb_root = Path(cfg["embeddings_root"])
            ref_path = embedding_path(emb_root, "pca", "reference")
            ad_ref = ad.read_h5ad(ref_path)
            rotation = special_ortho_group.rvs(ad_ref.n_vars, random_state=3)
            rotated = np.asarray(ad_ref.X, dtype=np.float64) @ rotation

            iid = "downsample_bbbbbbbbbbbb"
            manip_dir = Path(cfg["manipulations_dir"])
            counts = sp.csr_matrix(np.ones((ad_ref.n_obs, 10), dtype=np.float32))
            ad.AnnData(
                X=counts,
                obs=ad_ref.obs.copy(),
                var=pd.DataFrame(index=[f"gene_{i}" for i in range(10)]),
            ).write_h5ad(manip_dir / f"{iid}.h5ad")
            ad.AnnData(X=rotated.astype(np.float32), obs=ad_ref.obs.copy()).write_h5ad(
                emb_root / "pca" / f"pca_{iid}.h5ad"
            )

            run_umap(cfg)
            df = pd.read_parquet(umap_coords_parquet_path(cfg["results_dir"], "pca"))
            ref = (
                df[df["intervention_id"] == "reference"]
                .sort_values("cell_id")
                .reset_index(drop=True)
            )
            man = (
                df[df["intervention_id"] == iid].sort_values("cell_id").reset_index(drop=True)
            )
            self.assertEqual(len(ref), len(man))
            # Exact rigid rotation of reference should land near the reference UMAP
            # after Procrustes + transform (UMAP.transform is approximate).
            delta = np.sqrt(
                (ref["umap1"] - man["umap1"]) ** 2 + (ref["umap2"] - man["umap2"]) ** 2
            )
            span = float(
                max(
                    ref["umap1"].max() - ref["umap1"].min(),
                    ref["umap2"].max() - ref["umap2"].min(),
                    1e-6,
                )
            )
            self.assertLess(float(delta.median()) / span, 0.25)


if __name__ == "__main__":
    unittest.main()
