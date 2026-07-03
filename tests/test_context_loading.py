"""Integration-style tests for evaluation data loading."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from scfm_controlled_manipulations.evaluation.context import (
    load_dataset_context,
    load_intervention_bundle,
    load_model_context,
)
from scfm_controlled_manipulations.evaluation.data import dense_embedding_aligned_to_obs
from scfm_controlled_manipulations.io import embedding_path


class ContextLoadingTest(unittest.TestCase):
    def _write_fixture(self, root: Path) -> tuple[str, list[str]]:
        obs_names = [f"cell_{i}" for i in range(8)]
        obs = {"cell_type": ["a", "b", "a", "b", "a", "b", "a", "b"]}
        var = {"gene_name": [f"g{i}" for i in range(5)]}
        rng = np.random.default_rng(0)

        manip_dir = root / "results" / "manipulations"
        manip_dir.mkdir(parents=True)
        emb_root = root / "embeddings" / "pca"
        emb_root.mkdir(parents=True)

        ref_x = sp.csr_matrix(rng.poisson(1, size=(8, 5)).astype(np.float64))
        ad_ref = ad.AnnData(X=ref_x, obs=obs, var=var)
        ad_ref.obs_names = obs_names
        ad_ref.write_h5ad(manip_dir / "reference.h5ad")

        shuffled_obs = list(reversed(obs_names))
        ad_man = ad.AnnData(X=ref_x.copy(), obs=obs, var=var)
        ad_man.obs_names = obs_names
        ad_man.write_h5ad(manip_dir / "downsample_abc123.h5ad")

        ref_emb = rng.standard_normal((8, 3)).astype(np.float32)
        ad_emb_ref = ad.AnnData(X=ref_emb)
        ad_emb_ref.obs_names = obs_names
        ad_emb_ref.write_h5ad(emb_root / "pca_reference.h5ad")

        man_emb = rng.standard_normal((8, 3)).astype(np.float32)
        ad_emb_man = ad.AnnData(X=man_emb)
        ad_emb_man.obs_names = shuffled_obs
        ad_emb_man.write_h5ad(emb_root / "pca_downsample_abc123.h5ad")
        return "downsample_abc123", obs_names

    def _write_subset_fixture(self, root: Path) -> tuple[str, list[str]]:
        iid, obs_names = self._write_fixture(root)
        rng = np.random.default_rng(1)
        subset_obs = obs_names[:-1]
        subset_order = list(reversed(subset_obs))
        ad_emb_man = ad.AnnData(X=rng.standard_normal((7, 3)).astype(np.float32))
        ad_emb_man.obs_names = subset_order
        ad_emb_man.write_h5ad(root / "embeddings" / "pca" / "pca_downsample_abc123.h5ad")
        return iid, subset_obs

    def test_dense_embedding_aligned_to_obs_reorders(self) -> None:
        adata = ad.AnnData(
            X=np.arange(6, dtype=np.float32).reshape(3, 2),
            obs={"id": ["b", "a", "c"]},
        )
        adata.obs_names = ["b", "a", "c"]
        aligned = dense_embedding_aligned_to_obs(adata, pd.Index(["a", "b", "c"]), label="emb")
        np.testing.assert_allclose(aligned[:, 0], [2, 0, 4])

    def test_load_intervention_bundle_aligns_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iid, obs_names = self._write_fixture(root)
            dataset_ctx = load_dataset_context(root / "results")
            model_ctx = load_model_context(
                root / "embeddings",
                "pca",
                "reference",
                target_obs=dataset_ctx.obs.index,
            )
            bundle = load_intervention_bundle(
                dataset_ctx=dataset_ctx,
                model_ctx=model_ctx,
                results_dir=root / "results",
                embeddings_root=root / "embeddings",
                model="pca",
                intervention_id=iid,
            )
            self.assertEqual(bundle.emb_man.shape, (8, 3))
            self.assertTrue(np.all(dataset_ctx.obs.index == obs_names))
            self.assertEqual(
                embedding_path(root / "embeddings", "pca", iid).name,
                "pca_downsample_abc123.h5ad",
            )

    def test_load_intervention_bundle_uses_shared_cell_subset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iid, subset_obs_names = self._write_subset_fixture(root)
            dataset_ctx = load_dataset_context(root / "results")
            model_ctx = load_model_context(
                root / "embeddings",
                "pca",
                "reference",
                target_obs=dataset_ctx.obs.index,
            )
            bundle = load_intervention_bundle(
                dataset_ctx=dataset_ctx,
                model_ctx=model_ctx,
                results_dir=root / "results",
                embeddings_root=root / "embeddings",
                model="pca",
                intervention_id=iid,
            )
            self.assertEqual(bundle.emb_ref.shape, (7, 3))
            self.assertEqual(bundle.emb_man.shape, (7, 3))
            self.assertFalse(bundle.uses_full_reference)
            self.assertEqual(bundle.obs.index.tolist(), subset_obs_names)

    def test_load_model_context_subsets_reference_within_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iid, obs_names = self._write_fixture(root)
            dataset_ctx = load_dataset_context(root / "results")
            subset_obs = obs_names[:-1]
            for fname in ("pca_reference.h5ad", f"pca_{iid}.h5ad"):
                emb_path = root / "embeddings" / "pca" / fname
                ad_emb = ad.read_h5ad(emb_path)
                ad_emb = ad_emb[subset_obs].copy()
                ad_emb.write_h5ad(emb_path)

            model_ctx = load_model_context(
                root / "embeddings",
                "pca",
                "reference",
                target_obs=dataset_ctx.obs.index,
                min_cell_coverage=0.99,
                max_missing_cells=10,
            )
            self.assertEqual(model_ctx.emb_ref.shape, (7, 3))
            self.assertEqual(model_ctx.reference_obs.tolist(), subset_obs)
            bundle = load_intervention_bundle(
                dataset_ctx=dataset_ctx,
                model_ctx=model_ctx,
                results_dir=root / "results",
                embeddings_root=root / "embeddings",
                model="pca",
                intervention_id=iid,
            )
            self.assertEqual(bundle.emb_ref.shape, (7, 3))
            self.assertEqual(bundle.emb_man.shape, (7, 3))

    def test_load_intervention_bundle_drops_extra_manipulation_cells(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            iid, obs_names = self._write_fixture(root)
            dataset_ctx = load_dataset_context(root / "results")
            subset_obs = obs_names[:-1]
            emb_path = root / "embeddings" / "pca" / "pca_reference.h5ad"
            ad_emb_ref = ad.read_h5ad(emb_path)
            ad_emb_ref = ad_emb_ref[subset_obs].copy()
            ad_emb_ref.write_h5ad(emb_path)

            model_ctx = load_model_context(
                root / "embeddings",
                "pca",
                "reference",
                target_obs=dataset_ctx.obs.index,
                min_cell_coverage=0.99,
                max_missing_cells=10,
            )
            bundle = load_intervention_bundle(
                dataset_ctx=dataset_ctx,
                model_ctx=model_ctx,
                results_dir=root / "results",
                embeddings_root=root / "embeddings",
                model="pca",
                intervention_id=iid,
            )
            self.assertEqual(bundle.emb_ref.shape, (7, 3))
            self.assertEqual(bundle.emb_man.shape, (7, 3))
            self.assertFalse(bundle.uses_full_reference)


if __name__ == "__main__":
    unittest.main()
