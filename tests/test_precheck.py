"""Tests for input AnnData precheck (gene metadata)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import anndata as ad
import numpy as np
import pandas as pd

from scfm_controlled_manipulations.precheck.gene_metadata import (
    prepare_input_adata,
    require_gene_metadata,
)
from scfm_controlled_manipulations.precheck.run import precheck_file


class GeneMetadataPrecheckTest(unittest.TestCase):
    def _raw_adata(self) -> ad.AnnData:
        rng = np.random.default_rng(0)
        n_obs, n_vars = 20, 10
        return ad.AnnData(
            X=rng.poisson(2, size=(n_obs, n_vars)).astype(np.float32),
            obs=pd.DataFrame(index=[f"c{i}" for i in range(n_obs)]),
            var=pd.DataFrame(
                {
                    "gene_symbol": [f"GENE{i}" for i in range(n_vars)],
                    "gene_ids": [f"ENSG{i:011d}" for i in range(n_vars)],
                },
                index=[f"ENSG{i:011d}" for i in range(n_vars)],
            ),
        )

    def test_prepare_sets_columns_and_var_names(self) -> None:
        adata = self._raw_adata()
        prepare_input_adata(adata)
        self.assertIn("gene_name", adata.var.columns)
        self.assertIn("ensembl_id", adata.var.columns)
        self.assertTrue((adata.var_names == adata.var["gene_name"].astype(str)).all())
        require_gene_metadata(adata)

    def test_require_fails_without_precheck(self) -> None:
        adata = self._raw_adata()
        with self.assertRaises(ValueError):
            require_gene_metadata(adata)

    def test_precheck_file_roundtrip(self) -> None:
        adata = self._raw_adata()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "raw.h5ad"
            dst = Path(tmp) / "ready.h5ad"
            adata.write_h5ad(src)
            precheck_file(
                src,
                dst,
                gene_name_column="gene_name",
                ensembl_id_column="ensembl_id",
            )
            out = ad.read_h5ad(dst)
            require_gene_metadata(out)
            self.assertIn("scfm_precheck", out.uns)


if __name__ == "__main__":
    unittest.main()
