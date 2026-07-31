"""Datasets summary — cells, genes, cell types, batches."""

from __future__ import annotations

import bootstrap  # noqa: F401

import logging

import pandas as pd
import streamlit as st

from metrics_dashboard.runtime import log_startup_context

log = logging.getLogger("scfm_dashboard.summary_page")
log_startup_context()

from metrics_dashboard.catalog import catalog_table, discover_datasets
from metrics_dashboard.config import bundle_root
from metrics_dashboard.labels import dataset_label
from metrics_dashboard.load import load_dataset_summary
from metrics_dashboard.style import render_theme_sidebar

render_theme_sidebar()

root = bundle_root()
datasets = discover_datasets(root)

st.title("Datasets summary")
st.markdown("Counts from exported `summary.json` in each bundle.")

if not datasets:
    st.warning(f"No bundles under `{root}`.")
    st.stop()

rows = [load_dataset_summary(ds, root) for ds in datasets]
df = pd.DataFrame(rows)
if "dataset_id" in df.columns:
    df.insert(0, "dataset", df["dataset_id"].map(dataset_label))
cols = ["dataset", "dataset_id", "n_cells", "n_genes", "n_cell_types", "n_batches"]
for extra in ("cell_type_column", "batch_column", "cell_type_column_configured"):
    if extra in df.columns:
        cols.append(extra)
if "error" in df.columns:
    cols.append("error")
st.dataframe(df[[c for c in cols if c in df.columns]], width="stretch", hide_index=True)

with st.expander("Field definitions"):
    st.markdown(
        """
- **dataset**: friendly display name
- **dataset_id**: technical bundle id
- **n_cells**: observations in the reference atlas
- **n_genes**: features in reference
- **n_cell_types**: unique cell-type labels (from configured `cell_type` column)
- **n_batches**: unique batch labels (from `batch`, `sample_id`, etc.)
- **cell_type_column** / **batch_column**: which `obs` columns were matched when exported
        """
    )

st.subheader("Catalog")
st.dataframe(
    pd.DataFrame(
        [
            {
                "dataset": dataset_label(s.dataset_id),
                "dataset_id": s.dataset_id,
                "models": ", ".join(s.models),
                "n_cells": s.n_cells,
            }
            for s in catalog_table(root)
        ]
    ),
    width="stretch",
    hide_index=True,
)
