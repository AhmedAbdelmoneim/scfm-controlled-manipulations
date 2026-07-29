"""Neighbourhood metrics: preservation sweeps and R_NX curves."""

from __future__ import annotations

import bootstrap  # noqa: F401

import logging
import traceback

import streamlit as st

from metrics_dashboard.catalog import discover_datasets
from metrics_dashboard.config import DEFAULT_PLOT_SCALE, bundle_root
from metrics_dashboard.filters import render_sidebar_controls
from metrics_dashboard.labels import RNX_HTML
from metrics_dashboard.load import load_multi_dataset_metrics
from metrics_dashboard.plot_display import show_figure
from metrics_dashboard.plotly_charts import (
    plot_set1_main_metrics_plotly,
    plot_set2_rnx_curves_plotly,
)
from metrics_dashboard.runtime import log_startup_context
from metrics_dashboard.transforms import (
    average_metrics_across_datasets,
    prepare_set1_main_metrics,
    prepare_set2_rnx_curves,
)

log = logging.getLogger("scfm_dashboard.metrics_page")
log_startup_context()

st.set_page_config(
    page_title="Neighbourhood metrics",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    root = bundle_root()
    log.info("Metrics page start root=%s", root)
    datasets = discover_datasets(root)
    if not datasets:
        st.error(f"No data in `{root}`. Export bundles and commit `data/dashboard_bundles/`.")
        st.stop()

    controls = render_sidebar_controls(datasets)
    if controls is None:
        st.stop()

    with st.spinner("Loading metrics…"):
        metrics_df = load_multi_dataset_metrics(controls.dataset_ids, controls.models, root)

    if metrics_df.empty:
        st.error("No metrics rows for the selected datasets and models.")
        st.stop()

    if len(controls.dataset_ids) > 1:
        metrics_df = average_metrics_across_datasets(metrics_df)

    st.header("Neighbourhood metrics")

    st.subheader("Neighbourhood Preservation Metrics")
    with st.spinner("Building neighbourhood preservation plot…"):
        layout1 = prepare_set1_main_metrics(metrics_df, controls.models)
        log.info(
            "set1 main metrics %d metrics x %d manipulations",
            len(layout1.metric_labels),
            len(layout1.manipulations),
        )
        if layout1.data.empty:
            st.info("No rows for the neighbourhood preservation metrics.")
        else:
            fig1 = plot_set1_main_metrics_plotly(layout1, controls.models, scale=DEFAULT_PLOT_SCALE)
            show_figure(fig1)

    st.markdown(f"### {RNX_HTML} curves", unsafe_allow_html=True)
    with st.spinner("Building R_NX curves…"):
        rnx_layout = prepare_set2_rnx_curves(metrics_df, controls.models)
        if rnx_layout.data.empty:
            st.info("No R_NX curve rows for the selected datasets and models.")
        else:
            fig2 = plot_set2_rnx_curves_plotly(rnx_layout, controls.models, scale=DEFAULT_PLOT_SCALE)
            show_figure(fig2)

    log.info("Metrics page render complete")

except Exception:
    log.exception("Metrics page failed")
    st.error("The metrics page failed to render. See Streamlit Cloud logs for details.")
    with st.expander("Error details"):
        st.code(traceback.format_exc())
