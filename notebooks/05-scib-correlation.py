import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # scIB and trajectory validation

      Curated datasets only (`data/test-datasets.csv`).
      Structure metrics from `6.3-analysis` use **null-corrected** scores
      `(obs − null μ) / (1 − null μ)` (same as 7.1/7.2).
      scIB and trajectory remain from `6-analysis` (not present under 6.3).
      No scIB composites; all metrics aggregated by mean. One CSV export for correlation plot data.
      Also checks whether **n cell types** confounds scIB scores across models.

      **Marimo note:** each variable can be defined in only one cell (reactive DAG).
      Shared logic lives in helper functions; downstream cells call them without redefining
      the same names.
    """)
    return


@app.cell
def _():
    import sys
    import os
from pathlib import Path
    import warnings

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from scipy import stats

    warnings.filterwarnings("ignore", category=FutureWarning)

    REPO_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO_ROOT))
    from scfm_controlled_manipulations.dataset_labels import assign_dataset_labels
    from scfm_controlled_manipulations.io import evaluation_structure_nulls_parquet_path

    ANALYSIS_ROOT = Path(
        os.environ.get(
            "SCFM_ANALYSIS_ROOT",
            "/vault/amoneim/scfm-controlled-manipulations/6.2-analysis",
        )
    )
    REFERENCE_ROOT = Path(
        os.environ.get(
            "SCFM_REFERENCE_ROOT",
            "/vault/amoneim/scfm-controlled-manipulations/6-analysis",
        )
    )
    CURATED_DATASETS_CSV = REPO_ROOT / "data" / "test-datasets.csv"
    FIGURE_4_DIR = REPO_ROOT / "figures" / "figure_4"
    FIGURE_4_DIR.mkdir(parents=True, exist_ok=True)

    PROJECT_SPACE = "embedding"
    SCIB_SPACE = "embedding_reference"
    SCIB_CATEGORIES = ("bio_conservation_metrics", "batch_correction_metrics")
    EXCLUDED_SCIB_METRICS = {
        "nmi_ari_cluster_labels_kmeans_ari",
        "nmi_ari_cluster_labels_kmeans_nmi",
        "pcr_comparison",
    }
    EXCLUDED_TRAJECTORY_METRICS = {"frac_connected"}
    EXCLUDED_INTERVENTIONS = {"reference"}
    MIN_CORR_POINTS = 4

    CANONICAL_METRIC_MAP = {
        "viscore_local_sp": "Local RNX",
        "viscore_global_sp": "Global RNX",
        "distcorr": "DistCorr",
        "leiden_ari": "Leiden ARI",
    }
    MODELS = ("pca", "scgpt", "geneformer", "scfoundation", "scimilarity", "scconcept")
    MODEL_DISPLAY_NAMES = {
        "pca": "PCA",
        "scgpt": "scGPT",
        "geneformer": "Geneformer",
        "scfoundation": "scFoundation",
        "scimilarity": "SCimilarity",
        "scconcept": "scConcept",
    }
    MANIPULATION_ORDER = (
        "downsample",
        "gene_dropout",
        "poisson_resampling",
        "local_smoothing",
    )
    MANIPULATION_DISPLAY_NAMES = {
        "downsample": "Downsampling",
        "gene_dropout": "Gene Dropout",
        "poisson_resampling": "Poisson Resampling",
        "local_smoothing": "Local Smoothing",
    }
    REFERENCE_COLUMN_SPECS = (
        ("scib_cell_type_avg", "scIB cell type"),
        ("scib_batch_avg", "scIB batch"),
        ("trajectory_avg", "Trajectory"),
    )
    FIGURE_FONT_SIZE = 8
    FIGURE_4_TICK_FONT_SIZE = 5  # Arial 5 pt ticks / annotations at 12 cm
    FIGURE_4_TITLE_FONT_SIZE = 6  # Arial 6 pt titles / labels at 12 cm
    FIGURE_4_WIDTH_MM = 120  # 12 cm
    FIGURE_4_PANEL_ASPECT = 2.0 / 2.6
    FIGURE_4_EXPORT_DPI = 300
    _MODEL_MARKER_SHAPES = ("o", "s", "D", "^", "v", "P")
    with plt.style.context("tableau-colorblind10"):
        TABLEAU_COLORBLIND10 = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])

    sns.set_theme(style="ticks", context="paper", font_scale=1.0)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial", "sans-serif"],
            "font.size": FIGURE_FONT_SIZE,
            "axes.titlesize": FIGURE_FONT_SIZE,
            "axes.labelsize": FIGURE_FONT_SIZE,
            "xtick.labelsize": FIGURE_FONT_SIZE,
            "ytick.labelsize": FIGURE_FONT_SIZE,
            "legend.fontsize": FIGURE_FONT_SIZE,
            "legend.title_fontsize": FIGURE_FONT_SIZE,
            "figure.titlesize": FIGURE_FONT_SIZE,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#333333",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "lines.linewidth": 1.5,
            "lines.markersize": 4,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": FIGURE_4_EXPORT_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    MODEL_PALETTE = {
        model: TABLEAU_COLORBLIND10[idx % len(TABLEAU_COLORBLIND10)]
        for idx, model in enumerate(MODELS)
    }
    MODEL_FIGURE_STYLES = {
        model: {
            "color": MODEL_PALETTE[model],
            "marker": _MODEL_MARKER_SHAPES[idx % len(_MODEL_MARKER_SHAPES)],
        }
        for idx, model in enumerate(MODELS)
    }
    return (
        ANALYSIS_ROOT,
        CANONICAL_METRIC_MAP,
        CURATED_DATASETS_CSV,
        EXCLUDED_INTERVENTIONS,
        EXCLUDED_SCIB_METRICS,
        EXCLUDED_TRAJECTORY_METRICS,
        FIGURE_4_DIR,
        FIGURE_4_EXPORT_DPI,
        FIGURE_4_PANEL_ASPECT,
        FIGURE_4_TICK_FONT_SIZE,
        FIGURE_4_TITLE_FONT_SIZE,
        FIGURE_4_WIDTH_MM,
        MANIPULATION_DISPLAY_NAMES,
        MANIPULATION_ORDER,
        MIN_CORR_POINTS,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_FIGURE_STYLES,
        PROJECT_SPACE,
        REFERENCE_COLUMN_SPECS,
        REFERENCE_ROOT,
        SCIB_CATEGORIES,
        SCIB_SPACE,
        assign_dataset_labels,
        evaluation_structure_nulls_parquet_path,
        mo,
        np,
        pd,
        plt,
        sns,
        stats,
    )


@app.cell
def _(
    CANONICAL_METRIC_MAP,
    EXCLUDED_INTERVENTIONS,
    FIGURE_4_DIR,
    FIGURE_4_EXPORT_DPI,
    FIGURE_4_PANEL_ASPECT,
    FIGURE_4_TICK_FONT_SIZE,
    FIGURE_4_TITLE_FONT_SIZE,
    FIGURE_4_WIDTH_MM,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MIN_CORR_POINTS,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    PROJECT_SPACE,
    REFERENCE_COLUMN_SPECS,
    np,
    pd,
    plt,
    sns,
    stats,
):
    canonical_metric_order = list(CANONICAL_METRIC_MAP.values())

    def _format_p_value(p_val) -> str:
        if pd.isna(p_val):
            return "n/a"
        if p_val < 0.001:
            return "<0.001"
        return f"{p_val:.3f}"

    def _format_corr_annotation(stat_row) -> str:
        pearson_r = stat_row.get("r_pearson", np.nan)
        pearson_p = stat_row.get("p_pearson", np.nan)
        spearman_r = stat_row.get("r_spearman", np.nan)
        spearman_p = stat_row.get("p_spearman", np.nan)
        pearson_line = (
            f"r={pearson_r:.2f}, p={_format_p_value(pearson_p)}"
            if pd.notna(pearson_r)
            else "r=n/a"
        )
        spearman_line = (
            f"ρ={spearman_r:.2f}, p={_format_p_value(spearman_p)}"
            if pd.notna(spearman_r)
            else "ρ=n/a"
        )
        return f"{pearson_line}\n{spearman_line}"
    def _slugify(text: str) -> str:
        cleaned = str(text).strip().lower()
        return "".join(
            ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in cleaned
        ).strip("_")

    def save_correlation_plot_table(df: pd.DataFrame, stem: str = "correlation_plot_data"):
        slug = _slugify(stem)
        out_path = FIGURE_4_DIR / f"{slug}.csv"
        df.to_csv(out_path, index=False)
        return out_path

    def build_correlation_plot_table(
        project_df: pd.DataFrame,
        scib_df: pd.DataFrame,
        trajectory_df: pd.DataFrame,
        *,
        canonical_order: list[str],
    ) -> pd.DataFrame:
        if project_df.empty:
            return pd.DataFrame()

        proj_wide = (
            project_df.groupby(
                ["dataset_key", "model", "canonical"], observed=True
            )["proj_value"]
            .mean()
            .reset_index()
            .pivot_table(
                index=["dataset_key", "model"],
                columns="canonical",
                values="proj_value",
                aggfunc="mean",
            )
            .reset_index()
        )
        if "dataset_label" in project_df.columns:
            label_lookup = (
                project_df[["dataset_key", "dataset_label"]]
                .drop_duplicates("dataset_key")
                .set_index("dataset_key")["dataset_label"]
            )
            proj_wide["dataset_label"] = proj_wide["dataset_key"].map(label_lookup)

        def _reference_average(
            metric_df: pd.DataFrame, *, category: str | None, out_col: str
        ) -> pd.DataFrame:
            if metric_df.empty:
                return pd.DataFrame(columns=["dataset_key", "model", out_col])
            work = metric_df.copy()
            if category is not None and "metric_category" in work.columns:
                work = work[work["metric_category"].astype(str).eq(category)]
            if work.empty:
                return pd.DataFrame(columns=["dataset_key", "model", out_col])
            return (
                work.groupby(["dataset_key", "model"], observed=True)["value_mean"]
                .mean()
                .reset_index(name=out_col)
            )

        bio_avg_df = _reference_average(
            scib_df,
            category="bio_conservation_metrics",
            out_col="scib_cell_type_avg",
        )
        batch_avg_df = _reference_average(
            scib_df,
            category="batch_correction_metrics",
            out_col="scib_batch_avg",
        )
        traj_avg_df = _reference_average(
            trajectory_df, category=None, out_col="trajectory_avg"
        )

        merged = proj_wide.merge(bio_avg_df, on=["dataset_key", "model"], how="left")
        merged = merged.merge(batch_avg_df, on=["dataset_key", "model"], how="left")
        merged = merged.merge(traj_avg_df, on=["dataset_key", "model"], how="left")

        id_cols = (
            ["dataset_label", "dataset_key", "model"]
            if "dataset_label" in merged.columns
            else ["dataset_key", "model"]
        )
        ref_cols = ["scib_cell_type_avg", "scib_batch_avg", "trajectory_avg"]
        metric_cols = [name for name in canonical_order if name in merged.columns]
        return merged[id_cols + ref_cols + metric_cols].sort_values(
            ["dataset_key", "model"], kind="stable"
        )

    def corr_with_checks(x_vals, y_vals):
        x_arr = np.asarray(x_vals, float)
        y_arr = np.asarray(y_vals, float)
        missing = {
            "r_pearson": np.nan,
            "p_pearson": np.nan,
            "r_spearman": np.nan,
            "p_spearman": np.nan,
        }
        if len(x_arr) < MIN_CORR_POINTS:
            return missing
        if np.unique(x_arr).size < 2 or np.unique(y_arr).size < 2:
            return missing
        pearson = stats.pearsonr(x_arr, y_arr)
        spearman = stats.spearmanr(x_arr, y_arr)
        return {
            "r_pearson": float(pearson.statistic),
            "p_pearson": float(pearson.pvalue),
            "r_spearman": float(spearman.statistic),
            "p_spearman": float(spearman.pvalue),
        }

    def attach_family(df, family_lookup: dict, label_lookup: dict):
        if df.empty:
            return df
        out = df.copy()
        keys = out["dataset_key"].astype(str)
        out["dataset_family"] = keys.map(family_lookup).fillna("other")
        out["dataset_label"] = keys.map(label_lookup).fillna(keys)
        return out

    def build_project_overall(main_df: pd.DataFrame) -> pd.DataFrame:
        """Overall project metrics from null-corrected structure scores."""
        if main_df.empty:
            return pd.DataFrame()
        work = main_df.copy()
        work = work[
            work["space"].astype(str).eq(PROJECT_SPACE)
            & work["metric_name"].isin(CANONICAL_METRIC_MAP)
        ].copy()
        if "intervention_name" in work.columns:
            work = work[~work["intervention_name"].astype(str).isin(EXCLUDED_INTERVENTIONS)]
        if work.empty:
            return pd.DataFrame()
        work["canonical"] = work["metric_name"].map(CANONICAL_METRIC_MAP)
        if "null_corr" not in work.columns:
            raise ValueError(
                "main_df is missing null_corr; load structure nulls before build_project_overall"
            )
        work["score"] = pd.to_numeric(work["null_corr"], errors="coerce")
        work = work.dropna(subset=["score"])
        if work.empty:
            return pd.DataFrame()
        if "intervention_name" not in work.columns:
            work["intervention_name"] = "all"
        per_manip = (
            work.groupby(
                ["dataset_key", "dataset_id", "model", "canonical", "intervention_name"],
                observed=True,
            )["score"]
            .mean()
            .reset_index(name="proj_value")
        )
        return (
            per_manip.groupby(
                ["dataset_key", "dataset_id", "model", "canonical"], observed=True
            )["proj_value"]
            .mean()
            .reset_index()
        )

    def build_project_by_manipulation(main_df: pd.DataFrame) -> pd.DataFrame:
        """Null-corrected structure scores averaged within each manipulation."""
        if main_df.empty:
            return pd.DataFrame()
        work = main_df.copy()
        work = work[
            work["space"].astype(str).eq(PROJECT_SPACE)
            & work["metric_name"].isin(CANONICAL_METRIC_MAP)
        ].copy()
        if "intervention_name" in work.columns:
            work = work[
                ~work["intervention_name"].astype(str).isin(EXCLUDED_INTERVENTIONS)
            ]
            work = work[
                work["intervention_name"].astype(str).isin(MANIPULATION_ORDER)
            ]
        if work.empty:
            return pd.DataFrame()
        work["canonical"] = work["metric_name"].map(CANONICAL_METRIC_MAP)
        if "null_corr" not in work.columns:
            raise ValueError(
                "main_df is missing null_corr; load structure nulls before "
                "build_project_by_manipulation"
            )
        work["score"] = pd.to_numeric(work["null_corr"], errors="coerce")
        work = work.dropna(subset=["score"])
        if work.empty:
            return pd.DataFrame()
        return (
            work.groupby(
                [
                    "dataset_key",
                    "dataset_id",
                    "model",
                    "canonical",
                    "intervention_name",
                ],
                observed=True,
            )["score"]
            .mean()
            .reset_index(name="proj_value")
        )

    def summarize_perf_by_family(metric_df: pd.DataFrame) -> pd.DataFrame:
        if metric_df.empty:
            return metric_df
        return (
            metric_df.groupby(["dataset_family", "model", "metric_name"], observed=True)[
                "value_mean"
            ]
            .mean()
            .reset_index()
        )

    def plot_model_performance(scib_perf, traj_perf):
        perf_fig, perf_axes = plt.subplots(1, 2, figsize=(13, 5), squeeze=False)
        panels = (
            (scib_perf, "scIB model performance", 0),
            (traj_perf, "Trajectory model performance", 1),
        )
        for panel_df, panel_title, col_idx in panels:
            ax_panel = perf_axes[0, col_idx]
            if panel_df.empty:
                ax_panel.text(0.5, 0.5, "No metrics", ha="center", va="center")
                ax_panel.set_axis_off()
                continue
            sns.stripplot(
                data=panel_df,
                x="model",
                y="value_mean",
                hue="dataset_family",
                dodge=True,
                alpha=0.8,
                size=4,
                ax=ax_panel,
            )
            ax_panel.set_title(panel_title)
            ax_panel.tick_params(axis="x", rotation=35)
            ax_panel.spines[["top", "right"]].set_visible(False)
        for col_idx in (0, 1):
            if perf_axes[0, col_idx].legend_ is not None:
                perf_axes[0, col_idx].legend_.remove()
        perf_handles, perf_labels = perf_axes[0, 0].get_legend_handles_labels()
        if perf_handles:
            perf_fig.legend(
                perf_handles,
                perf_labels,
                loc="upper center",
                ncol=min(6, len(perf_labels)),
                frameon=False,
            )
        perf_fig.tight_layout()
        perf_fig.subplots_adjust(top=0.84)
        return perf_fig

    def metric_heatmap_table(metric_df: pd.DataFrame) -> pd.DataFrame:
        if metric_df.empty:
            return metric_df
        grouped = (
            metric_df.groupby(["dataset_key", "model", "metric_name"], observed=True)[
                "value_mean"
            ]
            .mean()
            .reset_index()
        )
        if "dataset_label" in metric_df.columns:
            label_by_key = (
                metric_df[["dataset_key", "dataset_label"]]
                .drop_duplicates("dataset_key")
                .set_index("dataset_key")["dataset_label"]
            )
            grouped["dataset_label"] = grouped["dataset_key"].map(label_by_key)
            grouped = grouped[
                ["dataset_label", "dataset_key", "model", "metric_name", "value_mean"]
            ]
        return grouped

    def plot_metric_heatmap(heat_df: pd.DataFrame, *, title: str, cmap: str):
        heat_fig = plt.figure(figsize=(12, 5))
        heat_ax = heat_fig.add_subplot(111)
        if heat_df.empty:
            heat_ax.text(0.5, 0.5, "No metrics available", ha="center", va="center")
            heat_ax.set_axis_off()
            return heat_fig
        plot_df = heat_df.copy()
        dataset_index = (
            "dataset_label"
            if "dataset_label" in plot_df.columns
            else "dataset_key"
        )
        heat_matrix = plot_df.pivot_table(
            index=[dataset_index, "metric_name"], columns="model", values="value_mean"
        )
        sns.heatmap(heat_matrix, cmap=cmap, ax=heat_ax, cbar_kws={"label": "score"})
        heat_ax.set_title(title)
        heat_ax.set_xlabel("")
        heat_ax.set_ylabel("dataset")
        heat_ax.tick_params(axis="y", labelsize=8)
        heat_fig.tight_layout()
        return heat_fig

    def compute_target_correlations(
        project_df: pd.DataFrame, target_df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if project_df.empty or target_df.empty:
            return pd.DataFrame(), pd.DataFrame()
        target_group_cols = ["dataset_key", "model", "metric_name"]
        if "metric_category" in target_df.columns:
            target_group_cols.append("metric_category")
        target_metrics = (
            target_df.groupby(target_group_cols, observed=True)["value_mean"]
            .mean()
            .reset_index()
            .rename(columns={"metric_name": "target_metric", "value_mean": "target_value"})
        )
        summary_rows = []
        point_parts = []
        proj_cols = ["dataset_key", "model", "proj_value"]
        if "dataset_label" in project_df.columns:
            proj_cols.append("dataset_label")
        target_pairs = target_metrics[["target_metric"]].drop_duplicates()
        if "metric_category" in target_metrics.columns:
            target_pairs = target_metrics[
                ["target_metric", "metric_category"]
            ].drop_duplicates()
        for canonical_name in sorted(project_df["canonical"].astype(str).unique()):
            proj_slice = project_df[project_df["canonical"].astype(str).eq(canonical_name)][
                proj_cols
            ]
            for _, target_row in target_pairs.iterrows():
                target_name = str(target_row["target_metric"])
                target_slice = target_metrics[
                    target_metrics["target_metric"].astype(str).eq(target_name)
                ]
                if "metric_category" in target_row.index:
                    target_category = str(target_row["metric_category"])
                    target_slice = target_slice[
                        target_slice["metric_category"].astype(str).eq(target_category)
                    ]
                joined = proj_slice.merge(
                    target_slice, on=["dataset_key", "model"], how="inner"
                ).dropna(subset=["proj_value", "target_value"])
                n_pts = int(len(joined))
                corr_stats = corr_with_checks(joined["target_value"], joined["proj_value"])
                summary_entry = {
                    "canonical": canonical_name,
                    "target_metric": target_name,
                    "n_points": n_pts,
                    **corr_stats,
                }
                if "metric_category" in target_slice.columns and not target_slice.empty:
                    summary_entry["metric_category"] = str(
                        target_slice["metric_category"].iloc[0]
                    )
                summary_rows.append(summary_entry)
                if n_pts:
                    point_row = joined.copy()
                    point_row["canonical"] = canonical_name
                    point_row["target_metric"] = target_name
                    if "metric_category" in target_slice.columns and not target_slice.empty:
                        point_row["metric_category"] = str(
                            target_slice["metric_category"].iloc[0]
                        )
                    point_parts.append(point_row)
        summary = pd.DataFrame(summary_rows)
        points = pd.concat(point_parts, ignore_index=True) if point_parts else pd.DataFrame()
        return summary, points

    def filter_correlation_tables(
        summary_df: pd.DataFrame,
        points_df: pd.DataFrame,
        *,
        metric_category: str | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if metric_category is None or "metric_category" not in summary_df.columns:
            return summary_df, points_df
        category_mask = summary_df["metric_category"].astype(str).eq(metric_category)
        filtered_summary = summary_df[category_mask].copy()
        if points_df.empty or "metric_category" not in points_df.columns:
            return filtered_summary, points_df
        filtered_points = points_df[
            points_df["metric_category"].astype(str).eq(metric_category)
        ].copy()
        return filtered_summary, filtered_points

    def plot_correlation_scatter_grid(
        points_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        *,
        title_prefix: str,
        canonical_order: list[str],
    ):
        if points_df.empty:
            scatter_fig, scatter_ax = plt.subplots(figsize=(8, 4))
            scatter_ax.text(0.5, 0.5, "No correlation points", ha="center", va="center")
            scatter_ax.set_axis_off()
            return scatter_fig

        available_canonicals = set(points_df["canonical"].astype(str).unique())
        canonicals = [
            name for name in canonical_order if name in available_canonicals
        ] + sorted(available_canonicals - set(canonical_order))
        targets = sorted(points_df["target_metric"].astype(str).unique())
        n_rows = len(canonicals)
        n_cols = len(targets)
        fig_w = max(2.6 * n_cols, 8.0)
        fig_h = max(2.4 * n_rows, 4.5)
        scatter_fig, scatter_axes = plt.subplots(
            n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False
        )

        legend_handles = None
        legend_labels = None
        for row_idx, canonical_name in enumerate(canonicals):
            for col_idx, target_name in enumerate(targets):
                panel_ax = scatter_axes[row_idx, col_idx]
                panel_df = points_df[
                    points_df["target_metric"].astype(str).eq(target_name)
                    & points_df["canonical"].astype(str).eq(canonical_name)
                ]
                panel_stat = summary_df[
                    summary_df["target_metric"].astype(str).eq(target_name)
                    & summary_df["canonical"].astype(str).eq(canonical_name)
                ]
                if panel_df.empty:
                    panel_ax.text(
                        0.5,
                        0.5,
                        "No data",
                        ha="center",
                        va="center",
                        transform=panel_ax.transAxes,
                    )
                    panel_ax.set_axis_off()
                    continue

                sns.scatterplot(
                    data=panel_df,
                    x="target_value",
                    y="proj_value",
                    hue="model",
                    ax=panel_ax,
                    legend=col_idx == 0 and row_idx == 0,
                    s=28,
                    alpha=0.85,
                )
                if panel_ax.legend_ is not None:
                    legend_handles, legend_labels = panel_ax.get_legend_handles_labels()
                    panel_ax.legend_.remove()

                if not panel_stat.empty:
                    stat0 = panel_stat.iloc[0]
                    n_points = int(stat0["n_points"])
                    panel_ax.text(
                        0.02,
                        0.98,
                        _format_corr_annotation(stat0),
                        transform=panel_ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=7,
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.8,
                            "edgecolor": "none",
                        },
                    )
                    panel_title = (
                        f"{target_name} (n={n_points})"
                        if row_idx == 0
                        else f"n={n_points}"
                    )
                else:
                    panel_title = target_name if row_idx == 0 else ""

                panel_ax.set_title(panel_title, fontsize=8 if row_idx == 0 else 7)
                if row_idx == n_rows - 1:
                    panel_ax.set_xlabel("reference value", fontsize=8)
                else:
                    panel_ax.set_xlabel("")
                if col_idx == 0:
                    panel_ax.set_ylabel(canonical_name, fontsize=9)
                else:
                    panel_ax.set_ylabel("")
                panel_ax.tick_params(labelsize=7)
                panel_ax.set_xlim(0, 1)
                panel_ax.set_ylim(0, 1.2)
                panel_ax.spines[["top", "right"]].set_visible(False)

        if legend_handles:
            scatter_fig.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=min(6, len(legend_labels)),
                frameon=False,
                fontsize=8,
            )
        scatter_fig.suptitle(
            f"{title_prefix}: project metrics vs reference metrics",
            y=1.06 if legend_handles else 1.02,
            fontsize=11,
        )
        scatter_fig.tight_layout()
        return scatter_fig

    def _column_point_count(plot_df: pd.DataFrame, ref_col: str, canonical_order: list[str]):
        counts = []
        for metric_name in canonical_order:
            if metric_name not in plot_df.columns:
                counts.append(0)
                continue
            counts.append(len(plot_df[[ref_col, metric_name]].dropna()))
        unique_counts = set(counts)
        if len(unique_counts) == 1:
            return counts[0]
        return None

    def _format_panel_annotation(corr_stats: dict, *, show_n: bool, n_points: int) -> str:
        annotation = _format_corr_annotation(corr_stats)
        if show_n:
            return f"{annotation}\nn={n_points}"
        return annotation

    def plot_main_correlation_figure(
        plot_df: pd.DataFrame,
        *,
        canonical_order: list[str],
        bare: bool = False,
    ):
        from matplotlib.offsetbox import AnchoredText
        from matplotlib.ticker import MultipleLocator

        _Y_AXIS_TOP = 1.15

        if plot_df.empty:
            empty_fig, empty_ax = plt.subplots(figsize=(8, 4), facecolor="white")
            empty_ax.text(0.5, 0.5, "No correlation data", ha="center", va="center")
            empty_ax.set_axis_off()
            return empty_fig

        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
                "font.size": FIGURE_4_TICK_FONT_SIZE,
                "svg.fonttype": "none",
            }
        )
        n_rows = len(canonical_order)
        n_cols = len(REFERENCE_COLUMN_SPECS)
        layout_width_in = FIGURE_4_WIDTH_MM / 25.4
        panel_width_in = layout_width_in / n_cols
        panel_height_in = panel_width_in * FIGURE_4_PANEL_ASPECT
        figure_height_in = panel_height_in * n_rows + (0.0 if bare else 0.42)
        figure, axes_grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(layout_width_in, figure_height_in),
            squeeze=False,
            facecolor="white",
        )

        column_n_lookup = {
            ref_col: _column_point_count(plot_df, ref_col, canonical_order)
            for ref_col, _ref_title in REFERENCE_COLUMN_SPECS
        }
        legend_entries: dict[str, object] = {}

        for row_idx, metric_name in enumerate(canonical_order):
            for col_idx, (ref_col, ref_title) in enumerate(REFERENCE_COLUMN_SPECS):
                plot_axis = axes_grid[row_idx, col_idx]
                if metric_name not in plot_df.columns:
                    plot_axis.set_axis_off()
                    continue

                panel_df = plot_df.dropna(subset=[ref_col, metric_name])
                if panel_df.empty:
                    plot_axis.set_axis_off()
                    continue

                for model_name in MODELS:
                    model_frame = panel_df[panel_df["model"].astype(str).eq(model_name)]
                    if model_frame.empty:
                        continue
                    style_spec = MODEL_FIGURE_STYLES[model_name]
                    scatter_artist = plot_axis.scatter(
                        model_frame[ref_col],
                        model_frame[metric_name],
                        c=style_spec["color"],
                        marker=style_spec["marker"],
                        s=30,
                        linewidths=0.6,
                        edgecolors="white",
                        label=MODEL_DISPLAY_NAMES[model_name],
                        zorder=3,
                    )
                    legend_entries.setdefault(model_name, scatter_artist)

                n_points = len(panel_df)
                corr_stats = corr_with_checks(panel_df[ref_col], panel_df[metric_name])
                shared_n = column_n_lookup[ref_col]
                show_n_in_panel = shared_n is None
                annotation_text = _format_panel_annotation(
                    corr_stats, show_n=show_n_in_panel, n_points=n_points
                )
                annotation_loc = "lower right" if row_idx == 0 else "upper left"
                anchored_text = AnchoredText(
                    annotation_text,
                    loc=annotation_loc,
                    frameon=True,
                    pad=0.2,
                    borderpad=0.25,
                    prop={
                        "size": FIGURE_4_TICK_FONT_SIZE,
                        "family": "sans-serif",
                    },
                )
                anchored_text.patch.set(
                    facecolor="white",
                    alpha=0.85,
                    edgecolor="none",
                    linewidth=0.0,
                )
                plot_axis.add_artist(anchored_text)

                is_bottom_row = row_idx == n_rows - 1
                is_left_col = col_idx == 0
                if not bare and row_idx == 0:
                    shared_n = column_n_lookup[ref_col]
                    title = (
                        f"{ref_title} (n={shared_n})"
                        if shared_n is not None
                        else ref_title
                    )
                    plot_axis.set_title(
                        title,
                        fontsize=FIGURE_4_TITLE_FONT_SIZE,
                        fontweight="bold",
                        pad=6,
                    )
                if not bare and is_bottom_row:
                    plot_axis.set_xlabel(
                        "Reference score",
                        fontsize=FIGURE_4_TITLE_FONT_SIZE,
                        fontweight="bold",
                        labelpad=3,
                    )
                else:
                    plot_axis.set_xlabel("")
                    if not is_bottom_row:
                        plot_axis.tick_params(
                            axis="x", which="both", bottom=True, labelbottom=False
                        )
                if not bare and is_left_col:
                    plot_axis.set_ylabel(
                        metric_name,
                        fontsize=FIGURE_4_TITLE_FONT_SIZE,
                        fontweight="bold",
                    )
                    plot_axis.tick_params(axis="y", labelsize=FIGURE_4_TICK_FONT_SIZE)
                elif is_left_col:
                    plot_axis.tick_params(axis="y", labelsize=FIGURE_4_TICK_FONT_SIZE)
                else:
                    plot_axis.set_ylabel("")
                    plot_axis.tick_params(
                        axis="y", which="both", left=False, labelleft=False
                    )

                plot_axis.set_xlim(0.0, 1.0)
                plot_axis.set_ylim(0.0, _Y_AXIS_TOP)
                plot_axis.yaxis.set_major_locator(MultipleLocator(0.2))
                plot_axis.xaxis.set_major_locator(MultipleLocator(0.2))
                plot_axis.tick_params(
                    axis="x",
                    which="major",
                    length=3,
                    pad=3,
                    labelsize=FIGURE_4_TICK_FONT_SIZE,
                    labelbottom=is_bottom_row,
                    bottom=True,
                )
                if is_left_col:
                    plot_axis.tick_params(axis="y", labelsize=FIGURE_4_TICK_FONT_SIZE)
                plot_axis.spines["top"].set_visible(False)
                plot_axis.spines["right"].set_visible(False)
                plot_axis.spines["bottom"].set_visible(True)
                plot_axis.spines["left"].set_visible(True)
                plot_axis.spines["bottom"].set_color("#333333")
                plot_axis.spines["left"].set_color("#333333")
                plot_axis.spines["bottom"].set_linewidth(1.2)
                plot_axis.spines["left"].set_linewidth(1.2)
                plot_axis.yaxis.grid(
                    True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0
                )
                plot_axis.xaxis.grid(False)
                plot_axis.set_axisbelow(True)

        if not bare:
            for col_idx in range(n_cols):
                bottom_axis = axes_grid[n_rows - 1, col_idx]
                if bottom_axis.xaxis.get_label().get_text():
                    bottom_axis.xaxis.set_label_coords(0.5, -0.20)

        if legend_entries:
            legend_handles = [
                legend_entries[model_name]
                for model_name in MODELS
                if model_name in legend_entries
            ]
            legend_labels = [
                MODEL_DISPLAY_NAMES[model_name]
                for model_name in MODELS
                if model_name in legend_entries
            ]
            figure.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.01 if bare else 0.085),
                ncol=len(legend_labels),
                frameon=False,
                fontsize=FIGURE_4_TICK_FONT_SIZE,
                handlelength=2.2,
                columnspacing=1.4,
            )
        if bare:
            figure.subplots_adjust(
                left=0.05,
                right=0.995,
                bottom=0.10,
                top=0.99,
                hspace=0.08,
                wspace=0.12,
            )
        else:
            figure.subplots_adjust(
                left=0.06,
                right=0.995,
                bottom=0.14,
                top=0.97,
                hspace=0.10,
                wspace=0.14,
            )
            figure.align_labels()
        return figure

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        import xml.etree.ElementTree as ET

        tree = ET.parse(svg_path)
        root = tree.getroot()
        view_box = root.get("viewBox")
        if not view_box:
            return
        _x, _y, view_width, view_height = (float(value) for value in view_box.split())
        height_mm = width_mm * view_height / view_width
        root.set("width", f"{width_mm}mm")
        root.set("height", f"{height_mm}mm")
        tree.write(svg_path)

    def export_main_correlation_figure(figure, stem: str = "main_correlation_figure") -> tuple:
        from io import BytesIO

        from PIL import Image

        slug = _slugify(stem)
        figure_stem = FIGURE_4_DIR / slug
        save_kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0,
            "facecolor": figure.get_facecolor(),
        }
        target_width_px = round(FIGURE_4_WIDTH_MM / 25.4 * FIGURE_4_EXPORT_DPI)
        png_buffer = BytesIO()
        figure.savefig(png_buffer, format="png", dpi=FIGURE_4_EXPORT_DPI, **save_kwargs)
        png_image = Image.open(png_buffer)
        target_height_px = round(png_image.height * target_width_px / png_image.width)
        png_path = figure_stem.with_suffix(".png")
        png_image.resize(
            (target_width_px, target_height_px), Image.Resampling.LANCZOS
        ).save(png_path, dpi=(FIGURE_4_EXPORT_DPI, FIGURE_4_EXPORT_DPI))

        svg_path = figure_stem.with_suffix(".svg")
        with plt.rc_context({"svg.fonttype": "path"}):
            figure.savefig(svg_path, format="svg", **save_kwargs)
        _set_svg_width_mm(svg_path, FIGURE_4_WIDTH_MM)
        return png_path, svg_path

    def compute_scib_n_cell_type_correlations(
        scib_df: pd.DataFrame, n_cell_types_lookup: dict
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Correlate each scIB metric (and bio/batch means) with n_cell_types per model."""
        if scib_df.empty or not n_cell_types_lookup:
            return pd.DataFrame(), pd.DataFrame()

        work = scib_df.copy()
        work["value_mean"] = pd.to_numeric(work["value_mean"], errors="coerce")
        work["n_cell_types"] = (
            work["dataset_key"].astype(str).map(n_cell_types_lookup)
        )
        work["n_cell_types"] = pd.to_numeric(work["n_cell_types"], errors="coerce")
        work = work.dropna(subset=["value_mean", "n_cell_types", "model", "metric_name"])
        if work.empty:
            return pd.DataFrame(), pd.DataFrame()

        has_label = "dataset_label" in work.columns
        group_cols = ["dataset_key", "model", "metric_name", "metric_category"]
        agg_map = {
            "value_mean": ("value_mean", "mean"),
            "n_cell_types": ("n_cell_types", "first"),
        }
        if has_label:
            agg_map["dataset_label"] = ("dataset_label", "first")
        metric_pts = work.groupby(group_cols, observed=True, as_index=False).agg(
            **{k: v for k, v in agg_map.items()}
        )
        if not has_label:
            metric_pts["dataset_label"] = metric_pts["dataset_key"]

        avg_rows = []
        for category, avg_name in (
            ("bio_conservation_metrics", "scIB cell type avg"),
            ("batch_correction_metrics", "scIB batch avg"),
        ):
            sub = work[work["metric_category"].astype(str).eq(category)]
            if sub.empty:
                continue
            avg_agg = {
                "value_mean": ("value_mean", "mean"),
                "n_cell_types": ("n_cell_types", "first"),
            }
            if has_label:
                avg_agg["dataset_label"] = ("dataset_label", "first")
            avg = sub.groupby(
                ["dataset_key", "model"], observed=True, as_index=False
            ).agg(**{k: v for k, v in avg_agg.items()})
            if not has_label:
                avg["dataset_label"] = avg["dataset_key"]
            avg["metric_name"] = avg_name
            avg["metric_category"] = category
            avg_rows.append(avg)

        points = pd.concat([metric_pts, *avg_rows], ignore_index=True) if avg_rows else metric_pts

        summary_rows = []
        for (model, metric_name, category), grp in points.groupby(
            ["model", "metric_name", "metric_category"], observed=True
        ):
            corr_stats = corr_with_checks(grp["n_cell_types"], grp["value_mean"])
            summary_rows.append(
                {
                    "model": model,
                    "metric_name": metric_name,
                    "metric_category": category,
                    "n_points": int(len(grp)),
                    "n_datasets": int(grp["dataset_key"].nunique()),
                    **corr_stats,
                }
            )
        # Pooled across models (same dataset can appear once per model)
        for (metric_name, category), grp in points.groupby(
            ["metric_name", "metric_category"], observed=True
        ):
            corr_stats = corr_with_checks(grp["n_cell_types"], grp["value_mean"])
            summary_rows.append(
                {
                    "model": "all_models",
                    "metric_name": metric_name,
                    "metric_category": category,
                    "n_points": int(len(grp)),
                    "n_datasets": int(grp["dataset_key"].nunique()),
                    **corr_stats,
                }
            )
        summary = pd.DataFrame(summary_rows)
        return summary, points

    def plot_scib_n_cell_type_rho_heatmap(summary_df: pd.DataFrame):
        """Spearman and Pearson heatmaps; * marks p < 0.05."""
        if summary_df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No scIB↔n_cell_types correlations", ha="center", va="center")
            ax.set_axis_off()
            return fig
        plot_df = summary_df[summary_df["model"].astype(str).ne("all_models")].copy()
        if plot_df.empty:
            plot_df = summary_df.copy()
        avg_names = ["scIB cell type avg", "scIB batch avg"]
        metric_order = [
            m
            for m in avg_names
            if m in set(plot_df["metric_name"].astype(str))
        ] + sorted(
            m
            for m in plot_df["metric_name"].astype(str).unique()
            if m not in avg_names
        )
        model_order = [m for m in MODELS if m in set(plot_df["model"].astype(str))]
        display_cols = [MODEL_DISPLAY_NAMES.get(c, c) for c in model_order]

        def _r_and_annot(r_col: str, p_col: str):
            r_mat = (
                plot_df.pivot_table(
                    index="metric_name",
                    columns="model",
                    values=r_col,
                    aggfunc="first",
                )
                .reindex(index=metric_order, columns=model_order)
            )
            p_mat = (
                plot_df.pivot_table(
                    index="metric_name",
                    columns="model",
                    values=p_col,
                    aggfunc="first",
                )
                .reindex(index=metric_order, columns=model_order)
            )
            r_mat.columns = display_cols
            p_mat.columns = display_cols
            annot = r_mat.copy().astype(object)
            for i in range(r_mat.shape[0]):
                for j in range(r_mat.shape[1]):
                    r_val = r_mat.iloc[i, j]
                    p_val = p_mat.iloc[i, j]
                    if pd.isna(r_val):
                        annot.iloc[i, j] = ""
                    else:
                        star = "*" if pd.notna(p_val) and float(p_val) < 0.05 else ""
                        annot.iloc[i, j] = f"{float(r_val):.2f}{star}"
            return r_mat, annot

        spearman_r, spearman_annot = _r_and_annot("r_spearman", "p_spearman")
        pearson_r, pearson_annot = _r_and_annot("r_pearson", "p_pearson")

        fig_w = max(12.0, 1.05 * len(display_cols) * 2 + 4.0)
        fig_h = max(3.8, 0.38 * len(metric_order) + 1.4)
        fig, axes = plt.subplots(1, 2, figsize=(fig_w, fig_h), sharey=True)
        for ax, r_mat, annot, title, cbar_label in (
            (
                axes[0],
                spearman_r,
                spearman_annot,
                "Spearman ρ vs n cell types (* p<0.05)",
                "Spearman ρ",
            ),
            (
                axes[1],
                pearson_r,
                pearson_annot,
                "Pearson r vs n cell types (* p<0.05)",
                "Pearson r",
            ),
        ):
            sns.heatmap(
                r_mat,
                ax=ax,
                cmap="RdBu_r",
                center=0,
                vmin=-1,
                vmax=1,
                annot=annot,
                fmt="",
                annot_kws={"size": 6.5},
                linewidths=0.4,
                linecolor="white",
                cbar_kws={"label": cbar_label, "shrink": 0.8},
            )
            ax.set_xlabel("model")
            ax.set_title(title, fontsize=8)
        axes[0].set_ylabel("scIB metric")
        axes[1].set_ylabel("")
        fig.suptitle("scIB vs n cell types", fontsize=9, y=1.01)
        fig.tight_layout()
        return fig

    def plot_scib_avg_vs_n_cell_types(points_df: pd.DataFrame):
        """Scatter grids for bio/batch averages vs n_cell_types, one panel per model."""
        avg_names = ("scIB cell type avg", "scIB batch avg")
        if points_df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No points", ha="center", va="center")
            ax.set_axis_off()
            return fig
        plot_df = points_df[points_df["metric_name"].isin(avg_names)].copy()
        if plot_df.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No scIB average points", ha="center", va="center")
            ax.set_axis_off()
            return fig
        models = [m for m in MODELS if m in set(plot_df["model"].astype(str))]
        fig, axes = plt.subplots(
            len(avg_names),
            len(models),
            figsize=(2.55 * max(len(models), 1), 2.7 * len(avg_names)),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for row_i, avg_name in enumerate(avg_names):
            for col_i, model in enumerate(models):
                ax = axes[row_i, col_i]
                sub = plot_df[
                    plot_df["metric_name"].eq(avg_name) & plot_df["model"].eq(model)
                ].dropna(subset=["n_cell_types", "value_mean"])
                style = MODEL_FIGURE_STYLES.get(model, {})
                ax.scatter(
                    sub["n_cell_types"],
                    sub["value_mean"],
                    s=18,
                    alpha=0.75,
                    c=style.get("color", "#4E79A7"),
                    marker=style.get("marker", "o"),
                    edgecolors="white",
                    linewidths=0.3,
                )
                corr_stats = corr_with_checks(sub["n_cell_types"], sub["value_mean"])
                annot = _format_corr_annotation(corr_stats)
                ax.text(
                    0.04,
                    0.96,
                    f"{annot}\nn={len(sub)}",
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=5.5,
                    bbox={
                        "facecolor": "white",
                        "alpha": 0.8,
                        "edgecolor": "none",
                    },
                )
                ax.set_ylim(-0.05, 1.05)
                ax.spines[["top", "right"]].set_visible(False)
                if row_i == 0:
                    ax.set_title(MODEL_DISPLAY_NAMES.get(model, model), fontsize=8)
                if row_i == len(avg_names) - 1:
                    ax.set_xlabel("n cell types", fontsize=7)
                if col_i == 0:
                    ax.set_ylabel(avg_name, fontsize=7)
                ax.tick_params(labelsize=6)
        fig.suptitle(
            "scIB averages vs n cell types (all models)", fontsize=9, y=1.01
        )
        fig.tight_layout()
        return fig

    def build_bio_vs_batch_points(
        plot_df: pd.DataFrame, bio_batch_datasets: frozenset
    ) -> pd.DataFrame:
        """One row per model×dataset with both scIB bio and batch averages."""
        if plot_df.empty or not bio_batch_datasets:
            return pd.DataFrame()
        keep_cols = [
            c
            for c in (
                "dataset_label",
                "dataset_key",
                "model",
                "scib_cell_type_avg",
                "scib_batch_avg",
            )
            if c in plot_df.columns
        ]
        out = plot_df[keep_cols].copy()
        out = out[out["dataset_key"].astype(str).isin(bio_batch_datasets)]
        out = out.dropna(subset=["scib_cell_type_avg", "scib_batch_avg", "model"])
        if out.empty:
            return out
        return out.drop_duplicates(
            ["dataset_key", "model"], keep="first"
        ).sort_values(["dataset_key", "model"], kind="stable")

    def plot_bio_vs_batch_scatter(points_df: pd.DataFrame):
        """Scatter bio conservation vs batch correction; one point per model×dataset."""
        if points_df.empty:
            fig, ax = plt.subplots(figsize=(5.5, 4.2), facecolor="white")
            ax.text(
                0.5,
                0.5,
                "No datasets with both cell-type and batch scIB scores",
                ha="center",
                va="center",
            )
            ax.set_axis_off()
            return fig

        fig, ax = plt.subplots(figsize=(5.8, 4.6), facecolor="white")
        legend_handles = []
        for model_name in MODELS:
            model_frame = points_df[points_df["model"].astype(str).eq(model_name)]
            if model_frame.empty:
                continue
            style = MODEL_FIGURE_STYLES[model_name]
            artist = ax.scatter(
                model_frame["scib_cell_type_avg"],
                model_frame["scib_batch_avg"],
                c=style["color"],
                marker=style["marker"],
                s=36,
                linewidths=0.5,
                edgecolors="white",
                label=MODEL_DISPLAY_NAMES[model_name],
                zorder=3,
            )
            legend_handles.append(artist)

        corr_stats = corr_with_checks(
            points_df["scib_cell_type_avg"], points_df["scib_batch_avg"]
        )
        n_points = len(points_df)
        n_datasets = points_df["dataset_key"].astype(str).nunique()
        ax.text(
            0.04,
            0.96,
            f"{_format_corr_annotation(corr_stats)}\n",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        ax.set_xlabel("scIB bio conservation", fontsize=8)
        ax.set_ylabel("scIB batch correction", fontsize=8)
        ax.set_title(
            f"Bio conservation vs batch correction\n n= {n_datasets} datasets x 6 methods",
            fontsize=9,
        )
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.yaxis.grid(
            True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0
        )
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        if legend_handles:
            ax.legend(
                handles=legend_handles,
                frameon=False,
                fontsize=7,
                title="Model",
                title_fontsize=7,
                loc="lower right",
            )
        fig.tight_layout()
        return fig

    def plot_bio_vs_n_cell_types_scatter(points_df: pd.DataFrame):
        """Scatter scIB bio conservation vs n cell types; one point per model×dataset."""
        if points_df.empty:
            fig, ax = plt.subplots(figsize=(5.5, 4.2), facecolor="white")
            ax.text(
                0.5,
                0.5,
                "No datasets with bio conservation and n cell types",
                ha="center",
                va="center",
            )
            ax.set_axis_off()
            return fig

        fig, ax = plt.subplots(figsize=(5.8, 4.6), facecolor="white")
        legend_handles = []
        for model_name in MODELS:
            model_frame = points_df[points_df["model"].astype(str).eq(model_name)]
            if model_frame.empty:
                continue
            style = MODEL_FIGURE_STYLES[model_name]
            artist = ax.scatter(
                model_frame["n_cell_types"],
                model_frame["scib_cell_type_avg"],
                c=style["color"],
                marker=style["marker"],
                s=36,
                linewidths=0.5,
                edgecolors="white",
                label=MODEL_DISPLAY_NAMES[model_name],
                zorder=3,
            )
            legend_handles.append(artist)

        corr_stats = corr_with_checks(
            points_df["n_cell_types"], points_df["scib_cell_type_avg"]
        )
        n_datasets = points_df["dataset_key"].astype(str).nunique()
        ax.text(
            0.04,
            0.96,
            _format_corr_annotation(corr_stats),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        ax.set_xlabel("n cell types", fontsize=8)
        ax.set_ylabel("scIB bio conservation", fontsize=8)
        ax.set_title(
            f"Bio conservation vs n cell types\n"
            f"n={n_datasets} datasets × {points_df['model'].nunique()} methods",
            fontsize=9,
        )
        ax.set_ylim(-0.05, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
        ax.yaxis.grid(
            True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0
        )
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        if legend_handles:
            ax.legend(
                handles=legend_handles,
                frameon=False,
                fontsize=7,
                title="Model",
                title_fontsize=7,
                loc="lower right",
            )
        fig.tight_layout()
        return fig

    def build_manip_vs_reference_frame(
        project_by_manip_df: pd.DataFrame,
        correlation_plot_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Join per-manipulation structure scores to reference averages."""
        if project_by_manip_df.empty or correlation_plot_df.empty:
            return pd.DataFrame()
        ref_cols = [
            c
            for c in (
                "dataset_key",
                "model",
                "scib_cell_type_avg",
                "scib_batch_avg",
                "trajectory_avg",
            )
            if c in correlation_plot_df.columns
        ]
        refs = correlation_plot_df[ref_cols].drop_duplicates(
            ["dataset_key", "model"], keep="first"
        )
        out = project_by_manip_df.merge(refs, on=["dataset_key", "model"], how="inner")
        if "dataset_label" not in out.columns and "dataset_label" in correlation_plot_df.columns:
            label_lookup = (
                correlation_plot_df[["dataset_key", "dataset_label"]]
                .drop_duplicates("dataset_key")
                .set_index("dataset_key")["dataset_label"]
            )
            out["dataset_label"] = out["dataset_key"].map(label_lookup)
        return out

    def plot_metric_manip_vs_reference(
        frame: pd.DataFrame,
        *,
        x_col: str,
        x_label: str,
        title: str,
        canonical_order: list[str],
    ):
        """Metric × manipulation scatter grid vs a reference score (colored by model)."""
        if frame.empty or x_col not in frame.columns:
            fig, ax = plt.subplots(figsize=(8, 3), facecolor="white")
            ax.text(0.5, 0.5, f"No data for {x_label}", ha="center", va="center")
            ax.set_axis_off()
            return fig

        work = frame.dropna(subset=[x_col, "proj_value", "canonical", "intervention_name"])
        metrics = [m for m in canonical_order if m in set(work["canonical"].astype(str))]
        manips = [
            m
            for m in MANIPULATION_ORDER
            if m in set(work["intervention_name"].astype(str))
        ]
        if not metrics or not manips:
            fig, ax = plt.subplots(figsize=(8, 3), facecolor="white")
            ax.text(0.5, 0.5, f"No panels for {x_label}", ha="center", va="center")
            ax.set_axis_off()
            return fig

        fig, axes = plt.subplots(
            len(metrics),
            len(manips),
            figsize=(2.55 * len(manips), 2.25 * max(len(metrics), 1)),
            sharex=True,
            sharey="row",
            squeeze=False,
            facecolor="white",
        )
        legend_handles: dict[str, object] = {}
        for row_i, canonical in enumerate(metrics):
            for col_i, manip in enumerate(manips):
                ax = axes[row_i, col_i]
                panel = work[
                    work["canonical"].astype(str).eq(canonical)
                    & work["intervention_name"].astype(str).eq(manip)
                ].copy()
                if panel.empty:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=7)
                    ax.set_axis_off()
                    continue
                panel = (
                    panel.groupby(
                        ["dataset_key", "model", x_col],
                        observed=True,
                        as_index=False,
                    )["proj_value"]
                    .mean()
                )
                for model_name in MODELS:
                    sub = panel[panel["model"].astype(str).eq(model_name)]
                    if sub.empty:
                        continue
                    style = MODEL_FIGURE_STYLES[model_name]
                    artist = ax.scatter(
                        sub[x_col],
                        sub["proj_value"],
                        c=style["color"],
                        marker=style["marker"],
                        s=22,
                        alpha=0.7,
                        linewidths=0.35,
                        edgecolors="white",
                        zorder=3,
                        label=MODEL_DISPLAY_NAMES[model_name],
                    )
                    legend_handles.setdefault(model_name, artist)
                corr_stats = corr_with_checks(panel[x_col], panel["proj_value"])
                annot = _format_corr_annotation(corr_stats)
                if annot != "r=n/a\nρ=n/a":
                    ax.text(
                        0.96,
                        0.04,
                        annot,
                        transform=ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=5.5,
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.75,
                            "edgecolor": "none",
                        },
                    )
                ax.set_ylim(-0.05, 1.05)
                ax.set_xlim(-0.05, 1.05)
                ax.yaxis.grid(
                    True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0
                )
                ax.xaxis.grid(False)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                ax.tick_params(labelsize=6)
                if row_i == 0:
                    ax.set_title(
                        MANIPULATION_DISPLAY_NAMES.get(manip, manip), fontsize=7.5
                    )
                if row_i == len(metrics) - 1:
                    ax.set_xlabel(x_label, fontsize=6.5)
                if col_i == 0:
                    ax.set_ylabel(canonical, fontsize=7)

        if legend_handles:
            fig.legend(
                [legend_handles[m] for m in MODELS if m in legend_handles],
                [
                    MODEL_DISPLAY_NAMES[m]
                    for m in MODELS
                    if m in legend_handles
                ],
                loc="upper center",
                ncol=min(6, len(legend_handles)),
                frameon=False,
                fontsize=6,
                bbox_to_anchor=(0.5, 1.06),
            )
        fig.suptitle(title, fontsize=9, y=1.08 if legend_handles else 1.02)
        fig.tight_layout()
        return fig

    return (
        attach_family,
        build_bio_vs_batch_points,
        build_correlation_plot_table,
        build_manip_vs_reference_frame,
        build_project_by_manipulation,
        build_project_overall,
        canonical_metric_order,
        compute_scib_n_cell_type_correlations,
        compute_target_correlations,
        export_main_correlation_figure,
        filter_correlation_tables,
        metric_heatmap_table,
        plot_bio_vs_batch_scatter,
        plot_bio_vs_n_cell_types_scatter,
        plot_correlation_scatter_grid,
        plot_main_correlation_figure,
        plot_metric_heatmap,
        plot_metric_manip_vs_reference,
        plot_model_performance,
        plot_scib_avg_vs_n_cell_types,
        plot_scib_n_cell_type_rho_heatmap,
        save_correlation_plot_table,
        summarize_perf_by_family,
    )


@app.cell
def _(CURATED_DATASETS_CSV, assign_dataset_labels, pd):
    curated_meta_df = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_CSV))
    curated_meta_df["dataset_key"] = curated_meta_df["dataset"].astype(str)
    curated_meta_df["n_cell_types"] = pd.to_numeric(
        curated_meta_df["n_cell_types"], errors="coerce"
    )
    curated_dataset_set = frozenset(curated_meta_df["dataset_key"])
    dataset_family_lookup = (
        curated_meta_df.set_index("dataset_key")["Meta origin"].astype(str).to_dict()
    )
    dataset_label_lookup = (
        curated_meta_df.set_index("dataset_key")["dataset_label"].astype(str).to_dict()
    )
    n_cell_types_lookup = (
        curated_meta_df.set_index("dataset_key")["n_cell_types"].to_dict()
    )
    bio_batch_dataset_set = frozenset(
        curated_meta_df.loc[
            curated_meta_df["Cell type task"].astype(bool)
            & curated_meta_df["Batch task"].astype(bool),
            "dataset_key",
        ].astype(str)
    )
    return (
        bio_batch_dataset_set,
        curated_dataset_set,
        dataset_family_lookup,
        dataset_label_lookup,
        n_cell_types_lookup,
    )


@app.cell
def _(
    ANALYSIS_ROOT,
    CANONICAL_METRIC_MAP,
    EXCLUDED_SCIB_METRICS,
    EXCLUDED_TRAJECTORY_METRICS,
    MODELS,
    REFERENCE_ROOT,
    SCIB_CATEGORIES,
    SCIB_SPACE,
    curated_dataset_set,
    evaluation_structure_nulls_parquet_path,
    np,
    pd,
):
    def _read_metrics_csv(path, dataset_key: str):
        csv_df = pd.read_csv(path)
        if csv_df.empty:
            return csv_df
        csv_df["dataset_key"] = dataset_key
        if "dataset_id" not in csv_df.columns or csv_df["dataset_id"].isna().all():
            csv_df["dataset_id"] = dataset_key
        csv_df["source_file"] = path.name
        return csv_df

    def _null_mean(values):
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        return float(arr.mean()) if arr.size else np.nan

    load_rows = []
    main_parts = []
    scib_parts = []
    traj_parts = []
    null_parts = []

    for dataset_key in sorted(curated_dataset_set):
        structure_eval = ANALYSIS_ROOT / dataset_key / "evaluation"
        reference_eval = REFERENCE_ROOT / dataset_key / "evaluation"
        n_main = 0
        n_null = 0
        n_scib = 0
        n_traj = 0

        if structure_eval.is_dir():
            for model in MODELS:
                main_path = structure_eval / f"{model}_metrics.csv"
                if main_path.is_file() and main_path.stat().st_size > 0:
                    main_parts.append(_read_metrics_csv(main_path, dataset_key))
                    n_main += 1
                nulls_path = evaluation_structure_nulls_parquet_path(
                    ANALYSIS_ROOT / dataset_key, model
                )
                if nulls_path.is_file() and nulls_path.stat().st_size > 0:
                    nframe = pd.read_parquet(
                        nulls_path,
                        columns=[
                            "intervention_id",
                            "intervention_name",
                            "metric_name",
                            "null_values",
                        ],
                    )
                    nframe["dataset_key"] = dataset_key
                    nframe["model"] = model
                    null_parts.append(nframe)
                    n_null += 1

        if reference_eval.is_dir():
            scib_paths = sorted(reference_eval.glob("*_scib_metrics.csv"))
            traj_paths = sorted(reference_eval.glob("*_trajectory_metrics.csv"))
            for scib_path in scib_paths:
                scib_parts.append(_read_metrics_csv(scib_path, dataset_key))
            for traj_path in traj_paths:
                traj_parts.append(_read_metrics_csv(traj_path, dataset_key))
            n_scib = len(scib_paths)
            n_traj = len(traj_paths)

        if n_main or n_scib or n_traj or n_null:
            load_rows.append(
                {
                    "dataset_key": dataset_key,
                    "main_csvs": n_main,
                    "null_parquets": n_null,
                    "scib_csvs": n_scib,
                    "trajectory_csvs": n_traj,
                }
            )

    load_summary_df = pd.DataFrame(load_rows)
    main_raw_df = pd.concat(main_parts, ignore_index=True) if main_parts else pd.DataFrame()
    scib_raw_df = pd.concat(scib_parts, ignore_index=True) if scib_parts else pd.DataFrame()
    trajectory_raw_df = (
        pd.concat(traj_parts, ignore_index=True) if traj_parts else pd.DataFrame()
    )

    if not main_raw_df.empty and null_parts:
        nulls_raw = pd.concat(null_parts, ignore_index=True)
        nulls_raw = nulls_raw[
            nulls_raw["metric_name"].astype(str).isin(CANONICAL_METRIC_MAP)
            & ~nulls_raw["intervention_name"].astype(str).eq("reference")
        ].copy()
        nulls_raw["null_mean"] = nulls_raw["null_values"].map(_null_mean)
        nulls_agg = (
            nulls_raw.groupby(
                [
                    "dataset_key",
                    "model",
                    "metric_name",
                    "intervention_id",
                    "intervention_name",
                ],
                observed=True,
                as_index=False,
            ).agg(null_mean=("null_mean", "mean"))
        )
        main_raw_df = main_raw_df.merge(
            nulls_agg,
            on=[
                "dataset_key",
                "model",
                "metric_name",
                "intervention_id",
                "intervention_name",
            ],
            how="left",
        )
        obs = pd.to_numeric(main_raw_df["value_mean"], errors="coerce")
        mu = pd.to_numeric(main_raw_df["null_mean"], errors="coerce")
        structure_mask = (
            main_raw_df["metric_name"].astype(str).isin(CANONICAL_METRIC_MAP)
            & main_raw_df["space"].astype(str).eq("embedding")
        )
        main_raw_df["null_corr"] = np.where(
            structure_mask & np.isfinite(obs) & np.isfinite(mu) & (mu < 1.0),
            (obs - mu) / (1.0 - mu),
            np.nan,
        )
    elif not main_raw_df.empty:
        main_raw_df["null_corr"] = np.nan
        main_raw_df["null_mean"] = np.nan

    if not scib_raw_df.empty:
        scib_raw_df["value_mean"] = pd.to_numeric(scib_raw_df["value_mean"], errors="coerce")
        scib_raw_df = scib_raw_df[
            scib_raw_df["metric_category"].isin(SCIB_CATEGORIES)
            & scib_raw_df["space"].astype(str).eq(SCIB_SPACE)
            & ~scib_raw_df["metric_name"].astype(str).isin(EXCLUDED_SCIB_METRICS)
        ].dropna(subset=["value_mean"])

    if not trajectory_raw_df.empty:
        trajectory_raw_df["value_mean"] = pd.to_numeric(
            trajectory_raw_df["value_mean"], errors="coerce"
        )
        trajectory_raw_df = trajectory_raw_df[
            ~trajectory_raw_df["metric_name"].astype(str).isin(EXCLUDED_TRAJECTORY_METRICS)
        ].dropna(subset=["value_mean"])
    return load_summary_df, main_raw_df, scib_raw_df, trajectory_raw_df


@app.cell
def _(
    attach_family,
    build_project_overall,
    dataset_family_lookup,
    dataset_label_lookup,
    main_raw_df,
    scib_raw_df,
    trajectory_raw_df,
):
    project_overall_df = build_project_overall(main_raw_df)
    project_family_df = attach_family(
        project_overall_df, dataset_family_lookup, dataset_label_lookup
    )
    scib_family_df = attach_family(scib_raw_df, dataset_family_lookup, dataset_label_lookup)
    trajectory_family_df = attach_family(
        trajectory_raw_df, dataset_family_lookup, dataset_label_lookup
    )
    return project_family_df, scib_family_df, trajectory_family_df


@app.cell(hide_code=True)
def _(
    dataset_label_lookup,
    load_summary_df,
    main_raw_df,
    mo,
    scib_raw_df,
    trajectory_raw_df,
):
    load_summary_display_df = load_summary_df.copy()
    if not load_summary_display_df.empty:
        load_summary_display_df["dataset_label"] = load_summary_display_df[
            "dataset_key"
        ].map(dataset_label_lookup)
        cols = [
            "dataset_label",
            "dataset_key",
            "main_csvs",
            "null_parquets",
            "scib_csvs",
            "trajectory_csvs",
        ]
        load_summary_display_df = load_summary_display_df[
            [c for c in cols if c in load_summary_display_df.columns]
        ]
    n_null_corr = (
        int(main_raw_df["null_corr"].notna().sum())
        if not main_raw_df.empty and "null_corr" in main_raw_df.columns
        else 0
    )
    mo.vstack(
        [
            mo.md(
                f"""
            ## Loaded outputs
            - datasets discovered: **{len(load_summary_df)}**
            - structure metric rows (`6.3-analysis`): **{len(main_raw_df):,}**
            - null-corrected structure rows: **{n_null_corr:,}**
            - scIB rows (`6-analysis`): **{len(scib_raw_df):,}**
            - trajectory rows (`6-analysis`): **{len(trajectory_raw_df):,}**
            """
            ),
            load_summary_display_df,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 1) Model performance on scIB and trajectory metrics
    """)
    return


@app.cell
def _(
    plot_model_performance,
    scib_family_df,
    summarize_perf_by_family,
    trajectory_family_df,
):
    scib_perf_df = summarize_perf_by_family(scib_family_df)
    traj_perf_df = summarize_perf_by_family(trajectory_family_df)
    perf_fig = plot_model_performance(scib_perf_df, traj_perf_df)
    perf_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2) scIB metrics then correlation plots
    """)
    return


@app.cell
def _(metric_heatmap_table, plot_metric_heatmap, scib_family_df):
    scib_heat_df = metric_heatmap_table(scib_family_df)
    scib_heatmap_fig = plot_metric_heatmap(
        scib_heat_df, title="scIB metrics by dataset/model", cmap="viridis"
    )
    scib_heatmap_fig
    return


@app.cell
def _(compute_target_correlations, project_family_df, scib_family_df):
    scib_corr_summary_df, scib_corr_points_df = compute_target_correlations(
        project_family_df, scib_family_df
    )
    return scib_corr_points_df, scib_corr_summary_df


@app.cell
def _(
    canonical_metric_order,
    filter_correlation_tables,
    mo,
    plot_correlation_scatter_grid,
    scib_corr_points_df,
    scib_corr_summary_df,
):
    scib_bio_summary_df, scib_bio_points_df = filter_correlation_tables(
        scib_corr_summary_df,
        scib_corr_points_df,
        metric_category="bio_conservation_metrics",
    )
    scib_batch_summary_df, scib_batch_points_df = filter_correlation_tables(
        scib_corr_summary_df,
        scib_corr_points_df,
        metric_category="batch_correction_metrics",
    )
    scib_bio_scatter_fig = plot_correlation_scatter_grid(
        scib_bio_points_df,
        scib_bio_summary_df,
        title_prefix="scIB cell type",
        canonical_order=canonical_metric_order,
    )
    scib_batch_scatter_fig = plot_correlation_scatter_grid(
        scib_batch_points_df,
        scib_batch_summary_df,
        title_prefix="scIB batch",
        canonical_order=canonical_metric_order,
    )
    mo.vstack([scib_bio_scatter_fig, scib_batch_scatter_fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2b) scIB vs n cell types (possible confounder)

    scIB bio metrics reward recovering annotated cell-type structure, so atlases with
    more types can look "easier" or systematically different. Below: Spearman ρ of each
    scIB metric (and bio/batch averages) vs **n cell types**, for every model, plus
    scatters for the averages.
    """)
    return


@app.cell
def _(
    MODEL_DISPLAY_NAMES,
    compute_scib_n_cell_type_correlations,
    mo,
    n_cell_types_lookup,
    plot_scib_avg_vs_n_cell_types,
    plot_scib_n_cell_type_rho_heatmap,
    scib_family_df,
):
    scib_nt_summary_df, scib_nt_points_df = compute_scib_n_cell_type_correlations(
        scib_family_df, n_cell_types_lookup
    )
    scib_nt_rho_fig = plot_scib_n_cell_type_rho_heatmap(scib_nt_summary_df)
    scib_nt_scatter_fig = plot_scib_avg_vs_n_cell_types(scib_nt_points_df)

    # Compact readout: averages only, including pooled all_models
    avg_summary = scib_nt_summary_df[
        scib_nt_summary_df["metric_name"]
        .astype(str)
        .isin(["scIB cell type avg", "scIB batch avg"])
    ].copy()
    if not avg_summary.empty:
        avg_summary["model_display"] = avg_summary["model"].map(
            lambda m: MODEL_DISPLAY_NAMES.get(m, m)
        )
        avg_display = (
            avg_summary[
                [
                    "model_display",
                    "metric_name",
                    "n_datasets",
                    "r_spearman",
                    "p_spearman",
                    "r_pearson",
                    "p_pearson",
                ]
            ]
            .sort_values(["metric_name", "model_display"])
            .round(3)
        )
    else:
        avg_display = avg_summary

    mo.vstack(
        [
            mo.md("### Spearman / Pearson ρ heatmaps (* = p<0.05)"),
            scib_nt_rho_fig,
            mo.md("### Bio / batch averages vs n cell types"),
            scib_nt_scatter_fig,
            mo.md("### Average correlations (including pooled `all_models`)"),
            avg_display,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3) trajectory metrics then correlation plots
    """)
    return


@app.cell
def _(compute_target_correlations, project_family_df, trajectory_family_df):
    traj_corr_summary_df, traj_corr_points_df = compute_target_correlations(
        project_family_df, trajectory_family_df
    )
    return traj_corr_points_df, traj_corr_summary_df


@app.cell
def _(
    canonical_metric_order,
    plot_correlation_scatter_grid,
    traj_corr_points_df,
    traj_corr_summary_df,
):
    traj_scatter_fig = plot_correlation_scatter_grid(
        traj_corr_points_df,
        traj_corr_summary_df,
        title_prefix="Trajectory",
        canonical_order=canonical_metric_order,
    )
    traj_scatter_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4) Export correlation plot data
    """)
    return


@app.cell
def _(
    build_correlation_plot_table,
    canonical_metric_order,
    mo,
    project_family_df,
    save_correlation_plot_table,
    scib_family_df,
    trajectory_family_df,
):
    correlation_plot_df = build_correlation_plot_table(
        project_family_df,
        scib_family_df,
        trajectory_family_df,
        canonical_order=canonical_metric_order,
    )
    correlation_plot_path = save_correlation_plot_table(correlation_plot_df)
    mo.vstack(
        [
            mo.md(f"Saved correlation plot table to `{correlation_plot_path}`"),
            correlation_plot_df,
        ]
    )
    return (correlation_plot_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5) Main figure

    4×3 scatter grid at 12 cm width (Arial 5–6 pt, Tableau Colorblind 10 model colors).
    Full and bare versions export to `figures/figure_4/`.
    """)
    return


@app.cell
def _(
    canonical_metric_order,
    correlation_plot_df,
    export_main_correlation_figure,
    mo,
    plot_main_correlation_figure,
):
    main_correlation_fig = plot_main_correlation_figure(
        correlation_plot_df,
        canonical_order=canonical_metric_order,
        bare=False,
    )
    main_correlation_bare_fig = plot_main_correlation_figure(
        correlation_plot_df,
        canonical_order=canonical_metric_order,
        bare=True,
    )
    main_png_path, main_svg_path = export_main_correlation_figure(
        main_correlation_fig, stem="main_correlation_figure"
    )
    bare_png_path, bare_svg_path = export_main_correlation_figure(
        main_correlation_bare_fig, stem="main_correlation_figure_bare"
    )
    mo.vstack(
        [
            mo.md(
                f"Saved full figure to `{main_png_path}` and `{main_svg_path}`; "
                f"bare figure to `{bare_png_path}` and `{bare_svg_path}`"
            ),
            main_correlation_fig,
            main_correlation_bare_fig,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6) Bio conservation vs batch correction

    Datasets flagged for both **Cell type task** and **Batch task** in
    `data/test-datasets.csv`. Each point is one model×dataset pair using the
    mean of scIB bio-conservation metrics vs the mean of batch-correction
    metrics (same averages as the main figure).
    """)
    return


@app.cell
def _(
    bio_batch_dataset_set,
    build_bio_vs_batch_points,
    correlation_plot_df,
    mo,
    plot_bio_vs_batch_scatter,
):
    bio_batch_points_df = build_bio_vs_batch_points(
        correlation_plot_df, bio_batch_dataset_set
    )
    bio_vs_batch_fig = plot_bio_vs_batch_scatter(bio_batch_points_df)
    _n_ds = (
        int(bio_batch_points_df["dataset_key"].nunique())
        if not bio_batch_points_df.empty
        else 0
    )
    _n_pts = len(bio_batch_points_df)
    _caption = (
        f"**Figure.** Relationship between scIB bio conservation and batch "
        f"correction across embedding models. Each point is one model×dataset "
        f"pair ({_n_pts} points; {_n_ds} curated datasets that provide both "
        "cell-type and batch labels). The *x*-axis is the mean of scIB "
        "bio-conservation metrics and the *y*-axis is the mean of scIB "
        "batch-correction metrics on the reference embedding (same averages "
        "as in the main correlation figure). Points are coloured and shaped "
        "by model (PCA, scGPT, Geneformer, scFoundation, SCimilarity, "
        "scConcept). Pearson *r* and Spearman ρ (inset) summarise the "
        "association across all model×dataset points."
    )
    mo.vstack(
        [
            bio_vs_batch_fig,
            mo.md(_caption),
            bio_batch_points_df,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6b) Bio conservation vs n cell types

    Pooled scatter over curated datasets with cell-type scIB scores. Each point is
    one model×dataset; *x* = `n_cell_types` from `data/test-datasets.csv`,
    *y* = mean scIB bio-conservation score.
    """)
    return


@app.cell
def _(
    FIGURE_4_DIR,
    FIGURE_4_EXPORT_DPI,
    correlation_plot_df,
    mo,
    n_cell_types_lookup,
    pd,
    plot_bio_vs_n_cell_types_scatter,
):
    bio_vs_nt_points_df = correlation_plot_df.dropna(
        subset=["scib_cell_type_avg", "model", "dataset_key"]
    ).copy()
    bio_vs_nt_points_df["n_cell_types"] = (
        bio_vs_nt_points_df["dataset_key"].astype(str).map(n_cell_types_lookup)
    )
    bio_vs_nt_points_df["n_cell_types"] = pd.to_numeric(
        bio_vs_nt_points_df["n_cell_types"], errors="coerce"
    )
    bio_vs_nt_points_df = bio_vs_nt_points_df.dropna(subset=["n_cell_types"])
    bio_vs_nt_points_df = bio_vs_nt_points_df.drop_duplicates(
        ["dataset_key", "model"], keep="first"
    ).sort_values(["dataset_key", "model"], kind="stable")

    bio_vs_nt_fig = plot_bio_vs_n_cell_types_scatter(bio_vs_nt_points_df)
    _n_ds = (
        int(bio_vs_nt_points_df["dataset_key"].nunique())
        if not bio_vs_nt_points_df.empty
        else 0
    )
    _n_pts = len(bio_vs_nt_points_df)
    _png = FIGURE_4_DIR / "bio_conservation_vs_n_cell_types.png"
    FIGURE_4_DIR.mkdir(parents=True, exist_ok=True)
    bio_vs_nt_fig.savefig(
        _png,
        format="png",
        dpi=FIGURE_4_EXPORT_DPI,
        bbox_inches="tight",
        pad_inches=0.05,
        facecolor=bio_vs_nt_fig.get_facecolor(),
    )
    _caption = (
        f"**Figure.** scIB bio conservation versus number of annotated cell "
        f"types. Each point is one model×dataset pair ({_n_pts} points; "
        f"{_n_ds} curated datasets with cell-type labels). The *x*-axis is "
        "`n_cell_types` from the curated dataset table; the *y*-axis is the "
        "mean of scIB bio-conservation metrics on the reference embedding. "
        "Points are coloured and shaped by model (PCA, scGPT, Geneformer, "
        "scFoundation, SCimilarity, scConcept). Pearson *r* and Spearman ρ "
        "with *p*-values (inset) summarise the association across all "
        "model×dataset points."
    )
    mo.vstack(
        [
            mo.md(f"Saved `{_png}`."),
            bio_vs_nt_fig,
            mo.md(_caption),
            bio_vs_nt_points_df[
                [
                    c
                    for c in (
                        "dataset_label",
                        "dataset_key",
                        "model",
                        "n_cell_types",
                        "scib_cell_type_avg",
                    )
                    if c in bio_vs_nt_points_df.columns
                ]
            ],
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 7) Distortion metrics vs bio / batch / trajectory

    Metric × manipulation grids (null-corrected distortion scores on *y*).
    Within each manipulation, scores are **averaged over strengths**.
    Each point is one model×dataset; colour/marker encode the model.
    Three figures use scIB bio conservation, scIB batch correction, and
    trajectory averages as the *x*-axis.
    """)
    return


@app.cell
def _(
    FIGURE_4_DIR,
    FIGURE_4_EXPORT_DPI,
    attach_family,
    build_manip_vs_reference_frame,
    build_project_by_manipulation,
    canonical_metric_order,
    correlation_plot_df,
    dataset_family_lookup,
    dataset_label_lookup,
    main_raw_df,
    mo,
    plot_metric_manip_vs_reference,
):
    project_by_manip_df = attach_family(
        build_project_by_manipulation(main_raw_df),
        dataset_family_lookup,
        dataset_label_lookup,
    )
    manip_vs_ref_df = build_manip_vs_reference_frame(
        project_by_manip_df, correlation_plot_df
    )
    _REF_FIGS = (
        (
            "scib_cell_type_avg",
            "scIB bio conservation",
            "Distortion metrics vs. scIB bio conservation",
            "distortion_vs_scib_bio",
            (
                "**Figure.** Distortion metrics versus scIB bio conservation. "
                "Each panel shows one distortion metric (rows: Local RNX, Global "
                "RNX, DistCorr, Leiden ARI) under one controlled manipulation "
                "(columns: downsampling, gene dropout, Poisson resampling, local "
                "smoothing). The *y*-axis is the null-corrected distortion score, "
                "averaged over manipulation strengths; the *x*-axis is the mean "
                "of scIB bio-conservation metrics on the reference embedding. "
                "Each point is one model×dataset pair (datasets with cell-type "
                "labels); colour and marker encode the embedding model (PCA, "
                "scGPT, Geneformer, scFoundation, SCimilarity, scConcept). "
                "Insets report Pearson *r* and Spearman ρ with *p*-values across "
                "all model×dataset points in the panel."
            ),
        ),
        (
            "scib_batch_avg",
            "scIB batch correction",
            "Distortion metrics vs. scIB batch correction",
            "distortion_vs_scib_batch",
            (
                "**Figure.** Distortion metrics versus scIB batch correction. "
                "Same metric × manipulation layout as above. The *y*-axis is the "
                "null-corrected distortion score averaged over strengths within "
                "each manipulation; the *x*-axis is the mean of scIB "
                "batch-correction metrics on the reference embedding. Points are "
                "model×dataset pairs on datasets with batch labels; colour and "
                "marker encode the embedding model. Insets report Pearson *r* "
                "and Spearman ρ with *p*-values for each panel."
            ),
        ),
        (
            "trajectory_avg",
            "Trajectory",
            "Distortion metrics vs. trajectory score",
            "distortion_vs_trajectory",
            (
                "**Figure.** Distortion metrics versus trajectory score. Same "
                "metric × manipulation layout as above. The *y*-axis is the "
                "null-corrected distortion score averaged over strengths within "
                "each manipulation; the *x*-axis is the mean trajectory metric "
                "on the reference embedding. Points are model×dataset pairs on "
                "trajectory-labelled datasets; colour and marker encode the "
                "embedding model. Insets report Pearson *r* and Spearman ρ with "
                "*p*-values for each panel."
            ),
        ),
    )
    FIGURE_4_DIR.mkdir(parents=True, exist_ok=True)
    _blocks = []
    _saved_paths = []
    for _x_col, _x_lab, _title, _stem, _caption in _REF_FIGS:
        _fig = plot_metric_manip_vs_reference(
            manip_vs_ref_df,
            x_col=_x_col,
            x_label=_x_lab,
            title=_title,
            canonical_order=canonical_metric_order,
        )
        _png_path = (FIGURE_4_DIR / _stem).with_suffix(".png")
        _fig.savefig(
            _png_path,
            format="png",
            dpi=FIGURE_4_EXPORT_DPI,
            bbox_inches="tight",
            pad_inches=0.05,
            facecolor=_fig.get_facecolor(),
        )
        _saved_paths.append(_png_path)
        _n = (
            int(
                manip_vs_ref_df.dropna(subset=[_x_col, "proj_value"])[
                    ["dataset_key", "model"]
                ]
                .drop_duplicates()
                .shape[0]
            )
            if not manip_vs_ref_df.empty and _x_col in manip_vs_ref_df.columns
            else 0
        )
        _blocks.extend(
            [
                mo.md(f"### {_title}"),
                mo.md(
                    f"{_n} model×dataset pairs with both scores. "
                    f"Saved `{_png_path}`."
                ),
                _fig,
                mo.md(_caption),
            ]
        )
    mo.vstack(_blocks)
    return


if __name__ == "__main__":
    app.run()
