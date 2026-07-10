import marimo

__generated_with = "0.23.5"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # scIB and trajectory validation

      Curated datasets only (`data/test-datasets.csv`), loaded from `6-analysis`.
      No scIB composites; all metrics aggregated by mean. One CSV export for correlation plot data.

      **Marimo note:** each variable can be defined in only one cell (reactive DAG).
      Shared logic lives in helper functions; downstream cells call them without redefining
      the same names.
    """)
    return


@app.cell
def _():
    import sys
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

    ANALYSIS_ROOT = Path("/vault/amoneim/scfm-controlled-manipulations/6-analysis")
    CURATED_DATASETS_CSV = REPO_ROOT / "data" / "test-datasets.csv"
    FIGURE_4_DIR = REPO_ROOT / "figures" / "figure_4"
    FIGURE_4_DIR.mkdir(parents=True, exist_ok=True)

    PROJECT_SPACE = "embedding"
    SCIB_SPACE = "embedding_reference"
    SCIB_CATEGORIES = ("bio_conservation_metrics", "batch_correction_metrics")
    EXCLUDED_SCIB_METRICS = {
        "nmi_ari_cluster_labels_kmeans_ari",
        "nmi_ari_cluster_labels_kmeans_nmi",
    }
    EXCLUDED_TRAJECTORY_METRICS = {"frac_connected"}
    EXCLUDED_INTERVENTIONS = {"reference"}
    MIN_CORR_POINTS = 4

    CANONICAL_METRIC_MAP = {
        "distcorr": "DistCorr",
        "viscore_local_sp": "Local RNX",
        "viscore_global_sp": "Global RNX",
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
    REFERENCE_COLUMN_SPECS = (
        ("scib_cell_type_avg", "scIB cell type"),
        ("scib_batch_avg", "scIB batch"),
        ("trajectory_avg", "Trajectory"),
    )
    FIGURE_FONT_SIZE = 8
    FIGURE_4_TITLE_FONT_SIZE = 8
    FIGURE_4_WIDTH_MM = 165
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
        FIGURE_4_TITLE_FONT_SIZE,
        FIGURE_4_WIDTH_MM,
        FIGURE_FONT_SIZE,
        MIN_CORR_POINTS,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_FIGURE_STYLES,
        PROJECT_SPACE,
        REFERENCE_COLUMN_SPECS,
        SCIB_CATEGORIES,
        SCIB_SPACE,
        assign_dataset_labels,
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
    FIGURE_4_TITLE_FONT_SIZE,
    FIGURE_4_WIDTH_MM,
    FIGURE_FONT_SIZE,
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
        work["value_mean"] = pd.to_numeric(work["value_mean"], errors="coerce")
        work = work.dropna(subset=["value_mean"])
        if "intervention_name" not in work.columns:
            work["intervention_name"] = "all"
        per_manip = (
            work.groupby(
                ["dataset_key", "dataset_id", "model", "canonical", "intervention_name"],
                observed=True,
            )["value_mean"]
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
                "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial", "sans-serif"],
                "font.size": FIGURE_FONT_SIZE,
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
                        "size": FIGURE_FONT_SIZE,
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
                        fontsize=FIGURE_FONT_SIZE,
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
                        fontsize=FIGURE_FONT_SIZE,
                        fontweight="bold",
                    )
                    plot_axis.tick_params(axis="y", labelsize=FIGURE_FONT_SIZE)
                elif is_left_col:
                    plot_axis.tick_params(axis="y", labelsize=FIGURE_FONT_SIZE)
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
                    labelsize=FIGURE_FONT_SIZE,
                    labelbottom=is_bottom_row,
                    bottom=True,
                )
                if is_left_col:
                    plot_axis.tick_params(axis="y", labelsize=FIGURE_FONT_SIZE)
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
                fontsize=FIGURE_FONT_SIZE,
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

    return (
        attach_family,
        build_correlation_plot_table,
        build_project_overall,
        canonical_metric_order,
        compute_target_correlations,
        export_main_correlation_figure,
        filter_correlation_tables,
        metric_heatmap_table,
        plot_correlation_scatter_grid,
        plot_main_correlation_figure,
        plot_metric_heatmap,
        plot_model_performance,
        save_correlation_plot_table,
        summarize_perf_by_family,
    )


@app.cell
def _(CURATED_DATASETS_CSV, assign_dataset_labels, pd):
    curated_meta_df = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_CSV))
    curated_meta_df["dataset_key"] = curated_meta_df["dataset"].astype(str)
    curated_dataset_set = frozenset(curated_meta_df["dataset_key"])
    dataset_family_lookup = (
        curated_meta_df.set_index("dataset_key")["Meta origin"].astype(str).to_dict()
    )
    dataset_label_lookup = (
        curated_meta_df.set_index("dataset_key")["dataset_label"].astype(str).to_dict()
    )
    return curated_dataset_set, dataset_family_lookup, dataset_label_lookup


@app.cell
def _(
    ANALYSIS_ROOT,
    EXCLUDED_SCIB_METRICS,
    EXCLUDED_TRAJECTORY_METRICS,
    SCIB_CATEGORIES,
    SCIB_SPACE,
    curated_dataset_set,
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

    load_rows = []
    main_parts = []
    scib_parts = []

    if ANALYSIS_ROOT.is_dir():
        for ds_dir in sorted(ANALYSIS_ROOT.iterdir()):
            if not ds_dir.is_dir() or ds_dir.name.startswith("."):
                continue
            dataset_key = ds_dir.name
            if dataset_key not in curated_dataset_set:
                continue
            eval_dir = ds_dir / "evaluation"
            if not eval_dir.is_dir():
                continue

            main_paths = sorted(
                p for p in eval_dir.glob("*_metrics.csv") if "_scib_metrics" not in p.stem
            )
            scib_paths = sorted(eval_dir.glob("*_scib_metrics.csv"))

            for main_path in main_paths:
                main_parts.append(_read_metrics_csv(main_path, dataset_key))
            for scib_path in scib_paths:
                scib_parts.append(_read_metrics_csv(scib_path, dataset_key))

            load_rows.append(
                {
                    "dataset_key": dataset_key,
                    "main_csvs": len(main_paths),
                    "scib_csvs": len(scib_paths),
                }
            )

    load_summary_df = pd.DataFrame(load_rows)
    main_raw_df = pd.concat(main_parts, ignore_index=True) if main_parts else pd.DataFrame()
    scib_raw_df = pd.concat(scib_parts, ignore_index=True) if scib_parts else pd.DataFrame()

    if not scib_raw_df.empty:
        scib_raw_df["value_mean"] = pd.to_numeric(scib_raw_df["value_mean"], errors="coerce")
        scib_raw_df = scib_raw_df[
            scib_raw_df["metric_category"].isin(SCIB_CATEGORIES)
            & scib_raw_df["space"].astype(str).eq(SCIB_SPACE)
            & ~scib_raw_df["metric_name"].astype(str).isin(EXCLUDED_SCIB_METRICS)
        ].dropna(subset=["value_mean"])

    trajectory_regex = "trajectory|lineage|pseudotime|kendall|f1_branches"
    trajectory_raw_df = pd.DataFrame()
    if not main_raw_df.empty:
        traj_mask = (
            main_raw_df.get("metric_category", pd.Series(index=main_raw_df.index, dtype=object))
            .astype(str)
            .str.contains("trajectory", case=False, na=False)
            | main_raw_df["metric_name"].astype(str).str.contains(
                trajectory_regex, case=False, na=False
            )
        )
        trajectory_raw_df = main_raw_df[traj_mask].copy()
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
        load_summary_display_df = load_summary_display_df[
            ["dataset_label", "dataset_key", "main_csvs", "scib_csvs"]
        ]
    mo.vstack(
        [
            mo.md(
                f"""
            ## Loaded outputs
            - datasets discovered: **{len(load_summary_df)}**
            - main metric rows: **{len(main_raw_df):,}**
            - scIB rows: **{len(scib_raw_df):,}**
            - trajectory rows: **{len(trajectory_raw_df):,}**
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

    4×3 scatter grid at 16.5 cm width (8 pt Roboto, Tableau Colorblind 10 model colors).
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


if __name__ == "__main__":
    app.run()
