import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Metric stability vs dataset size

    1. **Single manipulation** — metric vs subsample size for one intervention setting.
    2. **Summary tables** — per-curve convergence *n* across all manipulations.
    3. **CV across subsample sizes** — median cross-seed CV by atlas (raw per-curve CV exported to CSV).
    4. **Metric stabilization** — per-curve stabilization subsample size by atlas; combined CV + stabilization figure exported to `figures/figure_2`.
    """)
    return


@app.cell
def _():
    import sys
    from pathlib import Path

    import anndata as ad
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns

    REPO_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO_ROOT))
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "lib"))
    from cellcount_sweep import (
        CV_THRESHOLD,
        DEFAULT_ATLASES,
        DEFAULT_CELL_COUNTS,
        discover_runs_from_processed,
    )

    FIGURE_FONT_SIZE = 8
    FIGURE_EXPORT_DPI = 300
    STABILITY_FIGURE_WIDTH_MM = 165
    STABILITY_FIGURE_PANEL_ASPECT = 2.0 / 2.6
    STABILITY_BARE_X_TICKS = (2000, 5000, 10000, 15000, 20000)
    SUBSAMPLE_X_TICKS = (0, 5000, 10000, 15000, 20000)
    SUBSAMPLE_X_RIGHT_PAD = 1500
    CV_STABILIZATION_FIGURE_ASPECT = 0.42
    CONVERGENCE_ROW_PITCH = 0.68
    CONVERGENCE_JITTER_WIDTH = 0.38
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
            "savefig.dpi": FIGURE_EXPORT_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    VAULT = Path("/vault/amoneim/scfm-controlled-manipulations/archive")
    SIZE_SWEEP_ROOT = VAULT / "size_sweep" / "processed_size_sweep"
    FIGURE_2_DIR = REPO_ROOT / "figures" / "figure_2"

    ATLAS_DISPLAY_NAMES = {
        "arterial": "Arterial",
        "brain": "Brain",
        "immune": "Immune",
        "lung": "Lung",
        "retina": "Retina",
        "tabula_sapiens": "Tabula Sapiens",
    }

    SWEEP_ATLASES = DEFAULT_ATLASES
    ATLAS_COLORS = {
        atlas: TABLEAU_COLORBLIND10[idx % len(TABLEAU_COLORBLIND10)]
        for idx, atlas in enumerate(SWEEP_ATLASES)
    }
    _ATLAS_MARKER_SHAPES = ("o", "s", "D", "^", "v", "P")
    ATLAS_MARKERS = {
        atlas: _ATLAS_MARKER_SHAPES[idx % len(_ATLAS_MARKER_SHAPES)]
        for idx, atlas in enumerate(SWEEP_ATLASES)
    }
    CELL_COUNTS = DEFAULT_CELL_COUNTS
    SWEEP_MODEL = "scimilarity"
    METRIC_SPACE = "embedding"

    INTERVENTION_NAME = "gene_dropout"
    INTERVENTION_PARAM_VALUE = "0.4"  # None = all param values for INTERVENTION_NAME

    PARAM_KEYS = {
        "downsample": "fraction",
        "gene_dropout": "dropout_rate",
        "local_smoothing": "k",
        "poisson_resampling": "iterations",
        "gene_shuffle": "variant",
    }

    STABILITY_PANELS = (
        {
            "metric_name": "distcorr",
            "metric_category": "structure_metrics",
            "label": "Distance correlation",
            "ylim": (0.0, 1.0),
        },
        {
            "metric_name": "viscore_local_sp",
            "metric_category": "structure_metrics",
            "label": "Local SP",
            "ylim": (0.0, 1.0),
        },
        {
            "metric_name": "viscore_global_sp",
            "metric_category": "structure_metrics",
            "label": "Global SP",
            "ylim": (0.0, 1.0),
        },
        {
            "metric_name": "leiden_ari",
            "metric_category": "clustering_metrics",
            "label": "Leiden ARI",
            "ylim": (-1.0, 1.0),
            "avg_resolutions": True,
        },
    )

    METRIC_CONVERGENCE_TOLERANCE = {
        "distcorr": 0.05,
        "viscore_local_sp": 0.05,
        "viscore_global_sp": 0.05,
        "leiden_ari": 0.05,
    }

    CV_CSV_PATH = FIGURE_2_DIR / "cv_across_subsample_sizes.csv"
    CONVERGENCE_CSV_PATH = FIGURE_2_DIR / "metric_stabilization.csv"
    STABILITY_FIGURE_STEM = FIGURE_2_DIR / "single_manipulation_stability"
    STABILITY_BARE_FIGURE_STEM = FIGURE_2_DIR / "single_manipulation_stability_bare"
    STABILITY_CSV_PATH = FIGURE_2_DIR / "single_manipulation_stability.csv"
    CV_STABILIZATION_BARE_FIGURE_STEM = FIGURE_2_DIR / "cv_and_stabilization_bare"
    return (
        ATLAS_COLORS,
        ATLAS_DISPLAY_NAMES,
        ATLAS_MARKERS,
        CELL_COUNTS,
        CONVERGENCE_CSV_PATH,
        CONVERGENCE_JITTER_WIDTH,
        CONVERGENCE_ROW_PITCH,
        CV_CSV_PATH,
        CV_STABILIZATION_BARE_FIGURE_STEM,
        CV_STABILIZATION_FIGURE_ASPECT,
        CV_THRESHOLD,
        FIGURE_2_DIR,
        FIGURE_EXPORT_DPI,
        FIGURE_FONT_SIZE,
        INTERVENTION_NAME,
        INTERVENTION_PARAM_VALUE,
        METRIC_CONVERGENCE_TOLERANCE,
        METRIC_SPACE,
        PARAM_KEYS,
        Path,
        SIZE_SWEEP_ROOT,
        STABILITY_BARE_FIGURE_STEM,
        STABILITY_BARE_X_TICKS,
        STABILITY_CSV_PATH,
        STABILITY_FIGURE_PANEL_ASPECT,
        STABILITY_FIGURE_WIDTH_MM,
        STABILITY_PANELS,
        SUBSAMPLE_X_RIGHT_PAD,
        SUBSAMPLE_X_TICKS,
        SWEEP_ATLASES,
        SWEEP_MODEL,
        TABLEAU_COLORBLIND10,
        ad,
        discover_runs_from_processed,
        mo,
        np,
        pd,
        plt,
    )


@app.cell
def _(
    CELL_COUNTS,
    INTERVENTION_NAME,
    INTERVENTION_PARAM_VALUE,
    PARAM_KEYS,
    Path,
    SIZE_SWEEP_ROOT,
    SWEEP_ATLASES,
    SWEEP_MODEL,
    ad,
    discover_runs_from_processed,
    pd,
):
    _METRICS_COLUMNS = (
        "atlas",
        "cell_count",
        "sweep_seed",
        "model",
        "intervention_id",
        "intervention_name",
        "metric_category",
        "metric_name",
        "space",
        "value_mean",
    )

    def _empty_metrics_df() -> pd.DataFrame:
        return pd.DataFrame(columns=_METRICS_COLUMNS)

    def _read_eval_csv(results_dir: Path, model: str) -> pd.DataFrame:
        path = results_dir / "evaluation" / f"{model}_metrics.csv"
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()

    def _enrich_intervention_params(metrics: pd.DataFrame, runs: list[dict]) -> pd.DataFrame:
        manip_dirs = {Path(r["results_dir"]) / "manipulations" for r in runs}
        param_rows = []
        for iid in metrics["intervention_id"].drop_duplicates():
            h5ad_path = None
            for manip_dir in manip_dirs:
                candidate = manip_dir / f"{iid}.h5ad"
                if candidate.is_file():
                    h5ad_path = candidate
                    break
            if h5ad_path is None:
                continue
            name = metrics.loc[metrics["intervention_id"] == iid, "intervention_name"].iloc[0]
            adata = ad.read_h5ad(h5ad_path, backed="r")
            params = adata.uns.get("scfm_intervention", {}).get(name, {})
            key = PARAM_KEYS.get(name)
            value = params.get(key) if key else None
            param_rows.append(
                {
                    "intervention_id": iid,
                    "intervention_name": name,
                    "param_key": key,
                    "param_value": value,
                }
            )
            adata.file.close()
        if not param_rows:
            return metrics
        return metrics.merge(
            pd.DataFrame(param_rows), on=["intervention_id", "intervention_name"], how="left"
        )

    def load_size_sweep_metrics(
        *,
        sweep_root,
        atlases,
        cell_counts,
        model,
        intervention_name=None,
        param_value=None,
        exclude_reference: bool = True,
    ) -> pd.DataFrame:
        allowed_atlases = set(atlases)
        allowed_counts = {int(n) for n in cell_counts}
        runs = [
            r
            for r in discover_runs_from_processed(sweep_root)
            if r.get("atlas") in allowed_atlases and int(r["cell_count"]) in allowed_counts
        ]

        frames = []
        for run in runs:
            df = _read_eval_csv(Path(run["results_dir"]), model)
            if df.empty:
                continue
            df = df.assign(
                atlas=run["atlas"],
                cell_count=int(run["cell_count"]),
                sweep_seed=int(run["seed"]),
                run_id=run.get("run_id", ""),
            )
            frames.append(df)

        if not frames:
            return _empty_metrics_df()

        metrics = pd.concat(frames, ignore_index=True)
        metrics = _enrich_intervention_params(metrics, runs)
        if exclude_reference:
            metrics = metrics[metrics["intervention_name"] != "reference"].copy()
        if intervention_name is not None:
            metrics = metrics[metrics["intervention_name"] == intervention_name].copy()
        if param_value is not None and "param_value" in metrics.columns:
            if isinstance(param_value, (int, float)):
                metrics = metrics[
                    pd.to_numeric(metrics["param_value"], errors="coerce") == float(param_value)
                ]
            else:
                metrics = metrics[metrics["param_value"].astype(str) == str(param_value)]
        return metrics[metrics["model"].astype(str) == model].copy()

    metrics_df = load_size_sweep_metrics(
        sweep_root=SIZE_SWEEP_ROOT,
        atlases=SWEEP_ATLASES,
        cell_counts=CELL_COUNTS,
        model=SWEEP_MODEL,
        intervention_name=INTERVENTION_NAME,
        param_value=INTERVENTION_PARAM_VALUE,
    )
    metrics_all_df = load_size_sweep_metrics(
        sweep_root=SIZE_SWEEP_ROOT,
        atlases=SWEEP_ATLASES,
        cell_counts=CELL_COUNTS,
        model=SWEEP_MODEL,
    )
    return metrics_all_df, metrics_df


@app.cell
def _(METRIC_SPACE, STABILITY_PANELS, np, pd):
    def ordered_atlases(atlases: pd.Series, atlas_order: tuple[str, ...]) -> list[str]:
        known = [a for a in atlas_order if a in set(atlases)]
        extra = sorted(set(atlases) - set(atlas_order))
        return [*known, *extra]

    def per_seed_scalar(
        metrics_df: pd.DataFrame,
        panel: dict,
        *,
        extra_group_cols: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        required = {"metric_category", "metric_name", "space", "value_mean"}
        if metrics_df.empty or not required.issubset(metrics_df.columns):
            return pd.DataFrame()

        sub = metrics_df[
            (metrics_df["metric_category"] == panel["metric_category"])
            & (metrics_df["metric_name"] == panel["metric_name"])
            & (metrics_df["space"] == METRIC_SPACE)
        ].copy()
        sub["value_mean"] = pd.to_numeric(sub["value_mean"], errors="coerce")
        sub = sub.dropna(subset=["value_mean"])
        if sub.empty:
            return sub

        seed_cols = [c for c in ("atlas", "cell_count", "sweep_seed", *extra_group_cols) if c in sub.columns]
        if panel.get("avg_resolutions"):
            return (
                sub.groupby(seed_cols, observed=True)["value_mean"]
                .mean()
                .reset_index()
                .assign(metric_name=panel["metric_name"])
            )
        return (
            sub.groupby(seed_cols, observed=True)["value_mean"]
            .first()
            .reset_index()
            .assign(metric_name=panel["metric_name"])
        )

    def aggregate_metric_curves(
        metrics_df: pd.DataFrame,
        *,
        extra_group_cols: tuple[str, ...] = (),
    ) -> pd.DataFrame:
        parts = []
        group_cols = ["atlas", "cell_count", *extra_group_cols]
        for panel in STABILITY_PANELS:
            per_seed = per_seed_scalar(metrics_df, panel, extra_group_cols=extra_group_cols)
            if per_seed.empty:
                continue
            agg = (
                per_seed.groupby(group_cols, observed=True)["value_mean"]
                .agg(
                    mean_across_seeds="mean",
                    std_across_seeds=lambda s: float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                    n_seeds="count",
                )
                .reset_index()
            )
            agg["cv_across_seeds"] = np.where(
                agg["mean_across_seeds"].abs() > 0,
                agg["std_across_seeds"] / agg["mean_across_seeds"].abs(),
                np.nan,
            )
            agg["metric_name"] = panel["metric_name"]
            agg["panel_label"] = panel["label"]
            parts.append(agg)
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def find_convergence_n(curve: pd.DataFrame, tolerance: float) -> float:
        df = curve.sort_values("cell_count").reset_index(drop=True)
        if len(df) < 2:
            return float("inf")
        counts = df["cell_count"].astype(int).tolist()
        means = df["mean_across_seeds"].astype(float).tolist()
        steps_ok = [abs(means[i + 1] - means[i]) <= tolerance for i in range(len(means) - 1)]
        for k in range(len(counts)):
            if all(steps_ok[j] for j in range(k, len(steps_ok))):
                return float(counts[k])
        return float("inf")

    def convergence_rows_from_curves(
        curves: pd.DataFrame,
        *,
        tolerances: dict[str, float],
    ) -> pd.DataFrame:
        id_cols = [
            c
            for c in (
                "atlas",
                "intervention_name",
                "param_value",
                "metric_name",
                "panel_label",
            )
            if c in curves.columns
        ]
        rows = []
        for keys, grp in curves.groupby(id_cols, observed=True):
            keys = keys if isinstance(keys, tuple) else (keys,)
            row = dict(zip(id_cols, keys))
            metric_name = row.get("metric_name", "")
            row["step_tolerance"] = tolerances.get(metric_name, 0.05)
            row["n_converged"] = find_convergence_n(grp, row["step_tolerance"])
            rows.append(row)
        return pd.DataFrame(rows)

    def build_cv_raw_table(
        curves: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
    ) -> pd.DataFrame:
        """Per-curve cross-seed CV at each subsample size (one row per atlas × cell_count × curve)."""
        id_cols = [
            c
            for c in (
                "atlas",
                "cell_count",
                "intervention_name",
                "param_value",
                "metric_name",
                "panel_label",
            )
            if c in curves.columns
        ]
        value_cols = [
            c
            for c in (
                "mean_across_seeds",
                "std_across_seeds",
                "n_seeds",
                "cv_across_seeds",
            )
            if c in curves.columns
        ]
        columns = id_cols + value_cols
        if curves.empty or "cv_across_seeds" not in curves.columns:
            return pd.DataFrame(columns=columns)

        sub = curves[columns].copy()
        sub["cv_across_seeds"] = sub["cv_across_seeds"].replace([np.inf, -np.inf], np.nan)
        sub = sub.dropna(subset=["cv_across_seeds"])
        if sub.empty:
            return pd.DataFrame(columns=columns)

        atlas_list = ordered_atlases(sub["atlas"].dropna(), atlas_order)
        sub["atlas"] = pd.Categorical(sub["atlas"], categories=atlas_list, ordered=True)
        sort_cols = [c for c in ("atlas", "cell_count", "intervention_name", "param_value", "metric_name") if c in sub.columns]
        sub = sub.sort_values(sort_cols).reset_index(drop=True)
        sub["atlas"] = sub["atlas"].astype(str)
        return sub

    def build_cv_by_subsample_table(
        curves: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
    ) -> pd.DataFrame:
        """Atlas × cell_count summary used by the CV-across-subsample-sizes plot."""
        columns = [
            "atlas",
            "cell_count",
            "median_cv",
            "cv_ci_low",
            "cv_ci_high",
            "n_curves",
        ]
        if curves.empty or "cv_across_seeds" not in curves.columns:
            return pd.DataFrame(columns=columns)

        sub = curves.copy()
        sub["cv_across_seeds"] = sub["cv_across_seeds"].replace([np.inf, -np.inf], np.nan)
        sub = sub.dropna(subset=["cv_across_seeds"])
        if sub.empty:
            return pd.DataFrame(columns=columns)

        rng = np.random.default_rng(0)
        parts = []
        for atlas in ordered_atlases(sub["atlas"].dropna(), atlas_order):
            atlas_df = sub[sub["atlas"] == atlas]
            rows = []
            for cell_count, grp in atlas_df.groupby("cell_count", observed=True):
                values = grp["cv_across_seeds"].astype(float).to_numpy()
                if len(values) == 0:
                    continue
                median_cv = float(np.median(values))
                if len(values) == 1:
                    ci_low = ci_high = median_cv
                else:
                    boot_medians = np.empty(10_000, dtype=float)
                    for b in range(10_000):
                        boot_medians[b] = float(
                            np.median(rng.choice(values, size=len(values), replace=True))
                        )
                    ci_low, ci_high = np.percentile(boot_medians, [2.5, 97.5])
                rows.append(
                    {
                        "atlas": atlas,
                        "cell_count": int(cell_count),
                        "median_cv": median_cv,
                        "cv_ci_low": float(ci_low),
                        "cv_ci_high": float(ci_high),
                        "n_curves": len(values),
                    }
                )
            if rows:
                parts.append(pd.DataFrame(rows, columns=columns))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)

    def with_friendly_atlas_names(
        df: pd.DataFrame,
        *,
        atlas_display_names: dict[str, str],
    ) -> pd.DataFrame:
        if df.empty or "atlas" not in df.columns:
            return df
        out = df.copy()
        out["atlas"] = out["atlas"].map(lambda atlas: atlas_display_names.get(atlas, atlas))
        return out

    return (
        aggregate_metric_curves,
        build_cv_by_subsample_table,
        build_cv_raw_table,
        convergence_rows_from_curves,
        ordered_atlases,
        with_friendly_atlas_names,
    )


@app.cell
def _(
    METRIC_CONVERGENCE_TOLERANCE,
    SWEEP_ATLASES,
    aggregate_metric_curves,
    build_cv_by_subsample_table,
    build_cv_raw_table,
    convergence_rows_from_curves,
    metrics_all_df,
    metrics_df,
):
    single_manipulation_curves = aggregate_metric_curves(metrics_df)
    _stability_curves_all = aggregate_metric_curves(
        metrics_all_df,
        extra_group_cols=("intervention_name", "param_value"),
    )
    convergence_n_table = convergence_rows_from_curves(
        _stability_curves_all,
        tolerances=METRIC_CONVERGENCE_TOLERANCE,
    )
    cv_raw_df = build_cv_raw_table(
        _stability_curves_all,
        atlas_order=SWEEP_ATLASES,
    )
    cv_by_subsample_df = build_cv_by_subsample_table(
        _stability_curves_all,
        atlas_order=SWEEP_ATLASES,
    )
    return (
        convergence_n_table,
        cv_by_subsample_df,
        cv_raw_df,
        single_manipulation_curves,
    )


@app.cell
def _(
    ATLAS_COLORS,
    ATLAS_DISPLAY_NAMES,
    ATLAS_MARKERS,
    CONVERGENCE_JITTER_WIDTH,
    CONVERGENCE_ROW_PITCH,
    CV_STABILIZATION_FIGURE_ASPECT,
    FIGURE_EXPORT_DPI,
    FIGURE_FONT_SIZE,
    Path,
    STABILITY_BARE_X_TICKS,
    STABILITY_FIGURE_PANEL_ASPECT,
    STABILITY_FIGURE_WIDTH_MM,
    SUBSAMPLE_X_RIGHT_PAD,
    SUBSAMPLE_X_TICKS,
    TABLEAU_COLORBLIND10,
    np,
    ordered_atlases,
    pd,
    plt,
):
    from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

    def _compact_cell_count_tick(value: float, _pos: float) -> str:
        if value >= 1000 and float(value).is_integer() and int(value) % 1000 == 0:
            return f"{int(value) // 1000}k"
        return f"{int(value)}"

    def _symmetric_row_offsets(n: int, *, half_span: float) -> np.ndarray:
        if n <= 0:
            return np.array([], dtype=float)
        if n == 1:
            return np.array([0.0])
        return np.linspace(-half_span, half_span, n)

    def _beeswarm_y_offsets(x_values: np.ndarray, *, half_span: float) -> np.ndarray:
        offsets = np.zeros(len(x_values), dtype=float)
        x_to_indices: dict[float, list[int]] = {}
        for idx, x_val in enumerate(x_values):
            x_to_indices.setdefault(float(x_val), []).append(idx)
        for indices in x_to_indices.values():
            group_offsets = _symmetric_row_offsets(len(indices), half_span=half_span)
            for local_idx, global_idx in enumerate(indices):
                offsets[global_idx] = group_offsets[local_idx]
        return offsets

    def _alphabetical_atlases(
        atlases: list[str],
        *,
        atlas_display_names: dict[str, str],
    ) -> list[str]:
        return sorted(atlases, key=lambda atlas: atlas_display_names.get(atlas, atlas).lower())

    def _stabilization_y_tick_label(atlas: str, display_name: str) -> str:
        if atlas == "tabula_sapiens":
            return "Tabula\nSapiens"
        return display_name

    def _atlas_palette(atlases: list[str]) -> dict[str, str]:
        colors: dict[str, str] = {}
        fallback_idx = len(ATLAS_COLORS)
        for atlas in atlases:
            if atlas in ATLAS_COLORS:
                colors[atlas] = ATLAS_COLORS[atlas]
            else:
                colors[atlas] = TABLEAU_COLORBLIND10[
                    fallback_idx % len(TABLEAU_COLORBLIND10)
                ]
                fallback_idx += 1
        return colors

    def _atlas_marker(atlas: str) -> str:
        if atlas in ATLAS_MARKERS:
            return ATLAS_MARKERS[atlas]
        fallback_shapes = ("o", "s", "D", "^", "v", "P", "*", "X")
        atlas_idx = len(ATLAS_MARKERS)
        return fallback_shapes[atlas_idx % len(fallback_shapes)]

    def _style_axes(ax, *, grid_axis: str = "y", font_size: int = FIGURE_FONT_SIZE) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["bottom"].set_color("#333333")
        ax.spines["left"].set_color("#333333")
        if grid_axis == "both":
            ax.grid(
                True,
                axis="both",
                linestyle="-",
                linewidth=0.6,
                color="#D9D9D9",
                alpha=1.0,
            )
        elif grid_axis == "y":
            ax.yaxis.grid(
                True,
                linestyle="-",
                linewidth=0.6,
                color="#D9D9D9",
                alpha=1.0,
            )
            ax.set_axisbelow(True)
        ax.tick_params(
            axis="both",
            which="both",
            direction="out",
            length=3,
            width=0.8,
            colors="#333333",
            labelsize=font_size,
        )

    def _new_figure(*args, **kwargs):
        return plt.subplots(*args, facecolor="white", **kwargs)

    def plot_stability_panels(
        curves: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
        panels: tuple[dict, ...],
        title: str,
        bare: bool = False,
    ):
        _apply_figure_font_rcparams()
        if curves.empty:
            fig, ax = _new_figure(figsize=(8, 3))
            ax.text(
                0.5,
                0.5,
                "No data loaded",
                ha="center",
                va="center",
                fontsize=FIGURE_FONT_SIZE,
            )
            ax.set_axis_off()
            return fig

        n_panels = len(panels)
        if bare:
            nrows = 1
            ncols = n_panels
        else:
            ncols = 2
            nrows = int(np.ceil(n_panels / ncols))
        layout_width_in = STABILITY_FIGURE_WIDTH_MM / 25.4
        panel_width_in = layout_width_in / ncols
        panel_height_in = panel_width_in * STABILITY_FIGURE_PANEL_ASPECT
        figure_height_in = panel_height_in * nrows + 0.42
        fig, axes = _new_figure(
            nrows,
            ncols,
            figsize=(layout_width_in, figure_height_in),
            sharex=True,
            squeeze=False,
        )

        present_atlases = ordered_atlases(curves["atlas"].dropna(), atlas_order)
        atlas_colors = _atlas_palette(present_atlases)

        for ax, panel in zip(axes.flatten(), panels):
            panel_df = curves[curves["metric_name"] == panel["metric_name"]]
            for atlas in present_atlases:
                sub = panel_df[panel_df["atlas"] == atlas].sort_values("cell_count")
                if sub.empty:
                    continue
                ax.errorbar(
                    sub["cell_count"].astype(float),
                    sub["mean_across_seeds"].astype(float),
                    yerr=sub["std_across_seeds"].astype(float),
                    label=ATLAS_DISPLAY_NAMES.get(atlas, atlas),
                    color=atlas_colors[atlas],
                    marker=_atlas_marker(atlas),
                    capsize=2.5,
                    capthick=0.8,
                    elinewidth=0.8,
                    linewidth=1.5,
                    markersize=4,
                )
            if not bare:
                ax.set_title(panel["label"], fontsize=FIGURE_FONT_SIZE, fontweight="bold")
            ax.set_ylim(0.0, 1.0)
            if bare:
                ax.xaxis.set_major_locator(FixedLocator(STABILITY_BARE_X_TICKS))
                ax.xaxis.set_major_formatter(FuncFormatter(_compact_cell_count_tick))
                ax.tick_params(axis="x", pad=1, labelbottom=True)
            _style_axes(ax)

        for ax in axes.flatten()[n_panels:]:
            ax.set_visible(False)
        for ax in axes[-1, :]:
            if not ax.get_visible():
                continue
            if not bare:
                ax.set_xlabel("Subsample size", fontweight="bold")
        for col_idx, col_axes in enumerate(axes.T):
            for ax in col_axes:
                if not ax.get_visible():
                    continue
                if col_idx == 0 and not bare:
                    ax.set_ylabel("Metric value (mean across seeds)", fontweight="bold")
                elif col_idx != 0:
                    ax.tick_params(axis="y", labelleft=False)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.02 if bare else -0.01),
                ncol=min(len(present_atlases), 6),
                frameon=False,
                fontsize=FIGURE_FONT_SIZE,
                handlelength=2.0,
            )
        if not bare:
            fig.suptitle(title, y=0.98, fontsize=FIGURE_FONT_SIZE, fontweight="bold")
        if bare:
            fig.subplots_adjust(
                left=0.01,
                right=0.995,
                bottom=0.13 if handles else 0.05,
                top=0.995,
                wspace=0.10,
            )
        else:
            fig.subplots_adjust(
                bottom=0.16 if handles else 0.08,
                top=0.94,
                hspace=0.12,
                wspace=0.14,
            )
        return fig

    def _draw_cv_on_axes(
        ax,
        cv_table: pd.DataFrame,
        *,
        cv_threshold: float,
        bare: bool,
        show_legend: bool,
    ) -> tuple[list, list]:
        if cv_table.empty:
            ax.text(
                0.5,
                0.5,
                "No CV data loaded",
                ha="center",
                va="center",
                fontsize=FIGURE_FONT_SIZE,
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            return [], []

        present_atlases = _alphabetical_atlases(
            ordered_atlases(cv_table["atlas"].dropna(), tuple(ATLAS_COLORS)),
            atlas_display_names=ATLAS_DISPLAY_NAMES,
        )
        atlas_colors = _atlas_palette(present_atlases)
        handles: list = []
        labels: list[str] = []
        for atlas in present_atlases:
            sub = cv_table[cv_table["atlas"] == atlas].sort_values("cell_count")
            if sub.empty:
                continue
            median = sub["median_cv"].astype(float)
            ci_low = sub["cv_ci_low"].astype(float)
            ci_high = sub["cv_ci_high"].astype(float)
            artist = ax.errorbar(
                sub["cell_count"],
                median,
                yerr=[median - ci_low, ci_high - median],
                marker=_atlas_marker(atlas),
                linewidth=1.5,
                markersize=4,
                capsize=2.5,
                label=ATLAS_DISPLAY_NAMES.get(atlas, atlas),
                color=atlas_colors[atlas],
            )
            handles.append(artist)
            labels.append(ATLAS_DISPLAY_NAMES.get(atlas, atlas))

        ax.axhline(
            cv_threshold,
            color="#000000",
            linestyle=(0, (4, 3)),
            linewidth=1.8,
            zorder=2,
            label=None if bare else f"CV = {cv_threshold}",
        )
        ax.set_xlim(0, 20000)
        ax.xaxis.set_major_locator(FixedLocator(SUBSAMPLE_X_TICKS))
        ax.xaxis.set_major_formatter(FuncFormatter(_compact_cell_count_tick))
        ax.set_ylim(-0.008, 0.1)
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        ax.xaxis.grid(False)
        _style_axes(ax, grid_axis="y", font_size=FIGURE_FONT_SIZE)

        if show_legend and handles:
            ax.legend(
                loc="upper right",
                bbox_to_anchor=(1.0, 1.05),
                frameon=False,
                fontsize=FIGURE_FONT_SIZE,
                handlelength=2.0,
            )
        return handles, labels

    def _finite_convergence_by_atlas(
        table: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
    ) -> tuple[pd.DataFrame, list[str]] | None:
        if table.empty or "n_converged" not in table.columns:
            return None

        finite = table[np.isfinite(table["n_converged"])].copy()
        if finite.empty:
            return None

        atlas_list = ordered_atlases(finite["atlas"].dropna(), atlas_order)
        finite["atlas"] = pd.Categorical(finite["atlas"], categories=atlas_list, ordered=True)
        return finite, atlas_list

    def _apply_figure_font_rcparams(font_size: int = FIGURE_FONT_SIZE) -> None:
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial", "sans-serif"],
                "font.size": font_size,
                "axes.titlesize": font_size,
                "axes.labelsize": font_size,
                "xtick.labelsize": font_size,
                "ytick.labelsize": font_size,
                "legend.fontsize": font_size,
                "legend.title_fontsize": font_size,
                "figure.titlesize": font_size,
            }
        )

    def _set_svg_width_mm(svg_path: Path, width_mm: float) -> None:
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

    def save_figure(
        fig,
        stem: Path,
        *,
        dpi: int = FIGURE_EXPORT_DPI,
        width_mm: float | None = None,
    ) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0,
            "facecolor": "white",
            "edgecolor": "none",
        }
        if width_mm is None:
            fig.savefig(stem.with_suffix(".png"), dpi=dpi, **save_kwargs)
            fig.savefig(stem.with_suffix(".svg"), **save_kwargs)
            return

        from io import BytesIO

        from PIL import Image

        target_width_px = round(width_mm / 25.4 * dpi)
        png_buffer = BytesIO()
        fig.savefig(png_buffer, format="png", dpi=dpi, **save_kwargs)
        png_image = Image.open(png_buffer)
        target_height_px = round(png_image.height * target_width_px / png_image.width)
        png_image.resize(
            (target_width_px, target_height_px), Image.Resampling.LANCZOS
        ).save(stem.with_suffix(".png"), dpi=(dpi, dpi))

        svg_path = stem.with_suffix(".svg")
        fig.savefig(svg_path, format="svg", **save_kwargs)
        _set_svg_width_mm(svg_path, width_mm)

    def _median_bootstrap_ci(
        values: np.ndarray,
        *,
        n_bootstrap: int = 10_000,
        ci: float = 95.0,
        rng: np.random.Generator,
    ) -> tuple[float, float]:
        """Bootstrap percentile CI for the median (not the data's central range)."""
        sample = np.asarray(values, dtype=float)
        n = len(sample)
        if n == 0:
            return float("nan"), float("nan")
        if n == 1:
            return float(sample[0]), float(sample[0])

        boot_medians = np.empty(n_bootstrap, dtype=float)
        for b in range(n_bootstrap):
            boot_medians[b] = float(np.median(rng.choice(sample, size=n, replace=True)))
        alpha = (100.0 - ci) / 2.0
        ci_low, ci_high = np.percentile(boot_medians, [alpha, 100.0 - alpha])
        return float(ci_low), float(ci_high)

    def _draw_stabilization_on_axes(
        ax,
        table: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
        atlas_display_names: dict[str, str],
        bare: bool,
    ) -> None:
        prepared = _finite_convergence_by_atlas(table, atlas_order=atlas_order)
        if prepared is None:
            message = (
                "No convergence data loaded"
                if table.empty or "n_converged" not in table.columns
                else "No converged curves (all inf)"
            )
            ax.text(
                0.5,
                0.5,
                message,
                ha="center",
                va="center",
                fontsize=FIGURE_FONT_SIZE,
                transform=ax.transAxes,
            )
            ax.set_axis_off()
            return

        finite, atlas_list = prepared
        atlas_list = _alphabetical_atlases(
            atlas_list,
            atlas_display_names=atlas_display_names,
        )
        n_atlases = len(atlas_list)
        y_by_atlas = {
            atlas: (n_atlases - 1 - idx) * CONVERGENCE_ROW_PITCH
            for idx, atlas in enumerate(atlas_list)
        }
        display_labels = [
            _stabilization_y_tick_label(atlas, atlas_display_names.get(atlas, atlas))
            for atlas in atlas_list
        ]
        atlas_colors = _atlas_palette(atlas_list)
        row_half_span = CONVERGENCE_JITTER_WIDTH / 2
        rng = np.random.default_rng(0)

        for atlas in atlas_list:
            color = atlas_colors[atlas]
            y_center = y_by_atlas[atlas]
            values = finite.loc[finite["atlas"] == atlas, "n_converged"].astype(float).to_numpy()
            y_offsets = _beeswarm_y_offsets(values, half_span=row_half_span)
            ax.scatter(
                values,
                y_center + y_offsets,
                s=28 if bare else 26,
                alpha=0.9,
                color=color,
                marker=_atlas_marker(atlas),
                edgecolors="white",
                linewidths=0.4,
                zorder=2,
            )

            if not bare:
                median = float(np.median(values))
                ci_low, ci_high = _median_bootstrap_ci(values, rng=rng)
                ax.errorbar(
                    median,
                    y_center,
                    xerr=[[median - ci_low], [ci_high - median]],
                    fmt="none",
                    ecolor=color,
                    capsize=4,
                    capthick=1.5,
                    elinewidth=1.5,
                    zorder=3,
                )
                ax.vlines(
                    median,
                    y_center - row_half_span * 0.72,
                    y_center + row_half_span * 0.72,
                    colors=color,
                    linewidth=2.0,
                    zorder=3,
                )

        y_positions = np.array([y_by_atlas[atlas] for atlas in atlas_list], dtype=float)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(display_labels)
        y_pad = row_half_span + 0.12
        ax.set_ylim(y_positions.min() - y_pad, y_positions.max() + y_pad)
        ax.set_xlim(0, SUBSAMPLE_X_TICKS[-1] + SUBSAMPLE_X_RIGHT_PAD)
        ax.xaxis.set_major_locator(FixedLocator(SUBSAMPLE_X_TICKS))
        ax.xaxis.set_major_formatter(FuncFormatter(_compact_cell_count_tick))
        _style_axes(ax, font_size=FIGURE_FONT_SIZE)

    def plot_cv_and_stabilization(
        cv_table: pd.DataFrame,
        convergence_table: pd.DataFrame,
        *,
        cv_threshold: float,
        cv_title: str,
        atlas_order: tuple[str, ...],
        atlas_display_names: dict[str, str],
        bare: bool = False,
    ):
        _apply_figure_font_rcparams(FIGURE_FONT_SIZE)
        width_in = STABILITY_FIGURE_WIDTH_MM / 25.4
        height_in = width_in * CV_STABILIZATION_FIGURE_ASPECT
        fig, (ax_cv, ax_stab) = _new_figure(
            1,
            2,
            figsize=(width_in, height_in),
            gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.34},
        )

        legend_handles, legend_labels = _draw_cv_on_axes(
            ax_cv,
            cv_table,
            cv_threshold=cv_threshold,
            bare=bare,
            show_legend=False,
        )
        _draw_stabilization_on_axes(
            ax_stab,
            convergence_table,
            atlas_order=atlas_order,
            atlas_display_names=atlas_display_names,
            bare=bare,
        )

        if legend_handles:
            if bare:
                legend_anchor = (1.0, 1.05)
            else:
                legend_anchor = (1.0, 1.02)
            legend_kwargs = {
                "loc": "upper right",
                "bbox_to_anchor": legend_anchor,
                "frameon": False,
                "fontsize": FIGURE_FONT_SIZE,
                "handlelength": 2.0,
            }
            if bare:
                ax_cv.legend(**legend_kwargs)
            else:
                ax_cv.legend(
                    title="Atlas",
                    title_fontsize=FIGURE_FONT_SIZE,
                    **legend_kwargs,
                )

        if bare:
            fig.subplots_adjust(
                left=0.07,
                right=0.99,
                bottom=0.14,
                top=0.90 if legend_handles else 0.98,
            )
        else:
            ax_cv.set_title(cv_title, fontsize=FIGURE_FONT_SIZE, fontweight="bold")
            ax_cv.set_xlabel("Subsample size", fontweight="bold")
            ax_cv.set_ylabel("Median CV across seeds (95% CI)", fontweight="bold")
            ax_stab.set_title(
                "Metrics stabilization",
                fontsize=FIGURE_FONT_SIZE,
                fontweight="bold",
            )
            ax_stab.set_xlabel("Minimum stable cell subsample size", fontweight="bold")
            ax_stab.set_ylabel("Atlas", fontweight="bold")
            fig.subplots_adjust(
                left=0.08,
                right=0.99,
                bottom=0.16,
                top=0.90,
                wspace=0.34,
            )
        return fig

    return plot_cv_and_stabilization, plot_stability_panels, save_figure


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Metric vs subsample size (one manipulation)

    One intervention setting; lines show mean ± std across seeds at each subsample size.
    Full and bare versions are shown below. The bare 1×4 export is 16.5 cm wide at 8 pt Roboto; data are exported to `figures/figure_2`.
    """)
    return


@app.cell
def _(
    ATLAS_DISPLAY_NAMES,
    FIGURE_2_DIR,
    INTERVENTION_NAME,
    INTERVENTION_PARAM_VALUE,
    STABILITY_BARE_FIGURE_STEM,
    STABILITY_CSV_PATH,
    STABILITY_FIGURE_WIDTH_MM,
    STABILITY_PANELS,
    SWEEP_ATLASES,
    SWEEP_MODEL,
    mo,
    plot_stability_panels,
    save_figure,
    single_manipulation_curves,
    with_friendly_atlas_names,
):
    FIGURE_2_DIR.mkdir(parents=True, exist_ok=True)
    with_friendly_atlas_names(
        single_manipulation_curves,
        atlas_display_names=ATLAS_DISPLAY_NAMES,
    ).to_csv(STABILITY_CSV_PATH, index=False)
    param_note = f", {INTERVENTION_PARAM_VALUE}" if INTERVENTION_PARAM_VALUE is not None else ""
    _title = f"{INTERVENTION_NAME}{param_note} · {SWEEP_MODEL}"
    _stability_fig = plot_stability_panels(
        single_manipulation_curves,
        atlas_order=SWEEP_ATLASES,
        panels=STABILITY_PANELS,
        title=_title,
        bare=False,
    )
    _stability_bare_fig = plot_stability_panels(
        single_manipulation_curves,
        atlas_order=SWEEP_ATLASES,
        panels=STABILITY_PANELS,
        title=_title,
        bare=True,
    )
    save_figure(_stability_bare_fig, STABILITY_BARE_FIGURE_STEM, width_mm=STABILITY_FIGURE_WIDTH_MM)
    mo.vstack([_stability_fig, _stability_bare_fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Convergence summary (all manipulations)

    **Convergence n** = smallest subsample size where every later step changes the metric by
    at most `METRIC_CONVERGENCE_TOLERANCE[metric]` (absolute); `inf` if that never happens.
    """)
    return


@app.cell
def _(convergence_n_table, mo, np):
    if convergence_n_table.empty:
        mo.md("No convergence n values computed.")
    else:
        _rows = convergence_n_table
        _finite = _rows[np.isfinite(_rows["n_converged"])]
        _n_inf = len(_rows) - len(_finite)
        _summary = (
            _finite.groupby("atlas", observed=True)["n_converged"]
            .agg(
                n_converged_median="median",
                n_converged_p90=lambda s: s.quantile(0.9),
                n_curves="count",
            )
            .reset_index()
            .sort_values("n_converged_p90")
        )
        _detail = _rows.sort_values(["atlas", "metric_name", "n_converged"])
        mo.vstack(
            [
                mo.md(
                    f"**Per-atlas convergence summary** (median / p90 of `n_converged`; "
                    f"{_n_inf} / {len(_rows)} curves never converged → `inf`)."
                ),
                _summary,
                _detail,
            ]
        )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### CV across subsample sizes

    Median cross-seed CV across all manipulation × param × metric curves at each subsample size.
    Raw CSV is exported to `figures/figure_2`; publication figure is combined with stabilization below.
    """)
    return


@app.cell
def _(
    ATLAS_DISPLAY_NAMES,
    CV_CSV_PATH,
    FIGURE_2_DIR,
    cv_raw_df,
    with_friendly_atlas_names,
):
    FIGURE_2_DIR.mkdir(parents=True, exist_ok=True)
    with_friendly_atlas_names(cv_raw_df, atlas_display_names=ATLAS_DISPLAY_NAMES).to_csv(
        CV_CSV_PATH, index=False
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### CV and metric stabilization

    Side-by-side panels at 16.5 cm total width (8 pt Roboto). Per-curve stabilization CSV and
    combined bare figure are exported to `figures/figure_2`.
    """)
    return


@app.cell
def _(
    ATLAS_DISPLAY_NAMES,
    CONVERGENCE_CSV_PATH,
    CV_STABILIZATION_BARE_FIGURE_STEM,
    CV_THRESHOLD,
    FIGURE_2_DIR,
    STABILITY_FIGURE_WIDTH_MM,
    SWEEP_ATLASES,
    convergence_n_table,
    cv_by_subsample_df,
    mo,
    plot_cv_and_stabilization,
    save_figure,
    with_friendly_atlas_names,
):
    FIGURE_2_DIR.mkdir(parents=True, exist_ok=True)
    with_friendly_atlas_names(convergence_n_table, atlas_display_names=ATLAS_DISPLAY_NAMES).to_csv(
        CONVERGENCE_CSV_PATH, index=False
    )

    _combined_fig = plot_cv_and_stabilization(
        cv_by_subsample_df,
        convergence_n_table,
        cv_threshold=CV_THRESHOLD,
        cv_title="CV across subsample sizes (95% CI)",
        atlas_order=SWEEP_ATLASES,
        atlas_display_names=ATLAS_DISPLAY_NAMES,
        bare=False,
    )
    _combined_bare_fig = plot_cv_and_stabilization(
        cv_by_subsample_df,
        convergence_n_table,
        cv_threshold=CV_THRESHOLD,
        cv_title="CV across subsample sizes (95% CI)",
        atlas_order=SWEEP_ATLASES,
        atlas_display_names=ATLAS_DISPLAY_NAMES,
        bare=True,
    )
    save_figure(
        _combined_bare_fig,
        CV_STABILIZATION_BARE_FIGURE_STEM,
        width_mm=STABILITY_FIGURE_WIDTH_MM,
    )
    mo.vstack([_combined_fig, _combined_bare_fig])
    return


if __name__ == "__main__":
    app.run()
