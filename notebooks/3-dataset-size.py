import marimo

__generated_with = "0.23.9"
ap3p = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Metric stability vs dataset size

    1. **Snapshot** — metric vs intervention strength at one subsample size and seed.
    2. **Single manipulation** — metric vs subsample size for one intervention setting.
    3. **Summary tables** — per-curve convergence *n* across all manipulations.
    4. **CV across subsample sizes** — median cross-seed CV by atlas (raw per-curve CV exported to CSV).
    5. **Metric stabilization** — per-curve stabilization subsample size by atlas (exported to `figures/figure_2`).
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

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (12, 9)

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
    CELL_COUNTS = DEFAULT_CELL_COUNTS
    SWEEP_MODEL = "scimilarity"
    METRIC_SPACE = "embedding"

    MANIPULATION_ORDER = (
        "downsample",
        "gene_dropout",
        "poisson_resampling",
        "local_smoothing",
        "gene_shuffle",
    )

    INTERVENTION_NAME = "poisson_resampling"
    INTERVENTION_PARAM_VALUE = "2"  # None = all param values for INTERVENTION_NAME

    SNAPSHOT_CELL_COUNT = 10000
    SNAPSHOT_SEED = 0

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
    CV_FIGURE_STEM = FIGURE_2_DIR / "cv_across_subsample_sizes"
    STABILIZATION_FIGURE_STEM = FIGURE_2_DIR / "metric_stabilization"
    return (
        ATLAS_DISPLAY_NAMES,
        CELL_COUNTS,
        CONVERGENCE_CSV_PATH,
        CV_CSV_PATH,
        CV_FIGURE_STEM,
        CV_THRESHOLD,
        FIGURE_2_DIR,
        INTERVENTION_NAME,
        INTERVENTION_PARAM_VALUE,
        MANIPULATION_ORDER,
        METRIC_CONVERGENCE_TOLERANCE,
        METRIC_SPACE,
        PARAM_KEYS,
        Path,
        SIZE_SWEEP_ROOT,
        SNAPSHOT_CELL_COUNT,
        SNAPSHOT_SEED,
        STABILITY_PANELS,
        STABILIZATION_FIGURE_STEM,
        SWEEP_ATLASES,
        SWEEP_MODEL,
        ad,
        discover_runs_from_processed,
        mo,
        np,
        pd,
        plt,
        sns,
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

    def sort_param_values(values) -> list:
        vals = list(pd.Series(values).dropna().unique())
        try:
            return sorted(vals, key=lambda v: float(v))
        except (TypeError, ValueError):
            return sorted(vals, key=str)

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
        columns = ["atlas", "cell_count", "median_cv", "std_cv", "n_curves"]
        if curves.empty or "cv_across_seeds" not in curves.columns:
            return pd.DataFrame(columns=columns)

        sub = curves.copy()
        sub["cv_across_seeds"] = sub["cv_across_seeds"].replace([np.inf, -np.inf], np.nan)
        sub = sub.dropna(subset=["cv_across_seeds"])
        if sub.empty:
            return pd.DataFrame(columns=columns)

        parts = []
        for atlas in ordered_atlases(sub["atlas"].dropna(), atlas_order):
            stats = (
                sub[sub["atlas"] == atlas]
                .groupby("cell_count", observed=True)["cv_across_seeds"]
                .agg(median_cv="median", std_cv="std", n_curves="count")
                .reset_index()
                .assign(atlas=atlas)
            )
            if not stats.empty:
                parts.append(stats[columns])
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
        per_seed_scalar,
        sort_param_values,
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
    PARAM_KEYS,
    Path,
    np,
    ordered_atlases,
    pd,
    per_seed_scalar,
    plt,
    sns,
    sort_param_values,
):
    def _atlas_palette(atlases: list[str]):
        palette = sns.color_palette("colorblind", n_colors=max(len(atlases), 3))
        return dict(zip(atlases, palette, strict=False))

    def plot_stability_panels(
        curves: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
        panels: tuple[dict, ...],
        title: str,
    ):
        if curves.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No data loaded", ha="center", va="center")
            ax.set_axis_off()
            return fig

        n_panels = len(panels)
        ncols = 2
        nrows = int(np.ceil(n_panels / ncols))
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(5.5 * ncols, 4.2 * nrows), sharex=True, squeeze=False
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
                    label=atlas,
                    color=atlas_colors[atlas],
                    marker="o",
                    capsize=3,
                    capthick=0.8,
                    elinewidth=0.8,
                    linewidth=2,
                    markersize=5,
                )
            ax.set_title(panel["label"])
            ax.set_ylim(panel["ylim"])

        for ax in axes.flatten()[n_panels:]:
            ax.set_visible(False)
        for ax in axes[-1, :]:
            if ax.get_visible():
                ax.set_xlabel("Subsample size")
        for ax in axes[:, 0]:
            if ax.get_visible():
                ax.set_ylabel("Metric value (mean across seeds)")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                title="Atlas",
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=min(len(present_atlases), 6),
                frameon=False,
            )
        fig.suptitle(title, y=1.06, fontsize=13)
        fig.tight_layout()
        return fig

    def plot_manipulation_snapshot_grid(
        metrics_df: pd.DataFrame,
        *,
        cell_count: int,
        sweep_seed: int,
        manipulation_order: tuple[str, ...],
        panels: tuple[dict, ...],
        atlas_order: tuple[str, ...],
        model: str,
    ):
        snap = metrics_df[
            (metrics_df["cell_count"] == int(cell_count))
            & (metrics_df["sweep_seed"] == int(sweep_seed))
        ].copy()
        if snap.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No snapshot data", ha="center", va="center")
            ax.set_axis_off()
            return fig

        present_interventions = [
            m for m in manipulation_order if m in set(snap["intervention_name"])
        ]
        present_atlases = ordered_atlases(snap["atlas"].dropna(), atlas_order)
        atlas_colors = _atlas_palette(present_atlases)

        nrows = len(panels)
        ncols = len(present_interventions)
        fig, axes = plt.subplots(
            nrows, ncols, figsize=(3.8 * ncols, 3.4 * nrows), sharex="col", squeeze=False
        )

        for row_idx, panel in enumerate(panels):
            for col_idx, intervention in enumerate(present_interventions):
                ax = axes[row_idx, col_idx]
                seed_rows = per_seed_scalar(
                    snap[snap["intervention_name"] == intervention],
                    panel,
                    extra_group_cols=("param_value",),
                )
                if seed_rows.empty:
                    ax.set_visible(False)
                    continue

                param_key = PARAM_KEYS.get(intervention, "param")
                x_vals = sort_param_values(seed_rows["param_value"])
                x_positions = list(range(len(x_vals)))

                for atlas in present_atlases:
                    sub = seed_rows[seed_rows["atlas"] == atlas].copy()
                    if sub.empty:
                        continue
                    sub["param_value"] = sub["param_value"].astype(str)
                    y_by_param = dict(zip(sub["param_value"], sub["value_mean"], strict=False))
                    y = [y_by_param.get(str(v), np.nan) for v in x_vals]
                    ax.plot(
                        x_positions,
                        y,
                        marker="o",
                        linewidth=2,
                        color=atlas_colors[atlas],
                        label=atlas if row_idx == 0 and col_idx == 0 else None,
                    )

                ax.set_ylim(panel["ylim"])
                if row_idx == 0:
                    ax.set_title(intervention.replace("_", " "))
                if col_idx == 0:
                    ax.set_ylabel(panel["label"])
                if row_idx == nrows - 1:
                    ax.set_xticks(x_positions)
                    ax.set_xticklabels([str(v) for v in x_vals], rotation=30, ha="right")
                    ax.set_xlabel(param_key)
                else:
                    ax.tick_params(labelbottom=False)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                title="Atlas",
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=min(len(present_atlases), 6),
                frameon=False,
            )
        fig.suptitle(
            f"n = {cell_count:,} · seed = {sweep_seed} · {model}",
            y=1.05,
            fontsize=13,
        )
        fig.tight_layout()
        return fig

    def plot_cv_by_subsample(cv_table: pd.DataFrame, *, cv_threshold: float, title: str):
        if cv_table.empty:
            fig, ax = plt.subplots(figsize=(8, 3))
            ax.text(0.5, 0.5, "No CV data loaded", ha="center", va="center")
            ax.set_axis_off()
            return fig

        fig, ax = plt.subplots(figsize=(12, 8))
        for atlas, sub in cv_table.groupby("atlas", observed=True):
            sub = sub.sort_values("cell_count")
            ax.errorbar(
                sub["cell_count"],
                sub["median_cv"],
                yerr=sub["std_cv"],
                marker="o",
                linewidth=2,
                label=atlas,
                capsize=4,
            )

        ax.axhline(cv_threshold, color="gray", linestyle="--", label=f"CV = {cv_threshold}")
        ax.set_xlabel("Subsample size")
        ax.set_ylabel("Median CV across seeds")
        ax.set_title(title)
        ax.legend(title="Atlas")
        ax.grid(True, axis="both", linestyle="--", alpha=0.5)
        fig.tight_layout()
        return fig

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

    def _empty_convergence_figure(message: str):
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.text(0.5, 0.5, message, ha="center", va="center")
        ax.set_axis_off()
        return fig

    def save_figure(fig, stem: Path) -> None:
        stem.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
        fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight")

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

    def plot_metric_stabilization_by_atlas(
        table: pd.DataFrame,
        *,
        atlas_order: tuple[str, ...],
        atlas_display_names: dict[str, str],
    ):
        prepared = _finite_convergence_by_atlas(table, atlas_order=atlas_order)
        if prepared is None:
            message = (
                "No convergence data loaded"
                if table.empty or "n_converged" not in table.columns
                else "No converged curves (all inf)"
            )
            return _empty_convergence_figure(message)

        finite, atlas_list = prepared
        display_labels = [atlas_display_names.get(atlas, atlas) for atlas in atlas_list]
        x_positions = np.arange(len(atlas_list))
        jitter_width = 0.22
        rng = np.random.default_rng(0)

        fig, ax = plt.subplots(figsize=(9, 4.5))
        for i, atlas in enumerate(atlas_list):
            values = finite.loc[finite["atlas"] == atlas, "n_converged"].astype(float).to_numpy()
            jitter = rng.uniform(-jitter_width / 2, jitter_width / 2, size=len(values))
            ax.scatter(
                x_positions[i] + jitter,
                values,
                s=22,
                alpha=0.55,
                color="C0",
                edgecolors="none",
                zorder=1,
            )

            median = float(np.median(values))
            ci_low, ci_high = _median_bootstrap_ci(values, rng=rng)
            ax.errorbar(
                x_positions[i],
                median,
                yerr=[[median - ci_low], [ci_high - median]],
                fmt="none",
                ecolor="black",
                capsize=5,
                capthick=1.8,
                elinewidth=1.8,
                zorder=3,
            )
            ax.hlines(
                median,
                x_positions[i] - 0.14,
                x_positions[i] + 0.14,
                colors="black",
                linewidth=2.2,
                zorder=3,
            )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(display_labels, rotation=25, ha="right")
        ax.set_xlabel("Atlas")
        ax.set_ylabel("Minimum stable cell subsample size")
        ax.set_title("Metrics stabilization")
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        return fig

    return (
        plot_cv_by_subsample,
        plot_manipulation_snapshot_grid,
        plot_metric_stabilization_by_atlas,
        plot_stability_panels,
        save_figure,
    )


@app.cell(hide_code=True)
def _(SNAPSHOT_CELL_COUNT, SNAPSHOT_SEED, mo):
    mo.md(rf"""
    ### Snapshot at n = {SNAPSHOT_CELL_COUNT}, seed = {SNAPSHOT_SEED}

    Rows = metrics, columns = manipulations. Each panel: x = intervention parameter,
    y = metric value, one line per atlas.
    """)
    return


@app.cell
def _(
    MANIPULATION_ORDER,
    SNAPSHOT_CELL_COUNT,
    SNAPSHOT_SEED,
    STABILITY_PANELS,
    SWEEP_ATLASES,
    SWEEP_MODEL,
    metrics_all_df,
    plot_manipulation_snapshot_grid,
    plt,
):
    plot_manipulation_snapshot_grid(
        metrics_all_df,
        cell_count=SNAPSHOT_CELL_COUNT,
        sweep_seed=SNAPSHOT_SEED,
        manipulation_order=MANIPULATION_ORDER,
        panels=STABILITY_PANELS,
        atlas_order=SWEEP_ATLASES,
        model=SWEEP_MODEL,
    )
    plt.gcf()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Metric vs subsample size (one manipulation)

    One intervention setting; lines show mean ± std across seeds at each subsample size.
    """)
    return


@app.cell
def _(
    INTERVENTION_NAME,
    INTERVENTION_PARAM_VALUE,
    STABILITY_PANELS,
    SWEEP_ATLASES,
    SWEEP_MODEL,
    plot_stability_panels,
    plt,
    single_manipulation_curves,
):
    param_note = f", {INTERVENTION_PARAM_VALUE}" if INTERVENTION_PARAM_VALUE is not None else ""
    plot_stability_panels(
        single_manipulation_curves,
        atlas_order=SWEEP_ATLASES,
        panels=STABILITY_PANELS,
        title=f"{INTERVENTION_NAME}{param_note} · {SWEEP_MODEL}",
    )
    plt.gcf()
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
    Raw per-curve CV values and figure exports are written to `figures/figure_2`.
    """)
    return


@app.cell
def _(
    ATLAS_DISPLAY_NAMES,
    CV_CSV_PATH,
    CV_FIGURE_STEM,
    CV_THRESHOLD,
    FIGURE_2_DIR,
    cv_by_subsample_df,
    cv_raw_df,
    plot_cv_by_subsample,
    save_figure,
    with_friendly_atlas_names,
):
    FIGURE_2_DIR.mkdir(parents=True, exist_ok=True)
    with_friendly_atlas_names(cv_raw_df, atlas_display_names=ATLAS_DISPLAY_NAMES).to_csv(
        CV_CSV_PATH, index=False
    )

    _cv_fig = plot_cv_by_subsample(
        cv_by_subsample_df,
        cv_threshold=CV_THRESHOLD,
        title="CV across subsample sizes (error bars: ±1 SD)",
    )
    save_figure(_cv_fig, CV_FIGURE_STEM)
    _cv_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Metric stabilization

    Per-curve minimum stable subsample size by atlas (median bar with bootstrap 95% CI).
    Raw values and figure exports are written to `figures/figure_2`.
    """)
    return


@app.cell
def _(
    ATLAS_DISPLAY_NAMES,
    CONVERGENCE_CSV_PATH,
    FIGURE_2_DIR,
    STABILIZATION_FIGURE_STEM,
    SWEEP_ATLASES,
    convergence_n_table,
    plot_metric_stabilization_by_atlas,
    save_figure,
    with_friendly_atlas_names,
):
    FIGURE_2_DIR.mkdir(parents=True, exist_ok=True)
    with_friendly_atlas_names(convergence_n_table, atlas_display_names=ATLAS_DISPLAY_NAMES).to_csv(
        CONVERGENCE_CSV_PATH, index=False
    )

    _stabilization_fig = plot_metric_stabilization_by_atlas(
        convergence_n_table,
        atlas_order=SWEEP_ATLASES,
        atlas_display_names=ATLAS_DISPLAY_NAMES,
    )
    save_figure(_stabilization_fig, STABILIZATION_FIGURE_STEM)
    _stabilization_fig
    return


if __name__ == "__main__":
    app.run()
