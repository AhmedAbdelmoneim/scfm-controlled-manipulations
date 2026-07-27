import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # In-depth analysis (static)

    Granular exploration of structure-preservation results across the four analysis axes:
    **models × datasets × manipulations × strengths**.

    Notebooks `4.1` / `5` / `6` aggregate heavily (mean over datasets or manipulations).
    Here we keep the intervention-level grain, flag outliers, inspect exact scatter
    relationships, and look for patterns that only show up before averaging.

    Starts with spaghetti plots, then **per-model metric outliers** (datasets that
    repeatedly sit in the tails) with reference embedding dig-deeps. PCA geometry
    dig-deeps live in `7.1-pca-in-depth`.

    This is a **static** version: every figure is rendered directly for all metrics /
    manipulations / models, with no interactive controls. It reads the pre-built
    `notebooks/master_analysis.csv` (a long table joining project metrics, intervention
    parameters, dataset metadata, and reference scIB / trajectory averages) — the vault
    walk that produces that CSV lives in the builder notebook, not here.

    Figure-producing sections are split one cell per metric so no single cell output
    stacks enough figures to hit marimo's output-size limit.
    """)
    return


@app.cell
def _():
    import warnings
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from scipy import stats
    from sklearn.decomposition import PCA

    warnings.filterwarnings("ignore", category=FutureWarning)

    REPO_ROOT = Path(__file__).resolve().parents[1]
    MASTER_CSV_PATH = REPO_ROOT / "notebooks" / "master_analysis.csv"
    VAULT_ROOT = Path("/vault/amoneim/scfm-controlled-manipulations")
    REF_EMB_ROOT = VAULT_ROOT / "5.1-reference-embeddings"
    # Slow: per-model reference UMAPs in §3 dig-deep. Keep False unless needed.
    RUN_MODEL_OUTLIER_UMAPS = False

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
    PARAM_AXIS_LABELS = {
        "downsample": "Fraction",
        "gene_dropout": "Dropout Rate",
        "poisson_resampling": "Iterations",
        "local_smoothing": "K",
    }
    # Mild → harsh ordering for slope / delta (downsample: high fraction = mild).
    STRENGTH_ASCENDING_IS_HARSHER = {
        "downsample": False,
        "gene_dropout": True,
        "poisson_resampling": True,
        "local_smoothing": True,
    }
    CANONICAL_ORDER = ("DistCorr", "Local RNX", "Global RNX", "Leiden ARI")
    MIN_CORR_POINTS = 4
    OUTLIER_Z_THRESHOLD = 2.0
    N_OUTLIERS_TO_SHOW = 15

    # Match notebooks/4.1-manipulation-analysis.py figure style.
    FIGURE_FONT_SIZE = 8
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
    MODEL_MARKERS = {
        model: style["marker"] for model, style in MODEL_FIGURE_STYLES.items()
    }
    MODEL_DISPLAY_PALETTE = {
        MODEL_DISPLAY_NAMES[model]: MODEL_PALETTE[model] for model in MODELS
    }
    MODEL_DISPLAY_MARKERS = {
        MODEL_DISPLAY_NAMES[model]: MODEL_MARKERS[model] for model in MODELS
    }

    def apply_y_grid(ax):
        ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0) 
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_color("#333333")
        ax.spines["left"].set_color("#333333")

    # Canonical metrics are on [0, 1]; keep a little headroom at the top.
    METRIC_YLIM = (0.0, 1.05)

    def apply_metric_ylim(ax):
        ax.set_ylim(*METRIC_YLIM)

    return (
        CANONICAL_ORDER,
        MANIPULATION_DISPLAY_NAMES,
        MANIPULATION_ORDER,
        MASTER_CSV_PATH,
        MIN_CORR_POINTS,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_DISPLAY_PALETTE,
        MODEL_FIGURE_STYLES,
        MODEL_MARKERS,
        MODEL_PALETTE,
        N_OUTLIERS_TO_SHOW,
        OUTLIER_Z_THRESHOLD,
        PARAM_AXIS_LABELS,
        PCA,
        REF_EMB_ROOT,
        RUN_MODEL_OUTLIER_UMAPS,
        STRENGTH_ASCENDING_IS_HARSHER,
        apply_metric_ylim,
        apply_y_grid,
        mo,
        np,
        pd,
        plt,
        sns,
        stats,
    )


@app.cell
def _(MASTER_CSV_PATH, pd):
    # Read the pre-built master table directly. The builder notebook writes it.
    master = pd.read_csv(MASTER_CSV_PATH)
    if "pair_complete" in master.columns:
        master["pair_complete"] = (
            master["pair_complete"].astype(str).str.lower().isin({"true", "1"})
        )
    return (master,)


@app.cell(hide_code=True)
def _(master, mo):
    _n_rows = int(len(master))
    _n_datasets = int(master["dataset"].nunique()) if not master.empty else 0
    _n_models = int(master["model"].nunique()) if not master.empty else 0
    _n_complete = (
        int(master["pair_complete"].sum())
        if "pair_complete" in master.columns and not master.empty
        else 0
    )
    _n_scib = (
        int(master["scib_cell_type_avg"].notna().sum())
        if "scib_cell_type_avg" in master.columns
        else 0
    )
    _n_traj = (
        int(master["trajectory_avg"].notna().sum())
        if "trajectory_avg" in master.columns
        else 0
    )
    mo.md(
        f"""
        ## Master table

        Loaded **`master_analysis.csv`** (read-only here; regenerate in the builder notebook).

        | | |
        |---|---|
        | Project rows (dataset × model × intervention × metric) | {_n_rows:,} |
        | Datasets / models | {_n_datasets} / {_n_models} |
        | Complete pair rows | {_n_complete:,} |
        | scIB rows with a value | {_n_scib:,} |
        | Trajectory rows with a value | {_n_traj:,} |

        Grain: one row per canonical project metric after collapsing Leiden `k`/`resolution`.
        Reference scIB / trajectory averages are broadcast across manipulations.

        All downstream figures use **complete pairs only** and the full model set.
        """
    )
    return


@app.cell
def _(master, pd):
    # Static working frame: complete pairs only, all models (no UI filtering).
    working = master.copy() if not master.empty else pd.DataFrame()
    if not working.empty and "pair_complete" in working.columns:
        working = working[working["pair_complete"]].copy()
    return (working,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. All datasets — small multiples

    Mean±SD across datasets is in `4.1`. Here every dataset is a faint line; model means
    are overlaid in bold so outliers stand out visually.

    **By manipulation** (4 figures): rows = metrics, columns = models.

    **By model** (6 figures): rows = metrics, columns = manipulations — same panel
    content, rearranged. Downsampling x-axes always run high → low (mild → harsh).
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    PARAM_AXIS_LABELS,
    apply_metric_ylim,
    apply_y_grid,
    mo,
    np,
    pd,
    plt,
):
    SPAGHETTI_METRICS = ("DistCorr", "Global RNX", "Local RNX", "Leiden ARI")

    def _short_spaghetti_label(label, max_len=16):
        text = (
            str(label)
            .replace("Dynverse - ", "")
            .replace("scEval - ", "")
            .replace("scFM-Eval - ", "")
            .replace("HER2ST - ", "")
            .replace("Trajectory - ", "")
            .replace("spatialLIBD - ", "")
        )
        return text if len(text) <= max_len else text[: max_len - 1] + "…"

    def _draw_spaghetti_panel(
        ax, frame, manipulation, canonical, model, label_top_n=0
    ):
        style = MODEL_FIGURE_STYLES.get(model, {"color": "gray", "marker": "o"})
        model_df = frame[
            frame["intervention_name"].astype(str).eq(manipulation)
            & frame["canonical"].astype(str).eq(canonical)
            & frame["model"].eq(model)
        ]
        if model_df.empty:
            ax.set_axis_off()
            return False

        # Outliers from strength-averaged metric (one score / dataset).
        _ds_mean = (
            model_df.groupby(
                ["dataset", "dataset_label"], observed=True, as_index=False
            )["project_value"]
            .mean()
        )
        _top_ids = set()
        _top = pd.DataFrame()
        if label_top_n and len(_ds_mean) >= 2:
            _mu = float(_ds_mean["project_value"].mean())
            _sd = float(_ds_mean["project_value"].std(ddof=0))
            if np.isfinite(_sd) and _sd > 0:
                _ds_mean = _ds_mean.copy()
                _ds_mean["z"] = (_ds_mean["project_value"] - _mu) / _sd
                _ds_mean["abs_z"] = _ds_mean["z"].abs()
                _top = _ds_mean.nlargest(int(label_top_n), "abs_z")
                _top_ids = set(_top["dataset"].astype(str))

        for _dataset, ds_df in model_df.groupby("dataset", observed=True):
            if str(_dataset) in _top_ids:
                continue
            ds_df = ds_df.sort_values("param_value")
            ax.plot(
                ds_df["param_value"],
                ds_df["project_value"],
                color=style["color"],
                alpha=0.15,
                linewidth=0.8,
                zorder=1,
            )

        for _rank, _orow in enumerate(_top.itertuples(index=False), start=1):
            ds_df = model_df[
                model_df["dataset"].astype(str).eq(str(_orow.dataset))
            ].sort_values("param_value")
            if ds_df.empty:
                continue
            ax.plot(
                ds_df["param_value"],
                ds_df["project_value"],
                color=style["color"],
                alpha=0.95,
                linewidth=1.6,
                zorder=3,
            )
            # Label at the last param in sort order (line still shows all strengths).
            _x = float(ds_df["param_value"].iloc[-1])
            _sign = "+" if _orow.z >= 0 else "−"
            ax.annotate(
                f"{_short_spaghetti_label(_orow.dataset_label)} ({_sign})",
                xy=(_x, float(ds_df["project_value"].iloc[-1])),
                xytext=(3, 3 * (1 if _rank % 2 else -1)),
                textcoords="offset points",
                fontsize=5,
                color="#222222",
                ha="left",
                va="center",
                zorder=4,
            )

        mean_df = (
            model_df.groupby("param_value", observed=True)["project_value"]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("param_value")
        )
        ax.plot(
            mean_df["param_value"],
            mean_df["mean"],
            color=style["color"],
            linewidth=1.8,
            marker=style["marker"],
            markersize=5.5,
            markerfacecolor=style["color"],
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=5,
        )
        ax.fill_between(
            mean_df["param_value"],
            mean_df["mean"] - mean_df["std"].fillna(0),
            mean_df["mean"] + mean_df["std"].fillna(0),
            color=style["color"],
            alpha=0.15,
            zorder=2,
        )
        ax.spines[["top", "right"]].set_visible(False)
        apply_y_grid(ax)
        apply_metric_ylim(ax)
        ax.tick_params(labelsize=6)
        return True

    def _force_downsample_x_high_to_low(ax, manipulation):
        """Downsampling always displays Fraction from high → low (mild → harsh)."""
        if manipulation != "downsample":
            return
        left, right = ax.get_xlim()
        if left < right:
            ax.set_xlim(right, left)

    def plot_spaghetti_by_manipulation(frame, manipulation):
        models = [m for m in MODELS if m in set(frame["model"].astype(str))]
        n_models = max(len(models), 1)
        n_metrics = len(SPAGHETTI_METRICS)
        fig, axes = plt.subplots(
            n_metrics,
            n_models,
            figsize=(2.4 * n_models, 2.0 * n_metrics),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for i, canonical in enumerate(SPAGHETTI_METRICS):
            for j, model in enumerate(models):
                ax = axes[i][j]
                _draw_spaghetti_panel(ax, frame, manipulation, canonical, model)
                if i == 0:
                    ax.set_title(MODEL_DISPLAY_NAMES.get(model, model), fontsize=8)
                if j == 0:
                    ax.set_ylabel(canonical, fontsize=8)
                if i == n_metrics - 1:
                    ax.set_xlabel(
                        PARAM_AXIS_LABELS.get(manipulation, "strength"), fontsize=7
                    )
        # Invert once after plotting (sharex: repeated invert_xaxis would flip back).
        _force_downsample_x_high_to_low(axes[0][0], manipulation)
        fig.suptitle(
            f"{MANIPULATION_DISPLAY_NAMES.get(manipulation, manipulation)} — "
            f"per-dataset lines + model mean±SD",
            fontsize=10,
            y=1.01,
        )
        fig.tight_layout()
        return fig

    def plot_spaghetti_by_model(frame, model):
        n_manips = len(MANIPULATION_ORDER)
        n_metrics = len(SPAGHETTI_METRICS)
        fig, axes = plt.subplots(
            n_metrics,
            n_manips,
            figsize=(2.4 * n_manips, 2.0 * n_metrics),
            sharex=False,
            sharey="row",
            squeeze=False,
        )
        style = MODEL_FIGURE_STYLES.get(model, {"color": "gray", "marker": "o"})
        for i, canonical in enumerate(SPAGHETTI_METRICS):
            for j, manip in enumerate(MANIPULATION_ORDER):
                ax = axes[i][j]
                drawn = _draw_spaghetti_panel(ax, frame, manip, canonical, model)
                if drawn:
                    _force_downsample_x_high_to_low(ax, manip)
                if i == 0:
                    ax.set_title(MANIPULATION_DISPLAY_NAMES.get(manip, manip), fontsize=8)
                if j == 0:
                    ax.set_ylabel(canonical, fontsize=8)
                if i == n_metrics - 1:
                    ax.set_xlabel(PARAM_AXIS_LABELS.get(manip, "strength"), fontsize=7)
        fig.suptitle(
            f"{MODEL_DISPLAY_NAMES.get(model, model)} — "
            f"per-dataset lines + mean±SD",
            fontsize=10,
            y=1.01,
            color=style["color"],
        )
        fig.tight_layout()
        return fig

    def plot_spaghetti_all_models(frame):
        """One giant grid: rows = metrics, columns = model blocks × manipulations."""
        models = [m for m in MODELS if m in set(frame["model"].astype(str))]
        n_manips = len(MANIPULATION_ORDER)
        n_metrics = len(SPAGHETTI_METRICS)
        n_models = max(len(models), 1)
        n_cols = n_models * n_manips
        fig, axes = plt.subplots(
            n_metrics,
            n_cols,
            figsize=(1.85 * n_cols, 2.0 * n_metrics),
            sharex=False,
            sharey="row",
            squeeze=False,
        )
        for model_idx, model in enumerate(models):
            style = MODEL_FIGURE_STYLES.get(model, {"color": "gray", "marker": "o"})
            for manip_idx, manip in enumerate(MANIPULATION_ORDER):
                col = model_idx * n_manips + manip_idx
                for row, canonical in enumerate(SPAGHETTI_METRICS):
                    ax = axes[row][col]
                    drawn = _draw_spaghetti_panel(
                        ax, frame, manip, canonical, model, label_top_n=3
                    )
                    if drawn:
                        _force_downsample_x_high_to_low(ax, manip)
                    if row == 0:
                        manip_label = MANIPULATION_DISPLAY_NAMES.get(manip, manip)
                        if manip_idx == 0:
                            ax.set_title(
                                f"{MODEL_DISPLAY_NAMES.get(model, model)}\n{manip_label}",
                                fontsize=7,
                                color=style["color"],
                                fontweight="bold",
                                pad=4,
                            )
                        else:
                            ax.set_title(manip_label, fontsize=7, pad=4)
                    if col == 0:
                        ax.set_ylabel(canonical, fontsize=8)
                    else:
                        ax.set_ylabel("")
                    if row == n_metrics - 1:
                        ax.set_xlabel(
                            PARAM_AXIS_LABELS.get(manip, "strength"), fontsize=6
                        )
                    else:
                        ax.set_xlabel("")
        fig.suptitle(
            "All models × manipulations — per-dataset lines + mean±SD "
            "(top-3 \|z\| datasets labeled; z from strength-averaged score)",
            fontsize=11,
            y=1.01,
        )
        fig.tight_layout()
        return fig

    def spaghetti_for_manipulation(frame, manipulation):
        return mo.vstack(
            [
                mo.md(
                    f"### {MANIPULATION_DISPLAY_NAMES.get(manipulation, manipulation)}"
                ),
                plot_spaghetti_by_manipulation(frame, manipulation),
            ]
        )

    def spaghetti_for_model(frame, model):
        return mo.vstack(
            [
                mo.md(f"### {MODEL_DISPLAY_NAMES.get(model, model)}"),
                plot_spaghetti_by_model(frame, model),
            ]
        )

    return plot_spaghetti_all_models, spaghetti_for_manipulation


@app.cell
def _(MANIPULATION_ORDER, spaghetti_for_manipulation, working):
    spaghetti_downsample = spaghetti_for_manipulation(
        working, MANIPULATION_ORDER[0]
    )
    spaghetti_downsample
    return


@app.cell
def _(MANIPULATION_ORDER, spaghetti_for_manipulation, working):
    spaghetti_dropout = spaghetti_for_manipulation(working, MANIPULATION_ORDER[1])
    spaghetti_dropout
    return


@app.cell
def _(MANIPULATION_ORDER, spaghetti_for_manipulation, working):
    spaghetti_poisson = spaghetti_for_manipulation(working, MANIPULATION_ORDER[2])
    spaghetti_poisson
    return


@app.cell
def _(MANIPULATION_ORDER, spaghetti_for_manipulation, working):
    spaghetti_smoothing = spaghetti_for_manipulation(working, MANIPULATION_ORDER[3])
    spaghetti_smoothing
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Giant combined view — all models side by side

    Same panels as above in one figure: **4 metrics × (6 models × 4 manipulations)**.
    Model name appears above the first column of each block. In each panel the
    **top 3** datasets by \|z\| of the strength-averaged score are drawn bolder and
    labeled (`+` / `−` = above / below the panel mean).
    """)
    return


@app.cell
def _(plot_spaghetti_all_models, working):
    spaghetti_all_models = plot_spaghetti_all_models(working)
    spaghetti_all_models
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Per-model metric outliers

    Per-model dig-deep driven only by metrics (no spectrum regression).
    For PCA geometry / geodesic ratio analysis see `7.1-pca-in-depth`.

    For each **model × metric × manipulation**, average each dataset's score over
    strengths and z-score across datasets. Keep the **top 3** \|z\| as outliers.

    1. **Pattern overview** — mean z by technology / family × model (all datasets),
       plus signed outlier counts: are some techs systematically low for some models?
    2. **Per-model dig-deep** — datasets with ≥2 outlier panels: frequency / sign,
       metadata notes, and optionally that model's **reference UMAP** (gated by
       `RUN_MODEL_OUTLIER_UMAPS` in the setup cell; default off).
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    np,
    pd,
    working,
):
    TOP_Z_PER_PANEL = 3

    _all_rows = []
    _top_rows = []
    for _model in MODELS:
        for _canon in CANONICAL_ORDER:
            for _manip in MANIPULATION_ORDER:
                _sub = working[
                    working["model"].eq(_model)
                    & working["canonical"].astype(str).eq(_canon)
                    & working["intervention_name"].astype(str).eq(_manip)
                ]
                if _sub.empty:
                    continue
                _panel = (
                    _sub.groupby(
                        [
                            "dataset",
                            "dataset_label",
                            "dataset_family",
                            "technology_group",
                            "n_cells",
                            "n_cell_types",
                            "scib_cell_type_avg",
                        ],
                        observed=True,
                        as_index=False,
                    )["project_value"]
                    .mean()
                )
                if len(_panel) < 5:
                    continue
                _mu = float(_panel["project_value"].mean())
                _sd = float(_panel["project_value"].std(ddof=0))
                if not np.isfinite(_sd) or _sd <= 0:
                    continue
                _panel = _panel.copy()
                _panel["z"] = (_panel["project_value"] - _mu) / _sd
                _panel["abs_z"] = _panel["z"].abs()
                _panel["metric"] = _canon
                _panel["manipulation"] = _manip
                _panel["model"] = _model
                _panel["model_display"] = MODEL_DISPLAY_NAMES.get(_model, _model)
                _all_rows.append(_panel)
                _top_rows.append(_panel.nlargest(TOP_Z_PER_PANEL, "abs_z"))

    model_z_all = pd.concat(_all_rows, ignore_index=True) if _all_rows else pd.DataFrame()
    model_metric_outliers = (
        pd.concat(_top_rows, ignore_index=True) if _top_rows else pd.DataFrame()
    )

    _summary_rows = []
    if not model_metric_outliers.empty:
        for (_model, _lab), _g in model_metric_outliers.groupby(
            ["model", "dataset_label"], observed=True
        ):
            _summary_rows.append(
                {
                    "model": _model,
                    "model_display": MODEL_DISPLAY_NAMES.get(_model, _model),
                    "dataset": _g["dataset"].iloc[0],
                    "dataset_label": _lab,
                    "dataset_family": _g["dataset_family"].iloc[0],
                    "technology_group": _g["technology_group"].iloc[0],
                    "n_cells": _g["n_cells"].iloc[0],
                    "n_cell_types": _g["n_cell_types"].iloc[0],
                    "scib_cell_type_avg": _g["scib_cell_type_avg"].mean(),
                    "n_panels": len(_g),
                    "n_positive": int((_g["z"] > 0).sum()),
                    "n_negative": int((_g["z"] < 0).sum()),
                    "mean_z": float(_g["z"].mean()),
                    "mean_metric": float(_g["project_value"].mean()),
                }
            )
    model_outlier_summary = (
        pd.DataFrame(_summary_rows)
        .sort_values(["model", "n_panels", "mean_z"], ascending=[True, False, False])
        .reset_index(drop=True)
        if _summary_rows
        else pd.DataFrame()
    )

    _cohort = working.drop_duplicates("dataset")[
        ["dataset", "n_cells", "n_cell_types", "dataset_family", "technology_group"]
    ]
    cohort_n_cells_median = float(_cohort["n_cells"].median())
    return (
        TOP_Z_PER_PANEL,
        cohort_n_cells_median,
        model_metric_outliers,
        model_outlier_summary,
        model_z_all,
    )


@app.cell
def _(
    MODELS,
    MODEL_DISPLAY_NAMES,
    apply_y_grid,
    mo,
    model_metric_outliers,
    model_z_all,
    np,
    plt,
    sns,
):
    if model_z_all.empty:
        model_outlier_pattern_panel = mo.md("_No z-scores computed._")
    else:
        _model_order = [MODEL_DISPLAY_NAMES.get(m, m) for m in MODELS]
        _z = model_z_all.copy()
        _z["model_display"] = _z["model"].map(
            lambda m: MODEL_DISPLAY_NAMES.get(m, m)
        )

        # Mean z over all metric×manip panels → one value per dataset×model
        _ds_model = (
            _z.groupby(
                [
                    "model_display",
                    "dataset_label",
                    "technology_group",
                    "dataset_family",
                ],
                observed=True,
                as_index=False,
            )["z"]
            .mean()
        )

        _tech_pivot = (
            _ds_model.groupby(["technology_group", "model_display"], observed=True)[
                "z"
            ]
            .mean()
            .unstack("model_display")
            .reindex(columns=_model_order)
        )
        _fam_pivot = (
            _ds_model.groupby(["dataset_family", "model_display"], observed=True)["z"]
            .mean()
            .unstack("model_display")
            .reindex(columns=_model_order)
        )

        # Signed top-outlier panel counts by technology × model
        _out = model_metric_outliers.copy()
        _out["model_display"] = _out["model"].map(
            lambda m: MODEL_DISPLAY_NAMES.get(m, m)
        )
        _out["sign"] = np.where(_out["z"] >= 0, "positive", "negative")
        _neg_counts = (
            _out[_out["sign"].eq("negative")]
            .groupby(["technology_group", "model_display"], observed=True)
            .size()
            .unstack("model_display")
            .reindex(columns=_model_order)
            .fillna(0)
        )
        _pos_counts = (
            _out[_out["sign"].eq("positive")]
            .groupby(["technology_group", "model_display"], observed=True)
            .size()
            .unstack("model_display")
            .reindex(columns=_model_order)
            .fillna(0)
        )
        _signed = _pos_counts.subtract(_neg_counts, fill_value=0)

        _vmax = float(
            np.nanmax(np.abs(_tech_pivot.to_numpy()))
            if _tech_pivot.size
            else 1.0
        )
        _vmax = max(_vmax, 0.5)

        fig_pat, axes_pat = plt.subplots(1, 3, figsize=(14.5, 4.2))

        sns.heatmap(
            _tech_pivot,
            ax=axes_pat[0],
            cmap="RdBu_r",
            center=0,
            vmin=-_vmax,
            vmax=_vmax,
            annot=True,
            fmt=".2f",
            annot_kws={"size": 6},
            cbar_kws={"shrink": 0.7, "label": "mean z"},
        )
        axes_pat[0].set_title("Mean z by technology × model\n(all datasets)")
        axes_pat[0].set_xlabel("")
        axes_pat[0].set_ylabel("Technology")
        axes_pat[0].tick_params(labelsize=6)
        axes_pat[0].set_xticklabels(axes_pat[0].get_xticklabels(), rotation=30, ha="right")

        _vmax_f = float(
            np.nanmax(np.abs(_fam_pivot.to_numpy())) if _fam_pivot.size else 1.0
        )
        _vmax_f = max(_vmax_f, 0.5)
        sns.heatmap(
            _fam_pivot,
            ax=axes_pat[1],
            cmap="RdBu_r",
            center=0,
            vmin=-_vmax_f,
            vmax=_vmax_f,
            annot=True,
            fmt=".2f",
            annot_kws={"size": 6},
            cbar_kws={"shrink": 0.7, "label": "mean z"},
        )
        axes_pat[1].set_title("Mean z by family × model\n(all datasets)")
        axes_pat[1].set_xlabel("")
        axes_pat[1].set_ylabel("Dataset family")
        axes_pat[1].tick_params(labelsize=6)
        axes_pat[1].set_xticklabels(axes_pat[1].get_xticklabels(), rotation=30, ha="right")

        _sv = float(np.nanmax(np.abs(_signed.to_numpy())) if _signed.size else 1.0)
        _sv = max(_sv, 1.0)
        sns.heatmap(
            _signed,
            ax=axes_pat[2],
            cmap="RdBu_r",
            center=0,
            vmin=-_sv,
            vmax=_sv,
            annot=True,
            fmt=".0f",
            annot_kws={"size": 6},
            cbar_kws={"shrink": 0.7, "label": "#pos − #neg outlier panels"},
        )
        axes_pat[2].set_title(
            "Signed top-outlier panel count\nby technology × model"
        )
        axes_pat[2].set_xlabel("")
        axes_pat[2].set_ylabel("Technology")
        axes_pat[2].tick_params(labelsize=6)
        axes_pat[2].set_xticklabels(axes_pat[2].get_xticklabels(), rotation=30, ha="right")

        fig_pat.tight_layout()

        # Strip: dataset mean-z by technology, one panel per model
        _n_models = len(_model_order)
        fig_strip, axes_strip = plt.subplots(
            1, _n_models, figsize=(2.4 * _n_models, 3.6), sharey=True, squeeze=False
        )
        _techs = sorted(_ds_model["technology_group"].dropna().astype(str).unique())
        _tech_pos = {t: i for i, t in enumerate(_techs)}
        for _j, _md in enumerate(_model_order):
            _ax = axes_strip[0, _j]
            _sub = _ds_model[_ds_model["model_display"].eq(_md)]
            if _sub.empty:
                _ax.set_axis_off()
                continue
            _x = _sub["technology_group"].map(_tech_pos).to_numpy(dtype=float)
            _x = _x + np.random.default_rng(0).uniform(-0.15, 0.15, size=_x.size)
            _ax.axhline(0, color="#BBBBBB", linewidth=0.8, zorder=0)
            _ax.scatter(
                _x,
                _sub["z"],
                c="#4E79A7",
                s=14,
                alpha=0.65,
                edgecolors="white",
                linewidths=0.3,
                zorder=2,
            )
            _ax.set_xticks(range(len(_techs)))
            _ax.set_xticklabels(_techs, rotation=60, ha="right", fontsize=5.5)
            _ax.set_title(_md, fontsize=8)
            if _j == 0:
                _ax.set_ylabel("Mean z (dataset)", fontsize=7)
            _ax.spines[["top", "right"]].set_visible(False)
            apply_y_grid(_ax)
            _ax.tick_params(labelsize=6)
        fig_strip.suptitle(
            "Per-dataset mean z by technology (one column / model)",
            fontsize=9,
            y=1.02,
        )
        fig_strip.tight_layout()

        model_outlier_pattern_panel = mo.vstack(
            [
                mo.md(
                    "### Outlier / technology patterns across models\n"
                    "Left/middle: mean z over all metric×manip panels (red = below peers). "
                    "Right: among top-\|z\| outlier panels, `#positive − #negative` "
                    "(negative ⇒ that tech is repeatedly a low outlier for the model)."
                ),
                fig_pat,
                fig_strip,
            ]
        )
    model_outlier_pattern_panel
    return


@app.cell
def _(
    MODELS,
    MODEL_DISPLAY_NAMES,
    REF_EMB_ROOT,
    RUN_MODEL_OUTLIER_UMAPS,
    TOP_Z_PER_PANEL,
    cohort_n_cells_median,
    mo,
    model_outlier_summary,
    np,
    plt,
):
    def _short_label(lab):
        return (
            str(lab)
            .replace("Dynverse - ", "")
            .replace("scEval - ", "")
            .replace("scFM-Eval - ", "")
            .replace("HER2ST - ", "")
            .replace("Trajectory - ", "")
            .replace("spatialLIBD - ", "")
        )

    def _panel_for_model(model):
        _disp = MODEL_DISPLAY_NAMES.get(model, model)
        _sum = model_outlier_summary[model_outlier_summary["model"].eq(model)].copy()
        _sum = _sum[_sum["n_panels"] >= 2].sort_values(
            "n_panels", ascending=False
        )
        if _sum.empty:
            return mo.md(
                f"### {_disp}\n_No datasets with ≥2 top-\|{TOP_Z_PER_PANEL}\|z panels._"
            )

        _freq = _sum[
            [
                "dataset_label",
                "n_panels",
                "n_positive",
                "n_negative",
                "mean_z",
                "n_cells",
                "n_cell_types",
                "technology_group",
                "dataset_family",
            ]
        ].reset_index(drop=True)

        _notes = []
        _tiny = _sum[_sum["n_cells"] < 1000]
        _spatial = _sum[_sum["dataset_family"].astype(str).eq("spatial")]
        _all_pos = _sum[_sum["n_negative"].eq(0) & _sum["n_positive"].gt(0)]
        _all_neg = _sum[_sum["n_positive"].eq(0) & _sum["n_negative"].gt(0)]
        if not _tiny.empty:
            _notes.append(
                f"Tiny (<1k cells; cohort median {cohort_n_cells_median:.0f}): "
                + ", ".join(
                    f"{_short_label(r.dataset_label)} ({int(r.n_cells)})"
                    for r in _tiny.itertuples()
                )
            )
        if not _spatial.empty:
            _notes.append(
                "Spatial: "
                + ", ".join(
                    f"{_short_label(r.dataset_label)} "
                    f"x{int(r.n_panels)} ({'+' if r.mean_z > 0 else '−'})"
                    for r in _spatial.itertuples()
                )
            )
        if not _all_neg.empty:
            _notes.append(
                "Consistently **below** peers: "
                + ", ".join(
                    f"{_short_label(r.dataset_label)} (x{int(r.n_panels)})"
                    for r in _all_neg.itertuples()
                )
            )
        if not _all_pos.empty:
            _notes.append(
                "Consistently **above** peers: "
                + ", ".join(
                    f"{_short_label(r.dataset_label)} (x{int(r.n_panels)})"
                    for r in _all_pos.head(6).itertuples()
                )
            )
        _notes_md = (
            "\n".join(f"- {n}" for n in _notes)
            if _notes
            else "_No strong metadata pattern flagged._"
        )

        _header = mo.vstack(
            [
                mo.md(f"### {_disp}"),
                mo.md(
                    f"Top-\|{TOP_Z_PER_PANEL}\|z datasets (strength-averaged) "
                    f"with ≥2 panels.\n\n{_notes_md}"
                ),
                _freq.round({"mean_z": 2}),
            ]
        )
        if not RUN_MODEL_OUTLIER_UMAPS:
            return _header

        import scanpy as _sc
        import umap as _umap
        from scipy import sparse as _sparse
        from sklearn.decomposition import PCA as _SkPCA

        def _as_dense(X):
            return (
                X.toarray()
                if _sparse.issparse(X)
                else np.asarray(X, dtype=np.float64)
            )

        def _umap_coords(mat, random_state=0):
            n, d = mat.shape
            if n < 5 or d < 1:
                return None
            _X = np.asarray(mat, dtype=np.float64)
            if d > 50:
                _n_comp = min(50, n - 1, d)
                _X = _SkPCA(
                    n_components=_n_comp, random_state=random_state
                ).fit_transform(_X)
            _nn = max(2, min(15, n - 1))
            return _umap.UMAP(
                n_neighbors=_nn,
                min_dist=0.3,
                n_components=2,
                metric="euclidean",
                random_state=random_state,
                verbose=False,
            ).fit_transform(_X)

        _labels = _sum["dataset_label"].tolist()
        _n = len(_labels)
        _ncols = min(5, max(_n, 1))
        _nrows = int(np.ceil(_n / _ncols))
        fig, axes = plt.subplots(
            _nrows, _ncols, figsize=(2.9 * _ncols, 2.7 * _nrows), squeeze=False
        )
        for _idx, _lab in enumerate(_labels):
            _ax = axes[_idx // _ncols, _idx % _ncols]
            _row = _sum[_sum["dataset_label"].eq(_lab)].iloc[0]
            _ds = str(_row["dataset"])
            _emb = REF_EMB_ROOT / _ds / model / f"{model}_reference.h5ad"
            if not _emb.exists():
                _ax.text(0.5, 0.5, "no emb", ha="center", va="center", fontsize=7)
                _ax.set_axis_off()
                continue
            _ad = _sc.read_h5ad(_emb)
            _mat = _as_dense(_ad.X)
            _coords = _umap_coords(_mat, random_state=0)
            if _coords is None:
                _ax.text(0.5, 0.5, "UMAP failed", ha="center", va="center", fontsize=7)
                _ax.set_axis_off()
                continue
            if "cell_type" in _ad.obs.columns:
                _ax.scatter(
                    _coords[:, 0],
                    _coords[:, 1],
                    c=_ad.obs["cell_type"].astype("category").cat.codes.to_numpy(),
                    cmap="tab10",
                    s=8,
                    alpha=0.75,
                    linewidths=0,
                    rasterized=True,
                )
            else:
                _ax.scatter(
                    _coords[:, 0],
                    _coords[:, 1],
                    c="#4E79A7",
                    s=8,
                    alpha=0.75,
                    linewidths=0,
                    rasterized=True,
                )
            _ax.set_title(
                f"{_short_label(_lab)}\n"
                f"{int(_row.n_cells)} cells · {int(_row.n_cell_types)} types\n"
                f"x{int(_row.n_panels)}, +{int(_row.n_positive)}/−{int(_row.n_negative)}",
                fontsize=6.5,
            )
            _ax.set_xlabel("UMAP1", fontsize=7)
            _ax.set_ylabel("UMAP2", fontsize=7)
            _ax.tick_params(labelsize=5.5)
            _ax.spines[["top", "right"]].set_visible(False)
        for _idx in range(_n, _nrows * _ncols):
            axes[_idx // _ncols, _idx % _ncols].set_axis_off()
        fig.suptitle(
            f"{_disp} reference UMAPs — metric outliers (≥2 panels)",
            fontsize=9,
            y=1.01,
        )
        fig.tight_layout()
        return mo.vstack([_header, fig])

    _umap_note = (
        ""
        if RUN_MODEL_OUTLIER_UMAPS
        else mo.md(
            "_Reference UMAPs skipped_ (`RUN_MODEL_OUTLIER_UMAPS = False` "
            "in the setup cell)."
        )
    )
    model_outlier_panels = mo.vstack(
        [_umap_note] + [_panel_for_model(_m) for _m in MODELS]
    )
    model_outlier_panels
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Outliers (fine grain)


    For each **model × manipulation × strength × metric**, compute a z-score of
    `project_value` across datasets. Rows with \|z\| ≥ threshold are the unusual
    dataset×model responses worth inspecting (not just low absolute scores). Table spans
    all metrics.
    """)
    return


@app.cell
def _(N_OUTLIERS_TO_SHOW, OUTLIER_Z_THRESHOLD, mo, np, pd, working):
    def build_outlier_table(frame, z_threshold):
        if frame.empty:
            return pd.DataFrame()
        group_cols = ["model", "intervention_name", "param_value", "canonical"]
        work = frame.copy()
        stats_df = (
            work.groupby(group_cols, observed=True)["project_value"]
            .agg(group_mean="mean", group_std="std", n_datasets="count")
            .reset_index()
        )
        merged = work.merge(stats_df, on=group_cols, how="left")
        merged["z_score"] = np.where(
            merged["group_std"].fillna(0).gt(0),
            (merged["project_value"] - merged["group_mean"]) / merged["group_std"],
            np.nan,
        )
        outliers = merged[merged["z_score"].abs() >= z_threshold].copy()
        outliers["abs_z"] = outliers["z_score"].abs()
        return outliers.sort_values("abs_z", ascending=False)

    outliers = build_outlier_table(working, OUTLIER_Z_THRESHOLD)
    _preview = outliers.head(int(N_OUTLIERS_TO_SHOW))
    _display_cols = [
        c
        for c in [
            "dataset_label",
            "model_display",
            "intervention_name",
            "param_value",
            "canonical",
            "project_value",
            "group_mean",
            "z_score",
            "technology_group",
            "primary_tissue",
            "dataset_family",
        ]
        if c in _preview.columns
    ]
    outlier_panel = mo.vstack(
        [
            mo.md(
                f"**{len(outliers):,}** outlier rows with \\|z\\| ≥ {OUTLIER_Z_THRESHOLD} "
                f"(showing top {len(_preview)})."
            ),
            _preview[_display_cols].reset_index(drop=True)
            if not _preview.empty
            else mo.md("No outliers at this threshold."),
        ]
    )
    outlier_panel
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Sensitivity across strengths

    For each dataset × model × manipulation × metric, fit a simple slope of score vs
    strength (param_value), oriented so **positive slope = more robust** (scores drop
    less — or rise — as the manipulation gets harsher).

    Δ = score(mildest) − score(harshest). Large positive Δ means the embedding degrades
    under harsh settings. One box panel per metric. Then correlate per-manipulation
    Δ against reference scIB / trajectory averages (one grid per reference).
    """)
    return


@app.cell
def _(STRENGTH_ASCENDING_IS_HARSHER, np, pd, working):
    def compute_sensitivity(frame):
        if frame.empty:
            return pd.DataFrame()
        rows = []
        group_cols = ["dataset", "model", "intervention_name", "canonical"]
        for keys, grp in frame.groupby(group_cols, observed=True):
            dataset, model, manip, canonical = keys
            grp = grp.dropna(subset=["param_value", "project_value"]).sort_values(
                "param_value"
            )
            if len(grp) < 2:
                continue
            x = grp["param_value"].to_numpy(dtype=float)
            y = grp["project_value"].to_numpy(dtype=float)
            if not STRENGTH_ASCENDING_IS_HARSHER.get(manip, True):
                x_fit = -x
                mild_idx = int(np.argmax(x))
                harsh_idx = int(np.argmin(x))
            else:
                x_fit = x
                mild_idx = int(np.argmin(x))
                harsh_idx = int(np.argmax(x))
            slope = float(np.polyfit(x_fit, y, 1)[0])
            delta = float(y[mild_idx] - y[harsh_idx])
            rows.append(
                {
                    "dataset": dataset,
                    "dataset_label": grp["dataset_label"].iloc[0],
                    "model": model,
                    "model_display": grp["model_display"].iloc[0],
                    "intervention_name": manip,
                    "canonical": canonical,
                    "slope_vs_harsher": slope,
                    "delta_mild_minus_harsh": delta,
                    "score_mild": float(y[mild_idx]),
                    "score_harsh": float(y[harsh_idx]),
                    "scib_cell_type_avg": float(grp["scib_cell_type_avg"].iloc[0])
                    if "scib_cell_type_avg" in grp.columns
                    and pd.notna(grp["scib_cell_type_avg"].iloc[0])
                    else np.nan,
                    "scib_batch_avg": float(grp["scib_batch_avg"].iloc[0])
                    if "scib_batch_avg" in grp.columns
                    and pd.notna(grp["scib_batch_avg"].iloc[0])
                    else np.nan,
                    "trajectory_avg": float(grp["trajectory_avg"].iloc[0])
                    if "trajectory_avg" in grp.columns
                    and pd.notna(grp["trajectory_avg"].iloc[0])
                    else np.nan,
                    "dataset_family": grp["dataset_family"].iloc[0]
                    if "dataset_family" in grp.columns
                    else None,
                    "technology_group": grp["technology_group"].iloc[0]
                    if "technology_group" in grp.columns
                    else None,
                }
            )
        return pd.DataFrame(rows)

    sensitivity = compute_sensitivity(working)
    return (sensitivity,)


@app.cell
def _(
    MANIPULATION_ORDER,
    MODEL_DISPLAY_PALETTE,
    apply_y_grid,
    mo,
    pd,
    plt,
    sensitivity,
    sns,
):
    def plot_sensitivity_box(sens_df, value_col, title):
        fig, ax = plt.subplots(figsize=(9, 4.2))
        if sens_df.empty:
            ax.text(0.5, 0.5, "No sensitivity rows", ha="center", va="center")
            ax.set_axis_off()
            return fig
        plot_df = sens_df.copy()
        plot_df["intervention_name"] = pd.Categorical(
            plot_df["intervention_name"],
            categories=list(MANIPULATION_ORDER),
            ordered=True,
        )
        sns.boxplot(
            data=plot_df,
            x="intervention_name",
            y=value_col,
            hue="model_display",
            palette=MODEL_DISPLAY_PALETTE,
            ax=ax,
        )
        ax.axhline(0, color="#666666", linewidth=0.8, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("")
        ax.spines[["top", "right"]].set_visible(False)
        apply_y_grid(ax)
        if ax.legend_ is not None:
            ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        return fig

    def sensitivity_block_for_metric(canonical):
        sens_metric = sensitivity[
            sensitivity["canonical"].astype(str).eq(canonical)
        ].copy()
        fig = plot_sensitivity_box(
            sens_metric,
            "delta_mild_minus_harsh",
            f"Δ(mild − harsh) by manipulation — {canonical}",
        )
        top = (
            sens_metric.sort_values("delta_mild_minus_harsh", ascending=False).head(10)[
                [
                    c
                    for c in [
                        "dataset_label",
                        "model_display",
                        "intervention_name",
                        "delta_mild_minus_harsh",
                        "score_mild",
                        "score_harsh",
                        "slope_vs_harsher",
                        "technology_group",
                    ]
                    if c in sens_metric.columns
                ]
            ]
            if not sens_metric.empty
            else pd.DataFrame()
        )
        return mo.vstack(
            [
                mo.md(f"### {canonical}"),
                fig,
                mo.md(f"Largest degradations (top Δ) — {canonical}:"),
                top.reset_index(drop=True) if not top.empty else mo.md("No rows."),
            ]
        )

    return (sensitivity_block_for_metric,)


@app.cell
def _(CANONICAL_ORDER, sensitivity_block_for_metric):
    sensitivity_distcorr = sensitivity_block_for_metric(CANONICAL_ORDER[0])
    sensitivity_distcorr
    return


@app.cell
def _(CANONICAL_ORDER, sensitivity_block_for_metric):
    sensitivity_local_rnx = sensitivity_block_for_metric(CANONICAL_ORDER[1])
    sensitivity_local_rnx
    return


@app.cell
def _(CANONICAL_ORDER, sensitivity_block_for_metric):
    sensitivity_global_rnx = sensitivity_block_for_metric(CANONICAL_ORDER[2])
    sensitivity_global_rnx
    return


@app.cell
def _(CANONICAL_ORDER, sensitivity_block_for_metric):
    sensitivity_leiden_ari = sensitivity_block_for_metric(CANONICAL_ORDER[3])
    sensitivity_leiden_ari
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Δ (mild − harsh) vs reference benchmarks — per manipulation

    One figure per reference average (**scIB cell type**, **scIB batch**,
    **trajectory**). Grid: rows = structure metrics, columns = manipulations.
    Each point is a **dataset × model** for that manipulation; x = reference
    score, y = `Δ = score(mildest) − score(harshest)` (positive = degrades under
    harsher settings). Pearson / Spearman shown per panel.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MIN_CORR_POINTS,
    MODEL_DISPLAY_NAMES,
    MODEL_MARKERS,
    MODEL_PALETTE,
    apply_y_grid,
    mo,
    np,
    pd,
    plt,
    sensitivity,
    sns,
    stats,
):
    def _corr_with_checks(x_vals, y_vals):
        x_arr = np.asarray(x_vals, float)
        y_arr = np.asarray(y_vals, float)
        missing = {
            "r_pearson": np.nan,
            "p_pearson": np.nan,
            "r_spearman": np.nan,
            "p_spearman": np.nan,
            "n": int(len(x_arr)),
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
            "n": int(len(x_arr)),
        }

    def _format_corr(stat_row):
        if pd.isna(stat_row.get("r_pearson")):
            return f"n={stat_row.get('n', 0)}"
        return (
            f"r={stat_row['r_pearson']:.2f} (p={stat_row['p_pearson']:.3g})\n"
            f"ρ={stat_row['r_spearman']:.2f} (p={stat_row['p_spearman']:.3g})\n"
            f"n={stat_row['n']}"
        )

    _y_col = "delta_mild_minus_harsh"

    def delta_vs_ref_grid(x_col, x_label):
        nrows = len(CANONICAL_ORDER)
        ncols = len(MANIPULATION_ORDER)
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(2.9 * ncols, 2.45 * nrows),
            squeeze=False,
            sharex="col",
            sharey="row",
        )
        summary_rows = []
        legend_handles = None
        legend_labels = None
        for i, canonical in enumerate(CANONICAL_ORDER):
            for j, manip in enumerate(MANIPULATION_ORDER):
                ax = axes[i, j]
                panel = sensitivity[
                    sensitivity["intervention_name"].astype(str).eq(manip)
                    & sensitivity["canonical"].astype(str).eq(canonical)
                ].dropna(subset=[x_col, _y_col])
                if panel.empty:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=7)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                    continue
                sns.scatterplot(
                    data=panel,
                    x=x_col,
                    y=_y_col,
                    hue="model",
                    style="model",
                    palette=MODEL_PALETTE,
                    markers=MODEL_MARKERS,
                    ax=ax,
                    s=28,
                    alpha=0.8,
                    edgecolor="white",
                    linewidth=0.3,
                    legend=(i == 0 and j == 0),
                )
                if ax.legend_ is not None:
                    handles, labels = ax.get_legend_handles_labels()
                    keep_h, keep_l = [], []
                    seen = set()
                    for handle, label in zip(handles, labels):
                        if label in MODEL_PALETTE and label not in seen:
                            seen.add(label)
                            keep_h.append(handle)
                            keep_l.append(MODEL_DISPLAY_NAMES.get(label, label))
                    legend_handles, legend_labels = keep_h, keep_l
                    ax.legend_.remove()
                ax.axhline(0, color="#666666", linewidth=0.7, linestyle="--")
                corr_stats = _corr_with_checks(panel[x_col], panel[_y_col])
                summary_rows.append(
                    {
                        "reference": x_label,
                        "metric": canonical,
                        "manipulation": MANIPULATION_DISPLAY_NAMES.get(manip, manip),
                        **corr_stats,
                    }
                )
                ax.text(
                    0.02,
                    0.98,
                    _format_corr(corr_stats),
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=5.5,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
                if i == 0:
                    ax.set_title(
                        MANIPULATION_DISPLAY_NAMES.get(manip, manip), fontsize=8
                    )
                if j == 0:
                    ax.set_ylabel(f"{canonical}\nΔ mild−harsh", fontsize=7)
                else:
                    ax.set_ylabel("")
                if i == nrows - 1:
                    ax.set_xlabel(x_label, fontsize=7)
                else:
                    ax.set_xlabel("")
                ax.tick_params(labelsize=5.5)
                ax.spines[["top", "right"]].set_visible(False)
                apply_y_grid(ax)
        if legend_handles:
            fig.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                ncol=min(6, len(legend_labels)),
                frameon=False,
                bbox_to_anchor=(0.5, 1.02),
                fontsize=7,
            )
        fig.suptitle(
            f"Δ(mild − harsh) vs {x_label} by manipulation "
            "(each point = dataset × model)",
            y=1.055,
            fontsize=9,
        )
        fig.tight_layout()
        return fig, pd.DataFrame(summary_rows)

    def delta_vs_ref_block(x_col, x_label):
        fig, summary = delta_vs_ref_grid(x_col, x_label)
        return mo.vstack(
            [
                mo.md(f"#### {x_label}"),
                fig,
                summary.round(
                    {
                        "r_pearson": 3,
                        "p_pearson": 4,
                        "r_spearman": 3,
                        "p_spearman": 4,
                    }
                ).reset_index(drop=True)
                if not summary.empty
                else mo.md("_No correlation rows._"),
            ]
        )

    delta_vs_scib_cell = delta_vs_ref_block("scib_cell_type_avg", "scIB cell type")
    delta_vs_scib_batch = delta_vs_ref_block("scib_batch_avg", "scIB batch")
    delta_vs_trajectory = delta_vs_ref_block("trajectory_avg", "Trajectory")
    delta_vs_ref_panel = mo.vstack(
        [delta_vs_scib_cell, delta_vs_scib_batch, delta_vs_trajectory]
    )
    delta_vs_ref_panel
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Model rank stability across strengths

    At each strength setting, rank models within each dataset (higher score = better
    rank 1). Then measure how often the top model changes as strength increases. Stable
    models keep their relative order; unstable ones swap as noise gets harsher. One cell
    per metric (four manipulations each).
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    STRENGTH_ASCENDING_IS_HARSHER,
    apply_y_grid,
    mo,
    np,
    pd,
    plt,
):
    def model_ranks_at_strengths(frame, manipulation, canonical):
        subset = frame[
            frame["intervention_name"].astype(str).eq(manipulation)
            & frame["canonical"].astype(str).eq(canonical)
        ].copy()
        if subset.empty:
            return pd.DataFrame(), pd.DataFrame()
        subset["rank"] = subset.groupby(["dataset", "param_value"], observed=True)[
            "project_value"
        ].rank(ascending=False, method="average")
        mean_rank = (
            subset.groupby(["param_value", "model", "model_display"], observed=True)[
                "rank"
            ]
            .mean()
            .reset_index(name="mean_rank")
        )
        strengths = sorted(subset["param_value"].dropna().unique().tolist())
        if not STRENGTH_ASCENDING_IS_HARSHER.get(manipulation, True):
            strengths = list(reversed(strengths))
        stability_rows = []
        for left, right in zip(strengths[:-1], strengths[1:]):
            left_ranks = subset[subset["param_value"].eq(left)].pivot_table(
                index="dataset", columns="model", values="rank"
            )
            right_ranks = subset[subset["param_value"].eq(right)].pivot_table(
                index="dataset", columns="model", values="rank"
            )
            shared = left_ranks.index.intersection(right_ranks.index)
            if len(shared) == 0:
                continue
            rhos = []
            for dataset in shared:
                a = left_ranks.loc[dataset].dropna()
                b = right_ranks.loc[dataset].reindex(a.index).dropna()
                a = a.reindex(b.index)
                if len(a) < 3:
                    continue
                rho = float(pd.Series(a).corr(pd.Series(b), method="spearman"))
                if np.isfinite(rho):
                    rhos.append(rho)
            stability_rows.append(
                {
                    "from_strength": left,
                    "to_strength": right,
                    "mean_spearman_rank": float(np.mean(rhos)) if rhos else np.nan,
                    "n_datasets": len(rhos),
                }
            )
        return mean_rank, pd.DataFrame(stability_rows)

    def plot_mean_ranks(mean_rank, manipulation, canonical):
        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        if mean_rank.empty:
            ax.text(0.5, 0.5, "No ranks", ha="center", va="center")
            ax.set_axis_off()
            return fig
        for model in MODELS:
            model_df = mean_rank[mean_rank["model"].eq(model)].sort_values(
                "param_value"
            )
            if model_df.empty:
                continue
            style = MODEL_FIGURE_STYLES[model]
            ax.plot(
                model_df["param_value"],
                model_df["mean_rank"],
                color=style["color"],
                marker=style["marker"],
                markersize=5.5,
                markerfacecolor=style["color"],
                markeredgecolor="white",
                markeredgewidth=0.6,
                linewidth=1.8,
                label=MODEL_DISPLAY_NAMES.get(model, model),
            )
        if not STRENGTH_ASCENDING_IS_HARSHER.get(manipulation, True):
            ax.invert_xaxis()
        # Downsampling always high → low even if prior invert was skipped.
        if manipulation == "downsample":
            left, right = ax.get_xlim()
            if left < right:
                ax.set_xlim(right, left)
        ax.invert_yaxis()
        ax.set_ylabel("Mean rank (1 = best)")
        ax.set_xlabel("Strength")
        ax.set_title(
            f"Mean model rank vs strength — "
            f"{MANIPULATION_DISPLAY_NAMES.get(manipulation, manipulation)} / {canonical}"
        )
        ax.spines[["top", "right"]].set_visible(False)
        apply_y_grid(ax)
        ax.legend(frameon=False, loc="best", fontsize=8)
        fig.tight_layout()
        return fig

    def rank_block_for_metric(frame, canonical):
        blocks = [mo.md(f"### {canonical}")]
        for _manip in MANIPULATION_ORDER:
            mean_rank_df, stability_df = model_ranks_at_strengths(
                frame, _manip, canonical
            )
            blocks.append(
                mo.vstack(
                    [
                        plot_mean_ranks(mean_rank_df, _manip, canonical),
                        mo.md(
                            "Rank-order Spearman between adjacent strengths "
                            "(1 = ranks unchanged):"
                        ),
                        stability_df.reset_index(drop=True)
                        if not stability_df.empty
                        else mo.md("Not enough shared datasets for stability."),
                    ]
                )
            )
        return mo.vstack(blocks)

    return (rank_block_for_metric,)


@app.cell
def _(CANONICAL_ORDER, rank_block_for_metric, working):
    rank_distcorr = rank_block_for_metric(working, CANONICAL_ORDER[0])
    rank_distcorr
    return


@app.cell
def _(CANONICAL_ORDER, rank_block_for_metric, working):
    rank_local_rnx = rank_block_for_metric(working, CANONICAL_ORDER[1])
    rank_local_rnx
    return


@app.cell
def _(CANONICAL_ORDER, rank_block_for_metric, working):
    rank_global_rnx = rank_block_for_metric(working, CANONICAL_ORDER[2])
    rank_global_rnx
    return


@app.cell
def _(CANONICAL_ORDER, rank_block_for_metric, working):
    rank_leiden_ari = rank_block_for_metric(working, CANONICAL_ORDER[3])
    rank_leiden_ari
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Reference benchmarks vs robustness — exact scatters

    Notebook `5` correlates **manipulation-averaged** project scores with scIB. Below:
    the same points, plus an alternate y-axis using **sensitivity** (`Δ mild−harsh`
    averaged over manipulations) so we can ask whether bio/batch conservation predicts
    *robustness*, not just average preservation. One 2×3 grid per metric.
    """)
    return


@app.cell
def _(
    MIN_CORR_POINTS,
    MODEL_DISPLAY_NAMES,
    MODEL_MARKERS,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    mo,
    np,
    pd,
    plt,
    sensitivity,
    sns,
    stats,
    working,
):
    def corr_with_checks(x_vals, y_vals):
        x_arr = np.asarray(x_vals, float)
        y_arr = np.asarray(y_vals, float)
        missing = {
            "r_pearson": np.nan,
            "p_pearson": np.nan,
            "r_spearman": np.nan,
            "p_spearman": np.nan,
            "n": int(len(x_arr)),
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
            "n": int(len(x_arr)),
        }

    def format_corr(stat_row):
        if pd.isna(stat_row.get("r_pearson")):
            return "n/a"
        return (
            f"r={stat_row['r_pearson']:.2f} (p={stat_row['p_pearson']:.3g})\n"
            f"ρ={stat_row['r_spearman']:.2f} (p={stat_row['p_spearman']:.3g})"
        )

    def build_corr_grid(canonical):
        level = (
            working[working["canonical"].astype(str).eq(canonical)]
            .groupby(
                [
                    "dataset",
                    "dataset_label",
                    "model",
                    "model_display",
                    "scib_cell_type_avg",
                    "scib_batch_avg",
                    "trajectory_avg",
                    "dataset_family",
                ],
                observed=True,
            )["project_value"]
            .mean()
            .reset_index(name="manip_avg_value")
        )

        sens_metric = sensitivity[
            sensitivity["canonical"].astype(str).eq(canonical)
        ].copy()
        if sens_metric.empty:
            robustness = pd.DataFrame(
                columns=["dataset", "model", "mean_delta_mild_harsh"]
            )
        else:
            robustness = (
                sens_metric.groupby(["dataset", "model"], observed=True)[
                    "delta_mild_minus_harsh"
                ]
                .mean()
                .reset_index(name="mean_delta_mild_harsh")
            )

        corr_points = level.merge(robustness, on=["dataset", "model"], how="left")

        ref_specs = (
            ("scib_cell_type_avg", "scIB cell type"),
            ("scib_batch_avg", "scIB batch"),
            ("trajectory_avg", "Trajectory"),
        )
        y_specs = (
            ("manip_avg_value", f"{canonical} (manip avg)"),
            ("mean_delta_mild_harsh", f"{canonical} Δ mild−harsh"),
        )

        fig, axes = plt.subplots(
            len(y_specs), len(ref_specs), figsize=(11.5, 7.0), squeeze=False
        )
        corr_summary_rows = []
        legend_handles = None
        legend_labels = None
        for row_idx, (y_col, y_label) in enumerate(y_specs):
            for col_idx, (x_col, x_label) in enumerate(ref_specs):
                ax = axes[row_idx, col_idx]
                scatter_panel = corr_points.dropna(subset=[x_col, y_col])
                if scatter_panel.empty:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center")
                    ax.set_axis_off()
                    continue
                sns.scatterplot(
                    data=scatter_panel,
                    x=x_col,
                    y=y_col,
                    hue="model",
                    style="model",
                    palette=MODEL_PALETTE,
                    markers=MODEL_MARKERS,
                    ax=ax,
                    s=36,
                    alpha=0.85,
                    edgecolor="white",
                    linewidth=0.4,
                    legend=(row_idx == 0 and col_idx == 0),
                )
                if ax.legend_ is not None:
                    handles, labels = ax.get_legend_handles_labels()
                    keep_h, keep_l = [], []
                    seen = set()
                    for handle, label in zip(handles, labels):
                        if label in MODEL_PALETTE and label not in seen:
                            seen.add(label)
                            keep_h.append(handle)
                            keep_l.append(MODEL_DISPLAY_NAMES.get(label, label))
                    legend_handles, legend_labels = keep_h, keep_l
                    ax.legend_.remove()
                corr_stats = corr_with_checks(
                    scatter_panel[x_col], scatter_panel[y_col]
                )
                corr_summary_rows.append({"x": x_label, "y": y_label, **corr_stats})
                ax.text(
                    0.02,
                    0.98,
                    format_corr(corr_stats),
                    transform=ax.transAxes,
                    ha="left",
                    va="top",
                    fontsize=7,
                    bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"},
                )
                if row_idx == len(y_specs) - 1:
                    ax.set_xlabel(x_label)
                else:
                    ax.set_xlabel("")
                if col_idx == 0:
                    ax.set_ylabel(y_label)
                else:
                    ax.set_ylabel("")
                ax.spines[["top", "right"]].set_visible(False)
                apply_y_grid(ax)
                if y_col == "manip_avg_value":
                    apply_metric_ylim(ax)
        if legend_handles:
            fig.legend(
                legend_handles,
                legend_labels,
                loc="upper center",
                ncol=6,
                frameon=False,
                bbox_to_anchor=(0.5, 1.02),
            )
        fig.suptitle(f"Reference benchmarks vs robustness — {canonical}", y=1.06)
        fig.tight_layout()
        return fig, pd.DataFrame(corr_summary_rows), corr_points

    def corr_block_for_metric(canonical):
        fig, summary, points = build_corr_grid(canonical)
        block = mo.vstack(
            [
                mo.md(f"### {canonical}"),
                fig,
                summary.reset_index(drop=True)
                if not summary.empty
                else mo.md("No correlation rows."),
            ]
        )
        return block, points

    return (corr_block_for_metric,)


@app.cell
def _(CANONICAL_ORDER, corr_block_for_metric):
    corr_distcorr_block, corr_points_distcorr = corr_block_for_metric(CANONICAL_ORDER[0])
    corr_distcorr_block
    return (corr_points_distcorr,)


@app.cell
def _(CANONICAL_ORDER, corr_block_for_metric):
    corr_local_rnx_block, corr_points_local_rnx = corr_block_for_metric(
        CANONICAL_ORDER[1]
    )
    corr_local_rnx_block
    return (corr_points_local_rnx,)


@app.cell
def _(CANONICAL_ORDER, corr_block_for_metric):
    corr_global_rnx_block, corr_points_global_rnx = corr_block_for_metric(
        CANONICAL_ORDER[2]
    )
    corr_global_rnx_block
    return (corr_points_global_rnx,)


@app.cell
def _(CANONICAL_ORDER, corr_block_for_metric):
    corr_leiden_ari_block, corr_points_leiden_ari = corr_block_for_metric(
        CANONICAL_ORDER[3]
    )
    corr_leiden_ari_block
    return (corr_points_leiden_ari,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Correlation residuals — datasets that break the trend

    Fit a global linear trend of manip-averaged score vs scIB cell-type average, then
    list the largest absolute residuals (points that sit off the line). One table per
    metric.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    corr_points_distcorr,
    corr_points_global_rnx,
    corr_points_leiden_ari,
    corr_points_local_rnx,
    mo,
    np,
):
    def residual_block(corr_points, canonical):
        panel_data = corr_points.dropna(
            subset=["scib_cell_type_avg", "manip_avg_value"]
        )
        if len(panel_data) < 4:
            return mo.md(f"**{canonical}**: not enough points for residual analysis.")
        x = panel_data["scib_cell_type_avg"].to_numpy(dtype=float)
        y = panel_data["manip_avg_value"].to_numpy(dtype=float)
        coef = np.polyfit(x, y, 1)
        pred = coef[0] * x + coef[1]
        residual_table = panel_data.copy()
        residual_table["predicted"] = pred
        residual_table["residual"] = y - pred
        residual_table["abs_residual"] = residual_table["residual"].abs()
        residual_table = residual_table.sort_values("abs_residual", ascending=False)
        show_cols = [
            c
            for c in [
                "dataset_label",
                "model_display",
                "scib_cell_type_avg",
                "manip_avg_value",
                "predicted",
                "residual",
                "dataset_family",
                "mean_delta_mild_harsh",
            ]
            if c in residual_table.columns
        ]
        return mo.vstack(
            [
                mo.md(
                    f"**{canonical}** trend: "
                    f"`{canonical} ≈ {coef[0]:.3f}·scIB_cell_type + {coef[1]:.3f}`"
                ),
                residual_table[show_cols].head(15).reset_index(drop=True),
            ]
        )

    residual_panel = mo.vstack(
        [
            residual_block(corr_points_distcorr, CANONICAL_ORDER[0]),
            residual_block(corr_points_local_rnx, CANONICAL_ORDER[1]),
            residual_block(corr_points_global_rnx, CANONICAL_ORDER[2]),
            residual_block(corr_points_leiden_ari, CANONICAL_ORDER[3]),
        ]
    )
    residual_panel
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. Manipulation × strength interaction heatmap

    For a fixed metric: rows = models, columns = manipulation@strength. Cell = mean
    project score across datasets. Reveals which manipulations hurt which models most,
    without averaging strengths away. One heatmap per metric.
    """)
    return


@app.cell
def _(MANIPULATION_ORDER, mo, plt, sns, working):
    def build_interaction_heatmap(canonical):
        fig, ax = plt.subplots(figsize=(12, 4.5))
        subset = working[working["canonical"].astype(str).eq(canonical)].copy()
        if subset.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_axis_off()
            return fig

        def _fmt(v):
            try:
                return f"{float(v):g}"
            except (TypeError, ValueError):
                return str(v)

        subset["manip_strength"] = (
            subset["intervention_name"].astype(str)
            + "@"
            + subset["param_value"].map(_fmt)
        )
        col_order = []
        for manip in MANIPULATION_ORDER:
            manip_df = subset[subset["intervention_name"].eq(manip)]
            vals = sorted(manip_df["param_value"].dropna().unique().tolist())
            if manip == "downsample":
                vals = sorted(vals, reverse=True)
            col_order.extend([f"{manip}@{_fmt(v)}" for v in vals])

        heat = (
            subset.groupby(["model_display", "manip_strength"], observed=True)[
                "project_value"
            ]
            .mean()
            .reset_index()
            .pivot(
                index="model_display", columns="manip_strength", values="project_value"
            )
        )
        heat = heat.reindex(columns=[c for c in col_order if c in heat.columns])
        sns.heatmap(
            heat,
            cmap="viridis",
            ax=ax,
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": canonical},
        )
        ax.set_title(f"Mean {canonical} by model × manipulation@strength")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="x", labelrotation=55, labelsize=7)
        fig.tight_layout()
        return fig

    def heatmap_block_for_metric(canonical):
        return mo.vstack(
            [mo.md(f"### {canonical}"), build_interaction_heatmap(canonical)]
        )

    return (heatmap_block_for_metric,)


@app.cell
def _(CANONICAL_ORDER, heatmap_block_for_metric):
    heatmap_distcorr = heatmap_block_for_metric(CANONICAL_ORDER[0])
    heatmap_distcorr
    return


@app.cell
def _(CANONICAL_ORDER, heatmap_block_for_metric):
    heatmap_local_rnx = heatmap_block_for_metric(CANONICAL_ORDER[1])
    heatmap_local_rnx
    return


@app.cell
def _(CANONICAL_ORDER, heatmap_block_for_metric):
    heatmap_global_rnx = heatmap_block_for_metric(CANONICAL_ORDER[2])
    heatmap_global_rnx
    return


@app.cell
def _(CANONICAL_ORDER, heatmap_block_for_metric):
    heatmap_leiden_ari = heatmap_block_for_metric(CANONICAL_ORDER[3])
    heatmap_leiden_ari
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 8. Score-profile geometry (models as trajectories in strength-space)

    Flatten each **dataset × model** into a vector of scores over `(manipulation,
    strength)` for a metric, then project with PCA. Nearby points share similar
    robustness *profiles*, not just similar averages. Same projection shown **side by
    side**: left colored (and marked) by model using the shared figure styles; right
    colored by sequencing technology. One pair of panels per metric.
    """)
    return


@app.cell
def _(
    MANIPULATION_ORDER,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MODEL_PALETTE,
    PCA,
    apply_y_grid,
    mo,
    pd,
    plt,
    working,
):
    def build_profile_matrix(canonical):
        subset = working[working["canonical"].astype(str).eq(canonical)].copy()
        if subset.empty:
            return pd.DataFrame(), []

        def _fmt(v):
            try:
                return f"{float(v):g}"
            except (TypeError, ValueError):
                return str(v)

        feature_order = []
        for manip in MANIPULATION_ORDER:
            manip_df = subset[subset["intervention_name"].eq(manip)]
            vals = sorted(manip_df["param_value"].dropna().unique().tolist())
            if manip == "downsample":
                vals = sorted(vals, reverse=True)
            feature_order.extend([f"{manip}@{_fmt(v)}" for v in vals])

        subset["feature"] = (
            subset["intervention_name"].astype(str)
            + "@"
            + subset["param_value"].map(_fmt)
        )
        index_cols = [
            "dataset",
            "dataset_label",
            "model",
            "model_display",
            "dataset_family",
        ]
        if "technology_group" in subset.columns:
            index_cols.append("technology_group")
        wide = subset.pivot_table(
            index=index_cols,
            columns="feature",
            values="project_value",
            aggfunc="mean",
        )
        wide = wide.reindex(columns=[c for c in feature_order if c in wide.columns])
        wide = wide.dropna(axis=0, how="any")
        return wide.reset_index(), list(wide.columns)

    def _category_palette(categories):
        with plt.style.context("tableau-colorblind10"):
            colors = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
        return {
            cat: colors[idx % len(colors)] for idx, cat in enumerate(list(categories))
        }

    def _scatter_colored(ax, plot_df, color_col, color_palette, title, marker_by=None):
        for color_key, color_df in plot_df.groupby(color_col, observed=True):
            if marker_by == "model" and "model" in color_df.columns:
                # One model per color_key when coloring by model_legend.
                model_key = color_df["model"].iloc[0]
                marker = MODEL_FIGURE_STYLES.get(model_key, {}).get("marker", "o")
                ax.scatter(
                    color_df["PC1"],
                    color_df["PC2"],
                    c=color_palette.get(color_key, "gray"),
                    marker=marker,
                    s=42,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.4,
                    label=str(color_key),
                )
            else:
                ax.scatter(
                    color_df["PC1"],
                    color_df["PC2"],
                    c=color_palette.get(color_key, "gray"),
                    marker="o",
                    s=42,
                    alpha=0.85,
                    edgecolors="white",
                    linewidths=0.4,
                    label=str(color_key),
                )
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
        apply_y_grid(ax)
        handles, labels = ax.get_legend_handles_labels()
        seen = set()
        keep_h, keep_l = [], []
        for handle, label in zip(handles, labels):
            if label in seen:
                continue
            seen.add(label)
            keep_h.append(handle)
            keep_l.append(label)
        ax.legend(keep_h, keep_l, frameon=False, fontsize=7, loc="best")

    def plot_profile_pca(meta_df, features, canonical):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)
        if meta_df.empty or len(features) < 2 or len(meta_df) < 3:
            for ax in axes:
                ax.text(
                    0.5, 0.5, "Not enough complete profiles", ha="center", va="center"
                )
                ax.set_axis_off()
            return fig, pd.DataFrame()

        X = meta_df[features].to_numpy(dtype=float)
        pca = PCA(n_components=2)
        coords = pca.fit_transform(X)
        meta_cols = [
            c
            for c in [
                "dataset_label",
                "model",
                "model_display",
                "dataset_family",
                "technology_group",
            ]
            if c in meta_df.columns
        ]
        plot_df = meta_df[meta_cols].copy()
        plot_df["PC1"] = coords[:, 0]
        plot_df["PC2"] = coords[:, 1]

        pc1_lab = f"PC1 ({100 * pca.explained_variance_ratio_[0]:.1f}%)"
        pc2_lab = f"PC2 ({100 * pca.explained_variance_ratio_[1]:.1f}%)"

        model_palette = {
            model: MODEL_PALETTE.get(model, "gray")
            for model in plot_df["model"].unique()
        }
        model_display_palette = {
            MODEL_DISPLAY_NAMES.get(m, m): model_palette[m] for m in model_palette
        }
        plot_df["model_legend"] = plot_df["model"].map(
            lambda m: MODEL_DISPLAY_NAMES.get(m, m)
        )
        _scatter_colored(
            axes[0],
            plot_df,
            "model_legend",
            model_display_palette,
            "Color by model",
            marker_by="model",
        )

        if "technology_group" in plot_df.columns:
            tech_order = sorted(plot_df["technology_group"].astype(str).unique())
            tech_palette = _category_palette(tech_order)
            _scatter_colored(
                axes[1],
                plot_df,
                "technology_group",
                tech_palette,
                "Color by technology",
            )
        else:
            fam_order = sorted(plot_df["dataset_family"].astype(str).unique())
            fam_palette = _category_palette(fam_order)
            _scatter_colored(
                axes[1],
                plot_df,
                "dataset_family",
                fam_palette,
                "Color by dataset family",
            )

        for ax in axes:
            ax.set_xlabel(pc1_lab)
            ax.set_ylabel(pc2_lab)

        fig.suptitle(
            f"PCA of {canonical} strength profiles "
            f"(n={len(plot_df)}, {len(features)} features)",
            fontsize=10,
            y=1.02,
        )
        fig.tight_layout()
        return fig, plot_df

    def profile_block_for_metric(canonical):
        meta_df, features = build_profile_matrix(canonical)
        fig, coords = plot_profile_pca(meta_df, features, canonical)
        if coords.empty:
            table_block = mo.md("No complete profiles for extremes.")
        else:
            extremes = pd.concat(
                [
                    coords.sort_values("PC1").head(6),
                    coords.sort_values("PC1").tail(6),
                ]
            )[
                [
                    c
                    for c in [
                        "dataset_label",
                        "model_display",
                        "dataset_family",
                        "technology_group",
                        "PC1",
                        "PC2",
                    ]
                    if c in coords.columns
                ]
            ].reset_index(drop=True)
            table_block = extremes
        return mo.vstack(
            [
                mo.md(f"### {canonical}"),
                fig,
                mo.md(f"Extreme PC1 profiles — {canonical}:"),
                table_block,
            ]
        )

    return (profile_block_for_metric,)


@app.cell
def _(CANONICAL_ORDER, profile_block_for_metric):
    profile_distcorr = profile_block_for_metric(CANONICAL_ORDER[0])
    profile_distcorr
    return


@app.cell
def _(CANONICAL_ORDER, profile_block_for_metric):
    profile_local_rnx = profile_block_for_metric(CANONICAL_ORDER[1])
    profile_local_rnx
    return


@app.cell
def _(CANONICAL_ORDER, profile_block_for_metric):
    profile_global_rnx = profile_block_for_metric(CANONICAL_ORDER[2])
    profile_global_rnx
    return


@app.cell
def _(CANONICAL_ORDER, profile_block_for_metric):
    profile_leiden_ari = profile_block_for_metric(CANONICAL_ORDER[3])
    profile_leiden_ari
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 9. Per-dataset strength curves

    One panel per dataset: **model lines** vs manipulation strength. This is the view
    that averaging in `4.1` hides — which datasets drive the mean, and where model
    rankings flip with strength. Split into one cell per metric (each renders the four
    manipulations, faceted by dataset) to keep outputs small.
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    PARAM_AXIS_LABELS,
    STRENGTH_ASCENDING_IS_HARSHER,
    apply_metric_ylim,
    apply_y_grid,
    mo,
    plt,
):
    def plot_all_dataset_strength_curves(frame, manipulation, canonical):
        subset = frame[
            frame["intervention_name"].astype(str).eq(manipulation)
            & frame["canonical"].astype(str).eq(canonical)
        ].copy()
        if subset.empty:
            fig, ax = plt.subplots(figsize=(5, 2))
            ax.text(0.5, 0.5, "No data for selection", ha="center", va="center")
            ax.set_axis_off()
            return fig

        datasets = sorted(subset["dataset"].astype(str).unique())
        n = len(datasets)
        ncols = min(7, n)
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=(2.15 * ncols, 1.85 * nrows),
            squeeze=False,
            gridspec_kw={"wspace": 0.18, "hspace": 0.35},
        )
        flat_axes = [ax for row in axes for ax in row]
        ascending = STRENGTH_ASCENDING_IS_HARSHER.get(manipulation, True)
        for idx, (ax, dataset) in enumerate(zip(flat_axes, datasets)):
            col = idx % ncols
            ds_subset = subset[subset["dataset"].astype(str).eq(dataset)]
            for model, model_df in ds_subset.groupby("model", observed=True):
                model_df = model_df.sort_values("param_value", ascending=True)
                style = MODEL_FIGURE_STYLES.get(
                    model, {"color": "gray", "marker": "o"}
                )
                ax.plot(
                    model_df["param_value"],
                    model_df["project_value"],
                    color=style["color"],
                    marker=style["marker"],
                    label=MODEL_DISPLAY_NAMES.get(model, model),
                    linewidth=1.5,
                    markersize=4,
                    markerfacecolor=style["color"],
                    markeredgecolor="white",
                    markeredgewidth=0.5,
                )
            # Downsampling always high → low (mild → harsh).
            if manipulation == "downsample":
                left, right = ax.get_xlim()
                if left < right:
                    ax.set_xlim(right, left)
            elif not ascending:
                ax.invert_xaxis()
            _label = ds_subset["dataset_label"].iloc[0]
            ax.set_title(str(_label), fontsize=7, pad=2)
            apply_metric_ylim(ax)
            ax.tick_params(labelsize=6, pad=1)
            ax.spines[["top", "right"]].set_visible(False)
            apply_y_grid(ax)

            is_left = col == 0
            is_bottom = idx + ncols >= n
            if is_left:
                ax.set_ylabel(canonical, fontsize=7)
            else:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            if is_bottom:
                ax.set_xlabel(
                    PARAM_AXIS_LABELS.get(manipulation, "strength"), fontsize=7
                )
            else:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
        for ax in flat_axes[n:]:
            ax.set_axis_off()
        _handles, _labels = flat_axes[0].get_legend_handles_labels()
        fig.tight_layout(pad=0.25, w_pad=0.25, h_pad=0.4, rect=[0, 0, 1, 0.93])
        if _handles:
            fig.legend(
                _handles,
                _labels,
                frameon=False,
                loc="lower center",
                ncol=min(6, len(_labels)),
                bbox_to_anchor=(0.5, 0.935),
                fontsize=7,
                borderaxespad=0,
            )
        fig.suptitle(
            f"{MANIPULATION_DISPLAY_NAMES.get(manipulation, manipulation)} — {canonical}",
            fontsize=10,
            y=0.995,
        )
        return fig

    def dataset_curves_cell(frame, canonical, manipulation):
        # One faceted figure for a single metric × manipulation, kept in its own
        # cell so no single output stacks enough panels to hit the size limit.
        return mo.vstack(
            [
                mo.md(
                    f"### {canonical} — "
                    f"{MANIPULATION_DISPLAY_NAMES.get(manipulation, manipulation)}"
                ),
                plot_all_dataset_strength_curves(frame, manipulation, canonical),
            ]
        )

    return (dataset_curves_cell,)


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_distcorr_downsample = dataset_curves_cell(
        working, CANONICAL_ORDER[0], MANIPULATION_ORDER[0]
    )
    dataset_curves_distcorr_downsample
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_distcorr_dropout = dataset_curves_cell(
        working, CANONICAL_ORDER[0], MANIPULATION_ORDER[1]
    )
    dataset_curves_distcorr_dropout
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_distcorr_poisson = dataset_curves_cell(
        working, CANONICAL_ORDER[0], MANIPULATION_ORDER[2]
    )
    dataset_curves_distcorr_poisson
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_distcorr_smoothing = dataset_curves_cell(
        working, CANONICAL_ORDER[0], MANIPULATION_ORDER[3]
    )
    dataset_curves_distcorr_smoothing
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_local_rnx_downsample = dataset_curves_cell(
        working, CANONICAL_ORDER[1], MANIPULATION_ORDER[0]
    )
    dataset_curves_local_rnx_downsample
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_local_rnx_dropout = dataset_curves_cell(
        working, CANONICAL_ORDER[1], MANIPULATION_ORDER[1]
    )
    dataset_curves_local_rnx_dropout
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_local_rnx_poisson = dataset_curves_cell(
        working, CANONICAL_ORDER[1], MANIPULATION_ORDER[2]
    )
    dataset_curves_local_rnx_poisson
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_local_rnx_smoothing = dataset_curves_cell(
        working, CANONICAL_ORDER[1], MANIPULATION_ORDER[3]
    )
    dataset_curves_local_rnx_smoothing
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_global_rnx_downsample = dataset_curves_cell(
        working, CANONICAL_ORDER[2], MANIPULATION_ORDER[0]
    )
    dataset_curves_global_rnx_downsample
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_global_rnx_dropout = dataset_curves_cell(
        working, CANONICAL_ORDER[2], MANIPULATION_ORDER[1]
    )
    dataset_curves_global_rnx_dropout
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_global_rnx_poisson = dataset_curves_cell(
        working, CANONICAL_ORDER[2], MANIPULATION_ORDER[2]
    )
    dataset_curves_global_rnx_poisson
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_global_rnx_smoothing = dataset_curves_cell(
        working, CANONICAL_ORDER[2], MANIPULATION_ORDER[3]
    )
    dataset_curves_global_rnx_smoothing
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_leiden_ari_downsample = dataset_curves_cell(
        working, CANONICAL_ORDER[3], MANIPULATION_ORDER[0]
    )
    dataset_curves_leiden_ari_downsample
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_leiden_ari_dropout = dataset_curves_cell(
        working, CANONICAL_ORDER[3], MANIPULATION_ORDER[1]
    )
    dataset_curves_leiden_ari_dropout
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_leiden_ari_poisson = dataset_curves_cell(
        working, CANONICAL_ORDER[3], MANIPULATION_ORDER[2]
    )
    dataset_curves_leiden_ari_poisson
    return


@app.cell
def _(CANONICAL_ORDER, MANIPULATION_ORDER, dataset_curves_cell, working):
    dataset_curves_leiden_ari_smoothing = dataset_curves_cell(
        working, CANONICAL_ORDER[3], MANIPULATION_ORDER[3]
    )
    dataset_curves_leiden_ari_smoothing
    return


if __name__ == "__main__":
    app.run()
