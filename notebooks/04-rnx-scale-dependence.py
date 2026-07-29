import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # RNX in depth

    Full **$R_{NX}(u)$** curves and **k-band endpoints** from stored
    `rnx_curve_json` in `6.3-analysis` (embedding space, all cells).

    0. Setup + load null-corrected scores (`avg`, `long`)
    0b. Geneformer $\Delta$GL vs n cell types (per dataset)
    0c. Spearman ρ(Local RNX, n cell types) — models × manips
    0d. Publication figure — Local RNX vs n cell types heatmap
    1. Raw $R_{NX}(u)$ curves — curated atlases (6 manip settings)
    1a. Raw $R_{NX}(u)$ curves — all Droplet datasets
    1a′. Geneformer per-cell $R_{NX}$ UMAPs — Droplet @ $f=0.95$
    1b. Publication figure — mild downsampling (Brain, Spatial, Dendritic cells)
    1c. UMAP vignettes — RNX-curve atlases (models × mild / harsh manips)
    2. $R_{NX}$ at $k_{\min}$ / $k_{\max}$ — mildest vs harshest
    2b. Publication figure — cohort $k$-band strip plot at downsampling $f=0.95$
    3. Per-cell $R_{NX}$ UMAPs — ref / mild DS × atlases (CT + $R_{NX}$)
    3b. Publication figure — per-cell $R_{NX}$ UMAPs (11.5 × 10 cm)
    4. Brain — oligodendrocyte vs neuron per-cell $R_{NX}$

    Data: `6.3-analysis` + curated `data/test-datasets.csv` +
    `results/per_cell_rnx/per_cell_rnx.parquet`.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup
    """)
    return


@app.cell
def _():
    import warnings
    import os
from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import yaml
    from scipy import stats
    from scfm_controlled_manipulations.dataset_labels import assign_dataset_labels
    from scfm_controlled_manipulations.io import (
        evaluation_structure_nulls_parquet_path,
        intervention_id as make_intervention_id,
    )
    from scfm_controlled_manipulations.sweep_config import expand_intervention_specs

    warnings.filterwarnings("ignore", category=FutureWarning)

    def _repo_root():
        try:
            return Path(__file__).resolve().parents[1]
        except NameError:
            _cwd = Path.cwd().resolve()
            for _candidate in (_cwd, *_cwd.parents):
                if (_candidate / "data" / "test-datasets.csv").is_file():
                    return _candidate
            return _cwd

    REPO_ROOT = _repo_root()
    CURATED_DATASETS_PATH = REPO_ROOT / "data" / "test-datasets.csv"
    DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
    VAULT_ROOT = Path(
        os.environ.get(
            "SCFM_VAULT_ROOT",
            "/vault/amoneim/scfm-controlled-manipulations",
        )
    )
    ANALYSIS_ROOT = Path(
        os.environ.get("SCFM_ANALYSIS_ROOT", str(VAULT_ROOT / "6.2-analysis"))
    )
    MAN_EMB_ROOT = Path(
        os.environ.get(
            "SCFM_MAN_EMB_ROOT", str(VAULT_ROOT / "5.2-manipulation-embeddings")
        )
    )
    UMAP_COORDS_ROOT = Path(
        os.environ.get("SCFM_UMAP_ROOT", str(VAULT_ROOT / "6-analysis"))
    )
    FIGURE_RNX_DIR = REPO_ROOT / "figures" / "rnx-indepth"
    FIGURE_RNX_PUB_WIDTH_MM = 115.0  # 11.5 cm — three horizontal panels
    FIGURE_RNX_PUB_HEIGHT_MM = 45.0  # 4.5 cm incl. bottom legend
    FIGURE_RNX_PUB_BARE_HEIGHT_MM = FIGURE_RNX_PUB_HEIGHT_MM * 0.75  # 3.375 cm
    FIGURE_RNX_TICK_FONT_SIZE = 6  # Arial 6 pt ticks at 11.5 cm
    FIGURE_RNX_TITLE_FONT_SIZE = 7  # panel / suptitle at 11.5 cm
    FIGURE_RNX_HEATMAP_WIDTH_MM = 35.0  # 3.5 cm
    FIGURE_RNX_HEATMAP_HEIGHT_MM = 46.2  # 4.62 cm (~10% taller than 4.2 cm)
    FIGURE_RNX_HEATMAP_BARE_HEIGHT_MM = FIGURE_RNX_HEATMAP_HEIGHT_MM * 0.75
    FIGURE_RNX_UMAP_PUB_WIDTH_MM = 120.0  # 11.5 cm
    FIGURE_RNX_UMAP_PUB_HEIGHT_MM = 75.0  # 10 cm
    PER_CELL_RNX_PATH = (
        REPO_ROOT / "results" / "per_cell_rnx" / "per_cell_rnx.parquet"
    )

    MODELS = (
        "pca",
        "scgpt",
        "geneformer",
        "scfoundation",
        "scimilarity",
        "scconcept",
    )
    MODEL_DISPLAY_NAMES = {
        "pca": "PCA",
        "scgpt": "scGPT",
        "geneformer": "Geneformer",
        "scfoundation": "scFoundation",
        "scimilarity": "SCimilarity",
        "scconcept": "scConcept",
    }
    with plt.style.context("tableau-colorblind10"):
        _tableau = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    MODEL_PALETTE = {
        _m: _tableau[_i % len(_tableau)] for _i, _m in enumerate(MODELS)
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
    PARAM_KEYS = {
        "downsample": "fraction",
        "gene_dropout": "dropout_rate",
        "local_smoothing": "k",
        "poisson_resampling": "iterations",
    }
    PARAM_AXIS_LABELS = {
        "downsample": "Fraction",
        "gene_dropout": "Dropout Rate",
        "poisson_resampling": "Iterations",
        "local_smoothing": "K",
    }
    CANONICAL_METRICS = {
        "viscore_local_sp": "Local RNX",
        "viscore_global_sp": "Global RNX",
        "distcorr": "DistCorr",
        "leiden_ari": "Leiden ARI",
    }

    FIGURE_FONT_SIZE = 8
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial", "sans-serif"],
            "font.size": FIGURE_FONT_SIZE,
            "axes.titlesize": FIGURE_FONT_SIZE,
            "axes.labelsize": FIGURE_FONT_SIZE,
            "xtick.labelsize": FIGURE_FONT_SIZE,
            "ytick.labelsize": FIGURE_FONT_SIZE,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )

    def apply_y_grid(ax):
        ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0)
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_color("#333333")
        ax.spines["left"].set_color("#333333")

    def apply_metric_ylim(ax):
        ax.set_ylim(-0.05, 1.05)

    def short_label(label, max_len=22):
        _text = str(label)
        for _prefix in (
            "Dynverse - ",
            "scEval - ",
            "scFM-Eval - ",
            "HER2ST - ",
            "Trajectory - ",
            "spatialLIBD - ",
        ):
            _text = _text.replace(_prefix, "")
        return _text if len(_text) <= max_len else _text[: max_len - 1] + "…"

    return (
        ANALYSIS_ROOT,
        CANONICAL_METRICS,
        CURATED_DATASETS_PATH,
        DEFAULT_CONFIG_PATH,
        FIGURE_RNX_DIR,
        FIGURE_RNX_HEATMAP_BARE_HEIGHT_MM,
        FIGURE_RNX_HEATMAP_HEIGHT_MM,
        FIGURE_RNX_HEATMAP_WIDTH_MM,
        FIGURE_RNX_PUB_BARE_HEIGHT_MM,
        FIGURE_RNX_PUB_HEIGHT_MM,
        FIGURE_RNX_PUB_WIDTH_MM,
        FIGURE_RNX_TICK_FONT_SIZE,
        FIGURE_RNX_TITLE_FONT_SIZE,
        FIGURE_RNX_UMAP_PUB_HEIGHT_MM,
        FIGURE_RNX_UMAP_PUB_WIDTH_MM,
        MANIPULATION_DISPLAY_NAMES,
        MANIPULATION_ORDER,
        MAN_EMB_ROOT,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_PALETTE,
        PARAM_AXIS_LABELS,
        PARAM_KEYS,
        PER_CELL_RNX_PATH,
        UMAP_COORDS_ROOT,
        apply_metric_ylim,
        apply_y_grid,
        assign_dataset_labels,
        evaluation_structure_nulls_parquet_path,
        expand_intervention_specs,
        make_intervention_id,
        mo,
        np,
        pd,
        plt,
        short_label,
        stats,
        yaml,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load scores
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    CANONICAL_METRICS,
    CURATED_DATASETS_PATH,
    DEFAULT_CONFIG_PATH,
    MODELS,
    MODEL_DISPLAY_NAMES,
    PARAM_KEYS,
    assign_dataset_labels,
    evaluation_structure_nulls_parquet_path,
    expand_intervention_specs,
    make_intervention_id,
    np,
    pd,
    yaml,
):
    _curated = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_PATH))
    _meta = _curated[
        ["dataset", "dataset_label", "Technology", "n_cell_types", "Meta origin"]
    ].drop_duplicates("dataset")
    _meta["n_cell_types"] = pd.to_numeric(_meta["n_cell_types"], errors="coerce")
    _curated_names = set(_meta["dataset"].astype(str))

    _config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    _param_rows = []
    for _spec in expand_intervention_specs(_config["interventions"]):
        _name = _spec["name"]
        if _name not in PARAM_KEYS:
            continue
        _param_rows.append(
            {
                "intervention_id": make_intervention_id(_name, _spec["kwargs"]),
                "intervention_name": _name,
                "param_value": _spec["kwargs"][PARAM_KEYS[_name]],
            }
        )
    _param_lu = pd.DataFrame(_param_rows)

    def _null_mean(values):
        _arr = np.asarray(values, dtype=float).ravel()
        _arr = _arr[np.isfinite(_arr)]
        return float(_arr.mean()) if _arr.size else np.nan

    _metric_frames = []
    _null_frames = []
    for _dataset in sorted(_curated_names):
        for _model in MODELS:
            _metrics_path = (
                ANALYSIS_ROOT / _dataset / "evaluation" / f"{_model}_metrics.csv"
            )
            if _metrics_path.is_file() and _metrics_path.stat().st_size > 0:
                _frame = pd.read_csv(_metrics_path)
                _frame["dataset"] = _dataset
                _frame["model"] = _model
                _metric_frames.append(_frame)
            _nulls_path = evaluation_structure_nulls_parquet_path(
                ANALYSIS_ROOT / _dataset, _model
            )
            if _nulls_path.is_file() and _nulls_path.stat().st_size > 0:
                _nframe = pd.read_parquet(
                    _nulls_path,
                    columns=[
                        "intervention_id",
                        "intervention_name",
                        "metric_name",
                        "null_values",
                    ],
                )
                _nframe["dataset"] = _dataset
                _nframe["model"] = _model
                _null_frames.append(_nframe)

    _metrics_raw = pd.concat(_metric_frames, ignore_index=True)
    _nulls_raw = pd.concat(_null_frames, ignore_index=True)
    _metrics_raw = _metrics_raw[
        _metrics_raw["metric_name"].astype(str).isin(CANONICAL_METRICS)
        & _metrics_raw["space"].astype(str).eq("embedding")
        & ~_metrics_raw["intervention_name"].astype(str).eq("reference")
    ].copy()
    _metrics_raw["canonical"] = _metrics_raw["metric_name"].map(CANONICAL_METRICS)
    _metrics_raw["value_mean"] = pd.to_numeric(
        _metrics_raw["value_mean"], errors="coerce"
    )

    long = (
        _metrics_raw.groupby(
            [
                "dataset",
                "model",
                "canonical",
                "intervention_id",
                "intervention_name",
            ],
            observed=True,
            as_index=False,
        )
        .agg(obs=("value_mean", "mean"), n_cells=("n_cells", "first"))
        .merge(
            _param_lu,
            on=["intervention_id", "intervention_name"],
            how="left",
        )
        .merge(_meta, on="dataset", how="inner")
    )
    long["param_value"] = pd.to_numeric(long["param_value"], errors="coerce")
    long["model_display"] = long["model"].map(
        lambda _m: MODEL_DISPLAY_NAMES.get(_m, _m)
    )

    _nulls_raw = _nulls_raw[
        _nulls_raw["metric_name"].astype(str).isin(CANONICAL_METRICS)
        & ~_nulls_raw["intervention_name"].astype(str).eq("reference")
    ].copy()
    _nulls_raw["canonical"] = _nulls_raw["metric_name"].map(CANONICAL_METRICS)
    _nulls_raw["null_mean"] = _nulls_raw["null_values"].map(_null_mean)
    _nulls_agg = (
        _nulls_raw.drop(columns=["null_values"])
        .groupby(
            [
                "dataset",
                "model",
                "canonical",
                "intervention_id",
                "intervention_name",
            ],
            observed=True,
            as_index=False,
        )
        .agg(null_mean=("null_mean", "mean"))
    )
    long = long.merge(
        _nulls_agg,
        on=[
            "dataset",
            "model",
            "canonical",
            "intervention_id",
            "intervention_name",
        ],
        how="left",
    )
    _mu = pd.to_numeric(long["null_mean"], errors="coerce")
    _obs = pd.to_numeric(long["obs"], errors="coerce")
    long["null_corr"] = np.where(
        np.isfinite(_mu) & np.isfinite(_obs) & (_mu < 1.0),
        (_obs - _mu) / (1.0 - _mu),
        np.nan,
    )

    avg = (
        long.groupby(
            ["dataset", "model", "canonical", "intervention_name"],
            observed=True,
            as_index=False,
        )
        .agg(
            score=("null_corr", "mean"),
            n_cells=("n_cells", "first"),
        )
        .merge(
            long[
                [
                    "dataset",
                    "dataset_label",
                    "n_cell_types",
                    "model_display",
                    "model",
                ]
            ].drop_duplicates(["dataset", "model"]),
            on=["dataset", "model"],
            how="left",
        )
    )
    n_curated = len(_curated_names)
    return avg, long


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Geneformer $\Delta$GL vs n cell types

    One point per dataset. **$\Delta$GL = Global RNX − Local RNX** (null-corrected),
    averaged over all manipulations and strengths. Top 10 by $\Delta$GL (red labels)
    and top 10 by n cell types (blue labels) are annotated. Dashed line at zero:
    Local and Global agree on average.
    """)
    return


@app.cell
def _(
    MANIPULATION_ORDER,
    MODEL_PALETTE,
    apply_y_grid,
    long,
    plt,
    short_label,
    stats,
):
    _gf = long[
        long["model"].eq("geneformer")
        & long["canonical"].isin(("Local RNX", "Global RNX"))
        & long["intervention_name"].isin(MANIPULATION_ORDER)
    ].copy()
    _wide = (
        _gf.pivot_table(
            index=[
                "dataset",
                "dataset_label",
                "n_cell_types",
                "intervention_name",
                "param_value",
            ],
            columns="canonical",
            values="null_corr",
            aggfunc="first",
        )
        .reset_index()
        .dropna(subset=["Local RNX", "Global RNX"])
    )
    _wide["gap_GL"] = _wide["Global RNX"] - _wide["Local RNX"]
    _per_ds = (
        _wide.groupby(
            ["dataset", "dataset_label", "n_cell_types"], observed=True, as_index=False
        )
        .agg(gap_GL=("gap_GL", "mean"))
        .dropna(subset=["n_cell_types", "gap_GL"])
    )

    fig_dgl, ax_dgl = plt.subplots(figsize=(6.8, 4.6), facecolor="white")
    ax_dgl.scatter(
        _per_ds["n_cell_types"],
        _per_ds["gap_GL"],
        s=28,
        c=MODEL_PALETTE["geneformer"],
        alpha=0.75,
        edgecolors="white",
        linewidths=0.3,
        zorder=3,
    )
    _top_dgl = _per_ds.nlargest(10, "gap_GL")
    _top_nt = _per_ds.nlargest(10, "n_cell_types")
    _labeled = set()
    for _r in _top_dgl.itertuples():
        ax_dgl.annotate(
            short_label(_r.dataset_label, 16),
            (_r.n_cell_types, _r.gap_GL),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=5.5,
            color="#B10026",
            zorder=4,
        )
        _labeled.add(_r.dataset)
    for _r in _top_nt.itertuples():
        if _r.dataset in _labeled:
            continue
        ax_dgl.annotate(
            short_label(_r.dataset_label, 16),
            (_r.n_cell_types, _r.gap_GL),
            textcoords="offset points",
            xytext=(4, -9),
            fontsize=5.5,
            color="#006ba4",
            zorder=4,
        )
        _labeled.add(_r.dataset)
    ax_dgl.axhline(0.0, color="#333", linestyle="--", linewidth=0.8, zorder=1)
    apply_y_grid(ax_dgl)
    ax_dgl.spines[["top", "right"]].set_visible(False)
    ax_dgl.set_xlabel("n cell types", fontsize=8)
    ax_dgl.set_ylabel(r"mean $\Delta$GL (Global − Local RNX)", fontsize=8)
    ax_dgl.set_title(
        "Geneformer — per-dataset Global−Local gap vs n cell types",
        fontsize=9,
        pad=6,
    )
    if len(_per_ds) >= 6:
        _rho, _pv = stats.spearmanr(_per_ds["n_cell_types"], _per_ds["gap_GL"])
        ax_dgl.text(
            0.03,
            0.97,
            f"Spearman ρ = {_rho:+.2f}  (p = {_pv:.3g}, n = {len(_per_ds)})",
            transform=ax_dgl.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
    fig_dgl.tight_layout()
    fig_dgl
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Descriptor: n cell types

    Same as `7.2-models-in-depth` §4 — Spearman ρ of null-corrected **Local RNX**
    vs **n cell types** (models × manipulations), plus scatter panels to inspect points.
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    mo,
    np,
    pd,
    plt,
    stats,
):
    def _spearman_model_manip(frame, metric, x_col):
        _rho = pd.DataFrame(
            index=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
            columns=[MANIPULATION_DISPLAY_NAMES[_m] for _m in MANIPULATION_ORDER],
            dtype=float,
        )
        _pval = _rho.copy()
        for _model in MODELS:
            for _manip in MANIPULATION_ORDER:
                _s = frame[
                    frame["model"].eq(_model)
                    & frame["canonical"].eq(metric)
                    & frame["intervention_name"].eq(_manip)
                ][["score", x_col]].dropna()
                if len(_s) < 6:
                    continue
                _r, _pv = stats.spearmanr(_s["score"], _s[x_col])
                _rho.loc[
                    MODEL_DISPLAY_NAMES[_model],
                    MANIPULATION_DISPLAY_NAMES[_manip],
                ] = float(_r)
                _pval.loc[
                    MODEL_DISPLAY_NAMES[_model],
                    MANIPULATION_DISPLAY_NAMES[_manip],
                ] = float(_pv)
        return _rho, _pval

    def _corr_heatmap(matrix, title, *, pvalues=None, vmin=-1, vmax=1):
        _alpha = 0.05
        _fig, _ax = plt.subplots(
            figsize=(
                max(4.6, 1.2 * matrix.shape[1] + 1.4),
                max(2.8, 0.5 * matrix.shape[0] + 1.1),
            ),
            facecolor="white",
        )
        _im = _ax.imshow(
            matrix.to_numpy(float),
            vmin=vmin,
            vmax=vmax,
            cmap="RdBu_r",
            aspect="auto",
            interpolation="nearest",
        )
        _ax.set_xticks(range(len(matrix.columns)))
        _ax.set_xticklabels(
            [str(_c) for _c in matrix.columns],
            rotation=30,
            ha="right",
            fontsize=7,
        )
        _ax.set_yticks(range(len(matrix.index)))
        _ax.set_yticklabels([str(_r) for _r in matrix.index], fontsize=7)
        _p = (
            pvalues.reindex(index=matrix.index, columns=matrix.columns)
            if pvalues is not None
            else None
        )
        for _i in range(matrix.shape[0]):
            for _j in range(matrix.shape[1]):
                _v = matrix.iloc[_i, _j]
                if _v != _v:
                    _ax.text(
                        _j, _i, "—", ha="center", va="center", fontsize=6.5, color="#666"
                    )
                    continue
                _star = ""
                if _p is not None:
                    _pv = _p.iloc[_i, _j]
                    if pd.notna(_pv) and float(_pv) < _alpha:
                        _star = "*"
                _dark = abs(float(_v)) > 0.55
                _ax.text(
                    _j,
                    _i,
                    f"{_v:.2f}{_star}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if _dark else "#222",
                )
        _title = f"{title} (* p<{_alpha:g})" if _p is not None else title
        _ax.set_title(_title, fontsize=8)
        _fig.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
        _fig.tight_layout()
        return _fig

    def _local_ntypes_scatter_grid(frame):
        _metric = "Local RNX"
        _x_col = "n_cell_types"
        _fig, _axes = plt.subplots(
            1,
            len(MANIPULATION_ORDER),
            figsize=(2.55 * len(MANIPULATION_ORDER), 2.6),
            sharex=True,
            sharey=True,
            squeeze=False,
            facecolor="white",
        )
        _legend_handles = {}
        for _j, _manip in enumerate(MANIPULATION_ORDER):
            _ax = _axes[0, _j]
            _panel = frame[
                frame["canonical"].astype(str).eq(_metric)
                & frame["intervention_name"].astype(str).eq(_manip)
            ].dropna(subset=[_x_col, "score"])
            if _panel.empty:
                _ax.set_axis_off()
                continue
            _panel = _panel.groupby(
                ["dataset", "model", _x_col], observed=True, as_index=False
            )["score"].mean()
            for _model in MODELS:
                _sub = _panel[_panel["model"].eq(_model)]
                if _sub.empty:
                    continue
                _h = _ax.scatter(
                    _sub[_x_col],
                    _sub["score"],
                    c=MODEL_PALETTE[_model],
                    s=14,
                    alpha=0.65,
                    edgecolors="white",
                    linewidths=0.25,
                    zorder=2,
                    label=MODEL_DISPLAY_NAMES[_model],
                )
                _legend_handles.setdefault(_model, _h)
            if len(_panel) >= 4:
                _x = _panel[_x_col].to_numpy(float)
                _y = _panel["score"].to_numpy(float)
                if np.unique(_x).size >= 2 and np.unique(_y).size >= 2:
                    _rho, _ = stats.spearmanr(_x, _y)
                    _ax.text(
                        0.96,
                        0.04,
                        f"ρ={float(_rho):.2f}",
                        transform=_ax.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=5.5,
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.75,
                            "edgecolor": "none",
                        },
                    )
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.tick_params(labelsize=6)
            _ax.set_title(
                MANIPULATION_DISPLAY_NAMES.get(_manip, _manip),
                fontsize=7.5,
            )
            _ax.set_xlabel("n cell types", fontsize=6.5)
            if _j == 0:
                _ax.set_ylabel(f"{_metric}\n(null-corr score)", fontsize=7)
        if _legend_handles:
            _fig.legend(
                [_legend_handles[_m] for _m in MODELS if _m in _legend_handles],
                [
                    MODEL_DISPLAY_NAMES[_m]
                    for _m in MODELS
                    if _m in _legend_handles
                ],
                loc="upper center",
                ncol=len(MODELS),
                frameon=False,
                fontsize=6,
                bbox_to_anchor=(0.5, 1.08),
            )
        _fig.suptitle(
            "Local RNX vs n cell types — raw points (one per dataset × model)",
            fontsize=9,
            y=1.14 if _legend_handles else 1.02,
        )
        _fig.tight_layout()
        return _fig

    _mat, _pmat = _spearman_model_manip(avg, "Local RNX", "n_cell_types")
    fig_local_ntypes = _corr_heatmap(
        _mat,
        "Spearman ρ(Local RNX, n cell types) — models × manips",
        pvalues=_pmat,
    )
    fig_local_ntypes_scatter = _local_ntypes_scatter_grid(avg)
    mo.vstack(
        [
            mo.md("### Spearman heatmap"),
            fig_local_ntypes,
            mo.md("### Raw scatter grid (inspect underlying points)"),
            fig_local_ntypes_scatter,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Publication figure — Spearman ρ(Local RNX, n cell types)

    Full + bare SVG (Arial 6–7 pt, 3.5 × 4.6 cm full; bare 75% height).
    """)
    return


@app.cell
def _(
    FIGURE_RNX_DIR,
    FIGURE_RNX_HEATMAP_BARE_HEIGHT_MM,
    FIGURE_RNX_HEATMAP_HEIGHT_MM,
    FIGURE_RNX_HEATMAP_WIDTH_MM,
    FIGURE_RNX_TICK_FONT_SIZE,
    FIGURE_RNX_TITLE_FONT_SIZE,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    avg,
    mo,
    pd,
    plt,
    stats,
):
    import re as _re

    _MANIP_PUB = {
        "Downsampling": "Downsamp.",
        "Gene Dropout": "Dropout",
        "Poisson Resampling": "Poisson",
        "Local Smoothing": "Smooth.",
    }

    def _spearman_model_manip(frame, metric, x_col):
        _rho = pd.DataFrame(
            index=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
            columns=[MANIPULATION_DISPLAY_NAMES[_m] for _m in MANIPULATION_ORDER],
            dtype=float,
        )
        _pval = _rho.copy()
        for _model in MODELS:
            for _manip in MANIPULATION_ORDER:
                _s = frame[
                    frame["model"].eq(_model)
                    & frame["canonical"].eq(metric)
                    & frame["intervention_name"].eq(_manip)
                ][["score", x_col]].dropna()
                if len(_s) < 6:
                    continue
                _r, _pv = stats.spearmanr(_s["score"], _s[x_col])
                _rho.loc[
                    MODEL_DISPLAY_NAMES[_model],
                    MANIPULATION_DISPLAY_NAMES[_manip],
                ] = float(_r)
                _pval.loc[
                    MODEL_DISPLAY_NAMES[_model],
                    MANIPULATION_DISPLAY_NAMES[_manip],
                ] = float(_pv)
        return _rho, _pval

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        _text = svg_path.read_text(encoding="utf-8")
        _m = _re.search(
            r'viewBox="([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"',
            _text,
        )
        if not _m:
            return
        _view_width = float(_m.group(3))
        _view_height = float(_m.group(4))
        _height_mm = width_mm * _view_height / _view_width
        _text = _re.sub(r'width="[^"]+"', f'width="{width_mm}mm"', _text, count=1)
        _text = _re.sub(r'height="[^"]+"', f'height="{_height_mm}mm"', _text, count=1)
        svg_path.write_text(_text, encoding="utf-8")

    _tick_fs = FIGURE_RNX_TICK_FONT_SIZE
    _title_fs = FIGURE_RNX_TITLE_FONT_SIZE
    _cell_fs = 5
    _width_in = FIGURE_RNX_HEATMAP_WIDTH_MM / 25.4
    _height_in = FIGURE_RNX_HEATMAP_HEIGHT_MM / 25.4
    _bare_height_in = FIGURE_RNX_HEATMAP_BARE_HEIGHT_MM / 25.4
    _alpha = 0.05

    _mat, _pmat = _spearman_model_manip(avg, "Local RNX", "n_cell_types")
    _xlabels = [_MANIP_PUB.get(str(_c), str(_c)) for _c in _mat.columns]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )

    def _draw_pub_heatmap(*, bare: bool):
        _fig_h = _bare_height_in if bare else _height_in
        _fig, _ax = plt.subplots(
            figsize=(_width_in, _fig_h),
            facecolor="white",
        )
        _im = _ax.imshow(
            _mat.to_numpy(float),
            vmin=-1,
            vmax=1,
            cmap="RdBu_r",
            aspect="auto",
            interpolation="nearest",
        )
        _ax.set_xticks(range(len(_mat.columns)))
        _ax.set_yticks(range(len(_mat.index)))
        _p = _pmat.reindex(index=_mat.index, columns=_mat.columns)
        for _i in range(_mat.shape[0]):
            for _j in range(_mat.shape[1]):
                _v = _mat.iloc[_i, _j]
                if _v != _v:
                    continue
                _star = ""
                _pv = _p.iloc[_i, _j]
                _sig = pd.notna(_pv) and float(_pv) < _alpha
                if _sig:
                    _star = "*"
                _ax.text(
                    _j,
                    _i,
                    f"{_v:.2f}{_star}",
                    ha="center",
                    va="center",
                    fontsize=_cell_fs,
                    color="white" if _sig else "#222",
                )
        _ax.tick_params(axis="both", length=2, pad=1, labelsize=_tick_fs)
        if bare:
            _ax.set_title("")
            _ax.set_xticklabels([])
            _ax.set_yticklabels([])
        else:
            _ax.set_title(
                r"Spearman $\rho$(Local RNX, n cell types)",
                fontsize=_title_fs,
                pad=3,
            )
            _ax.set_xticklabels(
                _xlabels,
                rotation=55,
                ha="right",
                fontsize=_tick_fs,
            )
            _ax.set_yticklabels(list(_mat.index), fontsize=_tick_fs)
        _cbar = _fig.colorbar(_im, ax=_ax, fraction=0.05, pad=0.04)
        _cbar.ax.tick_params(labelsize=_tick_fs, length=2)
        if bare:
            _cbar.ax.set_ylabel("")
        _fig.subplots_adjust(left=0.22, right=0.88, bottom=0.20, top=0.88)
        return _fig

    fig_local_ntypes_pub = _draw_pub_heatmap(bare=False)
    fig_local_ntypes_pub_bare = _draw_pub_heatmap(bare=True)

    FIGURE_RNX_DIR.mkdir(parents=True, exist_ok=True)
    _svg_full = (
        FIGURE_RNX_DIR / "local_rnx_ntypes_spearman_pub"
    ).with_suffix(".svg")
    _svg_bare = (
        FIGURE_RNX_DIR / "local_rnx_ntypes_spearman_pub_bare"
    ).with_suffix(".svg")
    fig_local_ntypes_pub.savefig(
        _svg_full,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor=fig_local_ntypes_pub.get_facecolor(),
    )
    fig_local_ntypes_pub_bare.savefig(
        _svg_bare,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor=fig_local_ntypes_pub_bare.get_facecolor(),
    )
    _set_svg_width_mm(_svg_full, FIGURE_RNX_HEATMAP_WIDTH_MM)
    _set_svg_width_mm(_svg_bare, FIGURE_RNX_HEATMAP_WIDTH_MM)

    mo.vstack(
        [
            mo.md(
                f"Saved full figure to `{_svg_full}`; "
                f"bare figure to `{_svg_bare}`."
            ),
            fig_local_ntypes_pub,
            fig_local_ntypes_pub_bare,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Raw $R_{NX}(u)$ curves — curated atlases

    **Stored `rnx_curve`** for six curated atlases across models at six settings
    ($u=K/n$ log x-axis): mild / extreme downsample, mild / extreme gene dropout,
    mild Poisson resampling, mild local smoothing.
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    PARAM_AXIS_LABELS,
    apply_y_grid,
    avg,
    long,
    mo,
    np,
    pd,
    plt,
    short_label,
):
    _json = __import__("json")

    _blocks = []

    _CURATED_ATLASES = [
        (
            "cellxgene__D12__0b4a15a7-4e9e-4555-9733-2423e5c66469__single_cell_rna_seq_data_from_normal_adult_kidney_tissue",
            "Adult Kidney",
        ),
        (
            "cellxgene__D13__9ba03780-4b13-44bc-a7d3-ce532ea0a856__tabula_sapiens_stomach",
            "Tabula Sapiens Stomach",
        ),
        ("pancrm", "scEval Pancreas"),
        ("veres", "Veres Pancreas"),
        ("hspc_ifna", "HSPC IFNa"),
        ("151507", "spatialLIBD 151507"),
    ]

    _CONDITIONS = (
        ("downsample", "mild", "Mild downsampling"),
        ("downsample", "harsh", "Extreme downsampling"),
        ("gene_dropout", "mild", "Mild gene dropout"),
        ("gene_dropout", "harsh", "Extreme gene dropout"),
        ("poisson_resampling", "mild", "Mild Poisson resampling"),
        ("local_smoothing", "mild", "Mild local smoothing"),
    )
    _HIGH_IS_MILD = {"downsample"}

    _gf_local = (
        avg[
            avg["model"].eq("geneformer")
            & avg["canonical"].eq("Local RNX")
            & avg["intervention_name"].eq("downsample")
        ]
        .groupby("dataset", observed=True, as_index=False)
        .agg(
            gf_local=("score", "mean"),
            n_cell_types=("n_cell_types", "first"),
            dataset_label=("dataset_label", "first"),
        )
    )
    _gf_lu = _gf_local.set_index("dataset")

    _picks = []
    for _ds_id, _tag in _CURATED_ATLASES:
        if _ds_id not in _gf_lu.index:
            continue
        _row = _gf_lu.loc[_ds_id]
        _picks.append(
            (
                _ds_id,
                str(_row["dataset_label"]),
                int(_row["n_cell_types"]),
                float(_row["gf_local"]),
                _tag,
            )
        )

    _param_lu = (
        long[["intervention_id", "intervention_name", "param_value"]]
        .drop_duplicates()
        .dropna(subset=["param_value"])
    )
    _param_lu["intervention_id"] = _param_lu["intervention_id"].astype(str)
    _param_lu["param_value"] = pd.to_numeric(_param_lu["param_value"], errors="coerce")
    _param_lu = _param_lu.dropna(subset=["param_value"])

    def _severity_param(manip: str, which: str):
        _vals = sorted(
            {
                float(_v)
                for _v in _param_lu.loc[
                    _param_lu["intervention_name"].eq(manip), "param_value"
                ]
            }
        )
        if not _vals:
            return None
        if manip in _HIGH_IS_MILD:
            return _vals[-1] if which == "mild" else _vals[0]
        return _vals[0] if which == "mild" else _vals[-1]

    def _intervention_id(manip: str, which: str):
        _pval = _severity_param(manip, which)
        if _pval is None:
            return None, None
        _hit = _param_lu[
            _param_lu["intervention_name"].eq(manip)
            & np.isclose(_param_lu["param_value"].to_numpy(float), _pval)
        ]
        if _hit.empty:
            return None, _pval
        return str(_hit.iloc[0]["intervention_id"]), _pval

    if _param_lu.empty or not _picks:
        _blocks.append(mo.md("_No RNX curves available for selected atlases._"))
    else:
        def _load_curve(dataset: str, model: str, intervention_id: str):
            _path = ANALYSIS_ROOT / dataset / "evaluation" / f"{model}_metrics.csv"
            if not _path.is_file():
                return None
            _df = pd.read_csv(
                _path,
                usecols=[
                    "intervention_id",
                    "metric_name",
                    "space",
                    "rnx_curve_json",
                    "value_mean",
                ],
            )
            _row = _df[
                _df["intervention_id"].astype(str).eq(intervention_id)
                & _df["metric_name"].astype(str).eq("rnx_curve")
                & _df["space"].astype(str).eq("embedding")
            ]
            if _row.empty or pd.isna(_row.iloc[0]["rnx_curve_json"]):
                return None
            _payload = _json.loads(str(_row.iloc[0]["rnx_curve_json"]))
            _u = np.asarray(_payload["u"], dtype=float)
            _rnx = np.asarray(_payload["rnx"], dtype=float)
            if _u.size == 0 or _rnx.size == 0:
                return None
            _n = min(_u.size, _rnx.size)
            return _u[:_n], _rnx[:_n]

        _n_ds = len(_picks)
        _n_cond = len(_CONDITIONS)
        fig_rnx, _axes_rnx = plt.subplots(
            _n_ds,
            _n_cond,
            figsize=(2.35 * _n_cond, 2.2 * _n_ds),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for _ri, (_ds, _lab, _nt, _gf_sc, _tag) in enumerate(_picks):
            for _ci, (_manip, _which, _cond_lab) in enumerate(_CONDITIONS):
                _ax = _axes_rnx[_ri, _ci]
                _iid, _pval = _intervention_id(_manip, _which)
                if _iid is None:
                    _ax.set_axis_off()
                    continue
                for _model in MODELS:
                    _curve = _load_curve(_ds, _model, _iid)
                    if _curve is None:
                        continue
                    _u, _rnx = _curve
                    _ax.plot(
                        _u,
                        _rnx,
                        color=MODEL_PALETTE[_model],
                        lw=1.1,
                        alpha=0.85,
                        label=MODEL_DISPLAY_NAMES[_model],
                    )
                # _ax.set_xscale("log")
                _ax.axhline(0, color="#888", ls="--", lw=0.7)
                apply_y_grid(_ax)
                _ax.set_ylim(-0.05, 1.05)
                _ax.spines[["top", "right"]].set_visible(False)
                _ax.tick_params(labelsize=5.5)
                if _ri == 0:
                    _plab = PARAM_AXIS_LABELS.get(_manip, "param")
                    _ax.set_title(
                        f"{_cond_lab}\n({_plab}={_pval:g})",
                        fontsize=6.5,
                    )
                if _ri == _n_ds - 1:
                    _ax.set_xlabel(r"$u=K/n$", fontsize=6)
                if _ci == 0:
                    _ax.set_ylabel(
                        f"{short_label(_lab, 18)}\n"
                        f"(types={_nt}, GF Local≈{_gf_sc:.2f})\n"
                        r"$R_{NX}(u)$",
                        fontsize=6,
                    )
                    _ax.text(
                        0.02,
                        0.98,
                        _tag,
                        transform=_ax.transAxes,
                        ha="left",
                        va="top",
                        fontsize=5.5,
                        bbox={
                            "facecolor": "white",
                            "alpha": 0.8,
                            "edgecolor": "none",
                        },
                    )
        _handles, _labels = _axes_rnx[0, 0].get_legend_handles_labels()
        if _handles:
            fig_rnx.legend(
                _handles,
                _labels,
                loc="upper center",
                ncol=len(MODELS),
                frameon=False,
                fontsize=6,
                bbox_to_anchor=(0.5, 1.02),
            )
        fig_rnx.suptitle(
            r"Raw $R_{NX}$ curves — curated atlases × manipulation settings",
            fontsize=9,
            y=1.05,
        )
        fig_rnx.tight_layout()

    fig_rnx
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1a. Raw $R_{NX}(u)$ curves — Droplet @ downsample $f=0.95$

    **6 × 3** grid of all curated Droplet datasets (same order as the Geneformer
    per-cell UMAP grid below: mean Geneformer per-cell $R_{NX}$ low → high).
    One panel per dataset; all models overlaid at mild downsampling only.
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    PER_CELL_RNX_PATH,
    apply_y_grid,
    long,
    mo,
    np,
    pd,
    plt,
    short_label,
):
    _json = __import__("json")

    def _is_droplet(technology, dataset_label, dataset) -> bool:
        """Match 7.2 Droplet mapping (not Plate / Spatial / Other)."""
        _lab = str(dataset_label)
        _ds = str(dataset)
        if _ds.startswith("1515") or "spatialLIBD" in _lab or "HER2ST" in _lab:
            return False
        _t = str(technology).lower()
        if any(_x in _t for _x in ("smart-seq", "smartseq", "fluidigm", "mrna")):
            return False
        if "visium" in _t:
            return False
        return any(
            _x in _t for _x in ("10x", "indrops", "bd ", "droplet", "chromium")
        )

    _IID = "downsample_6e9bcd431d63"
    _PVAL = 0.95
    _NROWS, _NCOLS = 6, 3
    _PCR_DROPLET = (
        PER_CELL_RNX_PATH.parent / "per_cell_rnx_droplet_geneformer_ds095.parquet"
    )

    _meta_ds = (
        long[["dataset", "dataset_label", "Technology", "n_cell_types"]]
        .drop_duplicates("dataset")
        .copy()
    )
    _meta_ds["n_cell_types"] = pd.to_numeric(
        _meta_ds["n_cell_types"], errors="coerce"
    )
    _droplet = [
        (
            str(_r.dataset),
            str(_r.dataset_label),
            str(_r.Technology),
            int(_r.n_cell_types) if pd.notna(_r.n_cell_types) else -1,
        )
        for _r in _meta_ds.itertuples(index=False)
        if _is_droplet(_r.Technology, _r.dataset_label, _r.dataset)
    ]

    # Same sort key as §1a′ UMAP grid: mean Geneformer per-cell R_NX at f=0.95
    if _PCR_DROPLET.is_file():
        _pcr_df = pd.read_parquet(_PCR_DROPLET)
        _pcr_means = (
            _pcr_df[
                _pcr_df["intervention_id"].astype(str).eq(_IID)
                & _pcr_df["band"].astype(str).eq("kmid")
            ]
            .groupby("dataset", observed=True)["rnx_cell"]
            .mean()
            .to_dict()
        )
    else:
        _pcr_means = {}
    _droplet = sorted(
        [_d for _d in _droplet if _d[0] in _pcr_means],
        key=lambda _t: (_pcr_means.get(_t[0], 1.0), _t[1]),
    )

    # Confirm mild-DS intervention id from long (fallback to hardcoded hash)
    _param_lu = (
        long[["intervention_id", "intervention_name", "param_value"]]
        .drop_duplicates()
        .dropna(subset=["param_value"])
    )
    _param_lu["intervention_id"] = _param_lu["intervention_id"].astype(str)
    _param_lu["param_value"] = pd.to_numeric(_param_lu["param_value"], errors="coerce")
    _ds_params = _param_lu[_param_lu["intervention_name"].eq("downsample")].dropna(
        subset=["param_value"]
    )
    if not _ds_params.empty:
        _mild = float(_ds_params["param_value"].max())
        _hit = _ds_params[
            np.isclose(_ds_params["param_value"].to_numpy(float), _mild)
        ]
        if not _hit.empty:
            _IID = str(_hit.iloc[0]["intervention_id"])
            _PVAL = _mild

    def _load_curve(dataset: str, model: str, intervention_id: str):
        _path = ANALYSIS_ROOT / dataset / "evaluation" / f"{model}_metrics.csv"
        if not _path.is_file():
            return None
        _df = pd.read_csv(
            _path,
            usecols=[
                "intervention_id",
                "metric_name",
                "space",
                "rnx_curve_json",
            ],
        )
        _row = _df[
            _df["intervention_id"].astype(str).eq(intervention_id)
            & _df["metric_name"].astype(str).eq("rnx_curve")
            & _df["space"].astype(str).eq("embedding")
        ]
        if _row.empty or pd.isna(_row.iloc[0]["rnx_curve_json"]):
            return None
        _payload = _json.loads(str(_row.iloc[0]["rnx_curve_json"]))
        _u = np.asarray(_payload["u"], dtype=float)
        _rnx = np.asarray(_payload["rnx"], dtype=float)
        if _u.size == 0 or _rnx.size == 0:
            return None
        _n = min(_u.size, _rnx.size)
        return _u[:_n], _rnx[:_n]

    _n_show = min(len(_droplet), _NROWS * _NCOLS)
    if not _droplet:
        fig_rnx_droplet = mo.md("_No Droplet RNX curves available._")
    else:
        fig_rnx_droplet, _axes_rd = plt.subplots(
            _NROWS,
            _NCOLS,
            figsize=(2.6 * _NCOLS, 2.35 * _NROWS),
            sharex=True,
            sharey=True,
            squeeze=False,
            facecolor="white",
        )
        for _i in range(_NROWS * _NCOLS):
            _ax = _axes_rd[_i // _NCOLS, _i % _NCOLS]
            if _i >= _n_show:
                _ax.set_axis_off()
                continue
            _ds, _lab, _tech, _nt = _droplet[_i]
            _tag = short_label(_lab, 22)
            _mu = _pcr_means.get(_ds, float("nan"))
            for _model in MODELS:
                _curve = _load_curve(_ds, _model, _IID)
                if _curve is None:
                    continue
                _u, _rnx = _curve
                _ax.plot(
                    _u,
                    _rnx,
                    color=MODEL_PALETTE[_model],
                    lw=1.0,
                    alpha=0.85,
                    label=MODEL_DISPLAY_NAMES[_model],
                )
            _ax.axhline(0, color="#888", ls="--", lw=0.7)
            apply_y_grid(_ax)
            _ax.set_ylim(-0.05, 1.05)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.tick_params(labelsize=5)
            _title_mu = (
                rf"mean $R_{{NX}}$={_mu:.2f}" if np.isfinite(_mu) else ""
            )
            _ax.set_title(
                f"{_tag}\n{_title_mu} · {_tech}"
                if _title_mu
                else f"{_tag}\n{_tech} · types={_nt}",
                fontsize=6,
                pad=2,
            )
            if _i // _NCOLS == _NROWS - 1:
                _ax.set_xlabel(r"$u=K/n$", fontsize=5.5)
            if _i % _NCOLS == 0:
                _ax.set_ylabel(r"$R_{NX}(u)$", fontsize=5.5)
        _handles, _labels = _axes_rd[0, 0].get_legend_handles_labels()
        if _handles:
            fig_rnx_droplet.legend(
                _handles,
                _labels,
                loc="upper center",
                ncol=len(MODELS),
                frameon=False,
                fontsize=6,
                bbox_to_anchor=(0.5, 1.01),
            )
        fig_rnx_droplet.suptitle(
            rf"Raw $R_{{NX}}$ curves — Droplet datasets @ downsample "
            rf"$f={_PVAL:g}$ (n={_n_show}; same order as UMAP grid)",
            fontsize=8,
            y=1.01,
        )
        fig_rnx_droplet.tight_layout()

    mo.vstack(
        [
            mo.md(
                f"**{_n_show} Droplet datasets** in 6×3 — "
                "ordered by mean Geneformer per-cell "
                r"$R_{NX}(k_{\mathrm{meso}})$ at $f=0.95$ (low → high), "
                "matching the UMAP grid."
            ),
            fig_rnx_droplet,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1a′. Geneformer per-cell $R_{NX}$ UMAPs — Droplet @ downsample $f=0.95$

    **6 × 6** grids at **$k_{\mathrm{meso}}$** and **$k_{\min}$**: left three columns
    coloured by per-cell $R_{NX,i}$; right three columns are the **same
    datasets in the same order**, coloured by cell type. Shared RNX colour
    scale within each grid. Scores from
    `results/per_cell_rnx/per_cell_rnx_droplet_geneformer_ds095.parquet`.
    """)
    return


@app.cell
def _(
    MAN_EMB_ROOT,
    PER_CELL_RNX_PATH,
    UMAP_COORDS_ROOT,
    long,
    mo,
    np,
    pd,
    plt,
    short_label,
):
    import scanpy as _sc
    from matplotlib import cm as _cm
    from matplotlib.colors import Normalize as _Normalize

    _PCR_DROPLET = (
        PER_CELL_RNX_PATH.parent / "per_cell_rnx_droplet_geneformer_ds095.parquet"
    )
    _MODEL = "geneformer"
    _IID = "downsample_6e9bcd431d63"
    _NROWS = 6
    _NCOLS_HALF = 3
    _NCOLS = _NCOLS_HALF * 2  # left = RNX, right = cell type
    _CT_CANDS = ("cell_type", "celltype", "Cluster", "annotation")
    _BANDS = (
        ("kmid", r"$k_{\mathrm{meso}}$"),
        ("kmin", r"$k_{\mathrm{min}}$"),
    )

    def _is_droplet(technology, dataset_label, dataset) -> bool:
        _lab = str(dataset_label)
        _ds = str(dataset)
        if _ds.startswith("1515") or "spatialLIBD" in _lab or "HER2ST" in _lab:
            return False
        _t = str(technology).lower()
        if any(_x in _t for _x in ("smart-seq", "smartseq", "fluidigm", "mrna")):
            return False
        if "visium" in _t:
            return False
        return any(
            _x in _t for _x in ("10x", "indrops", "bd ", "droplet", "chromium")
        )

    def _load_cell_types(dataset: str) -> dict:
        _p = (
            MAN_EMB_ROOT
            / dataset
            / _MODEL
            / f"{_MODEL}_reference.h5ad"
        )
        if not _p.is_file():
            return {}
        try:
            _obs = _sc.read_h5ad(_p, backed="r").obs
        except Exception:
            return {}
        for _c in _CT_CANDS:
            if _c in _obs.columns:
                return _obs[_c].astype(str).to_dict()
        return {}

    _umap_errors = []
    if not _PCR_DROPLET.is_file():
        fig_gf_drop_umap = mo.md(
            f"_Missing `{_PCR_DROPLET.name}` — recompute droplet per-cell RNX first._"
        )
    else:
        _pcr_all = pd.read_parquet(_PCR_DROPLET)
        _pcr_all = _pcr_all[
            _pcr_all["model"].astype(str).eq(_MODEL)
            & _pcr_all["intervention_id"].astype(str).eq(_IID)
            & _pcr_all["band"].astype(str).isin([_b for _b, _ in _BANDS])
        ].copy()
        _pcr_all["cell_id"] = _pcr_all["cell_id"].astype(str)

        _meta_ds = (
            long[["dataset", "dataset_label", "Technology", "n_cells"]]
            .drop_duplicates("dataset")
            .copy()
        )
        _meta_ds["n_cells"] = pd.to_numeric(_meta_ds["n_cells"], errors="coerce")
        _n_cells_lu = {
            str(_r.dataset): (
                int(_r.n_cells) if pd.notna(_r.n_cells) else None
            )
            for _r in _meta_ds.itertuples(index=False)
        }
        _droplet_base = [
            (str(_r.dataset), str(_r.dataset_label), str(_r.Technology))
            for _r in _meta_ds.itertuples(index=False)
            if _is_droplet(_r.Technology, _r.dataset_label, _r.dataset)
        ]

        # Cache UMAP coords + cell types once
        _coords_lu = {}
        _ct_lu = {}
        for _ds, _lab, _tech in _droplet_base:
            _umap_path = (
                UMAP_COORDS_ROOT / _ds / "umap" / f"{_MODEL}_umap.parquet"
            )
            if not _umap_path.is_file():
                _umap_errors.append(f"{_ds}: missing UMAP parquet")
                continue
            try:
                _umap = pd.read_parquet(
                    _umap_path,
                    columns=["intervention_id", "cell_id", "umap1", "umap2"],
                )
            except Exception as _err:
                _umap_errors.append(f"{_ds}: {_err}")
                continue
            _coords = _umap[_umap["intervention_id"].astype(str).eq(_IID)][
                ["cell_id", "umap1", "umap2"]
            ].copy()
            _coords["cell_id"] = _coords["cell_id"].astype(str)
            if _coords.empty:
                _umap_errors.append(f"{_ds}: no UMAP rows for {_IID}")
                continue
            _coords_lu[_ds] = (_lab, _tech, _coords)
            _ct_lu[_ds] = _load_cell_types(_ds)
            if not _ct_lu[_ds]:
                _umap_errors.append(f"{_ds}: no cell-type column in reference")

        def _build_grid(band: str, band_lab: str):
            _pcr = _pcr_all[_pcr_all["band"].astype(str).eq(band)].copy()
            if _pcr.empty:
                return mo.md(f"_No droplet per-cell RNX for band `{band}`._")
            _means = (
                _pcr.groupby("dataset", observed=True)["rnx_cell"]
                .mean()
                .to_dict()
            )
            _droplet = sorted(
                [
                    (_ds, *_coords_lu[_ds][:2])
                    for _ds in _coords_lu
                    if _ds in _means
                ],
                key=lambda _t: (_means.get(_t[0], 1.0), _t[1]),
            )
            _panels = []
            for _ds, _lab, _tech in _droplet:
                _coords = _coords_lu[_ds][2]
                _scores = _pcr[_pcr["dataset"].astype(str).eq(_ds)][
                    ["cell_id", "rnx_cell"]
                ]
                _merged = _coords.merge(_scores, on="cell_id", how="inner")
                if _merged.empty:
                    _panels.append((_ds, _lab, _tech, None))
                    continue
                _lab_map = _ct_lu.get(_ds, {})
                _merged["cell_type"] = (
                    _merged["cell_id"].map(_lab_map).fillna("NA").astype(str)
                    if _lab_map
                    else "NA"
                )
                _panels.append((_ds, _lab, _tech, _merged))

            _ok = [_fr for *_r, _fr in _panels if _fr is not None]
            if not _ok:
                return mo.md(f"_No panels for `{band}`._")

            _all_rnx = np.concatenate(
                [_fr["rnx_cell"].to_numpy(float) for _fr in _ok]
            )
            _vmin = float(np.nanpercentile(_all_rnx, 2))
            _vmax = float(np.nanpercentile(_all_rnx, 98))
            _norm = _Normalize(vmin=_vmin, vmax=_vmax)
            _cmap = _cm.viridis
            _n_show = min(len(_panels), _NROWS * _NCOLS_HALF)
            _fig, _axes = plt.subplots(
                _NROWS,
                _NCOLS,
                figsize=(2.15 * _NCOLS, 2.35 * _NROWS),
                squeeze=False,
                facecolor="white",
            )
            _sc = None

            def _style_ax(_ax):
                _ax.set_xticks([])
                _ax.set_yticks([])
                _ax.set_aspect("equal", adjustable="datalim")
                for _sp in _ax.spines.values():
                    _sp.set_visible(False)

            def _panel_title(_ds_id, _lab, _tech, _fr, _mode: str):
                _ds_n = _n_cells_lu.get(_ds_id)
                if _ds_n is None:
                    _ds_n = int(len(_fr))
                _mu = float(_fr["rnx_cell"].mean())
                if _mode == "rnx":
                    return (
                        f"{short_label(_lab, 20)}\n"
                        f"n={_ds_n} · mean $R_{{NX}}$={_mu:.2f} · {_tech}"
                    )
                return (
                    f"{short_label(_lab, 20)}\n"
                    f"n={_ds_n} · cell type · {_tech}"
                )

            for _i in range(_NROWS * _NCOLS_HALF):
                _r = _i // _NCOLS_HALF
                _c_left = _i % _NCOLS_HALF
                _ax_rnx = _axes[_r, _c_left]
                _ax_ct = _axes[_r, _c_left + _NCOLS_HALF]
                if _i >= _n_show:
                    _ax_rnx.set_axis_off()
                    _ax_ct.set_axis_off()
                    continue
                _ds, _lab, _tech, _fr = _panels[_i]
                if _fr is None:
                    for _ax in (_ax_rnx, _ax_ct):
                        _ax.set_axis_off()
                        _ax.text(
                            0.5,
                            0.5,
                            f"{short_label(_lab, 18)}\n(no UMAP/RNX)",
                            ha="center",
                            va="center",
                            fontsize=6,
                            transform=_ax.transAxes,
                        )
                    continue
                _x = _fr["umap1"].to_numpy(float)
                _y = _fr["umap2"].to_numpy(float)
                _s = 1.8 if _x.size > 1500 else 3.0
                _sc = _ax_rnx.scatter(
                    _x,
                    _y,
                    c=_fr["rnx_cell"],
                    s=_s,
                    cmap=_cmap,
                    norm=_norm,
                    linewidths=0,
                    rasterized=True,
                )
                _ax_rnx.set_title(
                    _panel_title(_ds, _lab, _tech, _fr, "rnx"),
                    fontsize=5.5,
                    pad=2,
                )
                _style_ax(_ax_rnx)
                _types = sorted(_fr["cell_type"].astype(str).unique())
                _codes_map = {_t: _j for _j, _t in enumerate(_types)}
                _codes = (
                    _fr["cell_type"].astype(str).map(_codes_map).to_numpy(int)
                )
                _cmap_ct = "tab20" if len(_codes_map) > 10 else "tab10"
                _ax_ct.scatter(
                    _x,
                    _y,
                    c=_codes,
                    cmap=_cmap_ct,
                    s=_s,
                    alpha=0.75,
                    linewidths=0,
                    rasterized=True,
                    vmin=0,
                    vmax=max(len(_codes_map) - 1, 1),
                )
                _ax_ct.set_title(
                    _panel_title(_ds, _lab, _tech, _fr, "cell_type"),
                    fontsize=5.5,
                    pad=2,
                )
                _style_ax(_ax_ct)

            _fig.text(
                0.28,
                0.995,
                r"per-cell $R_{NX}$",
                ha="center",
                va="top",
                fontsize=8,
                fontweight="bold",
            )
            _fig.text(
                0.72,
                0.995,
                "cell type",
                ha="center",
                va="top",
                fontsize=8,
                fontweight="bold",
            )
            _cax = _fig.add_axes([0.935, 0.15, 0.012, 0.7])
            _cb = _fig.colorbar(_sc, cax=_cax)
            _cb.set_label(rf"$R_{{NX,i}}({band_lab[1:-1]})$", fontsize=7)
            _cb.ax.tick_params(labelsize=5.5)
            _fig.suptitle(
                rf"Geneformer UMAP — Droplet @ $f=0.95$, {band_lab} "
                r"(left: per-cell $R_{NX}$; right: cell type)",
                fontsize=8,
                y=1.02,
            )
            _fig.tight_layout(rect=(0.0, 0.0, 0.92, 0.97))
            return _fig

        _figs = []
        for _band, _band_lab in _BANDS:
            _figs.append(mo.md(f"### {_band_lab}"))
            _figs.append(
                mo.md(
                    "Left: shared RNX scale (2nd–98th percentile). "
                    "Right: same panels coloured by cell type. "
                    f"Sorted by mean per-cell $R_{{NX}}$ at {_band_lab} "
                    "(low → high). Title `n=` is curated dataset size."
                )
            )
            _figs.append(_build_grid(_band, _band_lab))
        if _umap_errors:
            _figs.append(
                mo.md(
                    "**UMAP load warnings**\n\n"
                    + "\n".join(f"- `{_e}`" for _e in _umap_errors)
                )
            )
        fig_gf_drop_umap = mo.vstack(_figs)

    fig_gf_drop_umap
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1b. Publication figure — $R_{NX}(u)$ at mild downsampling

    Three horizontal panels: **Brain (D04)**, **spatialLIBD 151507**, and
    **Dendritic cells** (Smart-seq plate). Full + bare SVG (Arial 6–7 pt,
    11.5 × 4.5 cm; bare uses the same panel size, titles/labels stripped).
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    FIGURE_RNX_DIR,
    FIGURE_RNX_PUB_HEIGHT_MM,
    FIGURE_RNX_PUB_WIDTH_MM,
    FIGURE_RNX_TICK_FONT_SIZE,
    FIGURE_RNX_TITLE_FONT_SIZE,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    apply_y_grid,
    long,
    mo,
    np,
    pd,
    plt,
):
    import json as _json
    import re as _re
    from matplotlib.lines import Line2D as _Line2D

    _PUB_PANELS = (
        (
            "cellxgene__D04__e2a00644-0a48-4815-ae87-d562045114f5__brain_dataset",
            "Brain",
        ),
        ("151507", "Spatial"),
        ("dendritic_cells", "Dendritic cells"),
    )

    _param_lu = (
        long[["intervention_id", "intervention_name", "param_value"]]
        .drop_duplicates()
        .dropna(subset=["param_value"])
    )
    _param_lu["intervention_id"] = _param_lu["intervention_id"].astype(str)
    _param_lu["param_value"] = pd.to_numeric(_param_lu["param_value"], errors="coerce")
    _param_lu = _param_lu.dropna(subset=["param_value"])

    _mild_frac = sorted(
        {
            float(_v)
            for _v in _param_lu.loc[
                _param_lu["intervention_name"].eq("downsample"), "param_value"
            ]
        }
    )
    _mild_iid = None
    if _mild_frac:
        _pval = _mild_frac[-1]
        _hit = _param_lu[
            _param_lu["intervention_name"].eq("downsample")
            & np.isclose(_param_lu["param_value"].to_numpy(float), _pval)
        ]
        if not _hit.empty:
            _mild_iid = str(_hit.iloc[0]["intervention_id"])

    def _load_curve(dataset: str, model: str, intervention_id: str):
        _path = ANALYSIS_ROOT / dataset / "evaluation" / f"{model}_metrics.csv"
        if not _path.is_file():
            return None
        _df = pd.read_csv(
            _path,
            usecols=[
                "intervention_id",
                "metric_name",
                "space",
                "rnx_curve_json",
            ],
        )
        _row = _df[
            _df["intervention_id"].astype(str).eq(intervention_id)
            & _df["metric_name"].astype(str).eq("rnx_curve")
            & _df["space"].astype(str).eq("embedding")
        ]
        if _row.empty or pd.isna(_row.iloc[0]["rnx_curve_json"]):
            return None
        _payload = _json.loads(str(_row.iloc[0]["rnx_curve_json"]))
        _u = np.asarray(_payload["u"], dtype=float)
        _rnx = np.asarray(_payload["rnx"], dtype=float)
        if _u.size == 0 or _rnx.size == 0:
            return None
        _n = min(_u.size, _rnx.size)
        return _u[:_n], _rnx[:_n]

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        _text = svg_path.read_text(encoding="utf-8")
        _m = _re.search(
            r'viewBox="([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"',
            _text,
        )
        if not _m:
            return
        _view_width = float(_m.group(3))
        _view_height = float(_m.group(4))
        _height_mm = width_mm * _view_height / _view_width
        _text = _re.sub(r'width="[^"]+"', f'width="{width_mm}mm"', _text, count=1)
        _text = _re.sub(r'height="[^"]+"', f'height="{_height_mm}mm"', _text, count=1)
        svg_path.write_text(_text, encoding="utf-8")

    _tick_fs = FIGURE_RNX_TICK_FONT_SIZE
    _title_fs = FIGURE_RNX_TITLE_FONT_SIZE
    _width_in = FIGURE_RNX_PUB_WIDTH_MM / 25.4
    _height_in = FIGURE_RNX_PUB_HEIGHT_MM / 25.4
    # Keep figsize + margins identical for full vs bare so panel axes match.
    _panel_margins = dict(left=0.09, right=0.995, bottom=0.24, top=0.82)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )

    def _draw_pub_panels(axes, *, bare: bool) -> None:
        for _ci, (_ax, (_ds, _title)) in enumerate(zip(axes, _PUB_PANELS)):
            if _mild_iid is None:
                _ax.set_axis_off()
                continue
            for _model in MODELS:
                _curve = _load_curve(_ds, _model, _mild_iid)
                if _curve is None:
                    continue
                _u, _rnx = _curve
                _ax.plot(
                    _u,
                    _rnx,
                    color=MODEL_PALETTE[_model],
                    lw=1.0,
                    alpha=0.9,
                )
            # _ax.set_xscale("log")
            _ax.axhline(0, color="#888", ls="--", lw=0.6, zorder=1)
            apply_y_grid(_ax)
            _ax.set_ylim(-0.05, 1.05)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.tick_params(axis="both", length=3, pad=2, labelsize=_tick_fs)
            if bare:
                _ax.set_title("")
                _ax.set_xlabel("")
                _ax.set_ylabel("")
                _ax.tick_params(labelleft=(_ci == 0))
            else:
                _subtitle = " (plate)" if _ds == "dendritic_cells" else ""
                _ax.set_title(f"{_title}{_subtitle}", fontsize=_title_fs, pad=2)
                _ax.set_xlabel(r"$u=K/n$", fontsize=_tick_fs)
                if _ci == 0:
                    _ax.set_ylabel(r"$R_{NX}(u)$", fontsize=_tick_fs)

    _legend_handles = [
        _Line2D(
            [0],
            [0],
            color=MODEL_PALETTE[_m],
            lw=1.0,
            label=MODEL_DISPLAY_NAMES[_m],
        )
        for _m in MODELS
    ]

    def _add_bottom_legend(fig) -> None:
        fig.legend(
            handles=_legend_handles,
            loc="lower center",
            ncol=len(MODELS),
            frameon=False,
            handlelength=1.2,
            handletextpad=0.3,
            columnspacing=0.6,
            prop={"family": "sans-serif", "size": _tick_fs},
            bbox_to_anchor=(0.5, 0.02),
        )

    if _mild_iid is None:
        _out = mo.md("_No mild downsampling intervention found._")
    else:
        fig_rnx_pub, _axes_pub = plt.subplots(
            1,
            len(_PUB_PANELS),
            figsize=(_width_in, _height_in),
            sharey=True,
            squeeze=False,
            facecolor="white",
        )
        _draw_pub_panels(_axes_pub[0], bare=False)
        _add_bottom_legend(fig_rnx_pub)
        _frac_txt = f"{_mild_frac[-1]:g}" if _mild_frac else "?"
        fig_rnx_pub.suptitle(
            rf"Mild downsampling ($f={_frac_txt}$) — $R_{{NX}}(u)$ curves",
            fontsize=_title_fs,
            y=0.98,
        )
        fig_rnx_pub.subplots_adjust(**_panel_margins)

        fig_rnx_pub_bare, _axes_pub_bare = plt.subplots(
            1,
            len(_PUB_PANELS),
            figsize=(_width_in, _height_in),
            sharey=True,
            squeeze=False,
            facecolor="white",
        )
        _draw_pub_panels(_axes_pub_bare[0], bare=True)
        _add_bottom_legend(fig_rnx_pub_bare)
        fig_rnx_pub_bare.subplots_adjust(**_panel_margins)

        FIGURE_RNX_DIR.mkdir(parents=True, exist_ok=True)
        _svg_full = (
            FIGURE_RNX_DIR / "rnx_curves_mild_downsample_pub"
        ).with_suffix(".svg")
        _svg_bare = (
            FIGURE_RNX_DIR / "rnx_curves_mild_downsample_pub_bare"
        ).with_suffix(".svg")
        fig_rnx_pub.savefig(
            _svg_full,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=fig_rnx_pub.get_facecolor(),
        )
        fig_rnx_pub_bare.savefig(
            _svg_bare,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=fig_rnx_pub_bare.get_facecolor(),
        )
        _set_svg_width_mm(_svg_full, FIGURE_RNX_PUB_WIDTH_MM)
        _set_svg_width_mm(_svg_bare, FIGURE_RNX_PUB_WIDTH_MM)

        _out = mo.vstack(
            [
                mo.md(
                    f"Saved full figure to `{_svg_full}`; "
                    f"bare figure to `{_svg_bare}`."
                ),
                fig_rnx_pub,
                fig_rnx_pub_bare,
            ]
        )

    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1c. UMAP vignettes — RNX-curve atlases

    Precomputed Procrustes-aligned UMAPs from `6-analysis/<ds>/umap/`.
    **Brain (D04)**, **Spatial (151507)**, **Dendritic cells** — rows = models,
    columns = reference then mildest / harshest for each manipulation.
    Cell-type colours from matched reference `h5ad`; panels annotated with
    null-corrected Local / Global RNX (L/G).
    """)
    return


@app.cell
def _(
    MANIPULATION_ORDER,
    MAN_EMB_ROOT,
    MODELS,
    MODEL_DISPLAY_NAMES,
    PARAM_AXIS_LABELS,
    UMAP_COORDS_ROOT,
    long,
    mo,
    np,
    pd,
    plt,
):
    import scanpy as _sc

    _blocks = []
    _HIGH_IS_MILD = {"downsample"}
    _UMAP_PICKS = (
        (
            "cellxgene__D04__e2a00644-0a48-4815-ae87-d562045114f5__brain_dataset",
            "Brain",
            ("cell_type", "celltype"),
        ),
        ("151507", "Spatial (151507)", ("Cluster", "cell_type")),
        ("dendritic_cells", "Dendritic cells (plate)", ("cell_type", "celltype")),
    )
    _MANIP_SHORT = {
        "downsample": "DS",
        "gene_dropout": "GD",
        "poisson_resampling": "PR",
        "local_smoothing": "SM",
    }

    _param_lu = (
        long[["intervention_id", "intervention_name", "param_value"]]
        .drop_duplicates()
        .dropna(subset=["param_value"])
    )
    _param_lu["param_value"] = pd.to_numeric(_param_lu["param_value"], errors="coerce")
    _param_lu = _param_lu.dropna(subset=["param_value"])

    def _extreme_id(manip: str, which: str):
        _sub = _param_lu[_param_lu["intervention_name"].eq(manip)]
        if _sub.empty:
            return None, None
        _vals = sorted({float(_v) for _v in _sub["param_value"]})
        _pval = (
            (_vals[-1] if which == "mild" else _vals[0])
            if manip in _HIGH_IS_MILD
            else (_vals[0] if which == "mild" else _vals[-1])
        )
        _hit = _sub[np.isclose(_sub["param_value"].to_numpy(float), _pval)]
        if _hit.empty:
            return None, None
        return str(_hit.iloc[0]["intervention_id"]), _pval

    _COND_COLS = [("reference", "reference", None, None)]
    for _manip in MANIPULATION_ORDER:
        _plab = PARAM_AXIS_LABELS.get(_manip, "param")
        _mshort = _MANIP_SHORT.get(_manip, _manip[:2].upper())
        for _which in ("mild", "harsh"):
            _iid, _pval = _extreme_id(_manip, _which)
            _title = (
                f"{_mshort} {_which}\n{_plab}={_pval:g}"
                if _pval is not None
                else f"{_mshort} {_which}"
            )
            _COND_COLS.append((_iid, _title, _manip, _which))

    _score_lu = (
        long[long["canonical"].isin(["Local RNX", "Global RNX"])]
        .groupby(
            ["dataset", "model", "intervention_id", "canonical"],
            observed=True,
            as_index=False,
        )
        .agg(score=("null_corr", "mean"))
    )
    _score_wide = (
        _score_lu.pivot_table(
            index=["dataset", "model", "intervention_id"],
            columns="canonical",
            values="score",
            aggfunc="first",
        )
        .reset_index()
    )
    _score_map = {}
    for _row in _score_wide.to_dict("records"):
        _score_map[
            (
                str(_row["dataset"]),
                str(_row["model"]),
                str(_row["intervention_id"]),
            )
        ] = (
            float(_row["Local RNX"])
            if pd.notna(_row.get("Local RNX"))
            else np.nan,
            float(_row["Global RNX"])
            if pd.notna(_row.get("Global RNX"))
            else np.nan,
        )

    def _fmt_rnx(local, global_):
        _parts = []
        if np.isfinite(local):
            _parts.append(f"L={local:.2f}")
        if np.isfinite(global_):
            _parts.append(f"G={global_:.2f}")
        return "  ".join(_parts)

    def _coords_path(dataset, model):
        return UMAP_COORDS_ROOT / dataset / "umap" / f"{model}_umap.parquet"

    def _has_all_coords(dataset):
        return all(_coords_path(dataset, _m).is_file() for _m in MODELS)

    _pq_cache = {}

    def _load_pq(dataset, model):
        _key = (dataset, model)
        if _key not in _pq_cache:
            _pq_cache[_key] = pd.read_parquet(
                _coords_path(dataset, model),
                columns=[
                    "intervention_id",
                    "coord_source",
                    "cell_id",
                    "umap1",
                    "umap2",
                ],
            )
        return _pq_cache[_key]

    def _label_map(dataset, candidates):
        for _model in MODELS:
            _p = MAN_EMB_ROOT / dataset / _model / f"{_model}_reference.h5ad"
            if not _p.is_file():
                continue
            _obs = _sc.read_h5ad(_p, backed="r").obs
            for _c in candidates:
                if _c in _obs.columns:
                    return _obs[_c].astype(str).to_dict(), _c
            return {}, None
        return {}, None

    def _panel_coords(dataset, model, intervention_id):
        if intervention_id is None:
            return None
        _df = _load_pq(dataset, model)
        if intervention_id == "reference":
            _sel = _df[
                _df["intervention_id"].eq("reference")
                | _df["coord_source"].eq("reference_fit")
            ]
        else:
            _sel = _df[_df["intervention_id"].eq(intervention_id)]
        return None if _sel.empty else _sel

    _picks = [(_ds, _title, _cands) for _ds, _title, _cands in _UMAP_PICKS]
    _missing = [_title for _ds, _title, _ in _picks if not _has_all_coords(_ds)]
    _picks = [(_ds, _title, _cands) for _ds, _title, _cands in _picks if _has_all_coords(_ds)]

    if not _picks:
        _out = mo.md("_No precomputed UMAP coords found for the RNX-curve atlases._")
    else:
        _n_rows = len(MODELS)
        _n_cols = len(_COND_COLS)
        for _ds, _title, _color_cands in _picks:
            _lab_map, _ = _label_map(_ds, _color_cands)
            _cat_codes = {}
            if _lab_map:
                for _v in sorted(set(_lab_map.values())):
                    _cat_codes[_v] = len(_cat_codes)
            _cmap = "tab20" if len(_cat_codes) > 10 else "tab10"

            fig_u, _axes_u = plt.subplots(
                _n_rows,
                _n_cols,
                figsize=(1.55 * _n_cols, 2.25 * _n_rows),
                squeeze=False,
                facecolor="white",
            )
            for _ri, _model in enumerate(MODELS):
                _lims = None
                _row = []
                for _ci, (_iid, _clab, _manip, _which) in enumerate(_COND_COLS):
                    _sel = _panel_coords(_ds, _model, _iid)
                    _scores = (
                        _score_map.get((_ds, _model, _iid), (np.nan, np.nan))
                        if _iid is not None and _iid != "reference"
                        else (np.nan, np.nan)
                    )
                    _row.append((_ci, _clab, _sel, _scores))
                    if _sel is None:
                        continue
                    _x = _sel["umap1"].to_numpy(float)
                    _y = _sel["umap2"].to_numpy(float)
                    _box = [float(_x.min()), float(_x.max()), float(_y.min()), float(_y.max())]
                    if _lims is None:
                        _lims = _box
                    else:
                        _lims[0] = min(_lims[0], _box[0])
                        _lims[1] = max(_lims[1], _box[1])
                        _lims[2] = min(_lims[2], _box[2])
                        _lims[3] = max(_lims[3], _box[3])

                for _ci, _clab, _sel, (_loc, _glob) in _row:
                    _ax = _axes_u[_ri, _ci]
                    if _sel is None:
                        _ax.text(0.5, 0.5, "missing", ha="center", va="center", fontsize=6)
                        _ax.set_axis_off()
                        continue
                    _x = _sel["umap1"].to_numpy(float)
                    _y = _sel["umap2"].to_numpy(float)
                    _s = 3 if _x.size > 1500 else 6
                    if _lab_map and _cat_codes:
                        _codes = np.asarray(
                            [
                                _cat_codes.get(_lab_map.get(_cid), -1)
                                for _cid in _sel["cell_id"]
                            ],
                            dtype=int,
                        )
                        _keep = _codes >= 0
                        _ax.scatter(
                            _x[_keep],
                            _y[_keep],
                            c=_codes[_keep],
                            cmap=_cmap,
                            s=_s,
                            alpha=0.7,
                            linewidths=0,
                            rasterized=True,
                            vmin=0,
                            vmax=max(len(_cat_codes) - 1, 1),
                        )
                    else:
                        _ax.scatter(
                            _x,
                            _y,
                            c="#4E79A7",
                            s=_s,
                            alpha=0.7,
                            linewidths=0,
                            rasterized=True,
                        )
                    if _lims is not None:
                        _padx = 0.03 * (_lims[1] - _lims[0] + 1e-9)
                        _pady = 0.03 * (_lims[3] - _lims[2] + 1e-9)
                        _ax.set_xlim(_lims[0] - _padx, _lims[1] + _padx)
                        _ax.set_ylim(_lims[2] - _pady, _lims[3] + _pady)
                    _score_txt = _fmt_rnx(_loc, _glob)
                    if _score_txt:
                        _ax.text(
                            0.02,
                            0.98,
                            _score_txt,
                            transform=_ax.transAxes,
                            ha="left",
                            va="top",
                            fontsize=5.5,
                            color="#111",
                            bbox={
                                "facecolor": "white",
                                "alpha": 0.75,
                                "edgecolor": "none",
                                "pad": 0.6,
                            },
                        )
                    _ax.set_xticks([])
                    _ax.set_yticks([])
                    _ax.spines[["top", "right"]].set_visible(False)
                    _ax.spines["bottom"].set_color("#333333")
                    _ax.spines["left"].set_color("#333333")
                    if _ri == 0:
                        _ax.set_title(_clab, fontsize=6)
                    if _ci == 0:
                        _ax.set_ylabel(MODEL_DISPLAY_NAMES[_model], fontsize=7)

            fig_u.suptitle(
                f"{_title} — reference vs mild / harsh extremes "
                "(L/G = null-corr Local / Global RNX)",
                fontsize=9,
                y=1.02,
            )
            fig_u.tight_layout()
            _blocks.append(fig_u)

        if _missing:
            _blocks.append(
                mo.md(
                    "_Pending UMAP coords (not on disk):_ "
                    + ", ".join(_missing)
                )
            )
        _out = mo.vstack(_blocks)

    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2b. Publication figure — $R_{NX}$ at $k_{\min}$ / $k_{\mathrm{meso}}$ / $k_{\max}$

    Cohort strip plot at downsampling **$f=0.95$** — top row of the mildest-param
    figure: columns = $k$-bands, points = all datasets, black bar = mean, x = models.
    Full + bare SVG (Arial 6–7 pt, 11.5 × 4.5 cm full; bare 75% height).
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    FIGURE_RNX_DIR,
    FIGURE_RNX_PUB_BARE_HEIGHT_MM,
    FIGURE_RNX_PUB_HEIGHT_MM,
    FIGURE_RNX_PUB_WIDTH_MM,
    FIGURE_RNX_TICK_FONT_SIZE,
    FIGURE_RNX_TITLE_FONT_SIZE,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    long,
    mo,
    np,
    pd,
    plt,
):
    import json as _json
    import re as _re

    _BANDS = ("kmin", "kmid", "kmax")
    _BAND_LABEL = {
        "kmin": r"$k_{\mathrm{min}}$",
        "kmid": r"$k_{\mathrm{meso}}$",
        "kmax": r"$k_{\mathrm{max}}$",
    }
    _DS_FRAC = 0.95

    _param_lu = (
        long[["intervention_id", "intervention_name", "param_value"]]
        .drop_duplicates()
        .dropna(subset=["param_value"])
    )
    _param_lu["intervention_id"] = _param_lu["intervention_id"].astype(str)
    _param_lu["param_value"] = pd.to_numeric(_param_lu["param_value"], errors="coerce")
    _param_lu = _param_lu.dropna(subset=["param_value"])
    _id_to_meta = _param_lu.set_index("intervention_id")[
        ["intervention_name", "param_value"]
    ].to_dict("index")
    _wanted_ids = set(_id_to_meta.keys())
    _datasets = sorted(avg["dataset"].astype(str).unique())

    _end_rows = []
    if _wanted_ids and _datasets:
        for _dataset in _datasets:
            for _model in MODELS:
                _path = (
                    ANALYSIS_ROOT / _dataset / "evaluation" / f"{_model}_metrics.csv"
                )
                if not _path.is_file():
                    continue
                _df = pd.read_csv(
                    _path,
                    usecols=[
                        "intervention_id",
                        "metric_name",
                        "space",
                        "rnx_curve_json",
                    ],
                )
                _df = _df[
                    _df["metric_name"].astype(str).eq("rnx_curve")
                    & _df["space"].astype(str).eq("embedding")
                    & _df["intervention_id"].astype(str).isin(_wanted_ids)
                ]
                if _df.empty:
                    continue
                for _row in _df.itertuples(index=False):
                    _iid = str(_row.intervention_id)
                    if _iid not in _id_to_meta or pd.isna(_row.rnx_curve_json):
                        continue
                    _meta = _id_to_meta[_iid]
                    if str(_meta["intervention_name"]) != "downsample":
                        continue
                    if not np.isclose(float(_meta["param_value"]), _DS_FRAC):
                        continue
                    try:
                        _payload = _json.loads(str(_row.rnx_curve_json))
                    except Exception:
                        continue
                    _rnx = np.asarray(_payload["rnx"], dtype=float)
                    _k = np.asarray(
                        _payload["k"]
                        if "k" in _payload
                        else np.arange(1, len(_rnx) + 1),
                        dtype=float,
                    )
                    _u = np.asarray(
                        _payload["u"]
                        if "u" in _payload
                        else (_k / float(_k[-1] + 2) if _k.size else _k),
                        dtype=float,
                    )
                    _n = int(min(_rnx.size, _k.size, _u.size))
                    if _n < 3:
                        continue
                    _rnx, _k, _u = _rnx[:_n], _k[:_n], _u[:_n]
                    if not (
                        np.isfinite(_rnx[0])
                        and np.isfinite(_rnx[-1])
                        and np.isfinite(_u[0])
                        and np.isfinite(_u[-1])
                        and _u[0] > 0
                        and _u[-1] > 0
                    ):
                        continue
                    _imid = int(np.argmin(np.abs(_u - float(np.sqrt(_u[0] * _u[-1])))))
                    for _band, _val in (
                        ("kmin", float(_rnx[0])),
                        ("kmid", float(_rnx[_imid])),
                        ("kmax", float(_rnx[-1])),
                    ):
                        if np.isfinite(_val):
                            _end_rows.append(
                                {
                                    "dataset": _dataset,
                                    "model": _model,
                                    "band": _band,
                                    "rnx": _val,
                                }
                            )

    rnx_pub_endpoints = pd.DataFrame(_end_rows)

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        _text = svg_path.read_text(encoding="utf-8")
        _m = _re.search(
            r'viewBox="([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"',
            _text,
        )
        if not _m:
            return
        _view_width = float(_m.group(3))
        _view_height = float(_m.group(4))
        _height_mm = width_mm * _view_height / _view_width
        _text = _re.sub(r'width="[^"]+"', f'width="{width_mm}mm"', _text, count=1)
        _text = _re.sub(r'height="[^"]+"', f'height="{_height_mm}mm"', _text, count=1)
        svg_path.write_text(_text, encoding="utf-8")

    _tick_fs = FIGURE_RNX_TICK_FONT_SIZE
    _title_fs = FIGURE_RNX_TITLE_FONT_SIZE
    _width_in = FIGURE_RNX_PUB_WIDTH_MM / 25.4
    _height_in = FIGURE_RNX_PUB_HEIGHT_MM / 25.4
    _bare_height_in = FIGURE_RNX_PUB_BARE_HEIGHT_MM / 25.4
    _rng = np.random.default_rng(11)
    _dot_s = 7
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )

    def _draw_cohort_row(axes, *, bare: bool) -> None:
        for _ci, _band in enumerate(_BANDS):
            _ax = axes[_ci]
            _panel = rnx_pub_endpoints[rnx_pub_endpoints["band"].eq(_band)]
            if _panel.empty:
                _ax.set_axis_off()
                continue
            for _i, _model in enumerate(MODELS):
                _ys = (
                    _panel[_panel["model"].eq(_model)]["rnx"]
                    .dropna()
                    .to_numpy(float)
                )
                if _ys.size == 0:
                    continue
                _xs = _i + _rng.uniform(-0.18, 0.18, size=_ys.size)
                _ax.scatter(
                    _xs,
                    _ys,
                    s=_dot_s,
                    alpha=0.55,
                    c=MODEL_PALETTE[_model],
                    edgecolors="white",
                    linewidths=0.15,
                    zorder=2,
                )
                _ax.hlines(
                    float(np.mean(_ys)),
                    _i - 0.28,
                    _i + 0.28,
                    colors="#111",
                    linewidths=0.8,
                    zorder=3,
                )
            _ax.set_xticks(range(len(MODELS)))
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.tick_params(axis="both", length=3, pad=2, labelsize=_tick_fs)
            if bare:
                _ax.set_title("")
                _ax.set_xlabel("")
                _ax.set_ylabel("")
                _ax.set_xticklabels([])
                _ax.tick_params(labelleft=(_ci == 0))
            else:
                _ax.set_title(_BAND_LABEL[_band], fontsize=_title_fs, pad=2)
                _ax.set_xticklabels(
                    [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                    rotation=35,
                    ha="right",
                    fontsize=_tick_fs,
                )
                if _ci == 0:
                    _ax.set_ylabel(
                        f"Downsampling ($f={_DS_FRAC:g}$)\n$R_{{NX}}$",
                        fontsize=_tick_fs,
                    )

    if rnx_pub_endpoints.empty:
        _out = mo.md("_No RNX endpoints at downsampling f=0.95._")
    else:
        fig_rnx_k_pub, _axes_k_pub = plt.subplots(
            1,
            len(_BANDS),
            figsize=(_width_in, _height_in),
            sharey=True,
            squeeze=False,
            facecolor="white",
        )
        _draw_cohort_row(_axes_k_pub[0], bare=False)
        fig_rnx_k_pub.suptitle(
            rf"Cohort $R_{{NX}}$ at $k$-band endpoints (downsampling $f={_DS_FRAC:g}$)",
            fontsize=_title_fs,
            y=0.98,
        )
        fig_rnx_k_pub.subplots_adjust(left=0.10, right=0.995, bottom=0.30, top=0.78)

        fig_rnx_k_pub_bare, _axes_k_pub_bare = plt.subplots(
            1,
            len(_BANDS),
            figsize=(_width_in, _bare_height_in),
            sharey=True,
            squeeze=False,
            facecolor="white",
        )
        _draw_cohort_row(_axes_k_pub_bare[0], bare=True)
        fig_rnx_k_pub_bare.subplots_adjust(
            left=0.07, right=0.995, bottom=0.16, top=0.88
        )

        FIGURE_RNX_DIR.mkdir(parents=True, exist_ok=True)
        _svg_full = (
            FIGURE_RNX_DIR / "rnx_kband_downsample095_pub"
        ).with_suffix(".svg")
        _svg_bare = (
            FIGURE_RNX_DIR / "rnx_kband_downsample095_pub_bare"
        ).with_suffix(".svg")
        fig_rnx_k_pub.savefig(
            _svg_full,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=fig_rnx_k_pub.get_facecolor(),
        )
        fig_rnx_k_pub_bare.savefig(
            _svg_bare,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=fig_rnx_k_pub_bare.get_facecolor(),
        )
        _set_svg_width_mm(_svg_full, FIGURE_RNX_PUB_WIDTH_MM)
        _set_svg_width_mm(_svg_bare, FIGURE_RNX_PUB_WIDTH_MM)

        _out = mo.vstack(
            [
                mo.md(
                    f"Saved full figure to `{_svg_full}`; "
                    f"bare figure to `{_svg_bare}`."
                ),
                fig_rnx_k_pub,
                fig_rnx_k_pub_bare,
            ]
        )

    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. $R_{NX}$ at $k_{\min}$ / $k_{\max}$ — mildest vs harshest

    One strip figure (4 × 4):

    - **rows** = Mildest $k_{\min}$, Mildest $k_{\max}$,
      Harshest $k_{\min}$, Harshest $k_{\max}$
    - **columns** = manipulations

    Points = datasets; black bar = mean. Then **rank heatmaps** — one per
    manipulation × severity: within each $k$-band, models are ranked by mean
    $R_{NX}$ (**1 = best**).
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    PARAM_AXIS_LABELS,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    long,
    mo,
    np,
    pd,
    plt,
):
    _json = __import__("json")

    def _corr_heatmap(
        matrix,
        title,
        *,
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        xtick_rot=0,
        pvalues=None,
        alpha=0.05,
        norm=None,
    ):
        _fig, _ax = plt.subplots(
            figsize=(
                max(4.6, 1.2 * matrix.shape[1] + 1.4),
                max(2.8, 0.5 * matrix.shape[0] + 1.1),
            ),
            facecolor="white",
        )
        _im_kw = dict(cmap=cmap, aspect="auto", interpolation="nearest")
        if norm is not None:
            _im = _ax.imshow(matrix.to_numpy(float), norm=norm, **_im_kw)
        else:
            _im = _ax.imshow(
                matrix.to_numpy(float), vmin=vmin, vmax=vmax, **_im_kw
            )
        _ax.set_xticks(range(len(matrix.columns)))
        _ax.set_xticklabels(
            [str(_c) for _c in matrix.columns],
            rotation=xtick_rot,
            ha="right",
            fontsize=7,
        )
        _ax.set_yticks(range(len(matrix.index)))
        _ax.set_yticklabels([str(_r) for _r in matrix.index], fontsize=7)
        _p = (
            pvalues.reindex(index=matrix.index, columns=matrix.columns)
            if pvalues is not None
            else None
        )
        _v0 = float(norm.vmin) if norm is not None else float(vmin)
        _v1 = float(norm.vmax) if norm is not None else float(vmax)
        _diverging = _v0 < 0.0 < _v1
        for _i in range(matrix.shape[0]):
            for _j in range(matrix.shape[1]):
                _v = matrix.iloc[_i, _j]
                if _v != _v:
                    _ax.text(
                        _j, _i, "—", ha="center", va="center", fontsize=6.5, color="#666"
                    )
                    continue
                _star = ""
                if _p is not None:
                    _pv = _p.iloc[_i, _j]
                    if pd.notna(_pv) and float(_pv) < alpha:
                        _star = "*"
                if _diverging:
                    _dark = abs(float(_v)) > 0.55 * max(abs(_v0), abs(_v1), 1e-9)
                else:
                    _t = (float(_v) - _v0) / (_v1 - _v0) if _v1 != _v0 else 0.5
                    if norm is not None:
                        _t = float(norm(float(_v)))
                    _dark = _t > 0.55
                _ax.text(
                    _j,
                    _i,
                    f"{_v:.2f}{_star}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if _dark else "#222",
                )
        _title = title
        if _p is not None and "*" not in str(title):
            _title = f"{title} (* p<{alpha:g})"
        _ax.set_title(_title, fontsize=8)
        _fig.colorbar(_im, ax=_ax, fraction=0.046, pad=0.04)
        _fig.tight_layout()
        return _fig

    _blocks = []

    _param_lu = (
        long[["intervention_id", "intervention_name", "param_value"]]
        .drop_duplicates()
        .dropna(subset=["param_value"])
    )
    _param_lu["intervention_id"] = _param_lu["intervention_id"].astype(str)
    _param_lu["param_value"] = pd.to_numeric(_param_lu["param_value"], errors="coerce")
    _param_lu = _param_lu.dropna(subset=["param_value"])
    _id_to_meta = _param_lu.set_index("intervention_id")[
        ["intervention_name", "param_value"]
    ].to_dict("index")
    _wanted_ids = set(_id_to_meta.keys())
    _datasets = sorted(avg["dataset"].astype(str).unique())
    _HIGH_IS_MILD = {"downsample"}
    _BANDS = ("kmin", "kmax")
    _BAND_LABEL = {
        "kmin": r"$k_{\mathrm{min}}$",
        "kmax": r"$k_{\mathrm{max}}$",
    }
    # One combined strip figure: rows = Mild×{kmin,kmax} | Harsh×{kmin,kmax}
    _ROW_SPECS = (
        ("mild", "kmin"),
        ("mild", "kmax"),
        ("harsh", "kmin"),
        ("harsh", "kmax"),
    )
    _SEVERITY_LABEL = {"mild": "Mildest", "harsh": "Harshest"}

    _end_rows = []
    if _wanted_ids and _datasets:
        for _dataset in _datasets:
            for _model in MODELS:
                _path = (
                    ANALYSIS_ROOT / _dataset / "evaluation" / f"{_model}_metrics.csv"
                )
                if not _path.is_file():
                    continue
                _df = pd.read_csv(
                    _path,
                    usecols=[
                        "intervention_id",
                        "metric_name",
                        "space",
                        "rnx_curve_json",
                    ],
                )
                _df = _df[
                    _df["metric_name"].astype(str).eq("rnx_curve")
                    & _df["space"].astype(str).eq("embedding")
                    & _df["intervention_id"].astype(str).isin(_wanted_ids)
                ]
                if _df.empty:
                    continue
                for _row in _df.itertuples(index=False):
                    _iid = str(_row.intervention_id)
                    if _iid not in _id_to_meta or pd.isna(_row.rnx_curve_json):
                        continue
                    _meta = _id_to_meta[_iid]
                    _manip = str(_meta["intervention_name"])
                    if _manip not in MANIPULATION_ORDER:
                        continue
                    try:
                        _payload = _json.loads(str(_row.rnx_curve_json))
                    except Exception:
                        continue
                    _rnx = np.asarray(_payload["rnx"], dtype=float)
                    _k = np.asarray(
                        _payload["k"]
                        if "k" in _payload
                        else np.arange(1, len(_rnx) + 1),
                        dtype=float,
                    )
                    _u = np.asarray(
                        _payload["u"]
                        if "u" in _payload
                        else (_k / float(_k[-1] + 2) if _k.size else _k),
                        dtype=float,
                    )
                    _n = int(min(_rnx.size, _k.size, _u.size))
                    if _n < 3:
                        continue
                    _rnx, _k, _u = _rnx[:_n], _k[:_n], _u[:_n]
                    if not (
                        np.isfinite(_rnx[0])
                        and np.isfinite(_rnx[-1])
                        and np.isfinite(_u[0])
                        and np.isfinite(_u[-1])
                        and _u[0] > 0
                        and _u[-1] > 0
                    ):
                        continue
                    for _band, _val in (
                        ("kmin", float(_rnx[0])),
                        ("kmax", float(_rnx[-1])),
                    ):
                        if not np.isfinite(_val):
                            continue
                        _end_rows.append(
                            {
                                "dataset": _dataset,
                                "model": _model,
                                "model_display": MODEL_DISPLAY_NAMES[_model],
                                "intervention_name": _manip,
                                "param_value": float(_meta["param_value"]),
                                "band": _band,
                                "rnx": _val,
                            }
                        )

    rnx_endpoints = pd.DataFrame(_end_rows)
    if rnx_endpoints.empty:
        _blocks.append(mo.md("_No RNX curve endpoints available._"))
    else:

        def _extreme_param(manip: str, which: str):
            _vals = sorted(
                {
                    float(_v)
                    for _v in rnx_endpoints.loc[
                        rnx_endpoints["intervention_name"].eq(manip), "param_value"
                    ]
                }
            )
            if not _vals:
                return None
            if manip in _HIGH_IS_MILD:
                return _vals[-1] if which == "mild" else _vals[0]
            return _vals[0] if which == "mild" else _vals[-1]

        def _plot_combined_severity_figure():
            """4 rows (mild/harsh × kmin/kmax) × 4 cols (manips); ~15 cm wide."""
            _rng = np.random.default_rng(11)
            _nrows = len(_ROW_SPECS)
            _ncols = len(MANIPULATION_ORDER)
            _width_mm = 150.0 * 1.5  # ~15 cm
            _height_mm = 140.0 * 1.5
            _tick_fs = 7
            _label_fs = 8
            _title_fs = 8
            _width_in = _width_mm / 25.4
            _height_in = _height_mm / 25.4

            plt.rcParams.update(
                {
                    "font.family": "sans-serif",
                    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
                    "font.size": _tick_fs,
                    "svg.fonttype": "none",
                }
            )
            _fig, _axes = plt.subplots(
                _nrows,
                _ncols,
                figsize=(_width_in, _height_in),
                sharex=True,
                sharey=True,
                squeeze=False,
                facecolor="white",
            )
            for _ri, (_which, _band) in enumerate(_ROW_SPECS):
                for _ci, _manip in enumerate(MANIPULATION_ORDER):
                    _ax = _axes[_ri, _ci]
                    _lab = PARAM_AXIS_LABELS.get(_manip, "param")
                    _pval = _extreme_param(_manip, _which)
                    if _pval is None:
                        _ax.set_axis_off()
                        continue
                    _panel = rnx_endpoints[
                        rnx_endpoints["intervention_name"].eq(_manip)
                        & rnx_endpoints["band"].eq(_band)
                        & np.isclose(
                            rnx_endpoints["param_value"].to_numpy(float), _pval
                        )
                    ]
                    for _i, _model in enumerate(MODELS):
                        _ys = (
                            _panel[_panel["model"].eq(_model)]["rnx"]
                            .dropna()
                            .to_numpy(float)
                        )
                        if _ys.size == 0:
                            continue
                        _xs = _i + _rng.uniform(-0.18, 0.18, size=_ys.size)
                        _ax.scatter(
                            _xs,
                            _ys,
                            s=9,
                            alpha=0.55,
                            c=MODEL_PALETTE[_model],
                            edgecolors="white",
                            linewidths=0.15,
                            zorder=2,
                        )
                        _ax.hlines(
                            float(np.mean(_ys)),
                            _i - 0.28,
                            _i + 0.28,
                            colors="#111",
                            linewidths=1.0,
                            zorder=3,
                        )
                    _ax.set_xticks(range(len(MODELS)))
                    if _ri == _nrows - 1:
                        _ax.set_xticklabels(
                            [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                            rotation=90,
                            ha="center",
                            va="top",
                            fontsize=_tick_fs,
                        )
                    else:
                        _ax.set_xticklabels([])
                    if _ri == 0:
                        _ax.set_title(
                            MANIPULATION_DISPLAY_NAMES[_manip],
                            fontsize=_title_fs,
                            pad=10,
                        )
                    if _ci == 0:
                        _ax.set_ylabel(
                            f"{_SEVERITY_LABEL[_which]} {_BAND_LABEL[_band]}\n"
                            r"$R_{NX}$",
                            fontsize=_label_fs,
                        )
                    apply_metric_ylim(_ax)
                    # Extra headroom so the param annotation sits clearly above data
                    _ax.set_ylim(-0.05, 1.22)
                    _ax.text(
                        0.98,
                        0.97,
                        f"{_lab}={_pval:g}",
                        transform=_ax.transAxes,
                        ha="right",
                        va="top",
                        fontsize=_label_fs,
                        color="#000000",
                        fontweight="bold",
                        clip_on=False,
                        zorder=5,
                    )
                    apply_y_grid(_ax)
                    _ax.spines[["top", "right"]].set_visible(False)
                    _ax.tick_params(labelsize=_tick_fs, length=2.5, pad=1.5)
            _fig.suptitle(
                r"Cohort $R_{NX}$ at $k_{\min}$ / $k_{\max}$ — "
                "mildest vs harshest (mean bars)",
                fontsize=_title_fs,
                y=0.995,
            )
            _fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
            # Extra top margin for column titles + param annotations; gap after mild rows
            _fig.subplots_adjust(hspace=0.32, wspace=0.12, top=0.88)
            return _fig

        def _rank_matrix(which: str, manip: str) -> pd.DataFrame:
            _pval = _extreme_param(manip, which)
            _cols = []
            _data = {MODEL_DISPLAY_NAMES[_m]: [] for _m in MODELS}
            for _band in _BANDS:
                _cols.append(_BAND_LABEL[_band])
                if _pval is None:
                    for _m in MODELS:
                        _data[MODEL_DISPLAY_NAMES[_m]].append(np.nan)
                    continue
                _means = {}
                for _model in MODELS:
                    _ys = rnx_endpoints[
                        rnx_endpoints["intervention_name"].eq(manip)
                        & rnx_endpoints["band"].eq(_band)
                        & rnx_endpoints["model"].eq(_model)
                        & np.isclose(
                            rnx_endpoints["param_value"].to_numpy(float), _pval
                        )
                    ]["rnx"].dropna()
                    _means[MODEL_DISPLAY_NAMES[_model]] = (
                        float(_ys.mean()) if len(_ys) else np.nan
                    )
                _s = pd.Series(_means)
                _ranks = _s.rank(ascending=False, method="min")
                for _md in _data:
                    _data[_md].append(
                        float(_ranks[_md]) if _md in _ranks.index else np.nan
                    )
            _mat = pd.DataFrame(_data, index=_cols).T
            _mat = _mat.reindex([MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
            _mat["mean rank"] = _mat.mean(axis=1)
            return _mat

        _blocks.append(_plot_combined_severity_figure())

        _blocks.append(mo.md("### Model ranks by mean $R_{NX}$ (1 = best)"))
        _rank_norm = __import__(
            "matplotlib.colors", fromlist=["PowerNorm"]
        ).PowerNorm(gamma=0.55, vmin=1.0, vmax=float(len(MODELS)))
        for _which, _lab in (("mild", "Mildest"), ("harsh", "Harshest")):
            _blocks.append(mo.md(f"**{_lab} param**"))
            for _manip in MANIPULATION_ORDER:
                _rmat = _rank_matrix(_which, _manip)
                _pval = _extreme_param(_manip, _which)
                _plab = PARAM_AXIS_LABELS.get(_manip, "param")
                _suffix = f" ({_plab}={_pval:g})" if _pval is not None else ""
                _blocks.append(
                    _corr_heatmap(
                        _rmat,
                        f"{MANIPULATION_DISPLAY_NAMES[_manip]}{_suffix} — "
                        r"rank of mean $R_{NX}$ (1=best; last col = mean rank)",
                        vmin=1,
                        vmax=len(MODELS),
                        cmap="YlOrRd",
                        xtick_rot=0,
                        norm=_rank_norm,
                    )
                )

    # mo.vstack(_blocks)

    _plot_combined_severity_figure()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Per-cell $R_{NX}$ UMAPs

    Grids from `results/per_cell_rnx/per_cell_rnx.parquet` + Procrustes
    UMAPs (`6-analysis/<ds>/umap/`), shown at **$k_{\mathrm{meso}}$** and
    **$k_{\mathrm{min}}$**:

    - **rows** (4): scFoundation then Geneformer; within each model,
      cell type then $R_{NX,i}$
    - **columns** (6): for each atlas (Brain → Spatial → Dendritic cells),
      **reference** then **mild downsampling** ($f=0.95$)

    Reference panels have no manipulated $R_{NX}$ (shown grey on RNX rows).
    Mild-DS RNX panels share one colour scale within each $k$-band;
    panel text = mean $R_{NX}$.
    """)
    return


@app.cell
def _(
    MAN_EMB_ROOT,
    MODEL_DISPLAY_NAMES,
    PER_CELL_RNX_PATH,
    UMAP_COORDS_ROOT,
    long,
    mo,
    np,
    pd,
    plt,
):
    import scanpy as _sc
    from matplotlib import cm as _cm
    from matplotlib.colors import Normalize as _Normalize

    _BANDS = (
        ("kmid", r"$k_{\mathrm{meso}}$"),
        ("kmin", r"$k_{\mathrm{min}}$"),
    )
    _MODELS = ("scfoundation", "geneformer")
    _DATASETS = (
        (
            "cellxgene__D04__e2a00644-0a48-4815-ae87-d562045114f5__brain_dataset",
            "Brain",
            ("cell_type", "celltype"),
        ),
        ("151507", "Spatial (151507)", ("Cluster", "cell_type")),
        ("dendritic_cells", "Dendritic cells", ("cell_type", "celltype")),
    )

    if not PER_CELL_RNX_PATH.is_file():
        _out = mo.md(
            f"_Missing `{PER_CELL_RNX_PATH}` — run "
            "`scripts/compute_per_cell_rnx.py` first._"
        )
    else:
        _pcr_all = pd.read_parquet(PER_CELL_RNX_PATH)
        _pcr_all = _pcr_all[
            _pcr_all["band"].astype(str).isin([_b for _b, _ in _BANDS])
            & _pcr_all["model"].astype(str).isin(_MODELS)
        ].copy()

        # Mildest downsampling among scored interventions (highest fraction).
        _ds_lu = (
            long[
                long["intervention_name"].eq("downsample")
                & long["intervention_id"]
                .astype(str)
                .isin(set(_pcr_all["intervention_id"].astype(str)))
            ][["intervention_id", "param_value"]]
            .drop_duplicates()
            .dropna(subset=["param_value"])
        )
        _ds_lu["param_value"] = pd.to_numeric(
            _ds_lu["param_value"], errors="coerce"
        )
        _ds_lu = _ds_lu.dropna(subset=["param_value"])
        if _ds_lu.empty:
            _mild_iid, _mild_pval = None, None
        else:
            _mild_pval = float(_ds_lu["param_value"].max())
            _mild_iid = str(
                _ds_lu.loc[
                    np.isclose(
                        _ds_lu["param_value"].to_numpy(float), _mild_pval
                    ),
                    "intervention_id",
                ].iloc[0]
            )

        def _coords_path(dataset, model):
            return UMAP_COORDS_ROOT / dataset / "umap" / f"{model}_umap.parquet"

        _pq_cache = {}

        def _load_umap(dataset, model):
            _key = (dataset, model)
            if _key not in _pq_cache:
                _path = _coords_path(dataset, model)
                if not _path.is_file():
                    _pq_cache[_key] = None
                else:
                    _pq_cache[_key] = pd.read_parquet(
                        _path,
                        columns=[
                            "intervention_id",
                            "coord_source",
                            "cell_id",
                            "umap1",
                            "umap2",
                        ],
                    )
            return _pq_cache[_key]

        def _umap_coords(dataset, model, intervention_id):
            _umap = _load_umap(dataset, model)
            if _umap is None or intervention_id is None:
                return None
            if intervention_id == "reference":
                _sel = _umap[
                    _umap["intervention_id"].eq("reference")
                    | _umap["coord_source"].eq("reference_fit")
                ]
            else:
                _sel = _umap[_umap["intervention_id"].eq(intervention_id)]
            if _sel.empty:
                return None
            return _sel[["cell_id", "umap1", "umap2"]].copy()

        def _label_map(dataset, candidates):
            for _model in _models:
                _p = (
                    MAN_EMB_ROOT
                    / dataset
                    / _model
                    / f"{_model}_reference.h5ad"
                )
                if not _p.is_file():
                    continue
                _obs = _sc.read_h5ad(_p, backed="r").obs
                for _c in candidates:
                    if _c in _obs.columns:
                        return _obs[_c].astype(str).to_dict()
                return {}
            return {}

        def _panel(dataset, model, intervention_id, with_rnx: bool):
            _coords = _umap_coords(dataset, model, intervention_id)
            if _coords is None:
                return None
            if not with_rnx or intervention_id == "reference":
                return _coords
            _scores = _pcr[
                _pcr["dataset"].eq(dataset)
                & _pcr["model"].eq(model)
                & _pcr["intervention_id"].eq(intervention_id)
            ][["cell_id", "rnx_cell"]]
            if _scores.empty:
                return None
            _merged = _coords.merge(_scores, on="cell_id", how="inner")
            return None if _merged.empty else _merged

        _band_outs = []
        for _BAND, _BAND_LAB in _BANDS:
            _pcr = _pcr_all[_pcr_all["band"].astype(str).eq(_BAND)].copy()
            _available_ds = set(_pcr["dataset"].astype(str))
            _available_models = set(_pcr["model"].astype(str))
            _models = [_m for _m in _MODELS if _m in _available_models]
            _ds_meta = [
                (_ds, _title, _cands)
                for _ds, _title, _cands in _DATASETS
                if _ds in _available_ds
            ]

            if not _models or not _ds_meta or _mild_iid is None:
                _band_outs.append(mo.md(f"_No coverage for {_BAND_LAB}._"))
                continue
            else:
                # Columns: (dataset, title, iid, col_label)
                _cols = []
                for _ds, _title, _ in _ds_meta:
                    _cols.append((_ds, _title, "reference", f"{_title}\nreference"))
                    _cols.append(
                        (
                            _ds,
                            _title,
                            _mild_iid,
                            f"{_title}\nmild DS\n$f$={_mild_pval:g}",
                        )
                    )

                # Rows: (model, colour_mode) colour_mode in {"cell_type", "rnx"}
                _rows = []
                for _model in _models:
                    _rows.append((_model, "cell_type"))
                    _rows.append((_model, "rnx"))

                _lab_maps = {}
                _cat_codes = {}
                for _ds, _title, _cands in _ds_meta:
                    _lab_maps[_ds] = _label_map(_ds, _cands)
                    _codes = {}
                    if _lab_maps[_ds]:
                        for _v in sorted(set(_lab_maps[_ds].values())):
                            _codes[_v] = len(_codes)
                    _cat_codes[_ds] = _codes

                _cache = {}
                _rnx_vals = []
                for _model, _mode in _rows:
                    for _ds, _, _iid, _ in _cols:
                        _key = (_model, _mode, _ds, _iid)
                        if _key in _cache:
                            continue
                        _fr = _panel(_ds, _model, _iid, with_rnx=(_mode == "rnx"))
                        _cache[_key] = _fr
                        if (
                            _mode == "rnx"
                            and _iid != "reference"
                            and _fr is not None
                            and "rnx_cell" in _fr.columns
                        ):
                            _rnx_vals.append(_fr["rnx_cell"].to_numpy(float))

                if not _rnx_vals:
                    _band_outs.append(mo.md(f"_No RNX join for {_BAND_LAB}._"))
                    continue
                else:
                    _all_rnx = np.concatenate(_rnx_vals)
                    _vmin = float(np.nanpercentile(_all_rnx, 2))
                    _vmax = float(np.nanpercentile(_all_rnx, 98))
                    if (
                        not np.isfinite(_vmin)
                        or not np.isfinite(_vmax)
                        or _vmin >= _vmax
                    ):
                        _vmin = float(np.nanmin(_all_rnx))
                        _vmax = float(np.nanmax(_all_rnx))
                    if _vmin >= _vmax:
                        _vmax = _vmin + 1e-6
                    _norm = _Normalize(vmin=_vmin, vmax=_vmax)
                    _cmap_rnx = _cm.viridis

                    def _lims_for(model, dataset):
                        _lims = None
                        for _iid in ("reference", _mild_iid):
                            for _mode in ("cell_type", "rnx"):
                                _fr = _cache.get((model, _mode, dataset, _iid))
                                if _fr is None:
                                    continue
                                _x = _fr["umap1"].to_numpy(float)
                                _y = _fr["umap2"].to_numpy(float)
                                _box = [
                                    float(_x.min()),
                                    float(_x.max()),
                                    float(_y.min()),
                                    float(_y.max()),
                                ]
                                if _lims is None:
                                    _lims = _box
                                else:
                                    _lims[0] = min(_lims[0], _box[0])
                                    _lims[1] = max(_lims[1], _box[1])
                                    _lims[2] = min(_lims[2], _box[2])
                                    _lims[3] = max(_lims[3], _box[3])
                        return _lims

                    _n_rows = len(_rows)
                    _n_cols = len(_cols)
                    fig_pcr, _axes = plt.subplots(
                        _n_rows,
                        _n_cols,
                        figsize=(1.7 * _n_cols, 2.15 * _n_rows),
                        squeeze=False,
                        facecolor="white",
                    )
                    _last_sc = None
                    for _ri, (_model, _mode) in enumerate(_rows):
                        _ylab = (
                            f"{MODEL_DISPLAY_NAMES[_model]}\n"
                            + (
                                "cell type"
                                if _mode == "cell_type"
                                else r"$R_{NX,i}$"
                            )
                        )
                        for _ci, (_ds, _title, _iid, _clab) in enumerate(_cols):
                            _ax = _axes[_ri, _ci]
                            _fr = _cache.get((_model, _mode, _ds, _iid))
                            if _fr is None:
                                _ax.text(
                                    0.5,
                                    0.5,
                                    "missing",
                                    ha="center",
                                    va="center",
                                    fontsize=6,
                                )
                                _ax.set_axis_off()
                                continue
                            _x = _fr["umap1"].to_numpy(float)
                            _y = _fr["umap2"].to_numpy(float)
                            _s = 2.5 if _x.size > 1500 else 5
                            _mean = np.nan
                            if _mode == "cell_type":
                                _lab_map = _lab_maps.get(_ds, {})
                                _codes_map = _cat_codes.get(_ds, {})
                                _cmap_ct = (
                                    "tab20" if len(_codes_map) > 10 else "tab10"
                                )
                                if _lab_map and _codes_map:
                                    _codes = np.asarray(
                                        [
                                            _codes_map.get(_lab_map.get(_cid), -1)
                                            for _cid in _fr["cell_id"]
                                        ],
                                        dtype=int,
                                    )
                                    _keep = _codes >= 0
                                    _ax.scatter(
                                        _x[_keep],
                                        _y[_keep],
                                        c=_codes[_keep],
                                        cmap=_cmap_ct,
                                        s=_s,
                                        alpha=0.7,
                                        linewidths=0,
                                        rasterized=True,
                                        vmin=0,
                                        vmax=max(len(_codes_map) - 1, 1),
                                    )
                                else:
                                    _ax.scatter(
                                        _x,
                                        _y,
                                        c="#4E79A7",
                                        s=_s,
                                        alpha=0.7,
                                        linewidths=0,
                                        rasterized=True,
                                    )
                            elif _iid == "reference" or "rnx_cell" not in _fr.columns:
                                _ax.scatter(
                                    _x,
                                    _y,
                                    c="#B0B0B0",
                                    s=_s,
                                    alpha=0.55,
                                    linewidths=0,
                                    rasterized=True,
                                )
                            else:
                                _c = _fr["rnx_cell"].to_numpy(float)
                                _mean = float(np.nanmean(_c))
                                _last_sc = _ax.scatter(
                                    _x,
                                    _y,
                                    c=_c,
                                    cmap=_cmap_rnx,
                                    norm=_norm,
                                    s=_s,
                                    alpha=0.75,
                                    linewidths=0,
                                    rasterized=True,
                                )

                            _lims = _lims_for(_model, _ds)
                            if _lims is not None:
                                _padx = 0.03 * (_lims[1] - _lims[0] + 1e-9)
                                _pady = 0.03 * (_lims[3] - _lims[2] + 1e-9)
                                _ax.set_xlim(
                                    _lims[0] - _padx, _lims[1] + _padx
                                )
                                _ax.set_ylim(
                                    _lims[2] - _pady, _lims[3] + _pady
                                )
                            if np.isfinite(_mean):
                                _ax.text(
                                    0.02,
                                    0.98,
                                    f"mean={_mean:.2f}",
                                    transform=_ax.transAxes,
                                    ha="left",
                                    va="top",
                                    fontsize=5.5,
                                    color="#111",
                                    bbox={
                                        "facecolor": "white",
                                        "alpha": 0.75,
                                        "edgecolor": "none",
                                        "pad": 0.6,
                                    },
                                )
                            _ax.set_xticks([])
                            _ax.set_yticks([])
                            _ax.spines[["top", "right"]].set_visible(False)
                            _ax.spines["bottom"].set_color("#333333")
                            _ax.spines["left"].set_color("#333333")
                            if _ri == 0:
                                _ax.set_title(_clab, fontsize=6.5)
                            if _ci == 0:
                                _ax.set_ylabel(_ylab, fontsize=7)

                    fig_pcr.suptitle(
                        r"Reference vs mild downsampling — cell type / "
                        rf"$R_{{NX,i}}({_BAND_LAB[1:-1]})$"
                        f"  (RNX scale [{_vmin:.2f}, {_vmax:.2f}])",
                        fontsize=9,
                        y=1.01,
                    )
                    fig_pcr.tight_layout()
                    fig_pcr.subplots_adjust(wspace=0.18, hspace=0.24)
                    if _last_sc is not None:
                        _cax = fig_pcr.add_axes([0.93, 0.18, 0.012, 0.55])
                        _cb = fig_pcr.colorbar(_last_sc, cax=_cax)
                        _cb.set_label(r"$R_{NX,i}$", fontsize=7)
                        _cb.ax.tick_params(labelsize=6)
                        fig_pcr.subplots_adjust(right=0.91, wspace=0.18, hspace=0.24)
                    _band_outs.append(mo.md(f"### {_BAND_LAB}"))
                    _band_outs.append(fig_pcr)
        _out = mo.vstack(_band_outs) if _band_outs else mo.md("_No bands rendered._")

    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3b. Publication figure — per-cell $R_{NX}$ UMAPs

    Same 4×6 layout as §3, exported for **$k_{\mathrm{meso}}$**,
    **$k_{\mathrm{min}}$**, and **$k=15$**. Full + bare SVG (Arial 6–7 pt,
    **11.5 × 10 cm**). Bare drops titles, row labels, mean annotations, and
    colourbar label.
    """)
    return


@app.cell
def _(
    FIGURE_RNX_DIR,
    FIGURE_RNX_TICK_FONT_SIZE,
    FIGURE_RNX_TITLE_FONT_SIZE,
    FIGURE_RNX_UMAP_PUB_HEIGHT_MM,
    FIGURE_RNX_UMAP_PUB_WIDTH_MM,
    MAN_EMB_ROOT,
    MODEL_DISPLAY_NAMES,
    PER_CELL_RNX_PATH,
    UMAP_COORDS_ROOT,
    long,
    mo,
    np,
    pd,
    plt,
):
    import re as _re
    import scanpy as _sc
    from matplotlib import cm as _cm
    from matplotlib.colors import Normalize as _Normalize

    _BANDS = (
        ("kmid", r"$k_{\mathrm{meso}}$"),
        ("kmin", r"$k_{\mathrm{min}}$"),
        ("k15", r"$k=15$"),
    )
    _MODELS = ("scfoundation", "geneformer")
    _DATASETS = (
        (
            "cellxgene__D04__e2a00644-0a48-4815-ae87-d562045114f5__brain_dataset",
            "Brain",
            ("cell_type", "celltype"),
        ),
        ("151507", "Spatial", ("Cluster", "cell_type")),
        ("dendritic_cells", "Dendritic cells", ("cell_type", "celltype")),
    )

    def _set_svg_size_mm(
        svg_path, width_mm: float, height_mm: float
    ) -> None:
        _text = svg_path.read_text(encoding="utf-8")
        _text = _re.sub(
            r'width="[^"]+"', f'width="{width_mm}mm"', _text, count=1
        )
        _text = _re.sub(
            r'height="[^"]+"', f'height="{height_mm}mm"', _text, count=1
        )
        svg_path.write_text(_text, encoding="utf-8")

    if not PER_CELL_RNX_PATH.is_file():
        _out = mo.md(
            f"_Missing `{PER_CELL_RNX_PATH}` — run "
            "`scripts/compute_per_cell_rnx.py` first._"
        )
    else:
        _pcr_all = pd.read_parquet(PER_CELL_RNX_PATH)
        _pcr_all = _pcr_all[
            _pcr_all["band"].astype(str).isin([_b for _b, _ in _BANDS])
            & _pcr_all["model"].astype(str).isin(_MODELS)
        ].copy()

        _ds_lu = (
            long[
                long["intervention_name"].eq("downsample")
                & long["intervention_id"]
                .astype(str)
                .isin(set(_pcr_all["intervention_id"].astype(str)))
            ][["intervention_id", "param_value"]]
            .drop_duplicates()
            .dropna(subset=["param_value"])
        )
        _ds_lu["param_value"] = pd.to_numeric(
            _ds_lu["param_value"], errors="coerce"
        )
        _ds_lu = _ds_lu.dropna(subset=["param_value"])
        if _ds_lu.empty:
            _mild_iid, _mild_pval = None, None
        else:
            _mild_pval = float(_ds_lu["param_value"].max())
            _mild_iid = str(
                _ds_lu.loc[
                    np.isclose(
                        _ds_lu["param_value"].to_numpy(float), _mild_pval
                    ),
                    "intervention_id",
                ].iloc[0]
            )

        def _coords_path(dataset, model):
            return UMAP_COORDS_ROOT / dataset / "umap" / f"{model}_umap.parquet"

        _pq_cache = {}

        def _load_umap(dataset, model):
            _key = (dataset, model)
            if _key not in _pq_cache:
                _path = _coords_path(dataset, model)
                if not _path.is_file():
                    _pq_cache[_key] = None
                else:
                    _pq_cache[_key] = pd.read_parquet(
                        _path,
                        columns=[
                            "intervention_id",
                            "coord_source",
                            "cell_id",
                            "umap1",
                            "umap2",
                        ],
                    )
            return _pq_cache[_key]

        def _umap_coords(dataset, model, intervention_id):
            _umap = _load_umap(dataset, model)
            if _umap is None or intervention_id is None:
                return None
            if intervention_id == "reference":
                _sel = _umap[
                    _umap["intervention_id"].eq("reference")
                    | _umap["coord_source"].eq("reference_fit")
                ]
            else:
                _sel = _umap[_umap["intervention_id"].eq(intervention_id)]
            if _sel.empty:
                return None
            return _sel[["cell_id", "umap1", "umap2"]].copy()

        def _label_map(dataset, candidates):
            for _model in _models:
                _p = (
                    MAN_EMB_ROOT
                    / dataset
                    / _model
                    / f"{_model}_reference.h5ad"
                )
                if not _p.is_file():
                    continue
                _obs = _sc.read_h5ad(_p, backed="r").obs
                for _c in candidates:
                    if _c in _obs.columns:
                        return _obs[_c].astype(str).to_dict()
                return {}
            return {}

        def _panel(dataset, model, intervention_id, with_rnx: bool):
            _coords = _umap_coords(dataset, model, intervention_id)
            if _coords is None:
                return None
            if not with_rnx or intervention_id == "reference":
                return _coords
            _scores = _pcr[
                _pcr["dataset"].eq(dataset)
                & _pcr["model"].eq(model)
                & _pcr["intervention_id"].eq(intervention_id)
            ][["cell_id", "rnx_cell"]]
            if _scores.empty:
                return None
            _merged = _coords.merge(_scores, on="cell_id", how="inner")
            return None if _merged.empty else _merged

        _band_outs = []
        for _BAND, _BAND_LAB in _BANDS:
            _pcr = _pcr_all[_pcr_all["band"].astype(str).eq(_BAND)].copy()
            _available_ds = set(_pcr["dataset"].astype(str))
            _available_models = set(_pcr["model"].astype(str))
            _models = [_m for _m in _MODELS if _m in _available_models]
            _ds_meta = [
                (_ds, _title, _cands)
                for _ds, _title, _cands in _DATASETS
                if _ds in _available_ds
            ]

            if not _models or not _ds_meta or _mild_iid is None:
                _band_outs.append(mo.md(f"_No coverage for {_BAND_LAB}._"))
                continue
            else:
                _cols = []
                for _ds, _title, _ in _ds_meta:
                    _cols.append((_ds, _title, "reference", "ref"))
                    _cols.append((_ds, _title, _mild_iid, "mild DS"))

                _rows = []
                for _model in _models:
                    _rows.append((_model, "cell_type"))
                    _rows.append((_model, "rnx"))

                _lab_maps = {}
                _cat_codes = {}
                for _ds, _title, _cands in _ds_meta:
                    _lab_maps[_ds] = _label_map(_ds, _cands)
                    _codes = {}
                    if _lab_maps[_ds]:
                        for _v in sorted(set(_lab_maps[_ds].values())):
                            _codes[_v] = len(_codes)
                    _cat_codes[_ds] = _codes

                _cache = {}
                _rnx_vals = []
                for _model, _mode in _rows:
                    for _ds, _, _iid, _ in _cols:
                        _key = (_model, _mode, _ds, _iid)
                        if _key in _cache:
                            continue
                        _fr = _panel(_ds, _model, _iid, with_rnx=(_mode == "rnx"))
                        _cache[_key] = _fr
                        if (
                            _mode == "rnx"
                            and _iid != "reference"
                            and _fr is not None
                            and "rnx_cell" in _fr.columns
                        ):
                            _rnx_vals.append(_fr["rnx_cell"].to_numpy(float))

                if not _rnx_vals:
                    _band_outs.append(mo.md(f"_No RNX join for {_BAND_LAB}._"))
                    continue
                else:
                    _all_rnx = np.concatenate(_rnx_vals)
                    _vmin = float(np.nanpercentile(_all_rnx, 2))
                    _vmax = float(np.nanpercentile(_all_rnx, 98))
                    if (
                        not np.isfinite(_vmin)
                        or not np.isfinite(_vmax)
                        or _vmin >= _vmax
                    ):
                        _vmin = float(np.nanmin(_all_rnx))
                        _vmax = float(np.nanmax(_all_rnx))
                    if _vmin >= _vmax:
                        _vmax = _vmin + 1e-6
                    _norm = _Normalize(vmin=_vmin, vmax=_vmax)
                    _cmap_rnx = _cm.viridis

                    def _lims_for(model, dataset):
                        _lims = None
                        for _iid in ("reference", _mild_iid):
                            for _mode in ("cell_type", "rnx"):
                                _fr = _cache.get((model, _mode, dataset, _iid))
                                if _fr is None:
                                    continue
                                _x = _fr["umap1"].to_numpy(float)
                                _y = _fr["umap2"].to_numpy(float)
                                _box = [
                                    float(_x.min()),
                                    float(_x.max()),
                                    float(_y.min()),
                                    float(_y.max()),
                                ]
                                if _lims is None:
                                    _lims = _box
                                else:
                                    _lims[0] = min(_lims[0], _box[0])
                                    _lims[1] = max(_lims[1], _box[1])
                                    _lims[2] = min(_lims[2], _box[2])
                                    _lims[3] = max(_lims[3], _box[3])
                        return _lims

                    _tick_fs = FIGURE_RNX_TICK_FONT_SIZE
                    _title_fs = FIGURE_RNX_TITLE_FONT_SIZE
                    _width_in = FIGURE_RNX_UMAP_PUB_WIDTH_MM / 25.4
                    _height_in = FIGURE_RNX_UMAP_PUB_HEIGHT_MM / 25.4
                    _n_rows = len(_rows)
                    _n_cols = len(_cols)
                    _dot_s = 1.2
                    plt.rcParams.update(
                        {
                            "font.family": "sans-serif",
                            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
                            "font.size": _tick_fs,
                            "svg.fonttype": "none",
                        }
                    )

                    def _draw_pub_grid(*, bare: bool):
                        _fig, _axes = plt.subplots(
                            _n_rows,
                            _n_cols,
                            figsize=(_width_in, _height_in),
                            squeeze=False,
                            facecolor="white",
                        )
                        _last_sc = None
                        for _ri, (_model, _mode) in enumerate(_rows):
                            _ylab = (
                                f"{MODEL_DISPLAY_NAMES[_model]}\n"
                                + (
                                    "cell type"
                                    if _mode == "cell_type"
                                    else r"$R_{NX,i}$"
                                )
                            )
                            for _ci, (_ds, _dstitle, _iid, _cond) in enumerate(
                                _cols
                            ):
                                _ax = _axes[_ri, _ci]
                                _fr = _cache.get((_model, _mode, _ds, _iid))
                                if _fr is None:
                                    _ax.set_axis_off()
                                    continue
                                _x = _fr["umap1"].to_numpy(float)
                                _y = _fr["umap2"].to_numpy(float)
                                _mean = np.nan
                                if _mode == "cell_type":
                                    _lab_map = _lab_maps.get(_ds, {})
                                    _codes_map = _cat_codes.get(_ds, {})
                                    _cmap_ct = (
                                        "tab20"
                                        if len(_codes_map) > 10
                                        else "tab10"
                                    )
                                    if _lab_map and _codes_map:
                                        _codes = np.asarray(
                                            [
                                                _codes_map.get(
                                                    _lab_map.get(_cid), -1
                                                )
                                                for _cid in _fr["cell_id"]
                                            ],
                                            dtype=int,
                                        )
                                        _keep = _codes >= 0
                                        _ax.scatter(
                                            _x[_keep],
                                            _y[_keep],
                                            c=_codes[_keep],
                                            cmap=_cmap_ct,
                                            s=_dot_s,
                                            alpha=0.7,
                                            linewidths=0,
                                            rasterized=True,
                                            vmin=0,
                                            vmax=max(len(_codes_map) - 1, 1),
                                        )
                                    else:
                                        _ax.scatter(
                                            _x,
                                            _y,
                                            c="#4E79A7",
                                            s=_dot_s,
                                            alpha=0.7,
                                            linewidths=0,
                                            rasterized=True,
                                        )
                                elif (
                                    _iid == "reference"
                                    or "rnx_cell" not in _fr.columns
                                ):
                                    _ax.scatter(
                                        _x,
                                        _y,
                                        c="#B0B0B0",
                                        s=_dot_s,
                                        alpha=0.55,
                                        linewidths=0,
                                        rasterized=True,
                                    )
                                else:
                                    _c = _fr["rnx_cell"].to_numpy(float)
                                    _mean = float(np.nanmean(_c))
                                    _last_sc = _ax.scatter(
                                        _x,
                                        _y,
                                        c=_c,
                                        cmap=_cmap_rnx,
                                        norm=_norm,
                                        s=_dot_s,
                                        alpha=0.75,
                                        linewidths=0,
                                        rasterized=True,
                                    )

                                _lims = _lims_for(_model, _ds)
                                if _lims is not None:
                                    _padx = 0.03 * (_lims[1] - _lims[0] + 1e-9)
                                    _pady = 0.03 * (_lims[3] - _lims[2] + 1e-9)
                                    _ax.set_xlim(
                                        _lims[0] - _padx, _lims[1] + _padx
                                    )
                                    _ax.set_ylim(
                                        _lims[2] - _pady, _lims[3] + _pady
                                    )
                                if not bare and np.isfinite(_mean):
                                    _ax.text(
                                        0.03,
                                        0.97,
                                        f"{_mean:.2f}",
                                        transform=_ax.transAxes,
                                        ha="left",
                                        va="top",
                                        fontsize=5,
                                        color="#111",
                                        bbox={
                                            "facecolor": "white",
                                            "alpha": 0.7,
                                            "edgecolor": "none",
                                            "pad": 0.4,
                                        },
                                    )
                                _ax.set_xticks([])
                                _ax.set_yticks([])
                                _ax.spines[["top", "right"]].set_visible(False)
                                _ax.spines["bottom"].set_color("#333333")
                                _ax.spines["left"].set_color("#333333")
                                if bare:
                                    _ax.set_title("")
                                    _ax.set_ylabel("")
                                else:
                                    if _ri == 0:
                                        # Dataset name on the first of each pair.
                                        if _ci % 2 == 0:
                                            _ax.set_title(
                                                f"{_dstitle}\n{_cond}",
                                                fontsize=_title_fs,
                                                pad=1,
                                            )
                                        else:
                                            _ax.set_title(
                                                _cond,
                                                fontsize=_title_fs,
                                                pad=1,
                                            )
                                    if _ci == 0:
                                        _ax.set_ylabel(_ylab, fontsize=_tick_fs)

                        if bare:
                            _fig.subplots_adjust(
                                left=0.01,
                                right=0.90,
                                bottom=0.01,
                                top=0.99,
                                wspace=0.18,
                                hspace=0.20,
                            )
                        else:
                            _fig.suptitle(
                                rf"Reference vs mild DS ($f={_mild_pval:g}$) — "
                                rf"cell type / $R_{{NX,i}}({_BAND_LAB[1:-1]})$",
                                fontsize=_title_fs,
                                y=0.995,
                            )
                            _fig.subplots_adjust(
                                left=0.10,
                                right=0.90,
                                bottom=0.01,
                                top=0.90,
                                wspace=0.18,
                                hspace=0.22,
                            )
                        if _last_sc is not None:
                            _cax = _fig.add_axes([0.915, 0.18, 0.015, 0.55])
                            _cb = _fig.colorbar(_last_sc, cax=_cax)
                            _cb.ax.tick_params(labelsize=_tick_fs, length=2)
                            if bare:
                                _cb.set_label("")
                            else:
                                _cb.set_label(r"$R_{NX,i}$", fontsize=_tick_fs)
                        return _fig

                    fig_pcr_pub = _draw_pub_grid(bare=False)
                    fig_pcr_pub_bare = _draw_pub_grid(bare=True)

                    FIGURE_RNX_DIR.mkdir(parents=True, exist_ok=True)
                    _svg_full = (
                        FIGURE_RNX_DIR / f"per_cell_rnx_umap_pub_{_BAND}"
                    ).with_suffix(".svg")
                    _svg_bare = (
                        FIGURE_RNX_DIR / f"per_cell_rnx_umap_pub_{_BAND}_bare"
                    ).with_suffix(".svg")
                    fig_pcr_pub.savefig(
                        _svg_full,
                        format="svg",
                        bbox_inches=None,
                        pad_inches=0,
                        facecolor=fig_pcr_pub.get_facecolor(),
                    )
                    fig_pcr_pub_bare.savefig(
                        _svg_bare,
                        format="svg",
                        bbox_inches=None,
                        pad_inches=0,
                        facecolor=fig_pcr_pub_bare.get_facecolor(),
                    )
                    _set_svg_size_mm(
                        _svg_full,
                        FIGURE_RNX_UMAP_PUB_WIDTH_MM,
                        FIGURE_RNX_UMAP_PUB_HEIGHT_MM,
                    )
                    _set_svg_size_mm(
                        _svg_bare,
                        FIGURE_RNX_UMAP_PUB_WIDTH_MM,
                        FIGURE_RNX_UMAP_PUB_HEIGHT_MM,
                    )

                    _band_outs.append(mo.md(f"### {_BAND_LAB}"))
                    _band_outs.append(
                        mo.md(
                            f"Saved `{_svg_full.name}` / `{_svg_bare.name}` "
                            f"({FIGURE_RNX_UMAP_PUB_WIDTH_MM:g} × "
                            f"{FIGURE_RNX_UMAP_PUB_HEIGHT_MM:g} mm)."
                        )
                    )
                    _band_outs.append(fig_pcr_pub)
                    _band_outs.append(fig_pcr_pub_bare)
        _out = mo.vstack(_band_outs) if _band_outs else mo.md("_No bands rendered._")

    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Brain — oligodendrocyte vs neuron per-cell $R_{NX}$

    Mild downsampling ($f=0.95$), all models, at **$k_{\mathrm{meso}}$**,
    **$k_{\mathrm{min}}$**, and **$k=15$**. Neurons = glutamatergic +
    GABAergic. Violins show the full per-cell distribution.
    """)
    return


@app.cell
def _(
    MAN_EMB_ROOT,
    MODELS,
    MODEL_DISPLAY_NAMES,
    PER_CELL_RNX_PATH,
    long,
    mo,
    np,
    pd,
    plt,
):
    import scanpy as _sc

    _BRAIN = (
        "cellxgene__D04__e2a00644-0a48-4815-ae87-d562045114f5__brain_dataset"
    )
    _IID = "downsample_6e9bcd431d63"
    _BANDS = (
        ("kmid", r"$k_{\mathrm{meso}}$"),
        ("kmin", r"$k_{\mathrm{min}}$"),
        ("k15", r"$k=15$"),
    )
    _ORDER_LIN = ("Oligodendrocyte", "Neuron")
    _LIN_COLORS = {
        "Oligodendrocyte": "#4E79A7",
        "Neuron": "#F28E2B",
    }

    if not PER_CELL_RNX_PATH.is_file():
        fig_brain_oligo = mo.md(
            f"_Missing `{PER_CELL_RNX_PATH}` — compute per-cell RNX first._"
        )
        gf_cells = pd.DataFrame()
    else:
        _pcr_all = pd.read_parquet(PER_CELL_RNX_PATH)
        _pcr_all = _pcr_all[
            _pcr_all["dataset"].astype(str).eq(_BRAIN)
            & _pcr_all["model"].astype(str).isin(MODELS)
            & _pcr_all["intervention_id"].astype(str).eq(_IID)
            & _pcr_all["band"].astype(str).isin([_b for _b, _ in _BANDS])
        ].copy()
        _pcr_all["cell_id"] = _pcr_all["cell_id"].astype(str)

        _ds_lu = (
            long[
                long["intervention_name"].eq("downsample")
                & long["intervention_id"]
                .astype(str)
                .isin(set(_pcr_all["intervention_id"].astype(str)))
            ][["intervention_id", "param_value"]]
            .drop_duplicates()
            .dropna(subset=["param_value"])
        )
        _pval = 0.95
        if not _ds_lu.empty:
            _ds_lu = _ds_lu.copy()
            _ds_lu["param_value"] = pd.to_numeric(
                _ds_lu["param_value"], errors="coerce"
            )
            _ds_lu = _ds_lu.dropna(subset=["param_value"])
            if not _ds_lu.empty:
                _pval = float(_ds_lu["param_value"].max())

        _obs = None
        for _model in MODELS:
            _ref = (
                MAN_EMB_ROOT
                / _BRAIN
                / _model
                / f"{_model}_reference.h5ad"
            )
            if _ref.is_file():
                _obs = _sc.read_h5ad(_ref, backed="r").obs
                break

        if _obs is None or _pcr_all.empty:
            fig_brain_oligo = mo.md(
                "_Could not load Brain reference cell types or per-cell RNX._"
            )
            gf_cells = pd.DataFrame()
        else:
            _obs = _obs.copy()
            _obs.index = _obs.index.astype(str)
            _ct_col = next(
                (
                    _c
                    for _c in ("cell_type", "celltype")
                    if _c in _obs.columns
                ),
                None,
            )
            if _ct_col is None:
                fig_brain_oligo = mo.md(
                    "_No cell_type column on Brain reference._"
                )
                gf_cells = pd.DataFrame()
            else:
                _ct_map = _obs[_ct_col].astype(str).to_dict()
                _pcr_all["cell_type"] = _pcr_all["cell_id"].map(_ct_map)
                _pcr_all = _pcr_all.dropna(subset=["cell_type"])

                def _lineage(ct: str) -> str | None:
                    _s = str(ct)
                    if _s == "oligodendrocyte":
                        return "Oligodendrocyte"
                    if "neuron" in _s.lower():
                        return "Neuron"
                    return None

                def _draw_violin(band: str, band_lab: str):
                    _pcr = _pcr_all[_pcr_all["band"].astype(str).eq(band)].copy()
                    _models = [
                        m for m in MODELS if m in set(_pcr["model"].astype(str))
                    ]
                    if not _models or _pcr.empty:
                        return None, None, None
                    _plot = _pcr.copy()
                    _plot["lineage"] = _plot["cell_type"].map(_lineage)
                    _plot = _plot.dropna(subset=["lineage"])
                    _n_models = len(_models)
                    _fig, _ax = plt.subplots(
                        figsize=(max(8.5, 1.35 * _n_models), 4.2),
                        facecolor="white",
                    )
                    _x = np.arange(_n_models, dtype=float)
                    _width = 0.36
                    _offsets = {
                        "Oligodendrocyte": -_width / 2,
                        "Neuron": _width / 2,
                    }
                    _ymax = -np.inf
                    _ymin = np.inf
                    for _lin in _ORDER_LIN:
                        _data = []
                        _positions = []
                        for _i, _model in enumerate(_models):
                            _vals = _plot.loc[
                                _plot["model"].eq(_model)
                                & _plot["lineage"].eq(_lin),
                                "rnx_cell",
                            ].to_numpy(float)
                            _data.append(_vals)
                            _positions.append(float(_x[_i] + _offsets[_lin]))
                            if _vals.size:
                                _ymax = max(_ymax, float(np.nanmax(_vals)))
                                _ymin = min(_ymin, float(np.nanmin(_vals)))
                        if not any(len(_v) for _v in _data):
                            continue
                        _parts = _ax.violinplot(
                            _data,
                            positions=_positions,
                            widths=_width * 0.95,
                            showmeans=False,
                            showmedians=True,
                            showextrema=False,
                        )
                        for _pc in _parts["bodies"]:
                            _pc.set_facecolor(_LIN_COLORS[_lin])
                            _pc.set_edgecolor("#333333")
                            _pc.set_alpha(0.75)
                            _pc.set_linewidth(0.6)
                        if "cmedians" in _parts:
                            _parts["cmedians"].set_color("#222222")
                            _parts["cmedians"].set_linewidth(1.0)
                        _ax.scatter(
                            [],
                            [],
                            s=40,
                            color=_LIN_COLORS[_lin],
                            alpha=0.75,
                            label=_lin,
                        )
                    _ax.set_xticks(_x)
                    _ax.set_xticklabels(
                        [MODEL_DISPLAY_NAMES.get(_m, _m) for _m in _models],
                        fontsize=9,
                    )
                    _ax.set_ylabel(
                        rf"per-cell $R_{{NX}}({band_lab[1:-1]})$",
                        fontsize=9,
                    )
                    if np.isfinite(_ymin) and np.isfinite(_ymax):
                        _pad = 0.04 * max(_ymax - _ymin, 0.2)
                        _ax.set_ylim(_ymin - _pad, _ymax + _pad)
                    _ax.axhline(0, color="#888", ls="--", lw=0.7, zorder=1)
                    _ax.spines[["top", "right"]].set_visible(False)
                    _ax.tick_params(labelsize=8)
                    _ax.yaxis.grid(
                        True, linestyle="-", linewidth=0.6, color="#D9D9D9"
                    )
                    _ax.set_axisbelow(True)
                    _ax.legend(
                        frameon=False,
                        fontsize=8,
                        loc="lower right",
                        ncol=1,
                    )
                    _ax.set_title(
                        "Brain dataset - per cell neighbourhood distortion "
                        f"at Downsample f={_pval:g} ({band_lab})",
                        fontsize=10,
                        pad=8,
                    )
                    _fig.tight_layout()

                    _n_oligo = int(
                        (
                            _plot["model"].eq(_models[0])
                            & _plot["lineage"].eq("Oligodendrocyte")
                        ).sum()
                    )
                    _n_neuron = int(
                        (
                            _plot["model"].eq(_models[0])
                            & _plot["lineage"].eq("Neuron")
                        ).sum()
                    )
                    _caption = (
                        f"**Figure** ({band_lab}). Brain dataset — per-cell "
                        "neighbourhood distortion at downsample "
                        f"$f={_pval:g}$. "
                        "Violin plots show the distribution of per-cell "
                        rf"$R_{{NX,i}}({band_lab[1:-1]})$ "
                        "(chance-corrected $k$-NN overlap between the reference "
                        "and mildly downsampled embeddings"
                        + (
                            r"; mesoscale "
                            r"$k_{\mathrm{meso}}=\mathrm{round}(\sqrt{N-2})$"
                            if band == "kmid"
                            else (
                                r"; local $k_{\mathrm{min}}=1$"
                                if band == "kmin"
                                else r"; $k=15$"
                            )
                        )
                        + ") for oligodendrocytes vs neurons, across all models "
                        "(PCA, scGPT, Geneformer, scFoundation, SCimilarity, "
                        "scConcept). Horizontal lines mark medians; dashed line "
                        "at zero is chance-level preservation. "
                        "**Lineage mapping** from the dataset `cell_type` labels: "
                        f"**Oligodendrocyte** = `oligodendrocyte` (n={_n_oligo}; "
                        "exact match only — `oligodendrocyte precursor cell` "
                        "excluded); "
                        f"**Neuron** = `glutamatergic neuron` + "
                        f"`GABAergic neuron` (n={_n_neuron}; any label "
                        "containing “neuron”). "
                        "Other types (astrocyte, microglia, OPC, vascular, etc.) "
                        "are omitted. Dataset: scFM-Eval Brain (D04), 10x, "
                        "N=5,000 cells."
                    )
                    _gf = (
                        _pcr[_pcr["model"].eq("geneformer")][
                            ["cell_id", "cell_type", "rnx_cell"]
                        ]
                        .rename(
                            columns={
                                "rnx_cell": f"rnx_{band}",
                            }
                        )
                        .sort_values(
                            [f"rnx_{band}", "cell_type", "cell_id"],
                            ascending=[True, True, True],
                        )
                        .reset_index(drop=True)
                    )
                    _gf[f"rnx_{band}"] = _gf[f"rnx_{band}"].round(6)
                    return _fig, _caption, _gf

                _blocks = []
                gf_cells = pd.DataFrame()
                for _band, _band_lab in _BANDS:
                    _fig, _caption, _gf = _draw_violin(_band, _band_lab)
                    if _fig is None:
                        _blocks.append(
                            mo.md(f"_No Brain per-cell RNX for `{_band}`._")
                        )
                        continue
                    if _band == "kmid":
                        gf_cells = _gf
                    _blocks.extend(
                        [
                            mo.md(f"### {_band_lab}"),
                            _fig,
                            mo.md(_caption),
                            mo.md(
                                f"**Geneformer per-cell table** — Brain @ "
                                f"downsample $f={_pval:g}$, {_band_lab} "
                                f"({len(_gf)} cells; sorted low → high "
                                r"$R_{NX}$)."
                            ),
                            mo.ui.table(_gf, selection=None, page_size=25),
                        ]
                    )
                fig_brain_oligo = mo.vstack(_blocks)

    fig_brain_oligo
    return


if __name__ == "__main__":
    app.run()
