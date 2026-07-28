import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Models in depth

    Apply the **PCA-calibrated yardstick** from `7.1-pca-in-depth` across **all**
    structure metrics — not Local RNX alone — for foundation models + PCA.

    **Principle:** every summary heatmap is paired with the underlying scatter /
    correlation grid (metric × manipulation, or model × manipulation).

    **Metrics:** Local RNX & Global RNX (primary; nulls ≈ 0), DistCorr & Leiden ARI
    (secondary; DistCorr null floors soft). Scores: `(obs − null μ) / (1 − null μ)`.

    0. Spaghetti (all metrics) + bare multi-model SVG
    0a. Per-model spaghetti — raw obs + per-dataset null μ (non-PCA)
    0b. Within-dataset ranks (bare SVG)
    0c. Performance by technology
    1. Null floors (per-model dataset violins + compact summaries)
    2. Gene dropout leaderboard — mild vs harsh + scConcept sweep;
       gene dropout vs downsampling and vs Poisson resampling (avg + harsh,
       paired boxes + paired differences)
    3. Assay modality (dense grids)
    4. Descriptor associations (geo, depth, n cell types)
    5. Metric gaps — (Global − Local) and (DistCorr − Local)
    6. Geneformer hypothesis — within-type collapse vs between-type separation
    7. UMAP vignettes — per-dataset grids (models × extremes)

    **RNX curves:** see `7.3-RNX-indepth` (full $R_{NX}(u)$ + k-band endpoints).

    Data: `6.3-analysis` + `7.1` geo/profile caches; curated `data/test-datasets.csv`.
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
            # Jupyter / ipynb: walk up from cwd until data/test-datasets.csv exists
            _cwd = Path.cwd().resolve()
            for _candidate in (_cwd, *_cwd.parents):
                if (_candidate / "data" / "test-datasets.csv").is_file():
                    return _candidate
            return _cwd

    REPO_ROOT = _repo_root()
    CURATED_DATASETS_PATH = REPO_ROOT / "data" / "test-datasets.csv"
    DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
    VAULT_ROOT = Path("/vault/amoneim/scfm-controlled-manipulations")
    ANALYSIS_ROOT = VAULT_ROOT / "6.2-analysis"
    # Matched ref + man cell sets (source of cell-type labels for the UMAP grid)
    MAN_EMB_ROOT = VAULT_ROOT / "5.2-manipulation-embeddings"
    # Precomputed reference-fit UMAP coordinates (ref + all manips, procrustes-aligned)
    UMAP_COORDS_ROOT = VAULT_ROOT / "6-analysis"
    GEO_RATIO_CACHE_PATH = REPO_ROOT / "notebooks" / "dataset_geo_eucl_ratio.csv"
    DATASET_PROFILE_CACHE_PATH = REPO_ROOT / "notebooks" / "dataset_pca_profile.csv"
    # §7 UMAP grid reads saved coords; flip off to skip the panel entirely.
    RUN_COLLAPSE_UMAPS = True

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
    _MODEL_MARKER_SHAPES = ("o", "s", "D", "^", "v", "P")
    MODEL_FIGURE_STYLES = {
        _m: {
            "color": MODEL_PALETTE[_m],
            "marker": _MODEL_MARKER_SHAPES[_i % len(_MODEL_MARKER_SHAPES)],
        }
        for _i, _m in enumerate(MODELS)
    }
    FIGURE_MODELS_DIR = REPO_ROOT / "figures" / "models-in-depth"
    FIGURE_MODELS_WIDTH_MM = 120  # 12 cm
    FIGURE_MODELS_TICK_FONT_SIZE = 6  # Arial 6–7 pt for bare exports at 12 cm
    RANK_FIGURE_WIDTH_MM = 50  # 5 cm
    RANK_FIGURE_HEIGHT_MM = 40  # 4 cm
    RANK_FIGURE_TICK_FONT_SIZE = 5
    RANK_FIGURE_LEGEND_FONT_SIZE = 4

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
    CANONICAL_ORDER = tuple(CANONICAL_METRICS.values())
    # Metric markers distinct from model icons (o/s/D/^/v/P) used in spaghetti.
    _METRIC_MARKER_SHAPES = ("*", "X", "h", "8")
    METRIC_PALETTE = {
        _metric: _tableau[_i % len(_tableau)]
        for _i, _metric in enumerate(CANONICAL_ORDER)
    }
    METRIC_FIGURE_STYLES = {
        _metric: {
            "color": METRIC_PALETTE[_metric],
            "marker": _METRIC_MARKER_SHAPES[_i % len(_METRIC_MARKER_SHAPES)],
        }
        for _i, _metric in enumerate(CANONICAL_ORDER)
    }
    PRIMARY_METRICS = ("Local RNX", "Global RNX")
    SYNTHESIS_METRIC = "Local RNX"
    # Embedding shift / collapse diagnostics (man vs reference)
    SHIFT_METRICS = (
        "paired_cell_l2_norm",
        "within_ref_pairwise_l2",
        "within_man_pairwise_l2",
        "shift_pairwise_cosine",
        "mean_row_l2_norm_man",
        "mean_row_l2_norm_ref",
        "col_variance_man",
        "col_variance_ref",
    )
    # "Other" is intentionally excluded: tech-faceted figures filter on TECH_ORDER.
    TECH_ORDER = ("Plate", "Droplet", "Spatial")
    FOCUS_MODELS = ("pca", "scfoundation", "geneformer", "scconcept")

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
            "figure.max_open_warning": 80,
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

    def tech_group(technology, dataset_label, dataset):
        """Visium + ST are pooled as Spatial; unmatched assays fall to Other."""
        _lab = str(dataset_label)
        _ds = str(dataset)
        if _ds.startswith("1515") or "spatialLIBD" in _lab:
            return "Spatial"
        if "HER2ST" in _lab:
            return "Spatial"
        _t = str(technology).lower()
        if any(_x in _t for _x in ("smart-seq", "smartseq", "fluidigm", "mrna")):
            return "Plate"
        if any(_x in _t for _x in ("10x", "indrops", "bd ", "droplet", "chromium")):
            return "Droplet"
        if "visium" in _t:
            return "Spatial"
        return "Other"

    def fmt(v, digits=2):
        if v is None or (isinstance(v, float) and v != v):
            return "?"
        return f"{float(v):.{digits}f}"

    return (
        ANALYSIS_ROOT,
        CANONICAL_METRICS,
        CANONICAL_ORDER,
        CURATED_DATASETS_PATH,
        DATASET_PROFILE_CACHE_PATH,
        DEFAULT_CONFIG_PATH,
        FIGURE_MODELS_DIR,
        FIGURE_MODELS_TICK_FONT_SIZE,
        FIGURE_MODELS_WIDTH_MM,
        FOCUS_MODELS,
        GEO_RATIO_CACHE_PATH,
        MANIPULATION_DISPLAY_NAMES,
        MANIPULATION_ORDER,
        MAN_EMB_ROOT,
        METRIC_FIGURE_STYLES,
        METRIC_PALETTE,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_FIGURE_STYLES,
        MODEL_PALETTE,
        PARAM_AXIS_LABELS,
        PARAM_KEYS,
        RANK_FIGURE_HEIGHT_MM,
        RANK_FIGURE_LEGEND_FONT_SIZE,
        RANK_FIGURE_TICK_FONT_SIZE,
        RANK_FIGURE_WIDTH_MM,
        RUN_COLLAPSE_UMAPS,
        SHIFT_METRICS,
        TECH_ORDER,
        UMAP_COORDS_ROOT,
        apply_metric_ylim,
        apply_y_grid,
        assign_dataset_labels,
        evaluation_structure_nulls_parquet_path,
        expand_intervention_specs,
        fmt,
        make_intervention_id,
        mo,
        np,
        pd,
        plt,
        short_label,
        stats,
        tech_group,
        yaml,
    )


@app.cell
def _(
    ANALYSIS_ROOT,
    CANONICAL_METRICS,
    CURATED_DATASETS_PATH,
    DATASET_PROFILE_CACHE_PATH,
    DEFAULT_CONFIG_PATH,
    GEO_RATIO_CACHE_PATH,
    MODELS,
    MODEL_DISPLAY_NAMES,
    PARAM_KEYS,
    SHIFT_METRICS,
    assign_dataset_labels,
    evaluation_structure_nulls_parquet_path,
    expand_intervention_specs,
    make_intervention_id,
    np,
    pd,
    tech_group,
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

    def _null_arr(values):
        _arr = np.asarray(values, dtype=float).ravel()
        return _arr[np.isfinite(_arr)]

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

    _metrics_all = pd.concat(_metric_frames, ignore_index=True)
    _nulls_raw = pd.concat(_null_frames, ignore_index=True)

    # --- Structure metrics (RNX / DistCorr / Leiden) ---
    _metrics_raw = _metrics_all[
        _metrics_all["metric_name"].astype(str).isin(CANONICAL_METRICS)
        & _metrics_all["space"].astype(str).eq("embedding")
        & ~_metrics_all["intervention_name"].astype(str).eq("reference")
    ].copy()
    _metrics_raw["canonical"] = _metrics_raw["metric_name"].map(CANONICAL_METRICS)
    _metrics_raw["value_mean"] = pd.to_numeric(
        _metrics_raw["value_mean"], errors="coerce"
    )

    # --- Man vs ref shift / collapse diagnostics ---
    _shift_raw = _metrics_all[
        _metrics_all["metric_name"].astype(str).isin(SHIFT_METRICS)
        & _metrics_all["space"].astype(str).eq("embedding")
        & ~_metrics_all["intervention_name"].astype(str).eq("reference")
    ].copy()
    _shift_raw["value_mean"] = pd.to_numeric(
        _shift_raw["value_mean"], errors="coerce"
    )
    shift = (
        _shift_raw.groupby(
            [
                "dataset",
                "model",
                "intervention_id",
                "intervention_name",
                "metric_name",
            ],
            observed=True,
            as_index=False,
        )
        .agg(value=("value_mean", "mean"), n_cells=("n_cells", "first"))
        .pivot_table(
            index=[
                "dataset",
                "model",
                "intervention_id",
                "intervention_name",
                "n_cells",
            ],
            columns="metric_name",
            values="value",
            aggfunc="first",
        )
        .reset_index()
    )
    shift = shift.merge(
        _param_lu, on=["intervention_id", "intervention_name"], how="left"
    ).merge(_meta, on="dataset", how="inner")
    shift["param_value"] = pd.to_numeric(shift["param_value"], errors="coerce")
    shift["model_display"] = shift["model"].map(
        lambda _m: MODEL_DISPLAY_NAMES.get(_m, _m)
    )
    shift["tech_group"] = [
        tech_group(_t, _lab, _ds)
        for _t, _lab, _ds in zip(
            shift["Technology"], shift["dataset_label"], shift["dataset"]
        )
    ]
    for _num_col in SHIFT_METRICS:
        if _num_col in shift.columns:
            shift[_num_col] = pd.to_numeric(shift[_num_col], errors="coerce")
    shift["spread_ratio"] = (
        shift["within_man_pairwise_l2"] / shift["within_ref_pairwise_l2"]
    )
    shift["var_ratio"] = shift["col_variance_man"] / shift["col_variance_ref"]
    shift["norm_ratio"] = (
        shift["mean_row_l2_norm_man"] / shift["mean_row_l2_norm_ref"]
    )
    shift["rel_disp"] = (
        shift["paired_cell_l2_norm"] / shift["within_ref_pairwise_l2"]
    )
    del _metrics_all, _shift_raw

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
    _nulls_raw["null_arr"] = _nulls_raw["null_values"].map(_null_arr)
    # Pooled permutation draws for violin grids (dataset × model × metric × manip)
    null_dist = (
        _nulls_raw.loc[_nulls_raw["null_arr"].map(lambda _a: getattr(_a, "size", 0) > 0)]
        .groupby(
            ["dataset", "model", "canonical", "intervention_name"],
            observed=True,
            as_index=False,
        )
        .agg(null_arr=("null_arr", lambda _s: np.concatenate(list(_s))))
        .merge(_meta[["dataset", "dataset_label"]], on="dataset", how="left")
    )
    null_dist["model_display"] = null_dist["model"].map(
        lambda _m: MODEL_DISPLAY_NAMES.get(_m, _m)
    )
    # Drop bulky arrays before aggregating means onto `long`
    _nulls_agg = (
        _nulls_raw.drop(columns=["null_values", "null_arr"])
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
    del _nulls_raw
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
    long["tech_group"] = [
        tech_group(_t, _lab, _ds)
        for _t, _lab, _ds in zip(
            long["Technology"], long["dataset_label"], long["dataset"]
        )
    ]

    _geo = pd.read_csv(GEO_RATIO_CACHE_PATH).drop_duplicates("dataset")
    _prof = pd.read_csv(DATASET_PROFILE_CACHE_PATH).drop_duplicates("dataset")
    long = long.merge(
        _geo[["dataset", "geo_eucl_ratio"]], on="dataset", how="left"
    ).merge(
        _prof[
            [
                "dataset",
                "mean_total_counts",
                "mean_genes_detected",
                "n_genes",
            ]
        ],
        on="dataset",
        how="left",
    )
    shift = shift.merge(
        _geo[["dataset", "geo_eucl_ratio"]], on="dataset", how="left"
    ).merge(
        _prof[
            [
                "dataset",
                "mean_total_counts",
                "mean_genes_detected",
                "n_genes",
            ]
        ],
        on="dataset",
        how="left",
    )

    avg = (
        long.groupby(
            ["dataset", "model", "canonical", "intervention_name"],
            observed=True,
            as_index=False,
        )
        .agg(
            score=("null_corr", "mean"),
            raw=("obs", "mean"),
            null_mu=("null_mean", "mean"),
            n_cells=("n_cells", "first"),
        )
        .merge(
            long[
                [
                    "dataset",
                    "dataset_label",
                    "tech_group",
                    "n_cell_types",
                    "geo_eucl_ratio",
                    "mean_total_counts",
                    "mean_genes_detected",
                    "model_display",
                    "model",
                ]
            ].drop_duplicates(["dataset", "model"]),
            on=["dataset", "model"],
            how="left",
        )
    )
    # Sweep-mean shift summary (aligned with avg grain)
    shift_avg = (
        shift.groupby(
            ["dataset", "model", "intervention_name"],
            observed=True,
            as_index=False,
        )
        .agg(
            paired_cell_l2_norm=("paired_cell_l2_norm", "mean"),
            within_ref_pairwise_l2=("within_ref_pairwise_l2", "mean"),
            within_man_pairwise_l2=("within_man_pairwise_l2", "mean"),
            shift_pairwise_cosine=("shift_pairwise_cosine", "mean"),
            spread_ratio=("spread_ratio", "mean"),
            var_ratio=("var_ratio", "mean"),
            norm_ratio=("norm_ratio", "mean"),
            rel_disp=("rel_disp", "mean"),
            n_cells=("n_cells", "first"),
        )
        .merge(
            shift[
                [
                    "dataset",
                    "dataset_label",
                    "tech_group",
                    "n_cell_types",
                    "geo_eucl_ratio",
                    "model_display",
                    "model",
                ]
            ].drop_duplicates(["dataset", "model"]),
            on=["dataset", "model"],
            how="left",
        )
    )
    n_curated = len(_curated_names)
    return avg, long, shift_avg


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    TECH_ORDER,
    apply_metric_ylim,
    apply_y_grid,
    np,
    pd,
    plt,
    stats,
):
    def metric_manip_scatter_grid(
        frame,
        x_col,
        x_label,
        title,
        y_col="score",
        log_x=False,
        metrics=None,
        identity_line=False,
        y_label=None,
        color_by_model=False,
    ):
        """Scatter grid: rows = metrics, cols = manipulations.

        By default expects one model already filtered (single color). Set
        ``color_by_model=True`` to overlay all models with the shared palette.
        ``identity_line`` draws y=x and locks both axes to the metric score range.
        """
        _metrics = [
            _m
            for _m in (metrics or CANONICAL_ORDER)
            if _m in set(frame["canonical"].astype(str))
        ]
        _manips = [
            _m
            for _m in MANIPULATION_ORDER
            if _m in set(frame["intervention_name"].astype(str))
        ]
        _fig, _axes = plt.subplots(
            len(_metrics),
            len(_manips),
            figsize=(2.55 * len(_manips), 2.25 * max(len(_metrics), 1)),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        _y_axis_label = y_label or "(null-corr)"
        _legend_handles = {}
        for _i, _canonical in enumerate(_metrics):
            for _j, _manip in enumerate(_manips):
                _ax = _axes[_i, _j]
                _panel = frame[
                    frame["canonical"].astype(str).eq(_canonical)
                    & frame["intervention_name"].astype(str).eq(_manip)
                ].dropna(subset=[x_col, y_col])
                if _panel.empty:
                    _ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=7)
                    _ax.set_axis_off()
                    continue
                if color_by_model and "model" in _panel.columns:
                    _group_cols = ["dataset", "model", x_col]
                    _panel = _panel.groupby(
                        _group_cols, observed=True, as_index=False
                    )[y_col].mean()
                    for _model in MODELS:
                        _sub = _panel[_panel["model"].eq(_model)]
                        if _sub.empty:
                            continue
                        _h = _ax.scatter(
                            _sub[x_col],
                            _sub[y_col],
                            c=MODEL_PALETTE[_model],
                            s=14,
                            alpha=0.65,
                            edgecolors="white",
                            linewidths=0.25,
                            zorder=2,
                            label=MODEL_DISPLAY_NAMES[_model],
                        )
                        _legend_handles.setdefault(_model, _h)
                else:
                    _panel = _panel.groupby(
                        ["dataset", x_col], observed=True, as_index=False
                    )[y_col].mean()
                    _ax.scatter(
                        _panel[x_col],
                        _panel[y_col],
                        c="#4E79A7",
                        s=16,
                        alpha=0.7,
                        edgecolors="white",
                        linewidths=0.3,
                        zorder=2,
                    )
                if len(_panel) >= 4 and not color_by_model:
                    _x = _panel[x_col].to_numpy(float)
                    _y = _panel[y_col].to_numpy(float)
                    if np.unique(_x).size >= 2 and np.unique(_y).size >= 2:
                        _slope, _intercept, _r, _p, _ = stats.linregress(_x, _y)
                        _rho, _p_rho = stats.spearmanr(_x, _y)
                        _xs = np.linspace(float(_x.min()), float(_x.max()), 40)
                        _ax.plot(
                            _xs,
                            _intercept + _slope * _xs,
                            color="#333",
                            linewidth=0.9,
                            zorder=3,
                        )
                        _ax.text(
                            0.96,
                            0.04,
                            f"r={_r:.2f}\nρ={float(_rho):.2f}",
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
                elif len(_panel) >= 4 and color_by_model:
                    _x = _panel[x_col].to_numpy(float)
                    _y = _panel[y_col].to_numpy(float)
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
                if identity_line:
                    _ax.plot(
                        [-0.05, 1.05],
                        [-0.05, 1.05],
                        color="#888",
                        linestyle="--",
                        linewidth=0.8,
                        zorder=1,
                    )
                    apply_metric_ylim(_ax)
                    _ax.set_xlim(-0.05, 1.05)
                else:
                    if log_x:
                        _ax.set_xscale("log")
                    apply_metric_ylim(_ax)
                apply_y_grid(_ax)
                _ax.spines[["top", "right"]].set_visible(False)
                _ax.tick_params(labelsize=6)
                if _i == 0:
                    _ax.set_title(
                        MANIPULATION_DISPLAY_NAMES.get(_manip, _manip), fontsize=7.5
                    )
                if _i == len(_metrics) - 1:
                    _ax.set_xlabel(x_label, fontsize=6.5)
                if _j == 0:
                    _ax.set_ylabel(f"{_canonical}\n{_y_axis_label}", fontsize=7)
        if _legend_handles:
            _fig.legend(
                [_legend_handles[_m] for _m in MODELS if _m in _legend_handles],
                [
                    MODEL_DISPLAY_NAMES[_m]
                    for _m in MODELS
                    if _m in _legend_handles
                ],
                loc="upper center",
                ncol=min(6, len(_legend_handles)),
                frameon=False,
                fontsize=6,
                bbox_to_anchor=(0.5, 1.06),
            )
        _fig.suptitle(title, fontsize=9, y=1.08 if _legend_handles else 1.02)
        _fig.tight_layout()
        return _fig

    def corr_heatmap(
        matrix,
        title,
        vmin=-1,
        vmax=1,
        cmap="RdBu_r",
        xtick_rot=30,
        pvalues=None,
        alpha=0.05,
        norm=None,
    ):
        _fig, _ax = plt.subplots(
            figsize=(
                max(4.6, 1.2 * matrix.shape[1] + 1.4),
                max(2.8, 0.5 * matrix.shape[0] + 1.1),
            )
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
        _p = None
        if pvalues is not None:
            _p = pvalues.reindex(index=matrix.index, columns=matrix.columns)
        _square_same = list(matrix.index) == list(matrix.columns)
        _v0 = float(norm.vmin) if norm is not None else float(vmin)
        _v1 = float(norm.vmax) if norm is not None else float(vmax)
        _diverging = _v0 < 0.0 < _v1
        for _i in range(matrix.shape[0]):
            for _j in range(matrix.shape[1]):
                _v = matrix.iloc[_i, _j]
                if _v != _v:
                    _ax.text(_j, _i, "—", ha="center", va="center", fontsize=6.5, color="#666")
                    continue
                _star = ""
                if _p is not None and not (_square_same and _i == _j):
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

    def corr_model_manip(frame, metric, x_col, method="spearman"):
        """Models × manips correlation of score vs descriptor (Spearman or Pearson)."""
        _rho = pd.DataFrame(
            index=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
            columns=[MANIPULATION_DISPLAY_NAMES[_m] for _m in MANIPULATION_ORDER],
            dtype=float,
        )
        _pval = _rho.copy()
        _corr_fn = stats.pearsonr if method == "pearson" else stats.spearmanr
        for _model in MODELS:
            for _manip in MANIPULATION_ORDER:
                _s = frame[
                    frame["model"].eq(_model)
                    & frame["canonical"].eq(metric)
                    & frame["intervention_name"].eq(_manip)
                ][["score", x_col]].dropna()
                if len(_s) < 6:
                    continue
                _r, _pv = _corr_fn(_s["score"], _s[x_col])
                _rho.loc[
                    MODEL_DISPLAY_NAMES[_model],
                    MANIPULATION_DISPLAY_NAMES[_manip],
                ] = float(_r)
                _pval.loc[
                    MODEL_DISPLAY_NAMES[_model],
                    MANIPULATION_DISPLAY_NAMES[_manip],
                ] = float(_pv)
        return _rho, _pval

    def spearman_model_manip(frame, metric, x_col):
        return corr_model_manip(frame, metric, x_col, method="spearman")

    def assay_dense_grid(frame, manip, title, score_col="score"):
        """One figure: rows=metrics, cols=techs; strips of models inside each panel."""
        _techs = [
            _t for _t in TECH_ORDER if _t in set(frame["tech_group"].astype(str))
        ]
        _panel0 = frame[frame["intervention_name"].eq(manip)]
        _fig, _axes = plt.subplots(
            len(CANONICAL_ORDER),
            len(_techs),
            figsize=(2.15 * max(len(_techs), 1), 2.05 * len(CANONICAL_ORDER)),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        _rng = np.random.default_rng(2)
        for _i, _metric in enumerate(CANONICAL_ORDER):
            for _j, _tech in enumerate(_techs):
                _ax = _axes[_i, _j]
                _sub = _panel0[
                    _panel0["canonical"].eq(_metric)
                    & _panel0["tech_group"].eq(_tech)
                ]
                for _k, _model in enumerate(MODELS):
                    _ys = (
                        _sub[_sub["model"].eq(_model)][score_col]
                        .dropna()
                        .to_numpy()
                    )
                    if _ys.size == 0:
                        continue
                    _xs = _k + _rng.uniform(-0.18, 0.18, size=_ys.size)
                    _ax.scatter(
                        _xs,
                        _ys,
                        s=10,
                        alpha=0.6,
                        c=MODEL_PALETTE[_model],
                        edgecolors="white",
                        linewidths=0.15,
                        zorder=2,
                    )
                    _ax.hlines(
                        float(np.mean(_ys)),
                        _k - 0.28,
                        _k + 0.28,
                        colors="#222",
                        linewidths=1.0,
                        zorder=3,
                    )
                apply_metric_ylim(_ax)
                apply_y_grid(_ax)
                _ax.spines[["top", "right"]].set_visible(False)
                _ax.tick_params(labelsize=5)
                if _i == 0:
                    _ax.set_title(_tech, fontsize=8)
                if _j == 0:
                    _ax.set_ylabel(_metric, fontsize=7)
                if _i == len(CANONICAL_ORDER) - 1:
                    _ax.set_xticks(range(len(MODELS)))
                    _ax.set_xticklabels(
                        [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                        rotation=55,
                        ha="right",
                        fontsize=5,
                    )
                else:
                    _ax.set_xticks(range(len(MODELS)))
                    _ax.set_xticklabels([])
        _fig.suptitle(title, fontsize=9, y=1.01)
        _fig.tight_layout()
        return _fig

    return (
        corr_heatmap,
        corr_model_manip,
        metric_manip_scatter_grid,
        spearman_model_manip,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0. Spaghetti — all metrics

    Cohort mean ± SD of null-corrected scores vs manipulation strength.
    One panel row per metric; models overlaid.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    PARAM_AXIS_LABELS,
    apply_metric_ylim,
    apply_y_grid,
    long,
    mo,
    pd,
    plt,
):
    fig_sp, _axes_sp = plt.subplots(
        len(CANONICAL_ORDER),
        len(MANIPULATION_ORDER),
        figsize=(2.7 * len(MANIPULATION_ORDER), 2.3 * len(CANONICAL_ORDER)),
        sharex="col",
        sharey="row",
        squeeze=False,
    )
    _cross_model_rows = []
    _per_model_rows = []
    for _i, _metric in enumerate(CANONICAL_ORDER):
        _mlong = long[long["canonical"].astype(str).eq(_metric)]
        for _j, _manip in enumerate(MANIPULATION_ORDER):
            _ax = _axes_sp[_i, _j]
            _sub = _mlong[_mlong["intervention_name"].eq(_manip)].dropna(
                subset=["param_value", "null_corr"]
            )
            _ascending = _manip != "downsample"
            _per_model = []
            for _model in MODELS:
                _ms = _sub[_sub["model"].eq(_model)]
                if _ms.empty:
                    continue
                _g = (
                    _ms.groupby("param_value", as_index=False)["null_corr"]
                    .agg(mean="mean", std="std")
                    .sort_values("param_value", ascending=_ascending)
                )
                _x = _g["param_value"].to_numpy(float)
                _y = _g["mean"].to_numpy(float)
                _sd = _g["std"].fillna(0).to_numpy(float)
                _style = MODEL_FIGURE_STYLES[_model]
                _ax.plot(
                    _x,
                    _y,
                    color=_style["color"],
                    marker=_style["marker"],
                    markersize=3.5,
                    markerfacecolor=_style["color"],
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    linewidth=1.2,
                    label=MODEL_DISPLAY_NAMES[_model] if (_i == 0 and _j == 0) else None,
                    zorder=3,
                )
                _ax.fill_between(
                    _x,
                    _y - _sd,
                    _y + _sd,
                    color=_style["color"],
                    alpha=0.10,
                    linewidth=0,
                    zorder=2,
                )
                _per_model.append(
                    _g[["param_value", "mean"]].assign(model=_model)
                )
                for _row in _g.itertuples(index=False):
                    _per_model_rows.append(
                        {
                            "metric": _metric,
                            "manipulation": MANIPULATION_DISPLAY_NAMES[_manip],
                            "param": PARAM_AXIS_LABELS[_manip],
                            "param_value": float(_row.param_value),
                            "model": MODEL_DISPLAY_NAMES[_model],
                            "mean": float(_row.mean),
                            "sd_across_datasets": (
                                float(_row.std)
                                if pd.notna(_row.std)
                                else float("nan")
                            ),
                        }
                    )
            if _per_model:
                _pm = pd.concat(_per_model, ignore_index=True)
                _across = (
                    _pm.groupby("param_value", as_index=False)
                    .agg(
                        mean_across_models=("mean", "mean"),
                        sd_across_models=("mean", "std"),
                        n_models=("mean", "count"),
                    )
                    .sort_values("param_value", ascending=_ascending)
                )
                for _row in _across.itertuples(index=False):
                    _cross_model_rows.append(
                        {
                            "metric": _metric,
                            "manipulation": MANIPULATION_DISPLAY_NAMES[_manip],
                            "param": PARAM_AXIS_LABELS[_manip],
                            "param_value": float(_row.param_value),
                            "mean_across_models": float(_row.mean_across_models),
                            "sd_across_models": (
                                float(_row.sd_across_models)
                                if pd.notna(_row.sd_across_models)
                                else float("nan")
                            ),
                            "n_models": int(_row.n_models),
                        }
                    )
            if _i == 0:
                _ax.set_title(MANIPULATION_DISPLAY_NAMES[_manip], fontsize=8)
            if _i == len(CANONICAL_ORDER) - 1:
                _ax.set_xlabel(PARAM_AXIS_LABELS[_manip], fontsize=7)
            if _j == 0:
                _ax.set_ylabel(f"{_metric}\n(null-corr)", fontsize=7)
            if _manip == "downsample":
                _ax.invert_xaxis()
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
    _handles, _labels = _axes_sp[0, 0].get_legend_handles_labels()
    fig_sp.legend(
        _handles,
        _labels,
        loc="upper center",
        ncol=len(MODELS),
        frameon=False,
        fontsize=6.5,
        bbox_to_anchor=(0.5, 1.03),
    )
    fig_sp.suptitle(
        "Cohort mean ± SD — all metrics, null-corrected", fontsize=9, y=1.06
    )
    fig_sp.tight_layout()

    spaghetti_cross_model = pd.DataFrame(_cross_model_rows)
    if not spaghetti_cross_model.empty:
        spaghetti_cross_model["mean_across_models"] = spaghetti_cross_model[
            "mean_across_models"
        ].round(4)
        spaghetti_cross_model["sd_across_models"] = spaghetti_cross_model[
            "sd_across_models"
        ].round(4)

    spaghetti_per_model = pd.DataFrame(_per_model_rows)
    if not spaghetti_per_model.empty:
        spaghetti_per_model["mean"] = spaghetti_per_model["mean"].round(4)
        spaghetti_per_model["sd_across_datasets"] = spaghetti_per_model[
            "sd_across_datasets"
        ].round(4)

    _model_col_order = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
    _panel_blocks = [
        fig_sp,
        mo.md(
            r"""
            ### Cross-model means at each param

            For each panel: first average null-corr across datasets within each model
            (same as the plotted lines), then average those model means. One row per
            metric × manipulation × param.
            """
        ),
    ]
    for _metric in CANONICAL_ORDER:
        for _manip in MANIPULATION_ORDER:
            _manip_lab = MANIPULATION_DISPLAY_NAMES[_manip]
            _panel = spaghetti_cross_model[
                spaghetti_cross_model["metric"].eq(_metric)
                & spaghetti_cross_model["manipulation"].eq(_manip_lab)
            ][
                [
                    "param",
                    "param_value",
                    "mean_across_models",
                    "sd_across_models",
                    "n_models",
                ]
            ]
            _panel_blocks.append(mo.md(f"**{_metric} × {_manip_lab}**"))
            _panel_blocks.append(_panel if not _panel.empty else mo.md("_No data._"))

    _panel_blocks.append(
        mo.md(
            r"""
            ### Per-model means at each param

            Same within-model cohort means as the plotted lines (mean ± SD across
            datasets). Wide table: rows = param, columns = models.
            """
        )
    )
    for _metric in CANONICAL_ORDER:
        for _manip in MANIPULATION_ORDER:
            _manip_lab = MANIPULATION_DISPLAY_NAMES[_manip]
            _sub_pm = spaghetti_per_model[
                spaghetti_per_model["metric"].eq(_metric)
                & spaghetti_per_model["manipulation"].eq(_manip_lab)
            ]
            _panel_blocks.append(mo.md(f"**{_metric} × {_manip_lab}**"))
            if _sub_pm.empty:
                _panel_blocks.append(mo.md("_No data._"))
                continue
            _wide = (
                _sub_pm.pivot_table(
                    index="param_value",
                    columns="model",
                    values="mean",
                    aggfunc="first",
                )
                .reindex(columns=[_c for _c in _model_col_order if _c in set(_sub_pm["model"])])
                .sort_index(
                    ascending=(_manip != "downsample")
                )
                .reset_index()
                .rename(columns={"param_value": PARAM_AXIS_LABELS[_manip]})
            )
            _panel_blocks.append(_wide)

    mo.vstack(_panel_blocks)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Spaghetti — bare (all models)
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_MODELS_DIR,
    FIGURE_MODELS_TICK_FONT_SIZE,
    FIGURE_MODELS_WIDTH_MM,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    apply_metric_ylim,
    apply_y_grid,
    long,
    plt,
):
    import xml.etree.ElementTree as _ET
    from matplotlib.lines import Line2D as _BareLine2D

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        tree = _ET.parse(svg_path)
        root = tree.getroot()
        view_box = root.get("viewBox")
        if not view_box:
            return
        _x, _y, view_width, view_height = (float(value) for value in view_box.split())
        height_mm = width_mm * view_height / view_width
        root.set("width", f"{width_mm}mm")
        root.set("height", f"{height_mm}mm")
        tree.write(svg_path)

    def _export_bare_svg(figure, stem):
        FIGURE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        svg_path = stem.with_suffix(".svg")
        figure.savefig(
            svg_path,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=figure.get_facecolor(),
        )
        _set_svg_width_mm(svg_path, FIGURE_MODELS_WIDTH_MM)
        return svg_path

    _n_rows = len(CANONICAL_ORDER)
    _n_cols = len(MANIPULATION_ORDER)
    _tick_fs = FIGURE_MODELS_TICK_FONT_SIZE
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )
    _width_in = FIGURE_MODELS_WIDTH_MM / 25.4
    _panel_w = _width_in / _n_cols
    _panel_h = _panel_w * (2.0 / 2.4)
    # Extra height for bottom legend (~0.35 in at 12 cm)
    _legend_h = 0.35
    _figsize = (_width_in, _panel_h * _n_rows + _legend_h)
    _mean_ms = 2.8

    fig_sp_bare, _axes_bare = plt.subplots(
        _n_rows,
        _n_cols,
        figsize=_figsize,
        sharex=False,
        sharey="row",
        squeeze=False,
        facecolor="white",
    )
    for _i, _metric in enumerate(CANONICAL_ORDER):
        _mlong = long[long["canonical"].astype(str).eq(_metric)]
        for _j, _manip in enumerate(MANIPULATION_ORDER):
            _ax = _axes_bare[_i][_j]
            _sub = _mlong[_mlong["intervention_name"].eq(_manip)].dropna(
                subset=["param_value", "null_corr"]
            )
            _ascending = _manip != "downsample"
            for _model in MODELS:
                _ms = _sub[_sub["model"].eq(_model)]
                if _ms.empty:
                    continue
                _g = (
                    _ms.groupby("param_value", as_index=False)["null_corr"]
                    .agg(mean="mean", std="std")
                    .sort_values("param_value", ascending=_ascending)
                )
                _x = _g["param_value"].to_numpy(float)
                _y = _g["mean"].to_numpy(float)
                _sd = _g["std"].fillna(0).to_numpy(float)
                _style = MODEL_FIGURE_STYLES[_model]
                _ax.plot(
                    _x,
                    _y,
                    color=_style["color"],
                    marker=_style["marker"],
                    markersize=_mean_ms,
                    markerfacecolor=_style["color"],
                    markeredgecolor="white",
                    markeredgewidth=0.35,
                    linewidth=1.0,
                    zorder=3,
                )
                _ax.fill_between(
                    _x,
                    _y - _sd,
                    _y + _sd,
                    color=_style["color"],
                    alpha=0.08,
                    linewidth=0,
                    zorder=2,
                )

            if _manip == "downsample":
                _left, _right = _ax.get_xlim()
                if _left < _right:
                    _ax.set_xlim(_right, _left)

            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_title("")
            _ax.set_xlabel("")
            _ax.set_ylabel("")

            _is_bottom = _i == _n_rows - 1
            _is_left = _j == 0
            _ax.tick_params(
                axis="x",
                which="major",
                length=3,
                pad=2,
                labelsize=_tick_fs,
                labelbottom=_is_bottom,
                bottom=True,
            )
            if _is_left:
                _ax.tick_params(
                    axis="y",
                    which="major",
                    length=3,
                    pad=2,
                    labelsize=_tick_fs,
                    labelleft=True,
                    left=True,
                )
            else:
                _ax.tick_params(
                    axis="y",
                    which="both",
                    left=False,
                    labelleft=False,
                )

    _legend_handles = [
        _BareLine2D(
            [0],
            [0],
            color=MODEL_FIGURE_STYLES[_model]["color"],
            marker=MODEL_FIGURE_STYLES[_model]["marker"],
            markersize=_mean_ms,
            markerfacecolor=MODEL_FIGURE_STYLES[_model]["color"],
            markeredgecolor="white",
            markeredgewidth=0.35,
            linewidth=1.0,
            label=MODEL_DISPLAY_NAMES[_model],
        )
        for _model in MODELS
    ]
    fig_sp_bare.subplots_adjust(
        left=0.07,
        right=0.995,
        bottom=0.14,
        top=0.995,
        hspace=0.08,
        wspace=0.08,
    )
    fig_sp_bare.legend(
        handles=_legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=len(MODELS),
        frameon=False,
        fontsize=_tick_fs,
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.9,
        borderaxespad=0.2,
        prop={"family": "sans-serif", "size": _tick_fs},
    )
    spaghetti_bare_svg = _export_bare_svg(
        fig_sp_bare,
        FIGURE_MODELS_DIR / "spaghetti_models_nullcorr_bare",
    )
    _ = spaghetti_bare_svg  # exported under figures/models-in-depth/
    fig_sp_bare
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Per-model spaghetti — raw obs + per-dataset null μ

    Same layout as PCA in `7.1`: for each non-PCA model, a metrics × manipulations
    grid with

    - light-gray lines = per-dataset null μ
    - coloured lines = per-dataset observed score (`obs`)
    - bold line + band = cohort mean ± SD

    PCA is covered in `7.1-pca-in-depth`; this section is the yardstick applied to
    the remaining models.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_MODELS_DIR,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    PARAM_AXIS_LABELS,
    apply_y_grid,
    long,
    mo,
    plt,
):
    _PER_DS_NULL_STYLE = {"color": "#C8C8C8", "alpha": 0.45, "linewidth": 0.7}
    _OTHER_MODELS = [_m for _m in MODELS if _m != "pca"]
    _Y_COL = "obs"

    def _draw_perds_panel(ax, frame, manip, canonical, style):
        model_df = frame[
            frame["intervention_name"].astype(str).eq(manip)
            & frame["canonical"].astype(str).eq(canonical)
        ].dropna(subset=[_Y_COL, "param_value"])
        if model_df.empty:
            ax.set_axis_off()
            return
        null_panel = model_df.dropna(subset=["null_mean", "param_value"])
        if not null_panel.empty:
            for _, ds_null in null_panel.groupby("dataset", observed=True):
                ds_null = ds_null.sort_values("param_value")
                ax.plot(
                    ds_null["param_value"],
                    ds_null["null_mean"],
                    color=_PER_DS_NULL_STYLE["color"],
                    alpha=_PER_DS_NULL_STYLE["alpha"],
                    linewidth=_PER_DS_NULL_STYLE["linewidth"],
                    zorder=0,
                )
        for _, ds_df in model_df.groupby("dataset", observed=True):
            ds_df = ds_df.sort_values("param_value")
            ax.plot(
                ds_df["param_value"],
                ds_df[_Y_COL],
                color=style["color"],
                alpha=0.15,
                linewidth=0.8,
                zorder=2,
            )
        mean_df = (
            model_df.groupby("param_value", observed=True)[_Y_COL]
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
            zorder=6,
        )
        ax.fill_between(
            mean_df["param_value"],
            mean_df["mean"] - mean_df["std"].fillna(0),
            mean_df["mean"] + mean_df["std"].fillna(0),
            color=style["color"],
            alpha=0.15,
            zorder=3,
        )
        ax.spines[["top", "right"]].set_visible(False)
        apply_y_grid(ax)
        ax.set_ylim(-0.05, 1.05)
        ax.tick_params(labelsize=6)

    def _spaghetti_perds_grid(model: str):
        style = MODEL_FIGURE_STYLES[model]
        display = MODEL_DISPLAY_NAMES[model]
        frame = long[long["model"].astype(str).eq(model)].copy()
        n_rows = len(CANONICAL_ORDER)
        n_cols = len(MANIPULATION_ORDER)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(2.4 * n_cols, 2.0 * n_rows),
            sharex=False,
            sharey="row",
            squeeze=False,
            facecolor="white",
        )
        if frame.empty:
            for ax in axes.ravel():
                ax.set_axis_off()
            fig.suptitle(f"{display} — no data", fontsize=10, color=style["color"])
            return fig
        for i, canonical in enumerate(CANONICAL_ORDER):
            for j, manip in enumerate(MANIPULATION_ORDER):
                ax = axes[i][j]
                _draw_perds_panel(ax, frame, manip, canonical, style)
                if manip == "downsample":
                    left, right = ax.get_xlim()
                    if left < right:
                        ax.set_xlim(right, left)
                if i == 0:
                    ax.set_title(
                        MANIPULATION_DISPLAY_NAMES.get(manip, manip), fontsize=8
                    )
                if j == 0:
                    ax.set_ylabel(canonical, fontsize=8)
                if i == n_rows - 1:
                    ax.set_xlabel(
                        PARAM_AXIS_LABELS.get(manip, "strength"), fontsize=7
                    )
                else:
                    ax.set_xlabel("")
                ax.tick_params(
                    axis="x",
                    which="major",
                    length=3,
                    pad=2,
                    labelsize=6,
                    labelbottom=(i == n_rows - 1),
                    bottom=True,
                )
                if j == 0:
                    ax.tick_params(
                        axis="y",
                        which="major",
                        length=3,
                        pad=2,
                        labelsize=6,
                        labelleft=True,
                        left=True,
                    )
                else:
                    ax.tick_params(
                        axis="y", which="both", left=False, labelleft=False
                    )
        fig.suptitle(
            f"{display} raw metrics",
            fontsize=10,
            y=1.01,
            color=style["color"],
        )
        fig.tight_layout()
        return fig

    if not _OTHER_MODELS:
        _out = mo.md("_No non-PCA models in `MODELS`._")
    elif _Y_COL not in long.columns or "null_mean" not in long.columns:
        _out = mo.md(
            f"_Need `{_Y_COL}` and `null_mean` on `long` for per-dataset spaghetti._"
        )
    else:
        FIGURE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        _blocks = []
        _saved = []
        for _model in _OTHER_MODELS:
            _fig = _spaghetti_perds_grid(_model)
            _png = FIGURE_MODELS_DIR / f"spaghetti_raw_perds_{_model}.png"
            _fig.savefig(
                _png,
                format="png",
                dpi=200,
                bbox_inches="tight",
                pad_inches=0.02,
                facecolor=_fig.get_facecolor(),
            )
            _saved.append(str(_png))
            _blocks.append(_fig)
        _blocks.insert(
            0,
            mo.md(
                "Saved PNGs:\n\n"
                + "\n".join(f"- `{_p}`" for _p in _saved)
            ),
        )
        _out = mo.vstack(_blocks)

    _out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Within-dataset ranks
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_MODELS_DIR,
    METRIC_FIGURE_STYLES,
    METRIC_PALETTE,
    MODELS,
    MODEL_DISPLAY_NAMES,
    RANK_FIGURE_HEIGHT_MM,
    RANK_FIGURE_LEGEND_FONT_SIZE,
    RANK_FIGURE_TICK_FONT_SIZE,
    RANK_FIGURE_WIDTH_MM,
    avg,
    mo,
    pd,
    plt,
):
    import xml.etree.ElementTree as _RankET
    import seaborn as sns
    from matplotlib.lines import Line2D as _RankLine2D
    from matplotlib.ticker import FixedLocator

    _RANK_Y_PAD_TOP = 0.70
    _RANK_Y_PAD_BOTTOM = 1.15  # extra room below worst rank for bottom-right legend
    _tick_fs = RANK_FIGURE_TICK_FONT_SIZE
    _legend_fs = RANK_FIGURE_LEGEND_FONT_SIZE
    _width_mm = RANK_FIGURE_WIDTH_MM

    metrics_overall = (
        avg.groupby(["dataset", "model", "canonical"], observed=True, as_index=False)
        .agg(project_value=("score", "mean"))
    )
    ranked = metrics_overall.copy()
    ranked["rank"] = ranked.groupby(["dataset", "canonical"], observed=True)[
        "project_value"
    ].rank(ascending=False, method="average")

    _metric_markers = [METRIC_FIGURE_STYLES[_m]["marker"] for _m in CANONICAL_ORDER]
    _model_labels = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
    # Alt metric colors: ColorBrewer Dark2 — deliberately distinct from MODEL_PALETTE
    # (tableau-colorblind10), which METRIC_PALETTE currently shares and confuses.
    _RANK_METRIC_COLORS_ALT = ("#1B9E77", "#D95F02", "#7570B3", "#E7298A")
    RANK_METRIC_PALETTE_ALT = {
        _metric: _RANK_METRIC_COLORS_ALT[_i % len(_RANK_METRIC_COLORS_ALT)]
        for _i, _metric in enumerate(CANONICAL_ORDER)
    }

    # Point values shown in the plot: mean ± SD of within-dataset ranks across datasets.
    rank_point_table = (
        ranked.groupby(["model", "canonical"], observed=True)["rank"]
        .agg(mean_rank="mean", sd_rank="std", n_datasets="count")
        .reset_index()
    )
    rank_point_table["model"] = pd.Categorical(
        rank_point_table["model"].map(MODEL_DISPLAY_NAMES),
        categories=_model_labels,
        ordered=True,
    )
    rank_point_table["canonical"] = pd.Categorical(
        rank_point_table["canonical"],
        categories=list(CANONICAL_ORDER),
        ordered=True,
    )
    rank_point_wide = (
        rank_point_table.pivot_table(
            index="model",
            columns="canonical",
            values="mean_rank",
            aggfunc="first",
        )
        .reindex(index=_model_labels, columns=list(CANONICAL_ORDER))
    )
    rank_point_wide["mean_across_metrics"] = rank_point_wide.mean(axis=1)
    rank_point_wide = rank_point_wide.round(3)
    rank_point_sd_wide = (
        rank_point_table.pivot_table(
            index="model",
            columns="canonical",
            values="sd_rank",
            aggfunc="first",
        )
        .reindex(index=_model_labels, columns=list(CANONICAL_ORDER))
        .round(3)
    )
    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        tree = _RankET.parse(svg_path)
        root = tree.getroot()
        view_box = root.get("viewBox")
        if not view_box:
            return
        _x, _y, view_width, view_height = (float(value) for value in view_box.split())
        height_mm = width_mm * view_height / view_width
        root.set("width", f"{width_mm}mm")
        root.set("height", f"{height_mm}mm")
        tree.write(svg_path)

    def _export_rank_svg(figure, stem):
        FIGURE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        svg_path = stem.with_suffix(".svg")
        figure.savefig(
            svg_path,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=figure.get_facecolor(),
        )
        _set_svg_width_mm(svg_path, _width_mm)
        return svg_path

    def _style_rank_axis(plot_axis, *, labelsize: float) -> None:
        plot_axis.spines["top"].set_visible(False)
        plot_axis.spines["right"].set_visible(False)
        plot_axis.spines["bottom"].set_color("#333333")
        plot_axis.spines["left"].set_color("#333333")
        plot_axis.yaxis.grid(
            True, linestyle="-", linewidth=0.5, color="#D9D9D9", alpha=1.0
        )
        plot_axis.xaxis.grid(False)
        plot_axis.set_axisbelow(True)
        plot_axis.tick_params(
            axis="both",
            which="both",
            direction="out",
            length=2.5,
            width=0.7,
            colors="#333333",
            labelsize=labelsize,
        )

    def _draw_rank_panel(ax, *, bare: bool, metric_palette: dict) -> None:
        sns.pointplot(
            data=ranked,
            x="model",
            y="rank",
            hue="canonical",
            order=list(MODELS),
            hue_order=list(CANONICAL_ORDER),
            palette=metric_palette,
            dodge=0.35,
            errorbar="sd",
            markers=_metric_markers,
            linestyles="",
            capsize=0.10,
            err_kws={"linewidth": 0.6},
            markersize=3.0,
            ax=ax,
            legend=False,
        )
        ax.set_ylim(
            1.0 - _RANK_Y_PAD_TOP,
            float(len(MODELS)) + _RANK_Y_PAD_BOTTOM,
        )
        ax.yaxis.set_major_locator(FixedLocator(list(range(1, len(MODELS) + 1))))
        ax.invert_yaxis()
        _style_rank_axis(ax, labelsize=_tick_fs)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        if bare:
            ax.tick_params(axis="x", labelbottom=False, bottom=True, length=2.5)
            ax.tick_params(axis="y", labelleft=True, left=True, labelsize=_tick_fs)
        else:
            ax.set_xticklabels(_model_labels, rotation=45, ha="right")
            ax.set_ylabel("Rank", fontsize=_tick_fs)
            ax.set_title("Within Dataset Rank", fontsize=_tick_fs + 1, pad=3)

    def _metric_legend_handles(metric_palette: dict):
        return [
            _RankLine2D(
                [0],
                [0],
                marker=METRIC_FIGURE_STYLES[_metric]["marker"],
                linestyle="",
                color=metric_palette[_metric],
                markerfacecolor=metric_palette[_metric],
                markeredgecolor="white",
                markeredgewidth=0.4,
                markersize=2.5,
                label=_metric,
            )
            for _metric in CANONICAL_ORDER
        ]

    def _add_rank_legend(ax, metric_palette: dict) -> None:
        ax.legend(
            handles=_metric_legend_handles(metric_palette),
            loc="lower right",
            ncol=1,
            frameon=False,
            fontsize=_legend_fs,
            handlelength=0.7,
            handletextpad=0.2,
            labelspacing=0.2,
            borderaxespad=0.3,
            prop={"family": "sans-serif", "size": _legend_fs},
        )

    def _make_rank_pair(metric_palette: dict, *, bare_stem: str):
        _fig, _ax = plt.subplots(figsize=(_width_in, _height_in), facecolor="white")
        _draw_rank_panel(_ax, bare=False, metric_palette=metric_palette)
        _add_rank_legend(_ax, metric_palette)
        _fig.subplots_adjust(left=0.18, right=0.98, bottom=0.22, top=0.92)

        _fig_bare, _ax_bare = plt.subplots(
            figsize=(_width_in, _height_in), facecolor="white"
        )
        _draw_rank_panel(_ax_bare, bare=True, metric_palette=metric_palette)
        _add_rank_legend(_ax_bare, metric_palette)
        _fig_bare.subplots_adjust(left=0.18, right=0.98, bottom=0.08, top=0.98)
        _svg = _export_rank_svg(_fig_bare, FIGURE_MODELS_DIR / bare_stem)
        return _fig, _fig_bare, _svg

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )
    _width_in = _width_mm / 25.4
    _height_in = RANK_FIGURE_HEIGHT_MM / 25.4

    # Original metric palette (shares tableau hues with models)
    fig_rank, fig_rank_bare, rank_bare_svg = _make_rank_pair(
        METRIC_PALETTE,
        bare_stem="within_dataset_ranks_bare",
    )
    # Alt palette: Dark2 — metrics no longer collide with model colors
    fig_rank_alt, fig_rank_bare_alt, rank_bare_alt_svg = _make_rank_pair(
        RANK_METRIC_PALETTE_ALT,
        bare_stem="within_dataset_ranks_alt_palette_bare",
    )
    _ = (rank_bare_svg, rank_bare_alt_svg)
    mo.vstack(
        [
            mo.md("**Original metric palette** (same Tableau hues as models)"),
            fig_rank,
            fig_rank_bare,
            mo.md(
                "**Alt metric palette** (ColorBrewer Dark2 — teal / orange / "
                "purple / magenta; distinct from model colors)"
            ),
            fig_rank_alt,
            fig_rank_bare_alt,
            mo.md(
                "### Point values (mean within-dataset rank ± SD across datasets)\n\n"
                "Rows = models; columns = metrics. Lower = better. "
                "Matches the `pointplot` points above (`errorbar='sd'`)."
            ),
            mo.md(
                "**Mean rank** (last column = mean of the per-metric mean ranks)"
            ),
            rank_point_wide,
            mo.md("**SD of rank**"),
            rank_point_sd_wide,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Performance by technology

    Null-corrected score (mean across manipulations, then mean ± SD across datasets)
    for each model within each assay group.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MODEL_PALETTE,
    TECH_ORDER,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    np,
    plt,
):
    import seaborn as _sns
    from matplotlib.lines import Line2D as _TechLine2D

    # Collapse across manipulations → one score per dataset × model × metric
    _per_ds = (
        avg.groupby(
            ["dataset", "model", "model_display", "canonical", "tech_group"],
            observed=True,
            as_index=False,
        )
        .agg(score=("score", "mean"))
    )
    _techs = [_t for _t in TECH_ORDER if _t in set(_per_ds["tech_group"].astype(str))]
    _n_rows = int(np.ceil(len(CANONICAL_ORDER) / 2))
    fig_tech, _axes_tech = plt.subplots(
        _n_rows,
        2,
        figsize=(7.2, 2.6 * _n_rows),
        sharex=True,
        sharey=False,
        squeeze=False,
        facecolor="white",
    )
    _palette = {MODEL_DISPLAY_NAMES[_m]: MODEL_PALETTE[_m] for _m in MODELS}
    _markers = [MODEL_FIGURE_STYLES[_m]["marker"] for _m in MODELS]

    for _i, _metric in enumerate(CANONICAL_ORDER):
        _r, _c = divmod(_i, 2)
        _ax = _axes_tech[_r][_c]
        _sub = _per_ds[_per_ds["canonical"].astype(str).eq(_metric)].copy()
        _sub["model_display"] = _sub["model"].map(MODEL_DISPLAY_NAMES)
        if _sub.empty:
            _ax.set_axis_off()
            continue
        _sns.pointplot(
            data=_sub,
            x="tech_group",
            y="score",
            hue="model_display",
            order=_techs,
            hue_order=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
            palette=_palette,
            dodge=0.45,
            errorbar="sd",
            markers=_markers,
            linestyles="",
            capsize=0.08,
            err_kws={"linewidth": 0.7},
            markersize=4.0,
            ax=_ax,
            legend=False,
        )
        apply_metric_ylim(_ax)
        apply_y_grid(_ax)
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_title(_metric, fontsize=8)
        _ax.set_xlabel("")
        _ax.set_ylabel("Metric value" if _c == 0 else "", fontsize=7)
        _ax.tick_params(labelsize=6)
        if _r == _n_rows - 1:
            # _ax.set_xticklabels(_techs, rotation=25, ha="right")
            pass
        else:
            _ax.tick_params(axis="x", labelbottom=False)

    for _j in range(len(CANONICAL_ORDER), _n_rows * 2):
        _r, _c = divmod(_j, 2)
        _axes_tech[_r][_c].set_axis_off()

    _legend_handles = [
        _TechLine2D(
            [0],
            [0],
            marker=MODEL_FIGURE_STYLES[_model]["marker"],
            linestyle="",
            color=MODEL_PALETTE[_model],
            markerfacecolor=MODEL_PALETTE[_model],
            markeredgecolor="white",
            markeredgewidth=0.4,
            markersize=4.5,
            label=MODEL_DISPLAY_NAMES[_model],
        )
        for _model in MODELS
    ]
    fig_tech.legend(
        handles=_legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(MODELS),
        frameon=False,
        fontsize=6.5,
        handlelength=1.0,
        columnspacing=0.9,
    )
    fig_tech.suptitle(
        "Performance by technology",
        fontsize=9,
        y=1.06,
    )
    fig_tech.tight_layout()
    fig_tech
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Performance by technology — Local RNX only
    """)
    return


@app.cell
def _(
    FIGURE_MODELS_DIR,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MODEL_PALETTE,
    RANK_FIGURE_HEIGHT_MM,
    RANK_FIGURE_TICK_FONT_SIZE,
    RANK_FIGURE_WIDTH_MM,
    TECH_ORDER,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    mo,
    plt,
):
    import xml.etree.ElementTree as _LocalTechET
    import seaborn as _sns_local

    _METRIC = "Local RNX"
    _tick_fs = RANK_FIGURE_TICK_FONT_SIZE
    _width_mm = RANK_FIGURE_WIDTH_MM
    _width_in = _width_mm / 25.4
    _height_in = RANK_FIGURE_HEIGHT_MM / 25.4

    _per_ds = (
        avg[avg["canonical"].astype(str).eq(_METRIC)]
        .groupby(
            ["dataset", "model", "tech_group"],
            observed=True,
            as_index=False,
        )
        .agg(score=("score", "mean"))
    )
    _techs = [_t for _t in TECH_ORDER if _t in set(_per_ds["tech_group"].astype(str))]
    _palette = {MODEL_DISPLAY_NAMES[_m]: MODEL_PALETTE[_m] for _m in MODELS}
    _markers = [MODEL_FIGURE_STYLES[_m]["marker"] for _m in MODELS]
    _model_labels = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        tree = _LocalTechET.parse(svg_path)
        root = tree.getroot()
        view_box = root.get("viewBox")
        if not view_box:
            return
        _x, _y, view_width, view_height = (float(value) for value in view_box.split())
        height_mm = width_mm * view_height / view_width
        root.set("width", f"{width_mm}mm")
        root.set("height", f"{height_mm}mm")
        tree.write(svg_path)

    def _export_svg(figure, stem):
        FIGURE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        svg_path = stem.with_suffix(".svg")
        figure.savefig(
            svg_path,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=figure.get_facecolor(),
        )
        _set_svg_width_mm(svg_path, _width_mm)
        return svg_path

    def _draw_local_tech(ax, *, bare: bool) -> None:
        _sns_local.pointplot(
            data=_per_ds.assign(
                model_display=lambda d: d["model"].map(MODEL_DISPLAY_NAMES)
            ),
            x="tech_group",
            y="score",
            hue="model_display",
            order=_techs,
            hue_order=_model_labels,
            palette=_palette,
            dodge=0.45,
            errorbar="sd",
            markers=_markers,
            linestyles="",
            capsize=0.08,
            err_kws={"linewidth": 0.7},
            markersize=3.0,
            ax=ax,
            legend=False,
        )
        apply_metric_ylim(ax)
        apply_y_grid(ax)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_title("")
        if bare:
            ax.tick_params(axis="x", labelbottom=False, bottom=True, length=2.5)
            ax.tick_params(axis="y", labelleft=True, left=True, labelsize=_tick_fs)
        else:
            ax.set_xticklabels(_techs, rotation=25, ha="right")
            ax.set_ylabel("Null-corr Local RNX", fontsize=_tick_fs)
            ax.set_title("Local RNX by technology", fontsize=_tick_fs + 1, pad=3)
            ax.tick_params(labelsize=_tick_fs)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )

    # Full (labelled) version — no legend
    fig_tech_local, ax_tech_local = plt.subplots(
        figsize=(_width_in, _height_in), facecolor="white"
    )
    _draw_local_tech(ax_tech_local, bare=False)
    fig_tech_local.subplots_adjust(left=0.22, right=0.98, bottom=0.22, top=0.88)

    # Bare version — no legend
    fig_tech_local_bare, ax_tech_local_bare = plt.subplots(
        figsize=(_width_in, _height_in), facecolor="white"
    )
    _draw_local_tech(ax_tech_local_bare, bare=True)
    fig_tech_local_bare.subplots_adjust(left=0.18, right=0.98, bottom=0.08, top=0.98)
    _local_tech_svg = _export_svg(
        fig_tech_local_bare,
        FIGURE_MODELS_DIR / "local_rnx_by_technology_bare",
    )
    _ = _local_tech_svg
    mo.vstack([fig_tech_local, fig_tech_local_bare])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Null floors — per-model dataset violins

    Same layout as PCA (`7.1`): **rows = metrics, columns = manipulations, x = dataset**.
    Each violin is the pooled permutation-null draws for that dataset under the
    manipulation (all strengths / Leiden variants concatenated).

    One grid per model (shared dataset order) so you can see whether high-null atlases
    are model-specific or shared. Below: compact top-floor rankings and median
    null summaries across models.
    """)
    return


@app.cell
def _():
    # N_STRIP = 40
    # _rng = np.random.default_rng(0)
    # _blocks = []

    # if null_dist.empty:
    #     null_out = mo.md("_No null draws available._")
    # else:
    #     # Shared dataset order (by short label) across every model grid
    #     _ds_order = (
    #         null_dist[["dataset", "dataset_label"]]
    #         .drop_duplicates()
    #         .assign(lab=lambda _d: _d["dataset_label"].map(lambda _x: short_label(_x, 18)))
    #         .sort_values("lab")
    #     )
    #     _ds_ids = _ds_order["dataset"].astype(str).tolist()
    #     _ds_labs = _ds_order["lab"].tolist()
    #     _pos = {_d: _i for _i, _d in enumerate(_ds_ids)}

    #     def _null_violin_grid(_frame, _title):
    #         _fig, _axes = plt.subplots(
    #             len(CANONICAL_ORDER),
    #             len(MANIPULATION_ORDER),
    #             figsize=(max(10, 0.28 * len(_ds_ids)), 2.15 * len(CANONICAL_ORDER)),
    #             sharex=True,
    #             sharey="row",
    #             squeeze=False,
    #         )
    #         for _i, _canonical in enumerate(CANONICAL_ORDER):
    #             for _j, _manip in enumerate(MANIPULATION_ORDER):
    #                 _ax = _axes[_i][_j]
    #                 _panel = _frame[
    #                     _frame["canonical"].astype(str).eq(_canonical)
    #                     & _frame["intervention_name"].astype(str).eq(_manip)
    #                 ]
    #                 _data = []
    #                 _positions = []
    #                 for _, _row in _panel.iterrows():
    #                     _ds = str(_row["dataset"])
    #                     if _ds not in _pos:
    #                         continue
    #                     _arr = np.asarray(_row["null_arr"], dtype=float).ravel()
    #                     _arr = _arr[np.isfinite(_arr)]
    #                     if _arr.size == 0:
    #                         continue
    #                     _data.append(_arr)
    #                     _positions.append(_pos[_ds])
    #                 if not _data:
    #                     _ax.set_axis_off()
    #                     continue
    #                 _parts = _ax.violinplot(
    #                     _data,
    #                     positions=_positions,
    #                     widths=0.85,
    #                     showmeans=True,
    #                     showextrema=False,
    #                     showmedians=False,
    #                 )
    #                 for _body in _parts["bodies"]:
    #                     _body.set_facecolor("#4E79A7")
    #                     _body.set_alpha(0.35)
    #                     _body.set_edgecolor("#4E79A7")
    #                 if "cmeans" in _parts:
    #                     _parts["cmeans"].set_color("#333333")
    #                     _parts["cmeans"].set_linewidth(0.8)
    #                 for _arr, _p in zip(_data, _positions):
    #                     _take = min(N_STRIP, _arr.size)
    #                     _samp = (
    #                         _arr
    #                         if _arr.size <= N_STRIP
    #                         else _rng.choice(_arr, size=_take, replace=False)
    #                     )
    #                     _ax.scatter(
    #                         np.full(_samp.size, _p)
    #                         + _rng.uniform(-0.12, 0.12, _samp.size),
    #                         _samp,
    #                         s=3,
    #                         c="#333333",
    #                         alpha=0.25,
    #                         linewidths=0,
    #                         zorder=3,
    #                     )
    #                 _ax.set_xlim(-0.8, len(_ds_ids) - 0.2)
    #                 _ax.set_ylim(-0.05, 1.05)
    #                 _ax.spines[["top", "right"]].set_visible(False)
    #                 apply_y_grid(_ax)
    #                 _ax.tick_params(labelsize=5)
    #                 if _i == 0:
    #                     _ax.set_title(
    #                         MANIPULATION_DISPLAY_NAMES.get(_manip, _manip), fontsize=8
    #                     )
    #                 if _j == 0:
    #                     _ax.set_ylabel(_canonical, fontsize=8)
    #                 if _i == len(CANONICAL_ORDER) - 1:
    #                     _ax.set_xticks(range(len(_ds_ids)))
    #                     _ax.set_xticklabels(_ds_labs, rotation=90, fontsize=4.5)
    #                 else:
    #                     _ax.set_xticks(range(len(_ds_ids)))
    #                     _ax.set_xticklabels([])
    #         _fig.suptitle(_title, fontsize=10, y=1.01)
    #         _fig.tight_layout()
    #         return _fig

    #     for _model in MODELS:
    #         _md = MODEL_DISPLAY_NAMES[_model]
    #         _blocks.append(mo.md(f"### {_md}"))
    #         _blocks.append(
    #             _null_violin_grid(
    #                 null_dist[null_dist["model"].eq(_model)],
    #                 f"{_md}: permutation null draws by dataset (pooled over strengths)",
    #             )
    #         )

    #     # Compact cross-model summaries (dataset heatmaps removed).
    #     _mu_ds = (
    #         avg.groupby(
    #             ["dataset", "dataset_label", "model_display", "canonical"],
    #             observed=True,
    #             as_index=False,
    #         )["null_mu"]
    #         .mean()
    #     )

    #     # Top-5 high DistCorr null μ per model
    #     _top_lines = []
    #     for _model in MODELS:
    #         _md = MODEL_DISPLAY_NAMES[_model]
    #         _sub = (
    #             _mu_ds[
    #                 _mu_ds["canonical"].eq("DistCorr")
    #                 & _mu_ds["model_display"].eq(_md)
    #             ]
    #             .sort_values("null_mu", ascending=False)
    #             .head(5)
    #         )
    #         _top_lines.append(
    #             f"- **{_md}**: "
    #             + ", ".join(
    #                 f"{short_label(_r.dataset_label, 20)} ({_r.null_mu:.2f})"
    #                 for _r in _sub.itertuples()
    #             )
    #         )
    #     _blocks.append(
    #         mo.md(
    #             "### Top DistCorr null floors by model\n" + "\n".join(_top_lines)
    #         )
    #     )

    #     _tbl = (
    #         avg.groupby(["model_display", "canonical"], observed=True)["null_mu"]
    #         .median()
    #         .unstack("canonical")
    #         .reindex(
    #             index=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
    #             columns=list(CANONICAL_ORDER),
    #         )
    #         .round(3)
    #     )
    #     _blocks.append(mo.md("### Median null μ (overview)"))
    #     _blocks.append(_tbl)

    #     null_out = mo.vstack(_blocks)
    # null_out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Gene dropout — model leaderboard (mild vs harsh)

    Zoom on **gene dropout** alone: per-model **Local RNX** and **Global RNX**
    (null-corrected, averaged over datasets) at the **mildest** (dropout=0.1) and
    **harshest** (dropout=0.6) parameter — shown both as the **absolute score**
    and as a **rank** (1 = best). scFoundation leads under mild thinning, but
    **scConcept is the most robust to harsh dropout**, climbing to **rank 1** at
    dropout=0.6 for both Local and Global RNX.
    """)
    return


@app.cell
def _(
    MODELS,
    MODEL_DISPLAY_NAMES,
    apply_metric_ylim,
    apply_y_grid,
    long,
    mo,
    np,
    plt,
):
    _GD = "gene_dropout"
    _HIGHLIGHT = "scconcept"

    def _gd_stats(metric):
        _sub = long[
            long["intervention_name"].eq(_GD) & long["canonical"].eq(metric)
        ]
        _vals = sorted(
            {float(_v) for _v in _sub["param_value"].dropna().to_numpy(float)}
        )
        _mild_p, _harsh_p = _vals[0], _vals[-1]

        def _means(pval):
            _hit = _sub[np.isclose(_sub["param_value"].to_numpy(float), pval)]
            _g = _hit.groupby("model", observed=True)["null_corr"].mean()
            return np.array([float(_g.get(_m, np.nan)) for _m in MODELS])

        _mild = _means(_mild_p)
        _harsh = _means(_harsh_p)
        # Rank 1 = highest score (NaN sinks to worst rank)
        def _rank(vals):
            _order = np.argsort(-np.nan_to_num(vals, nan=-np.inf))
            _r = np.empty(len(vals), dtype=float)
            for _pos, _idx in enumerate(_order, start=1):
                _r[_idx] = _pos if np.isfinite(vals[_idx]) else np.nan
            return _r

        return {
            "mild_p": _mild_p,
            "harsh_p": _harsh_p,
            "mild": _mild,
            "harsh": _harsh,
            "mild_rank": _rank(_mild),
            "harsh_rank": _rank(_harsh),
        }

    _metrics = ["Local RNX", "Global RNX"]
    _stats = {_m: _gd_stats(_m) for _m in _metrics}

    _x = np.arange(len(MODELS))
    _w = 0.4
    _labels = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
    _mild_c, _harsh_c = "#9ECAE1", "#08519C"

    _fig, _axes = plt.subplots(
        2, len(_metrics), figsize=(4.9 * len(_metrics), 6.4), squeeze=False
    )

    def _edge(model):
        return ("#B10026", 1.8) if model == _HIGHLIGHT else ("white", 0.4)

    for _j, _metric in enumerate(_metrics):
        _st = _stats[_metric]
        # --- Row 0: absolute null-corr scores ---
        _ax = _axes[0, _j]
        for _i, _model in enumerate(MODELS):
            _ec, _lw = _edge(_model)
            _ax.bar(
                _x[_i] - _w / 2, _st["mild"][_i], _w,
                color=_mild_c, edgecolor=_ec, linewidth=_lw, zorder=2,
            )
            _ax.bar(
                _x[_i] + _w / 2, _st["harsh"][_i], _w,
                color=_harsh_c, edgecolor=_ec, linewidth=_lw, zorder=2,
            )
            for _off, _v in ((-_w / 2, _st["mild"][_i]), (_w / 2, _st["harsh"][_i])):
                if np.isfinite(_v):
                    _ax.text(
                        _x[_i] + _off, _v + 0.015, f"{_v:.2f}",
                        ha="center", va="bottom", fontsize=5.5, rotation=90,
                    )
        apply_metric_ylim(_ax)
        apply_y_grid(_ax)
        _ax.set_xticks(_x)
        _ax.set_xticklabels(_labels, rotation=40, ha="right", fontsize=7)
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_ylabel(f"{_metric}\n(null-corr)", fontsize=8)
        _ax.set_title(
            f"{_metric} — score  "
            f"(mild={_st['mild_p']:g}, harsh={_st['harsh_p']:g})",
            fontsize=8.5,
        )
        # --- Row 1: rank (1 = best), y inverted so best sits on top ---
        _axr = _axes[1, _j]
        for _i, _model in enumerate(MODELS):
            _ec, _lw = _edge(_model)
            for _off, _r in ((-_w / 2, _st["mild_rank"][_i]), (_w / 2, _st["harsh_rank"][_i])):
                _is_harsh = _off > 0
                _col = _harsh_c if _is_harsh else _mild_c
                if np.isfinite(_r):
                    _axr.bar(
                        _x[_i] + _off, _r, _w,
                        color=_col, edgecolor=_ec, linewidth=_lw, zorder=2,
                    )
                    _axr.text(
                        _x[_i] + _off, _r - 0.12, f"{int(_r)}",
                        ha="center", va="top", fontsize=6.5,
                        color="white" if _is_harsh else "#111", zorder=3,
                    )
        _axr.set_ylim(len(MODELS) + 0.5, 0.5)
        _axr.set_yticks(range(1, len(MODELS) + 1))
        _axr.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#D9D9D9")
        _axr.set_axisbelow(True)
        _axr.set_xticks(_x)
        _axr.set_xticklabels(_labels, rotation=40, ha="right", fontsize=7)
        _axr.spines[["top", "right"]].set_visible(False)
        _axr.set_ylabel(f"{_metric}\nrank (1 = best)", fontsize=8)
        _axr.set_title(f"{_metric} — rank", fontsize=8.5)

    _mild_proxy = plt.Rectangle((0, 0), 1, 1, fc=_mild_c, ec="none")
    _harsh_proxy = plt.Rectangle((0, 0), 1, 1, fc=_harsh_c, ec="none")
    _hl_proxy = plt.Rectangle((0, 0), 1, 1, fc="none", ec="#B10026", lw=1.8)
    _fig.legend(
        [_mild_proxy, _harsh_proxy, _hl_proxy],
        ["mild (dropout=0.1)", "harsh (dropout=0.6)", "scConcept (highlighted)"],
        loc="upper center", ncol=3, frameon=False, fontsize=8,
        bbox_to_anchor=(0.5, 1.03),
    )
    _fig.suptitle(
        "Gene dropout — per-model Local / Global RNX and rank (mild vs harsh)",
        fontsize=10, y=1.06,
    )
    _fig.tight_layout()
    mo.vstack([_fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### scConcept under gene dropout — curves + rank bumps

    Mean null-corrected score vs dropout rate (top), and within-parameter model
    ranks (bottom; 1 = best). **scConcept** is drawn thicker so the climb to
    rank 1 at harsh dropout is easy to track.
    """)
    return


@app.cell
def _(
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    apply_metric_ylim,
    apply_y_grid,
    long,
    np,
    pd,
    plt,
):
    from matplotlib.lines import Line2D as _GdLine2D

    _GD = "gene_dropout"
    _HIGHLIGHT = "scconcept"
    _metrics = ("Local RNX", "Global RNX")

    _gd = long[
        long["intervention_name"].eq(_GD)
        & long["canonical"].astype(str).isin(_metrics)
    ].copy()
    _gd["param_value"] = pd.to_numeric(_gd["param_value"], errors="coerce")
    _rates = sorted(
        {float(_v) for _v in _gd["param_value"].dropna().to_numpy(float)}
    )

    # mean ± SE across datasets, per model × rate × metric
    _curve = (
        _gd.groupby(["canonical", "model", "param_value"], observed=True)["null_corr"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
    )
    _curve["se"] = _curve["std"] / np.sqrt(_curve["n"].clip(lower=1))

    def _rank_at(metric, rate):
        _hit = _gd[
            _gd["canonical"].astype(str).eq(metric)
            & np.isclose(_gd["param_value"].to_numpy(float), rate)
        ]
        _means = (
            _hit.groupby("model", observed=True)["null_corr"]
            .mean()
            .reindex(MODELS)
        )
        _vals = _means.to_numpy(dtype=float)
        _order = np.argsort(-np.nan_to_num(_vals, nan=-np.inf))
        _ranks = np.full(len(MODELS), np.nan)
        for _pos, _idx in enumerate(_order, start=1):
            if np.isfinite(_vals[_idx]):
                _ranks[_idx] = _pos
        return _ranks

    _rank_mat = {
        _m: np.vstack([_rank_at(_m, _r) for _r in _rates]) for _m in _metrics
    }

    fig_gd, _axes_gd = plt.subplots(
        2,
        2,
        figsize=(8.4, 5.8),
        sharex="col",
        facecolor="white",
    )

    for _j, _metric in enumerate(_metrics):
        _ax = _axes_gd[0, _j]
        for _model in MODELS:
            _style = MODEL_FIGURE_STYLES[_model]
            _sub = (
                _curve[
                    _curve["canonical"].astype(str).eq(_metric)
                    & _curve["model"].eq(_model)
                ]
                .sort_values("param_value")
            )
            if _sub.empty:
                continue
            _is_hl = _model == _HIGHLIGHT
            _ax.plot(
                _sub["param_value"],
                _sub["mean"],
                color=_style["color"],
                marker=_style["marker"],
                markersize=5.5 if _is_hl else 3.5,
                markerfacecolor=_style["color"],
                markeredgecolor="white",
                markeredgewidth=0.4,
                linewidth=2.4 if _is_hl else 1.1,
                zorder=5 if _is_hl else 3,
                label=MODEL_DISPLAY_NAMES[_model] if _j == 0 else None,
            )
            _ax.fill_between(
                _sub["param_value"],
                _sub["mean"] - _sub["se"].fillna(0),
                _sub["mean"] + _sub["se"].fillna(0),
                color=_style["color"],
                alpha=0.12 if not _is_hl else 0.22,
                linewidth=0,
                zorder=2,
            )
        apply_metric_ylim(_ax)
        apply_y_grid(_ax)
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_title(f"{_metric} — mean ± SE", fontsize=8)
        _ax.set_ylabel("Null-corr score" if _j == 0 else "", fontsize=7)
        _ax.tick_params(labelsize=6)

        # Rank bump chart
        _axr = _axes_gd[1, _j]
        _rm = _rank_mat[_metric]
        for _i, _model in enumerate(MODELS):
            _style = MODEL_FIGURE_STYLES[_model]
            _is_hl = _model == _HIGHLIGHT
            _y = _rm[:, _i]
            _axr.plot(
                _rates,
                _y,
                color=_style["color"],
                marker=_style["marker"],
                markersize=6.0 if _is_hl else 3.8,
                markerfacecolor=_style["color"],
                markeredgecolor="white",
                markeredgewidth=0.45,
                linewidth=2.6 if _is_hl else 1.1,
                zorder=5 if _is_hl else 3,
            )
            # end label at harsh end
            if np.isfinite(_y[-1]):
                _axr.text(
                    _rates[-1] + 0.015,
                    _y[-1],
                    MODEL_DISPLAY_NAMES[_model],
                    fontsize=5.5 if not _is_hl else 6.5,
                    fontweight="bold" if _is_hl else "normal",
                    color=_style["color"],
                    va="center",
                    ha="left",
                    zorder=6,
                )
        _axr.set_ylim(len(MODELS) + 0.4, 0.6)
        _axr.set_yticks(range(1, len(MODELS) + 1))
        _axr.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#D9D9D9")
        _axr.set_axisbelow(True)
        _axr.spines[["top", "right"]].set_visible(False)
        _axr.set_title(f"{_metric} — rank (1 = best)", fontsize=8)
        _axr.set_ylabel("Rank" if _j == 0 else "", fontsize=7)
        _axr.set_xlabel("Dropout rate", fontsize=7)
        _axr.tick_params(labelsize=6)
        _axr.set_xticks(_rates)

    _handles = [
        _GdLine2D(
            [0],
            [0],
            color=MODEL_FIGURE_STYLES[_m]["color"],
            marker=MODEL_FIGURE_STYLES[_m]["marker"],
            markersize=5.0 if _m == _HIGHLIGHT else 3.5,
            markerfacecolor=MODEL_FIGURE_STYLES[_m]["color"],
            markeredgecolor="white",
            markeredgewidth=0.4,
            linewidth=2.4 if _m == _HIGHLIGHT else 1.1,
            label=MODEL_DISPLAY_NAMES[_m],
        )
        for _m in MODELS
    ]
    fig_gd.legend(
        handles=_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(MODELS),
        frameon=False,
        fontsize=6.5,
        handlelength=1.6,
        columnspacing=0.9,
    )
    fig_gd.suptitle(
        "Gene dropout sweep — scConcept rises to #1 at harsh dropout",
        fontsize=9,
        y=1.06,
    )
    fig_gd.tight_layout()
    fig_gd
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Harsh gene dropout — distribution across datasets

    Each point is one dataset at dropout 0.6. Boxes show the interquartile range
    and median; diamonds show cross-dataset means. scConcept is outlined.
    """)
    return


@app.cell
def _(
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    long,
    np,
    plt,
):
    _GD = "gene_dropout"
    _HIGHLIGHT = "scconcept"
    _metrics = ("Local RNX", "Global RNX")
    _gd = long[
        long["intervention_name"].eq(_GD)
        & long["canonical"].astype(str).isin(_metrics)
    ].copy()
    _harsh_rate = float(_gd["param_value"].dropna().max())
    _harsh = _gd[
        np.isclose(_gd["param_value"].to_numpy(float), _harsh_rate)
    ]
    _harsh = (
        _harsh.groupby(
            ["dataset", "model", "canonical"],
            observed=True,
            as_index=False,
        )
        .agg(score=("null_corr", "mean"))
    )

    _positions = np.arange(len(MODELS))
    _labels = [MODEL_DISPLAY_NAMES[_model] for _model in MODELS]
    _rng = np.random.default_rng(24)
    fig_gd_dist, _axes_gd_dist = plt.subplots(
        1,
        2,
        figsize=(8.4, 3.4),
        sharey=True,
        facecolor="white",
    )

    for _j, _metric in enumerate(_metrics):
        _ax = _axes_gd_dist[_j]
        _panel = _harsh[_harsh["canonical"].astype(str).eq(_metric)]
        _data = [
            _panel[_panel["model"].eq(_model)]["score"].dropna().to_numpy(float)
            for _model in MODELS
        ]
        _boxes = _ax.boxplot(
            _data,
            positions=_positions,
            widths=0.55,
            patch_artist=True,
            showfliers=False,
            showmeans=True,
            meanprops={
                "marker": "D",
                "markerfacecolor": "black",
                "markeredgecolor": "white",
                "markeredgewidth": 0.4,
                "markersize": 4.0,
            },
            medianprops={"color": "#222222", "linewidth": 1.1},
            whiskerprops={"color": "#555555", "linewidth": 0.8},
            capprops={"color": "#555555", "linewidth": 0.8},
        )
        for _i, (_model, _box, _values) in enumerate(
            zip(MODELS, _boxes["boxes"], _data)
        ):
            _is_highlight = _model == _HIGHLIGHT
            _box.set_facecolor(MODEL_PALETTE[_model])
            _box.set_alpha(0.22 if not _is_highlight else 0.32)
            _box.set_edgecolor("#B10026" if _is_highlight else MODEL_PALETTE[_model])
            _box.set_linewidth(2.0 if _is_highlight else 1.0)
            if _values.size:
                _jitter = _rng.uniform(-0.15, 0.15, size=_values.size)
                _ax.scatter(
                    np.full(_values.size, _i) + _jitter,
                    _values,
                    s=13 if _is_highlight else 9,
                    marker=MODEL_FIGURE_STYLES[_model]["marker"],
                    color=MODEL_PALETTE[_model],
                    edgecolors="white",
                    linewidths=0.25,
                    alpha=0.85 if _is_highlight else 0.58,
                    zorder=3,
                )

        _means = np.array(
            [np.mean(_values) if _values.size else np.nan for _values in _data]
        )
        _best = int(np.nanargmax(_means))
        _ax.annotate(
            f"highest mean: {_labels[_best]} ({_means[_best]:.2f})",
            xy=(_best, _means[_best]),
            xytext=(0, 16),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=6.5,
            fontweight="bold" if MODELS[_best] == _HIGHLIGHT else "normal",
            color=MODEL_PALETTE[MODELS[_best]],
            arrowprops={
                "arrowstyle": "-",
                "color": MODEL_PALETTE[MODELS[_best]],
                "linewidth": 0.8,
            },
        )
        apply_metric_ylim(_ax)
        apply_y_grid(_ax)
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_xticks(_positions)
        _ax.set_xticklabels(_labels, rotation=38, ha="right", fontsize=6.5)
        _ax.set_title(_metric, fontsize=8)
        _ax.set_xlabel("")
        _ax.set_ylabel("Null-corrected score" if _j == 0 else "", fontsize=7)
        _ax.tick_params(axis="y", labelsize=6)

    fig_gd_dist.suptitle(
        f"Harsh gene dropout ({_harsh_rate:g}) — distributions across datasets",
        fontsize=9,
        y=1.02,
    )
    fig_gd_dist.tight_layout()
    fig_gd_dist
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Downsampling vs gene dropout — paired boxes

    For each model, two boxes side by side: **downsampling** and **gene dropout**
    (all four metrics). Top figure = score averaged across strengths; bottom =
    harshest setting (lowest downsample fraction / highest dropout rate). Then
    paired differences (gene dropout − downsampling) per dataset, boxed by model.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    long,
    mo,
    np,
    pd,
    plt,
):
    import seaborn as _sns_ds_gd
    from matplotlib.patches import Patch as _DsGdPatch

    _MANIPS = ("downsample", "gene_dropout")
    _MANIP_LABELS = {
        "downsample": "Downsampling",
        "gene_dropout": "Gene dropout",
    }
    _MANIP_COLORS = {
        "downsample": "#9ECAE1",
        "gene_dropout": "#08519C",
    }
    _METRICS = tuple(CANONICAL_ORDER)
    _HIGHLIGHT = "scconcept"
    _NCOLS = 2
    _NROWS = int(np.ceil(len(_METRICS) / _NCOLS))

    _sub = long[
        long["intervention_name"].astype(str).isin(_MANIPS)
        & long["canonical"].astype(str).isin(_METRICS)
    ].copy()
    _sub["param_value"] = pd.to_numeric(_sub["param_value"], errors="coerce")

    # Strength-averaged score per dataset × model × manip × metric
    _avg_df = (
        _sub.groupby(
            ["dataset", "model", "intervention_name", "canonical"],
            observed=True,
            as_index=False,
        )
        .agg(score=("null_corr", "mean"))
        .assign(setting="average")
    )

    # Harshest setting: downsample = lowest fraction; gene dropout = highest rate
    _harsh_rows = []
    for _manip in _MANIPS:
        _mframe = _sub[_sub["intervention_name"].eq(_manip)]
        _rates = sorted(
            {float(_v) for _v in _mframe["param_value"].dropna().to_numpy(float)}
        )
        if not _rates:
            continue
        _harsh_p = _rates[0] if _manip == "downsample" else _rates[-1]
        _hit = _mframe[np.isclose(_mframe["param_value"].to_numpy(float), _harsh_p)]
        _harsh_rows.append(
            _hit.groupby(
                ["dataset", "model", "intervention_name", "canonical"],
                observed=True,
                as_index=False,
            )
            .agg(score=("null_corr", "mean"))
            .assign(setting="harsh", harsh_param=_harsh_p)
        )
    _harsh_df = (
        pd.concat(_harsh_rows, ignore_index=True) if _harsh_rows else _avg_df.iloc[0:0]
    )

    def _paired_diff(frame):
        _wide = frame.pivot_table(
            index=["dataset", "model", "canonical"],
            columns="intervention_name",
            values="score",
            aggfunc="first",
        ).reset_index()
        if not {"downsample", "gene_dropout"}.issubset(_wide.columns):
            return pd.DataFrame(columns=["dataset", "model", "canonical", "diff"])
        _wide["diff"] = _wide["gene_dropout"] - _wide["downsample"]
        return _wide.dropna(subset=["diff"])

    def _paired_box_figure(frame, title, *, harsh_note=""):
        _fig, _axes = plt.subplots(
            _NROWS,
            _NCOLS,
            figsize=(9.2, 3.1 * _NROWS),
            sharey=True,
            facecolor="white",
            squeeze=False,
        )
        _plot = frame.copy()
        _plot["model_display"] = _plot["model"].map(MODEL_DISPLAY_NAMES)
        _plot["manip_label"] = _plot["intervention_name"].map(_MANIP_LABELS)
        _model_order = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
        _hue_order = [_MANIP_LABELS[_m] for _m in _MANIPS]
        _palette = {_MANIP_LABELS[_m]: _MANIP_COLORS[_m] for _m in _MANIPS}

        for _j, _metric in enumerate(_METRICS):
            _ax = _axes[_j // _NCOLS, _j % _NCOLS]
            _panel = _plot[_plot["canonical"].astype(str).eq(_metric)]
            if _panel.empty:
                _ax.set_axis_off()
                continue
            _sns_ds_gd.boxplot(
                data=_panel,
                x="model_display",
                y="score",
                hue="manip_label",
                order=_model_order,
                hue_order=_hue_order,
                palette=_palette,
                dodge=True,
                width=0.7,
                fliersize=0,
                linewidth=0.9,
                ax=_ax,
            )
            _sns_ds_gd.stripplot(
                data=_panel,
                x="model_display",
                y="score",
                hue="manip_label",
                order=_model_order,
                hue_order=_hue_order,
                palette=_palette,
                dodge=True,
                size=2.4,
                alpha=0.42,
                jitter=0.12,
                linewidth=0,
                ax=_ax,
                legend=False,
            )
            _leg = _ax.get_legend()
            if _leg is not None:
                _leg.remove()

            _hl_idx = list(MODELS).index(_HIGHLIGHT)
            _ax.axvspan(
                _hl_idx - 0.45,
                _hl_idx + 0.45,
                color="#B10026",
                alpha=0.06,
                zorder=0,
            )
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_title(_metric, fontsize=8)
            _ax.set_xlabel("")
            _ax.set_ylabel(
                "Null-corrected score" if (_j % _NCOLS) == 0 else "",
                fontsize=7,
            )
            _ax.tick_params(axis="x", labelsize=6, rotation=35)
            for _tick in _ax.get_xticklabels():
                _tick.set_ha("right")
            _ax.tick_params(axis="y", labelsize=6)

        for _j in range(len(_METRICS), _NROWS * _NCOLS):
            _axes[_j // _NCOLS, _j % _NCOLS].set_axis_off()

        _handles = [
            _DsGdPatch(
                facecolor=_MANIP_COLORS[_m], edgecolor="#333333", linewidth=0.6
            )
            for _m in _MANIPS
        ]
        _fig.legend(
            _handles,
            [_MANIP_LABELS[_m] for _m in _MANIPS],
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=7,
            bbox_to_anchor=(0.5, 1.02),
        )
        _fig.suptitle(title + harsh_note, fontsize=9, y=1.05)
        _fig.tight_layout()
        return _fig

    def _diff_box_figure(diff_frame, title, *, harsh_note=""):
        _fig, _axes = plt.subplots(
            _NROWS,
            _NCOLS,
            figsize=(9.2, 3.1 * _NROWS),
            sharey=True,
            facecolor="white",
            squeeze=False,
        )
        _positions = np.arange(len(MODELS))
        _labels = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
        _rng = np.random.default_rng(31)

        for _j, _metric in enumerate(_METRICS):
            _ax = _axes[_j // _NCOLS, _j % _NCOLS]
            _panel = diff_frame[diff_frame["canonical"].astype(str).eq(_metric)]
            _data = [
                _panel[_panel["model"].eq(_model)]["diff"].dropna().to_numpy(float)
                for _model in MODELS
            ]
            _boxes = _ax.boxplot(
                _data,
                positions=_positions,
                widths=0.55,
                patch_artist=True,
                showfliers=False,
                showmeans=True,
                meanprops={
                    "marker": "D",
                    "markerfacecolor": "black",
                    "markeredgecolor": "white",
                    "markeredgewidth": 0.4,
                    "markersize": 3.8,
                },
                medianprops={"color": "#222222", "linewidth": 1.0},
                whiskerprops={"color": "#555555", "linewidth": 0.8},
                capprops={"color": "#555555", "linewidth": 0.8},
            )
            for _i, (_model, _box, _values) in enumerate(
                zip(MODELS, _boxes["boxes"], _data)
            ):
                _is_hl = _model == _HIGHLIGHT
                _box.set_facecolor(MODEL_PALETTE[_model])
                _box.set_alpha(0.28 if _is_hl else 0.20)
                _box.set_edgecolor(
                    "#B10026" if _is_hl else MODEL_PALETTE[_model]
                )
                _box.set_linewidth(2.0 if _is_hl else 1.0)
                if _values.size:
                    _jitter = _rng.uniform(-0.14, 0.14, size=_values.size)
                    _ax.scatter(
                        np.full(_values.size, _i) + _jitter,
                        _values,
                        s=12 if _is_hl else 8,
                        marker=MODEL_FIGURE_STYLES[_model]["marker"],
                        color=MODEL_PALETTE[_model],
                        edgecolors="white",
                        linewidths=0.25,
                        alpha=0.85 if _is_hl else 0.55,
                        zorder=3,
                    )

            _ax.axhline(0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_xticks(_positions)
            _ax.set_xticklabels(_labels, rotation=35, ha="right", fontsize=6)
            _ax.set_title(_metric, fontsize=8)
            _ax.set_xlabel("")
            _ax.set_ylabel(
                "Gene dropout − downsampling" if (_j % _NCOLS) == 0 else "",
                fontsize=7,
            )
            _ax.tick_params(axis="y", labelsize=6)

            # Symmetric pad around the observed diffs
            _all = np.concatenate([_v for _v in _data if _v.size] or [np.array([0.0])])
            _span = float(np.nanmax(np.abs(_all))) if _all.size else 0.2
            _pad = max(0.08, _span * 1.15)
            _ax.set_ylim(-_pad, _pad)

        for _j in range(len(_METRICS), _NROWS * _NCOLS):
            _axes[_j // _NCOLS, _j % _NCOLS].set_axis_off()

        _fig.suptitle(title + harsh_note, fontsize=9, y=1.02)
        _fig.tight_layout()
        return _fig

    # Harsh param labels for subtitle
    _harsh_notes = []
    for _manip in _MANIPS:
        _mframe = _sub[_sub["intervention_name"].eq(_manip)]
        _rates = sorted(
            {float(_v) for _v in _mframe["param_value"].dropna().to_numpy(float)}
        )
        if not _rates:
            continue
        _hp = _rates[0] if _manip == "downsample" else _rates[-1]
        _harsh_notes.append(f"{_MANIP_LABELS[_manip]}={_hp:g}")
    _harsh_note = "  (" + ", ".join(_harsh_notes) + ")" if _harsh_notes else ""

    fig_ds_gd_avg = _paired_box_figure(
        _avg_df,
        "Downsampling vs gene dropout — averaged across strengths",
    )
    fig_ds_gd_harsh = _paired_box_figure(
        _harsh_df,
        "Downsampling vs gene dropout — harshest setting",
        harsh_note=_harsh_note,
    )
    fig_ds_gd_diff_avg = _diff_box_figure(
        _paired_diff(_avg_df),
        "Paired difference (gene dropout − downsampling) — averaged strengths",
    )
    fig_ds_gd_diff_harsh = _diff_box_figure(
        _paired_diff(_harsh_df),
        "Paired difference (gene dropout − downsampling) — harshest setting",
        harsh_note=_harsh_note,
    )
    mo.vstack(
        [
            fig_ds_gd_avg,
            fig_ds_gd_harsh,
            fig_ds_gd_diff_avg,
            fig_ds_gd_diff_harsh,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Poisson resampling vs gene dropout — paired boxes

    Same layout as above with **Poisson resampling** as the count-noise baseline:
    strength-averaged and harshest setting (most Poisson iterations / highest
    dropout rate), plus paired differences (gene dropout − Poisson resampling).
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    long,
    mo,
    np,
    pd,
    plt,
):
    import seaborn as _sns_pr_gd
    from matplotlib.patches import Patch as _PrGdPatch

    _MANIPS = ("poisson_resampling", "gene_dropout")
    _MANIP_LABELS = {
        "poisson_resampling": "Poisson resampling",
        "gene_dropout": "Gene dropout",
    }
    _MANIP_COLORS = {
        "poisson_resampling": "#A1D99B",
        "gene_dropout": "#08519C",
    }
    _METRICS = tuple(CANONICAL_ORDER)
    _HIGHLIGHT = "scconcept"
    _NCOLS = 2
    _NROWS = int(np.ceil(len(_METRICS) / _NCOLS))

    _sub = long[
        long["intervention_name"].astype(str).isin(_MANIPS)
        & long["canonical"].astype(str).isin(_METRICS)
    ].copy()
    _sub["param_value"] = pd.to_numeric(_sub["param_value"], errors="coerce")

    # Strength-averaged score per dataset × model × manip × metric
    _avg_df = (
        _sub.groupby(
            ["dataset", "model", "intervention_name", "canonical"],
            observed=True,
            as_index=False,
        )
        .agg(score=("null_corr", "mean"))
        .assign(setting="average")
    )

    # Harshest setting: most Poisson iterations / highest dropout rate
    _harsh_rows = []
    for _manip in _MANIPS:
        _mframe = _sub[_sub["intervention_name"].eq(_manip)]
        _rates = sorted(
            {float(_v) for _v in _mframe["param_value"].dropna().to_numpy(float)}
        )
        if not _rates:
            continue
        _harsh_p = _rates[-1]
        _hit = _mframe[np.isclose(_mframe["param_value"].to_numpy(float), _harsh_p)]
        _harsh_rows.append(
            _hit.groupby(
                ["dataset", "model", "intervention_name", "canonical"],
                observed=True,
                as_index=False,
            )
            .agg(score=("null_corr", "mean"))
            .assign(setting="harsh", harsh_param=_harsh_p)
        )
    _harsh_df = (
        pd.concat(_harsh_rows, ignore_index=True) if _harsh_rows else _avg_df.iloc[0:0]
    )

    def _paired_diff(frame):
        _wide = frame.pivot_table(
            index=["dataset", "model", "canonical"],
            columns="intervention_name",
            values="score",
            aggfunc="first",
        ).reset_index()
        if not {"poisson_resampling", "gene_dropout"}.issubset(_wide.columns):
            return pd.DataFrame(columns=["dataset", "model", "canonical", "diff"])
        _wide["diff"] = _wide["gene_dropout"] - _wide["poisson_resampling"]
        return _wide.dropna(subset=["diff"])

    def _paired_box_figure(frame, title, *, harsh_note=""):
        _fig, _axes = plt.subplots(
            _NROWS,
            _NCOLS,
            figsize=(9.2, 3.1 * _NROWS),
            sharey=True,
            facecolor="white",
            squeeze=False,
        )
        _plot = frame.copy()
        _plot["model_display"] = _plot["model"].map(MODEL_DISPLAY_NAMES)
        _plot["manip_label"] = _plot["intervention_name"].map(_MANIP_LABELS)
        _model_order = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
        _hue_order = [_MANIP_LABELS[_m] for _m in _MANIPS]
        _palette = {_MANIP_LABELS[_m]: _MANIP_COLORS[_m] for _m in _MANIPS}

        for _j, _metric in enumerate(_METRICS):
            _ax = _axes[_j // _NCOLS, _j % _NCOLS]
            _panel = _plot[_plot["canonical"].astype(str).eq(_metric)]
            if _panel.empty:
                _ax.set_axis_off()
                continue
            _sns_pr_gd.boxplot(
                data=_panel,
                x="model_display",
                y="score",
                hue="manip_label",
                order=_model_order,
                hue_order=_hue_order,
                palette=_palette,
                dodge=True,
                width=0.7,
                fliersize=0,
                linewidth=0.9,
                ax=_ax,
            )
            _sns_pr_gd.stripplot(
                data=_panel,
                x="model_display",
                y="score",
                hue="manip_label",
                order=_model_order,
                hue_order=_hue_order,
                palette=_palette,
                dodge=True,
                size=2.4,
                alpha=0.42,
                jitter=0.12,
                linewidth=0,
                ax=_ax,
                legend=False,
            )
            _leg = _ax.get_legend()
            if _leg is not None:
                _leg.remove()

            _hl_idx = list(MODELS).index(_HIGHLIGHT)
            _ax.axvspan(
                _hl_idx - 0.45,
                _hl_idx + 0.45,
                color="#B10026",
                alpha=0.06,
                zorder=0,
            )
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_title(_metric, fontsize=8)
            _ax.set_xlabel("")
            _ax.set_ylabel(
                "Metric value" if (_j % _NCOLS) == 0 else "",
                fontsize=7,
            )
            _ax.tick_params(axis="x", labelsize=6, rotation=35)
            for _tick in _ax.get_xticklabels():
                _tick.set_ha("right")
            _ax.tick_params(axis="y", labelsize=6)

        for _j in range(len(_METRICS), _NROWS * _NCOLS):
            _axes[_j // _NCOLS, _j % _NCOLS].set_axis_off()

        _handles = [
            _PrGdPatch(
                facecolor=_MANIP_COLORS[_m], edgecolor="#333333", linewidth=0.6
            )
            for _m in _MANIPS
        ]
        _fig.legend(
            _handles,
            [_MANIP_LABELS[_m] for _m in _MANIPS],
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=7,
            bbox_to_anchor=(0.5, 1.02),
        )
        _fig.suptitle(title + harsh_note, fontsize=9, y=1.05)
        _fig.tight_layout()
        return _fig

    def _diff_box_figure(diff_frame, title, *, harsh_note=""):
        _fig, _axes = plt.subplots(
            _NROWS,
            _NCOLS,
            figsize=(9.2, 3.1 * _NROWS),
            sharey=True,
            facecolor="white",
            squeeze=False,
        )
        _positions = np.arange(len(MODELS))
        _labels = [MODEL_DISPLAY_NAMES[_m] for _m in MODELS]
        _rng = np.random.default_rng(31)

        for _j, _metric in enumerate(_METRICS):
            _ax = _axes[_j // _NCOLS, _j % _NCOLS]
            _panel = diff_frame[diff_frame["canonical"].astype(str).eq(_metric)]
            _data = [
                _panel[_panel["model"].eq(_model)]["diff"].dropna().to_numpy(float)
                for _model in MODELS
            ]
            _boxes = _ax.boxplot(
                _data,
                positions=_positions,
                widths=0.55,
                patch_artist=True,
                showfliers=False,
                showmeans=True,
                meanprops={
                    "marker": "D",
                    "markerfacecolor": "black",
                    "markeredgecolor": "white",
                    "markeredgewidth": 0.4,
                    "markersize": 3.8,
                },
                medianprops={"color": "#222222", "linewidth": 1.0},
                whiskerprops={"color": "#555555", "linewidth": 0.8},
                capprops={"color": "#555555", "linewidth": 0.8},
            )
            for _i, (_model, _box, _values) in enumerate(
                zip(MODELS, _boxes["boxes"], _data)
            ):
                _is_hl = _model == _HIGHLIGHT
                _box.set_facecolor(MODEL_PALETTE[_model])
                _box.set_alpha(0.28 if _is_hl else 0.20)
                _box.set_edgecolor(
                    "#B10026" if _is_hl else MODEL_PALETTE[_model]
                )
                _box.set_linewidth(2.0 if _is_hl else 1.0)
                if _values.size:
                    _jitter = _rng.uniform(-0.14, 0.14, size=_values.size)
                    _ax.scatter(
                        np.full(_values.size, _i) + _jitter,
                        _values,
                        s=12 if _is_hl else 8,
                        marker=MODEL_FIGURE_STYLES[_model]["marker"],
                        color=MODEL_PALETTE[_model],
                        edgecolors="white",
                        linewidths=0.25,
                        alpha=0.85 if _is_hl else 0.55,
                        zorder=3,
                    )

            _ax.axhline(0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_xticks(_positions)
            _ax.set_xticklabels(_labels, rotation=35, ha="right", fontsize=6)
            _ax.set_title(_metric, fontsize=8)
            _ax.set_xlabel("")
            _ax.set_ylabel(
                "Gene dropout − Poisson resampling" if (_j % _NCOLS) == 0 else "",
                fontsize=7,
            )
            _ax.tick_params(axis="y", labelsize=6)

            _all = np.concatenate([_v for _v in _data if _v.size] or [np.array([0.0])])
            _span = float(np.nanmax(np.abs(_all))) if _all.size else 0.2
            _pad = max(0.08, _span * 1.15)
            _ax.set_ylim(-_pad, _pad)

        for _j in range(len(_METRICS), _NROWS * _NCOLS):
            _axes[_j // _NCOLS, _j % _NCOLS].set_axis_off()

        _fig.suptitle(title + harsh_note, fontsize=9, y=1.02)
        _fig.tight_layout()
        return _fig

    _harsh_notes = []
    for _manip in _MANIPS:
        _mframe = _sub[_sub["intervention_name"].eq(_manip)]
        _rates = sorted(
            {float(_v) for _v in _mframe["param_value"].dropna().to_numpy(float)}
        )
        if not _rates:
            continue
        _harsh_notes.append(f"{_MANIP_LABELS[_manip]}={_rates[-1]:g}")
    _harsh_note = "  (" + ", ".join(_harsh_notes) + ")" if _harsh_notes else ""

    fig_pr_gd_avg = _paired_box_figure(
        _avg_df,
        "Poisson resampling vs gene dropout — averaged across strengths",
    )
    fig_pr_gd_harsh = _paired_box_figure(
        _harsh_df,
        "Poisson resampling vs gene dropout",
        harsh_note=_harsh_note,
    )
    mo.vstack(
        [
            fig_pr_gd_avg,
            fig_pr_gd_harsh,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Publication figure — Global RNX, Poisson resampling vs gene dropout (harshest)

    Single panel at 9 cm (75% of the 12 cm models width) with Arial 6 pt ticks.
    Full (labelled) and bare versions; the bare version is exported to
    `figures/models-in-depth/`.
    """)
    return


@app.cell
def _(
    FIGURE_MODELS_DIR,
    FIGURE_MODELS_TICK_FONT_SIZE,
    FIGURE_MODELS_WIDTH_MM,
    MODELS,
    MODEL_DISPLAY_NAMES,
    apply_metric_ylim,
    apply_y_grid,
    long,
    mo,
    np,
    pd,
    plt,
):
    import xml.etree.ElementTree as _PubET
    from matplotlib.patches import Patch as _PubPatch
    from scipy.stats import wilcoxon as _wilcoxon

    _METRIC = "Global RNX"
    _MANIPS = ("poisson_resampling", "gene_dropout")
    _MANIP_LABELS = {
        "poisson_resampling": "Poisson resampling",
        "gene_dropout": "Gene dropout",
    }
    _MANIP_COLORS = {
        "poisson_resampling": "#A1D99B",
        "gene_dropout": "#08519C",
    }
    _tick_fs = FIGURE_MODELS_TICK_FONT_SIZE
    _width_mm = FIGURE_MODELS_WIDTH_MM * 0.75
    _width_in = _width_mm / 25.4
    # Keep the original (12 cm-based) height so only the width shrinks.
    _height_in = (FIGURE_MODELS_WIDTH_MM / 25.4) * 0.42

    _sub = long[
        long["intervention_name"].astype(str).isin(_MANIPS)
        & long["canonical"].astype(str).eq(_METRIC)
    ].copy()
    _sub["param_value"] = pd.to_numeric(_sub["param_value"], errors="coerce")

    # Harshest setting for both: most Poisson iterations / highest dropout rate
    _harsh_frames = []
    _harsh_params = {}
    for _manip in _MANIPS:
        _mframe = _sub[_sub["intervention_name"].eq(_manip)]
        _rates = sorted(
            {float(_v) for _v in _mframe["param_value"].dropna().to_numpy(float)}
        )
        if not _rates:
            continue
        _harsh_params[_manip] = _rates[-1]
        _hit = _mframe[np.isclose(_mframe["param_value"].to_numpy(float), _rates[-1])]
        _harsh_frames.append(
            _hit.groupby(
                ["dataset", "model", "intervention_name"],
                observed=True,
                as_index=False,
            ).agg(score=("null_corr", "mean"))
        )
    _harsh = (
        pd.concat(_harsh_frames, ignore_index=True)
        if _harsh_frames
        else pd.DataFrame(columns=["dataset", "model", "intervention_name", "score"])
    )

    _positions = np.arange(len(MODELS))
    _offset = 0.19
    _box_w = 0.32
    _HIGHLIGHT = "scconcept"
    _hl_idx = list(MODELS).index(_HIGHLIGHT)

    def _bh_fdr(p_values: np.ndarray) -> np.ndarray:
        _p = np.asarray(p_values, dtype=float)
        _q = np.full_like(_p, np.nan)
        _finite = np.isfinite(_p)
        if not _finite.any():
            return _q
        _vals = _p[_finite]
        _order = np.argsort(_vals)
        _m = _vals.size
        _adj = np.empty(_m, dtype=float)
        _prev = 1.0
        for _rank in range(_m - 1, -1, -1):
            _idx = _order[_rank]
            _adj[_idx] = min(_prev, _vals[_idx] * _m / (_rank + 1))
            _prev = _adj[_idx]
        _q[_finite] = np.clip(_adj, 0.0, 1.0)
        return _q

    def _diff_direction(median_diff: float) -> str:
        if not np.isfinite(median_diff):
            return "—"
        if median_diff > 0:
            return "GD > Poisson"
        if median_diff < 0:
            return "GD < Poisson"
        return "≈ tie"

    _pair_wide = (
        _harsh.pivot_table(
            index=["dataset", "model"],
            columns="intervention_name",
            values="score",
            aggfunc="first",
        )
        .reset_index()
        .dropna(subset=list(_MANIPS))
    )
    _pair_rows = []
    for _model in MODELS:
        _panel = _pair_wide[_pair_wide["model"].eq(_model)]
        _n = len(_panel)
        _median_poisson = (
            float(np.median(_panel["poisson_resampling"])) if _n else np.nan
        )
        _median_gene = (
            float(np.median(_panel["gene_dropout"])) if _n else np.nan
        )
        _diff = (
            _panel["gene_dropout"].to_numpy(float)
            - _panel["poisson_resampling"].to_numpy(float)
        )
        _median_diff = float(np.median(_diff)) if _n else np.nan
        _pct_change = (
            100.0 * (_median_gene - _median_poisson) / _median_poisson
            if (_n and np.isfinite(_median_poisson) and abs(_median_poisson) > 1e-12)
            else np.nan
        )
        if _n < 3:
            _p = np.nan
        elif np.allclose(_diff, 0.0):
            _p = 1.0
        else:
            try:
                _p = float(
                    _wilcoxon(_diff, alternative="two-sided", zero_method="wilcox").pvalue
                )
            except ValueError:
                _p = np.nan
        _pair_rows.append(
            {
                "model": _model,
                "model_display": MODEL_DISPLAY_NAMES[_model],
                "n_pairs": _n,
                "median_poisson": _median_poisson,
                "median_gene_dropout": _median_gene,
                "pct_change_gene_vs_poisson": _pct_change,
                "median_diff": _median_diff,
                "direction": _diff_direction(_median_diff),
                "p_value": _p,
            }
        )
    pub_pair_tests = pd.DataFrame(_pair_rows)
    pub_pair_tests["q_value"] = _bh_fdr(pub_pair_tests["p_value"].to_numpy(float))
    pub_pair_tests["significant"] = pub_pair_tests["q_value"] < 0.05
    pub_pair_tests["sig_stars"] = pub_pair_tests["q_value"].map(
        lambda _q: "***"
        if np.isfinite(_q) and _q < 0.001
        else "**"
        if np.isfinite(_q) and _q < 0.01
        else "*"
        if np.isfinite(_q) and _q < 0.05
        else ""
    )

    def _add_signif_brackets(ax, pair_tests: pd.DataFrame) -> None:
        _ymin, _ymax = ax.get_ylim()
        _span = _ymax - _ymin
        _tick_h = 0.012 * _span
        for _row in pair_tests.itertuples(index=False):
            if not _row.significant:
                continue
            _i = list(MODELS).index(_row.model)
            _x1 = _positions[_i] - _offset
            _x2 = _positions[_i] + _offset
            _y0 = _ymax - 0.06 * _span
            ax.plot(
                [_x1, _x1, _x2, _x2],
                [_y0, _y0 + _tick_h, _y0 + _tick_h, _y0],
                color="#222222",
                linewidth=0.7,
                clip_on=False,
                zorder=4,
            )
            ax.text(
                (_x1 + _x2) / 2.0,
                _y0 + _tick_h,
                _row.sig_stars,
                ha="center",
                va="bottom",
                fontsize=_tick_fs,
                color="#222222",
                clip_on=False,
                zorder=5,
            )

    def _draw_pub_panel(ax, *, bare: bool, pair_tests: pd.DataFrame) -> None:
        _rng = np.random.default_rng(7)
        ax.axvspan(
            _hl_idx - 0.45,
            _hl_idx + 0.45,
            color="#B10026",
            alpha=0.06,
            zorder=0,
        )
        for _k, _manip in enumerate(_MANIPS):
            _shift = -_offset if _k == 0 else _offset
            _data = [
                _harsh[
                    _harsh["model"].eq(_model)
                    & _harsh["intervention_name"].eq(_manip)
                ]["score"]
                .dropna()
                .to_numpy(float)
                for _model in MODELS
            ]
            _boxes = ax.boxplot(
                _data,
                positions=_positions + _shift,
                widths=_box_w,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#222222", "linewidth": 0.8},
                whiskerprops={"color": "#555555", "linewidth": 0.6},
                capprops={"color": "#555555", "linewidth": 0.6},
                boxprops={"linewidth": 0.6},
            )
            for _i, _box in enumerate(_boxes["boxes"]):
                _is_hl = MODELS[_i] == _HIGHLIGHT
                _box.set_facecolor(_MANIP_COLORS[_manip])
                _box.set_edgecolor("#B10026" if _is_hl else "#333333")
                _box.set_linewidth(1.4 if _is_hl else 0.6)
                _box.set_alpha(0.85)
            for _i, _values in enumerate(_data):
                if not _values.size:
                    continue
                _jitter = _rng.uniform(-0.07, 0.07, size=_values.size)
                ax.scatter(
                    np.full(_values.size, _positions[_i] + _shift) + _jitter,
                    _values,
                    s=2.5,
                    color="#333333",
                    alpha=0.45,
                    linewidths=0,
                    zorder=3,
                )

        apply_metric_ylim(ax)
        apply_y_grid(ax)
        _add_signif_brackets(ax, pair_tests)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        ax.set_xticks(_positions)
        ax.set_xlabel("")
        ax.set_title("")
        if bare:
            ax.set_xticklabels([])
            ax.set_ylabel("")
            ax.tick_params(
                axis="x", length=3, pad=2, bottom=True, labelbottom=False
            )
            ax.tick_params(
                axis="y", length=3, pad=2, left=True, labelsize=_tick_fs
            )
        else:
            ax.set_xticklabels(
                [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                fontsize=_tick_fs,
            )
            ax.set_ylabel(f"Null-corr {_METRIC}", fontsize=_tick_fs)
            ax.set_title(
                f"{_METRIC} at harshest setting "
                f"(Poisson={_harsh_params.get('poisson_resampling', float('nan')):g} "
                f"iterations, dropout="
                f"{_harsh_params.get('gene_dropout', float('nan')):g})",
                fontsize=_tick_fs + 1,
                pad=3,
            )
            ax.tick_params(axis="both", length=3, pad=2, labelsize=_tick_fs)

    def _add_pub_legend(ax) -> None:
        ax.legend(
            handles=[
                _PubPatch(
                    facecolor=_MANIP_COLORS[_m],
                    edgecolor="#333333",
                    linewidth=0.6,
                    label=_MANIP_LABELS[_m],
                )
                for _m in _MANIPS
            ],
            loc="lower right",
            frameon=False,
            handlelength=1.2,
            handletextpad=0.35,
            labelspacing=0.3,
            borderaxespad=0.4,
            prop={"family": "sans-serif", "size": _tick_fs},
        )

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        tree = _PubET.parse(svg_path)
        root = tree.getroot()
        view_box = root.get("viewBox")
        if not view_box:
            return
        _x, _y, view_width, view_height = (float(value) for value in view_box.split())
        root.set("width", f"{width_mm}mm")
        root.set("height", f"{width_mm * view_height / view_width}mm")
        tree.write(svg_path)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )

    fig_pub_gd_pr, _ax_pub = plt.subplots(
        figsize=(_width_in, _height_in), facecolor="white"
    )
    _draw_pub_panel(_ax_pub, bare=False, pair_tests=pub_pair_tests)
    _add_pub_legend(_ax_pub)
    fig_pub_gd_pr.subplots_adjust(left=0.07, right=0.995, bottom=0.16, top=0.90)

    fig_pub_gd_pr_bare, _ax_pub_bare = plt.subplots(
        figsize=(_width_in, _height_in), facecolor="white"
    )
    _draw_pub_panel(_ax_pub_bare, bare=True, pair_tests=pub_pair_tests)
    _add_pub_legend(_ax_pub_bare)
    fig_pub_gd_pr_bare.subplots_adjust(
        left=0.06, right=0.995, bottom=0.06, top=0.99
    )

    FIGURE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _pub_svg = (
        FIGURE_MODELS_DIR / "global_rnx_poisson_vs_dropout_harsh_bare"
    ).with_suffix(".svg")
    fig_pub_gd_pr_bare.savefig(
        _pub_svg,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor=fig_pub_gd_pr_bare.get_facecolor(),
    )
    _set_svg_width_mm(_pub_svg, _width_mm)

    pub_pair_table = pub_pair_tests.assign(
        median_diff=lambda d: d["median_diff"].round(4),
        significant=lambda d: d["significant"].map(lambda _v: "yes" if _v else "no"),
        median_poisson=lambda d: d["median_poisson"].map(
            lambda _v: round(float(_v), 4) if np.isfinite(_v) else np.nan
        ),
        median_gene_dropout=lambda d: d["median_gene_dropout"].map(
            lambda _v: round(float(_v), 4) if np.isfinite(_v) else np.nan
        ),
        p_value=lambda d: d["p_value"].map(
            lambda _p: f"{_p:.6f}" if np.isfinite(_p) else "—"
        ),
        q_value=lambda d: d["q_value"].map(
            lambda _q: f"{_q:.6f}" if np.isfinite(_q) else "—"
        ),
    )[
        [
            "model_display",
            "n_pairs",
            "median_diff",
            "direction",
            "sig_stars",
            "significant",
            "p_value",
            "q_value",
        ]
    ].rename(
        columns={
            "model_display": "Model",
            "n_pairs": "n",
            "median_diff": "Median Δ (GD−Poisson)",
            "direction": "Direction",
            "sig_stars": "Stars",
            "significant": "Significant (q<0.05)",
            "p_value": "p",
            "q_value": "q (BH)",
        }
    )

    mo.vstack(
        [
            fig_pub_gd_pr,
            fig_pub_gd_pr_bare,
            mo.md(
                "**Per-model paired Wilcoxon signed-rank** on null-corrected Global RNX "
                f"(Δ = gene dropout − Poisson resampling; harshest setting). "
                "Six independent two-sided tests; BH FDR across models. "
                "Direction is descriptive (sign of median Δ); brackets mark q < 0.05. "
                "Stars: * q < 0.05, ** q < 0.01, *** q < 0.001."
            ),
            pub_pair_table,
            mo.md(
                "#### Median by manipulation (harshest setting)\n\n"
                "| Model | median Poisson | median Gene dropout | %Δ (GD vs Poisson) |\n"
                "|---|---:|---:|---:|\n"
                + "\n".join(
                    [
                        "|".join(
                            [
                                MODEL_DISPLAY_NAMES[_m],
                                (
                                    f"{float(_r['median_poisson']):.4f}"
                                    if np.isfinite(_r["median_poisson"])
                                    else "—"
                                ),
                                (
                                    f"{float(_r['median_gene_dropout']):.4f}"
                                    if np.isfinite(_r["median_gene_dropout"])
                                    else "—"
                                ),
                                (
                                    f"{float(_r['pct_change_gene_vs_poisson']):+.1f}%"
                                    if np.isfinite(_r["pct_change_gene_vs_poisson"])
                                    else "—"
                                ),
                            ]
                        )
                        for _m in MODELS
                        for _r in [
                            pub_pair_tests.loc[
                                pub_pair_tests["model"].eq(_m),
                                :,
                            ].iloc[0].to_dict()
                        ]
                    ]
                )
                + "\n\n"
                "_%Δ computed as_ `100 * (median(GD) - median(Poisson)) / median(Poisson)`."
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Descriptor associations — heatmap + scatter grids

    Spearman ρ of score vs **geo/Euclidean**, **read depth**, and **n cell types**
    (models × manips), backed by metric × manipulation scatter grids for focus models.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FOCUS_MODELS,
    MODEL_DISPLAY_NAMES,
    avg,
    corr_heatmap,
    metric_manip_scatter_grid,
    mo,
    spearman_model_manip,
):
    _DESCS = [
        ("geo_eucl_ratio", "geo / Euclidean", False),
        ("mean_total_counts", "read depth", True),
        ("n_cell_types", "n cell types", False),
    ]
    _blocks = []
    for _col, _lab, _log_x in _DESCS:
        _blocks.append(mo.md(f"## Descriptor: {_lab}"))
        for _metric in CANONICAL_ORDER:
            _mat, _pmat = spearman_model_manip(avg, _metric, _col)
            _blocks.append(
                corr_heatmap(
                    _mat,
                    f"Spearman ρ({_metric}, {_lab}) — models × manips",
                    vmin=-1,
                    vmax=1,
                    cmap="RdBu_r",
                    pvalues=_pmat,
                )
            )
        _blocks.append(
            mo.md(
                f"### Scatter grids vs {_lab} (metric × manipulation) for focus models"
            )
        )
        for _model in FOCUS_MODELS:
            _frame = avg[avg["model"].eq(_model)]
            _blocks.append(
                metric_manip_scatter_grid(
                    _frame,
                    _col,
                    _lab + (" (log)" if _log_x else ""),
                    f"{MODEL_DISPLAY_NAMES[_model]} — score vs {_lab}",
                    y_col="score",
                    log_x=_log_x,
                )
            )
    mo.vstack(_blocks)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Score vs geo / Euclidean — forest plot (Spearman)

    Compact alternative to the per-metric heatmaps: one row per model (ordered by
    mean ρ), four points per model coloured by manipulation, faceted horizontally
    by metric. Vertical line at ρ = 0.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    avg,
    np,
    plt,
    spearman_model_manip,
):
    from matplotlib.lines import Line2D as _ForestLine2D

    _DESC_COL = "geo_eucl_ratio"
    _MANIP_LABELS = [MANIPULATION_DISPLAY_NAMES[_m] for _m in MANIPULATION_ORDER]
    _MANIP_PALETTE = {
        "Downsampling": "#4C78A8",
        "Gene Dropout": "#F58518",
        "Poisson Resampling": "#54A24B",
        "Local Smoothing": "#B279A2",
    }
    _MANIP_MARKERS = {
        "Downsampling": "o",
        "Gene Dropout": "s",
        "Poisson Resampling": "D",
        "Local Smoothing": "^",
    }

    # Spearman ρ per metric: rows = model display, cols = manip display
    _rho_by_metric = {
        _metric: spearman_model_manip(avg, _metric, _DESC_COL)[0]
        for _metric in CANONICAL_ORDER
    }

    # Order models by mean ρ across all metrics and manipulations
    _model_means = {}
    for _m in MODELS:
        _disp = MODEL_DISPLAY_NAMES[_m]
        _vals = [
            float(_rho_by_metric[_metric].loc[_disp, _manip])
            for _metric in CANONICAL_ORDER
            for _manip in _MANIP_LABELS
            if _disp in _rho_by_metric[_metric].index
        ]
        _vals = [_v for _v in _vals if np.isfinite(_v)]
        _model_means[_disp] = float(np.mean(_vals)) if _vals else np.nan
    _ordered = sorted(
        (MODEL_DISPLAY_NAMES[_m] for _m in MODELS),
        key=lambda d: (np.isnan(_model_means[d]), _model_means[d]),
    )
    _y_pos = {d: _i for _i, d in enumerate(_ordered)}

    fig_geo_forest, _axes_forest = plt.subplots(
        1,
        len(CANONICAL_ORDER),
        figsize=(11.0, 2.8),
        sharey=True,
        facecolor="white",
        squeeze=False,
    )
    _axes_forest = _axes_forest[0]
    _dodge = np.linspace(-0.24, 0.24, len(_MANIP_LABELS))

    for _c, _metric in enumerate(CANONICAL_ORDER):
        _ax = _axes_forest[_c]
        _mat = _rho_by_metric[_metric]
        _ax.axvline(0, color="#777777", linestyle="--", linewidth=0.9, zorder=1)
        for _k, _manip in enumerate(_MANIP_LABELS):
            for _disp in _ordered:
                if _disp not in _mat.index:
                    continue
                _val = float(_mat.loc[_disp, _manip])
                if not np.isfinite(_val):
                    continue
                _ax.scatter(
                    _val,
                    _y_pos[_disp] + _dodge[_k],
                    s=26,
                    marker=_MANIP_MARKERS[_manip],
                    color=_MANIP_PALETTE[_manip],
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=3,
                )
        _ax.set_xlim(-0.8, 0.5)
        _ax.set_ylim(-0.6, len(_ordered) - 0.4)
        _ax.set_yticks(range(len(_ordered)))
        _ax.set_yticklabels(_ordered if _c == 0 else [], fontsize=7)
        _ax.set_title(_metric, fontsize=8)
        _ax.set_xlabel("Spearman ρ", fontsize=7)
        _ax.tick_params(axis="x", labelsize=6)
        _ax.xaxis.grid(True, linestyle="-", linewidth=0.6, color="#E4E4E4")
        _ax.yaxis.grid(False)
        _ax.set_axisbelow(True)
        _ax.spines[["top", "right"]].set_visible(False)

    _handles = [
        _ForestLine2D(
            [0],
            [0],
            marker=_MANIP_MARKERS[_manip],
            color=_MANIP_PALETTE[_manip],
            markeredgecolor="white",
            markeredgewidth=0.4,
            linestyle="",
            markersize=6,
            label=_manip,
        )
        for _manip in _MANIP_LABELS
    ]
    fig_geo_forest.legend(
        handles=_handles,
        loc="upper center",
        ncol=len(_MANIP_LABELS),
        frameon=False,
        fontsize=7,
        bbox_to_anchor=(0.5, 1.08),
    )
    fig_geo_forest.suptitle(
        "Spearman ρ(score, geo / Euclidean) by model and manipulation",
        fontsize=9,
        y=1.16,
    )
    fig_geo_forest.tight_layout()
    fig_geo_forest
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Score vs geo / Euclidean — Pearson

    Same models × manips layout as above, but Pearson *r* instead of Spearman ρ
    against geo/Euclidean ratio — one heatmap per metric.
    """)
    return


@app.cell
def _(CANONICAL_ORDER, avg, corr_heatmap, corr_model_manip, mo):
    _blocks = []
    for _metric in CANONICAL_ORDER:
        _mat_p, _pmat_p = corr_model_manip(
            avg, _metric, "geo_eucl_ratio", method="pearson"
        )
        _blocks.append(
            corr_heatmap(
                _mat_p,
                f"Pearson r({_metric}, geo / Euclidean) — models × manips",
                vmin=-1,
                vmax=1,
                cmap="RdBu_r",
                pvalues=_pmat_p,
            )
        )
    mo.vstack(_blocks)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Metric gaps — Global−Local and DistCorr−Local

    **Opener.** For every *dataset × manipulation × strength*, compute
    **ΔGL = Global RNX − Local RNX** (null-corrected) and box it **per model**.
    A second block averages Local / Global across strengths first (one point per
    dataset × manip). Positive ⇒ global skeleton outruns neighborhoods; negative
    ⇒ the reverse; dashed zero = the two agree.

    Then the deeper sweep-mean view:

    - **ΔGL** and **ΔDL = DistCorr − Local RNX** (DistCorr floors make ΔDL diagnostic)
    - Heatmaps of mean gaps, underlying strips, Local vs Global / DistCorr scatters,
      and gap vs geo / n_types
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### ΔGL per model

    **Top:** one observation per *dataset × manip × strength*.
    **Bottom:** strengths averaged first → one observation per *dataset × manip*.

    Box = IQR with median line, white diamond = mean, whiskers 1.5×IQR.
    Jittered points are the underlying values. Each block has a pooled figure
    then a split-by-manipulation row.
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    apply_y_grid,
    long,
    mo,
    np,
    plt,
):
    _GAP_LAB = "Global − Local RNX  (ΔGL)"

    _rnx = long[
        long["canonical"].isin(("Local RNX", "Global RNX"))
        & long["intervention_name"].isin(MANIPULATION_ORDER)
    ].copy()
    _wide = (
        _rnx.pivot_table(
            index=[
                "dataset",
                "model",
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

    # Average Local / Global across strengths, then take the gap
    _avg = (
        _wide.groupby(
            ["dataset", "model", "intervention_name"],
            observed=True,
            as_index=False,
        )
        .agg(**{"Local RNX": ("Local RNX", "mean"), "Global RNX": ("Global RNX", "mean")})
    )
    _avg["gap_GL"] = _avg["Global RNX"] - _avg["Local RNX"]

    def _model_series(frame):
        return [
            frame[frame["model"].eq(_m)]["gap_GL"].dropna().to_numpy(float)
            for _m in MODELS
        ]

    def _gl_box(ax, frame, rng, point_size=11):
        _series = _model_series(frame)
        _keep = [_i for _i, _s in enumerate(_series) if _s.size]
        if _keep:
            _bp = ax.boxplot(
                [_series[_i] for _i in _keep],
                positions=_keep,
                widths=0.62,
                patch_artist=True,
                showfliers=False,
                showmeans=True,
                medianprops={"color": "#111", "linewidth": 1.3},
                whiskerprops={"color": "#555", "linewidth": 0.9},
                capprops={"color": "#555", "linewidth": 0.9},
                meanprops={
                    "marker": "D",
                    "markerfacecolor": "white",
                    "markeredgecolor": "#111",
                    "markersize": 3.4,
                },
            )
            for _patch, _i in zip(_bp["boxes"], _keep):
                _patch.set_facecolor(MODEL_PALETTE[MODELS[_i]])
                _patch.set_alpha(0.45)
                _patch.set_edgecolor("#333")
                _patch.set_linewidth(0.8)
        for _i in _keep:
            _s = _series[_i]
            _xs = _i + rng.uniform(-0.2, 0.2, size=_s.size)
            ax.scatter(
                _xs,
                _s,
                s=point_size,
                alpha=0.45,
                c=MODEL_PALETTE[MODELS[_i]],
                edgecolors="white",
                linewidths=0.15,
                zorder=3,
            )
        ax.axhline(0.0, color="#333", linestyle="--", linewidth=0.9, zorder=1)
        ax.set_xticks(np.arange(len(MODELS)))
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        apply_y_grid(ax)
        ax.spines[["top", "right"]].set_visible(False)
        return _series

    def _gl_figures(frame, *, title_pooled, title_split, seed, point_size_split=8):
        _all_vals = frame["gap_GL"].to_numpy(float)
        _lo = float(np.nanmin(_all_vals)) if _all_vals.size else -0.5
        _hi = float(np.nanmax(_all_vals)) if _all_vals.size else 0.5
        _pad = 0.06 * max(_hi - _lo, 1e-6)
        _ylim = (_lo - _pad, _hi + 3.0 * _pad)

        fig_p, _ax = plt.subplots(figsize=(6.6, 4.0))
        _pooled = _gl_box(_ax, frame, np.random.default_rng(seed))
        _ax.set_xticklabels(
            [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
            rotation=30,
            ha="right",
            fontsize=7.5,
        )
        _ax.set_ylabel(_GAP_LAB, fontsize=8)
        _ax.set_ylim(*_ylim)
        for _i, _s in enumerate(_pooled):
            if _s.size == 0:
                continue
            _ax.text(
                _i,
                _ylim[1],
                f"{np.median(_s):+.2f}\nn={_s.size}",
                ha="center",
                va="top",
                fontsize=5.8,
                color="#222",
            )
        _ax.set_title(title_pooled, fontsize=9)
        fig_p.tight_layout()

        fig_s, _axes_m = plt.subplots(
            1,
            len(MANIPULATION_ORDER),
            figsize=(2.85 * len(MANIPULATION_ORDER), 3.6),
            sharey=True,
            squeeze=False,
        )
        for _j, _manip in enumerate(MANIPULATION_ORDER):
            _axm = _axes_m[0, _j]
            _gl_box(
                _axm,
                frame[frame["intervention_name"].eq(_manip)],
                np.random.default_rng(seed + 1 + _j),
                point_size=point_size_split,
            )
            _axm.set_xticklabels(
                [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                rotation=45,
                ha="right",
                fontsize=6,
            )
            _axm.set_ylim(*_ylim)
            _axm.set_title(MANIPULATION_DISPLAY_NAMES.get(_manip, _manip), fontsize=8)
            if _j == 0:
                _axm.set_ylabel(_GAP_LAB, fontsize=8)
        fig_s.suptitle(title_split, fontsize=9, y=1.02)
        fig_s.tight_layout()

        _med_lines = []
        for _m, _s in zip(MODELS, _pooled):
            if _s.size == 0:
                continue
            _med_lines.append(
                f"- **{MODEL_DISPLAY_NAMES[_m]}** — median {np.median(_s):+.3f}, "
                f"IQR [{np.percentile(_s, 25):+.2f}, {np.percentile(_s, 75):+.2f}], "
                f"n={_s.size}"
            )
        return fig_p, fig_s, _med_lines

    fig_gl, fig_gl_m, _med_str = _gl_figures(
        _wide,
        title_pooled="ΔGL per model — dataset × manip × strength (median / n)",
        title_split="ΔGL per model, split by manipulation (all strengths)",
        seed=11,
        point_size_split=8,
    )
    fig_gl_avg, fig_gl_avg_m, _med_avg = _gl_figures(
        _avg,
        title_pooled="ΔGL per model — strengths averaged (dataset × manip)",
        title_split="ΔGL per model, split by manipulation (strengths averaged)",
        seed=21,
        point_size_split=11,
    )

    mo.vstack(
        [
            mo.md("#### Per strength"),
            fig_gl,
            fig_gl_m,
            mo.md(
                "**Pooled ΔGL by model** (per dataset × manip × strength)\n\n"
                + "\n".join(_med_str)
            ),
            mo.md("#### Strengths averaged"),
            fig_gl_avg,
            fig_gl_avg_m,
            mo.md(
                "**Pooled ΔGL by model** (per dataset × manip, mean over strengths)\n\n"
                + "\n".join(_med_avg)
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Publication figure — ΔGL per model (strengths averaged)

    Single panel at 7.5 cm × 4 cm with Arial 6 pt ticks. One box per model over
    *dataset × manip* observations (Local / Global RNX averaged across strengths
    first). Full (labelled) and bare versions; the bare version is exported to
    `figures/models-in-depth/`. Geneformer keeps its model colour with a red
    outline / background band.
    """)
    return


@app.cell
def _(
    FIGURE_MODELS_DIR,
    FIGURE_MODELS_TICK_FONT_SIZE,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    apply_y_grid,
    long,
    mo,
    np,
    plt,
):
    import re

    _GAP_LAB = "ΔGL (Global − Local RNX)"
    _tick_fs = FIGURE_MODELS_TICK_FONT_SIZE
    _width_mm = 75.0
    _width_in = _width_mm / 25.4
    _height_in = 40.0 / 25.4

    _HIGHLIGHT = "geneformer"
    _HL_COLOR = "#B10026"
    _hl_idx = list(MODELS).index(_HIGHLIGHT)

    # Local / Global RNX averaged across strengths, then ΔGL per dataset × manip
    _rnx = long[
        long["canonical"].isin(("Local RNX", "Global RNX"))
        & long["intervention_name"].isin(MANIPULATION_ORDER)
    ]
    _wide = (
        _rnx.pivot_table(
            index=["dataset", "model", "intervention_name", "param_value"],
            columns="canonical",
            values="null_corr",
            aggfunc="first",
        )
        .reset_index()
        .dropna(subset=["Local RNX", "Global RNX"])
    )
    _avg = (
        _wide.groupby(
            ["dataset", "model", "intervention_name"], observed=True, as_index=False
        ).agg(
            **{
                "Local RNX": ("Local RNX", "mean"),
                "Global RNX": ("Global RNX", "mean"),
            }
        )
    )
    _avg["gap_GL"] = _avg["Global RNX"] - _avg["Local RNX"]

    _series = [
        _avg[_avg["model"].eq(_m)]["gap_GL"].dropna().to_numpy(float) for _m in MODELS
    ]
    _positions = np.arange(len(MODELS))
    _all_vals = np.concatenate([_s for _s in _series if _s.size]) if any(
        _s.size for _s in _series
    ) else np.array([-0.5, 0.5])
    _lo = float(np.nanmin(_all_vals))
    _hi = float(np.nanmax(_all_vals))
    _pad = 0.08 * max(_hi - _lo, 1e-6)
    _ylim = (_lo - _pad, _hi + _pad)

    def _draw_gl_panel(ax, *, bare: bool) -> None:
        _rng = np.random.default_rng(5)
        ax.axvspan(
            _hl_idx - 0.45, _hl_idx + 0.45, color=_HL_COLOR, alpha=0.06, zorder=0
        )
        _keep = [_i for _i, _s in enumerate(_series) if _s.size]
        _boxes = ax.boxplot(
            [_series[_i] for _i in _keep],
            positions=[_positions[_i] for _i in _keep],
            widths=0.5,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#222222", "linewidth": 0.8},
            whiskerprops={"color": "#555555", "linewidth": 0.6},
            capprops={"color": "#555555", "linewidth": 0.6},
            boxprops={"linewidth": 0.6},
        )
        for _box, _i in zip(_boxes["boxes"], _keep):
            _is_hl = MODELS[_i] == _HIGHLIGHT
            _box.set_facecolor(MODEL_PALETTE[MODELS[_i]])
            _box.set_edgecolor(_HL_COLOR if _is_hl else "#333333")
            _box.set_linewidth(1.4 if _is_hl else 0.6)
            _box.set_alpha(0.55)
        for _i in _keep:
            _values = _series[_i]
            _jitter = _rng.uniform(-0.09, 0.09, size=_values.size)
            ax.scatter(
                np.full(_values.size, _positions[_i]) + _jitter,
                _values,
                s=2.5,
                c=MODEL_PALETTE[MODELS[_i]],
                alpha=0.45,
                linewidths=0,
                zorder=3,
            )
        ax.axhline(0.0, color="#333", linestyle="--", linewidth=0.7, zorder=1)
        apply_y_grid(ax)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(-0.6, len(MODELS) - 0.4)
        ax.set_ylim(*_ylim)
        ax.set_xticks(_positions)
        ax.set_xlabel("")
        ax.set_title("")
        if bare:
            ax.set_xticklabels([])
            ax.set_ylabel("")
            ax.tick_params(axis="x", length=3, pad=2, bottom=True, labelbottom=False)
            ax.tick_params(axis="y", length=3, pad=2, left=True, labelsize=_tick_fs)
        else:
            ax.set_xticklabels(
                [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                rotation=30,
                ha="right",
                fontsize=_tick_fs,
            )
            ax.set_ylabel(_GAP_LAB, fontsize=_tick_fs)
            ax.set_title(
                "ΔGL per model (strengths averaged)", fontsize=_tick_fs + 1, pad=3
            )
            ax.tick_params(axis="both", length=3, pad=2, labelsize=_tick_fs)

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
        """Set physical width without re-parsing SVG (preserves xlink namespaces)."""
        _text = svg_path.read_text(encoding="utf-8")
        _m = re.search(
            r'viewBox="([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)"',
            _text,
        )
        if not _m:
            return
        _view_width = float(_m.group(3))
        _view_height = float(_m.group(4))
        _height_mm = width_mm * _view_height / _view_width
        _text = re.sub(r'width="[^"]+"', f'width="{width_mm}mm"', _text, count=1)
        _text = re.sub(r'height="[^"]+"', f'height="{_height_mm}mm"', _text, count=1)
        svg_path.write_text(_text, encoding="utf-8")

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
            "font.size": _tick_fs,
            "svg.fonttype": "none",
        }
    )

    fig_gl_pub, _ax_gl_pub = plt.subplots(
        figsize=(_width_in, _height_in), facecolor="white"
    )
    _draw_gl_panel(_ax_gl_pub, bare=False)
    fig_gl_pub.subplots_adjust(left=0.14, right=0.995, bottom=0.22, top=0.88)

    fig_gl_pub_bare, _ax_gl_pub_bare = plt.subplots(
        figsize=(_width_in, _height_in), facecolor="white"
    )
    _draw_gl_panel(_ax_gl_pub_bare, bare=True)
    fig_gl_pub_bare.subplots_adjust(left=0.08, right=0.995, bottom=0.06, top=0.99)

    FIGURE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _gl_svg = (
        FIGURE_MODELS_DIR / "gap_gl_per_model_strengths_avg_bare"
    ).with_suffix(".svg")
    fig_gl_pub_bare.savefig(
        _gl_svg,
        format="svg",
        bbox_inches="tight",
        pad_inches=0.02,
        facecolor=fig_gl_pub_bare.get_facecolor(),
    )
    _set_svg_width_mm(_gl_svg, _width_mm)
    mo.vstack([fig_gl_pub, fig_gl_pub_bare])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Sweep-mean gaps — heatmaps and associations

    Below collapses strengths into a per-dataset / model / manipulation mean, then
    adds DistCorr−Local (ΔDL) and the association views.
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    TECH_ORDER,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    corr_heatmap,
    fmt,
    mo,
    np,
    pd,
    plt,
    short_label,
    stats,
):
    _piv = avg.pivot_table(
        index=[
            "dataset",
            "dataset_label",
            "model",
            "model_display",
            "intervention_name",
            "tech_group",
            "n_cell_types",
            "n_cells",
            "geo_eucl_ratio",
        ],
        columns="canonical",
        values="score",
        aggfunc="first",
    ).reset_index()
    for _need in ("Local RNX", "Global RNX", "DistCorr"):
        if _need not in _piv.columns:
            _piv[_need] = np.nan
    gaps = _piv.copy()
    gaps["gap_GL"] = gaps["Global RNX"] - gaps["Local RNX"]
    gaps["gap_DL"] = gaps["DistCorr"] - gaps["Local RNX"]

    _blocks = []

    # Mean gap heatmaps
    for _gcol, _glab in [
        ("gap_GL", "Global − Local RNX"),
        ("gap_DL", "DistCorr − Local RNX"),
    ]:
        _mat = (
            gaps.pivot_table(
                index="model_display",
                columns="intervention_name",
                values=_gcol,
                aggfunc="mean",
            )
            .reindex(index=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
            .reindex(columns=list(MANIPULATION_ORDER))
        )
        _mat.columns = [MANIPULATION_DISPLAY_NAMES[_c] for _c in _mat.columns]
        _blocks.append(mo.md(f"### Mean {_glab}"))
        _blocks.append(
            corr_heatmap(
                _mat,
                f"Mean {_glab} (models × manips)",
                vmin=-0.35,
                vmax=0.35,
                cmap="RdBu_r",
                xtick_rot=25,
            )
        )

    # Underlying strips: one figure per gap, panels = manips
    _rng = np.random.default_rng(5)
    for _gcol, _glab in [
        ("gap_GL", "Global − Local RNX"),
        ("gap_DL", "DistCorr − Local RNX"),
    ]:
        fig_st, _axes_st = plt.subplots(
            1,
            len(MANIPULATION_ORDER),
            figsize=(2.7 * len(MANIPULATION_ORDER), 3.5),
            sharey=True,
            squeeze=False,
        )
        for _j, _manip in enumerate(MANIPULATION_ORDER):
            _ax = _axes_st[0, _j]
            _panel = gaps[gaps["intervention_name"].eq(_manip)]
            for _i, _model in enumerate(MODELS):
                _ys = (
                    _panel[_panel["model"].eq(_model)][_gcol].dropna().to_numpy()
                )
                if _ys.size == 0:
                    continue
                _xs = _i + _rng.uniform(-0.18, 0.18, size=_ys.size)
                _ax.scatter(
                    _xs,
                    _ys,
                    s=11,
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
                    colors="#222",
                    linewidths=1.2,
                    zorder=3,
                )
            _ax.axhline(0, color="#888", linewidth=0.8)
            _ax.set_xticks(range(len(MODELS)))
            _ax.set_xticklabels(
                [MODEL_DISPLAY_NAMES[_m] for _m in MODELS],
                rotation=40,
                ha="right",
                fontsize=6,
            )
            _ax.set_title(MANIPULATION_DISPLAY_NAMES[_manip], fontsize=7.5)
            if _j == 0:
                _ax.set_ylabel(_glab, fontsize=7)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
        fig_st.suptitle(f"Underlying dataset {_glab}", fontsize=9, y=1.02)
        fig_st.tight_layout()
        _blocks.append(fig_st)

    # Local vs Global / DistCorr scatters under DS and SM
    _blocks.append(mo.md("### Local vs Global / DistCorr (scatter grids)"))
    fig_gap_sc, _axes_sc = plt.subplots(2, 2, figsize=(10.0, 8.0), sharex=True, sharey=True)
    for _ri, _manip in enumerate(("downsample", "local_smoothing")):
        _panel = gaps[gaps["intervention_name"].eq(_manip)]
        for _ci, (_ycol, _ylab) in enumerate(
            [("Global RNX", "Global RNX"), ("DistCorr", "DistCorr")]
        ):
            _ax = _axes_sc[_ri, _ci]
            for _model in MODELS:
                _s = _panel[_panel["model"].eq(_model)].dropna(
                    subset=["Local RNX", _ycol]
                )
                _ax.scatter(
                    _s["Local RNX"],
                    _s[_ycol],
                    s=14,
                    alpha=0.6,
                    c=MODEL_PALETTE[_model],
                    label=MODEL_DISPLAY_NAMES[_model],
                    edgecolors="white",
                    linewidths=0.15,
                )
            _ax.plot([0, 1], [0, 1], color="#888", ls="--", lw=0.8)
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_title(
                f"{MANIPULATION_DISPLAY_NAMES[_manip]} — Local vs {_ylab}",
                fontsize=8,
            )
            if _ri == 1:
                _ax.set_xlabel("Local RNX", fontsize=7)
            if _ci == 0:
                _ax.set_ylabel(_ylab, fontsize=7)
    _axes_sc[0, 0].legend(frameon=False, fontsize=5.5, ncol=2)
    fig_gap_sc.suptitle(
        "Above diagonal ⇒ Global/DistCorr > Local (gap positive)", fontsize=9, y=1.01
    )
    fig_gap_sc.tight_layout()
    _blocks.append(fig_gap_sc)

    # Gap vs geo / n_types under DS and SM — focus models
    _FOCUS = ("pca", "scfoundation", "geneformer", "scgpt")
    _blocks.append(mo.md("### What drives the gaps? (geo, n_types)"))
    fig_dr, _axes_dr = plt.subplots(2, 4, figsize=(12.5, 6.0), sharey="row")
    for _ri, (_gcol, _glab) in enumerate(
        [("gap_GL", "Δ Global−Local"), ("gap_DL", "Δ DistCorr−Local")]
    ):
        for _ci, _manip in enumerate(
            ("downsample", "local_smoothing", "gene_dropout", "poisson_resampling")
        ):
            _ax = _axes_dr[_ri, _ci]
            _panel = gaps[gaps["intervention_name"].eq(_manip)]
            for _model in _FOCUS:
                _s = _panel[_panel["model"].eq(_model)].dropna(
                    subset=["geo_eucl_ratio", _gcol]
                )
                _ax.scatter(
                    _s["geo_eucl_ratio"],
                    _s[_gcol],
                    s=14,
                    alpha=0.65,
                    c=MODEL_PALETTE[_model],
                    label=MODEL_DISPLAY_NAMES[_model],
                    edgecolors="white",
                    linewidths=0.15,
                )
            _ax.axhline(0, color="#888", lw=0.8)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            if _ri == 0:
                _ax.set_title(MANIPULATION_DISPLAY_NAMES[_manip], fontsize=7.5)
            if _ri == 1:
                _ax.set_xlabel("geo / Euclidean", fontsize=6.5)
            if _ci == 0:
                _ax.set_ylabel(_glab, fontsize=7)
            _ax.tick_params(labelsize=5.5)
    _axes_dr[0, 0].legend(frameon=False, fontsize=5, ncol=2)
    fig_dr.suptitle("Gaps vs geo/Euclidean", fontsize=9, y=1.01)
    fig_dr.tight_layout()
    _blocks.append(fig_dr)

    fig_nt, _axes_nt = plt.subplots(2, 2, figsize=(10.0, 6.5), sharey="row")
    for _ri, (_gcol, _glab) in enumerate(
        [("gap_GL", "Δ Global−Local"), ("gap_DL", "Δ DistCorr−Local")]
    ):
        for _ci, _manip in enumerate(("downsample", "local_smoothing")):
            _ax = _axes_nt[_ri, _ci]
            _panel = gaps[gaps["intervention_name"].eq(_manip)]
            for _model in _FOCUS:
                _s = _panel[_panel["model"].eq(_model)].dropna(
                    subset=["n_cell_types", _gcol]
                )
                _ax.scatter(
                    _s["n_cell_types"],
                    _s[_gcol],
                    s=14,
                    alpha=0.65,
                    c=MODEL_PALETTE[_model],
                    label=MODEL_DISPLAY_NAMES[_model],
                    edgecolors="white",
                    linewidths=0.15,
                )
            _ax.axhline(0, color="#888", lw=0.8)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
            _ax.set_title(
                f"{MANIPULATION_DISPLAY_NAMES[_manip]} — {_glab}", fontsize=8
            )
            if _ri == 1:
                _ax.set_xlabel("n cell types", fontsize=7)
            if _ci == 0:
                _ax.set_ylabel(_glab, fontsize=7)
    _axes_nt[0, 0].legend(frameon=False, fontsize=5.5, ncol=2)
    fig_nt.suptitle("Gaps vs n cell types", fontsize=9, y=1.01)
    fig_nt.tight_layout()
    _blocks.append(fig_nt)

    # Spearman: gap vs descriptors, per model under DS
    _assoc_rows = []
    for _model in MODELS:
        _md = MODEL_DISPLAY_NAMES[_model]
        _s = gaps[
            gaps["model"].eq(_model) & gaps["intervention_name"].eq("downsample")
        ]
        for _gcol, _glab in [("gap_GL", "ΔGL"), ("gap_DL", "ΔDL")]:
            _row = {"model": _md, "gap": _glab}
            for _xcol, _xlab in [
                ("geo_eucl_ratio", "geo"),
                ("n_cell_types", "n_types"),
                ("n_cells", "n_cells"),
                ("Local RNX", "Local"),
            ]:
                _ss = _s[[_gcol, _xcol]].dropna()
                if len(_ss) >= 6:
                    _r, _pv = stats.spearmanr(_ss[_gcol], _ss[_xcol])
                    _row[f"ρ({_xlab})"] = float(_r)
                    _row[f"p({_xlab})"] = float(_pv)
                else:
                    _row[f"ρ({_xlab})"] = np.nan
                    _row[f"p({_xlab})"] = np.nan
            _assoc_rows.append(_row)
    _assoc = pd.DataFrame(_assoc_rows)
    for _glab in ("ΔGL", "ΔDL"):
        _sub = (
            _assoc[_assoc["gap"].eq(_glab)]
            .set_index("model")[["ρ(geo)", "ρ(n_types)", "ρ(n_cells)", "ρ(Local)"]]
            .reindex([MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
            .round(2)
        )
        _sub_p = (
            _assoc[_assoc["gap"].eq(_glab)]
            .set_index("model")[["p(geo)", "p(n_types)", "p(n_cells)", "p(Local)"]]
            .reindex([MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
        )
        _sub_p.columns = ["ρ(geo)", "ρ(n_types)", "ρ(n_cells)", "ρ(Local)"]
        _blocks.append(mo.md(f"### Downsample: {_glab} vs descriptors (Spearman)"))
        _blocks.append(
            corr_heatmap(
                _sub,
                f"{_glab} associations under downsample",
                vmin=-0.8,
                vmax=0.8,
                cmap="RdBu_r",
                xtick_rot=0,
                pvalues=_sub_p,
            )
        )

    # Tech mean gaps under DS / SM
    for _manip in ("downsample", "local_smoothing"):
        for _gcol, _glab in [("gap_GL", "ΔGL"), ("gap_DL", "ΔDL")]:
            _piv_t = (
                gaps[gaps["intervention_name"].eq(_manip)]
                .pivot_table(
                    index="tech_group",
                    columns="model_display",
                    values=_gcol,
                    aggfunc="mean",
                )
                .reindex(
                    index=[_t for _t in TECH_ORDER if _t in gaps["tech_group"].unique()]
                )
                .reindex(columns=[MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
            )
            _blocks.append(
                corr_heatmap(
                    _piv_t,
                    f"Mean {_glab} — {MANIPULATION_DISPLAY_NAMES[_manip]} (tech × model)",
                    vmin=-0.3,
                    vmax=0.3,
                    cmap="RdBu_r",
                    xtick_rot=30,
                )
            )

    # Callouts from numbers
    _gl_ds = gaps[gaps["intervention_name"].eq("downsample")].groupby(
        "model_display"
    )["gap_GL"].mean()
    _dl_ds = gaps[gaps["intervention_name"].eq("downsample")].groupby(
        "model_display"
    )["gap_DL"].mean()
    _gl_sm = gaps[gaps["intervention_name"].eq("local_smoothing")].groupby(
        "model_display"
    )["gap_GL"].mean()
    _lines = []
    for _model in MODELS:
        _md = MODEL_DISPLAY_NAMES[_model]
        _lines.append(
            f"- **{_md}**: DS ΔGL≈{fmt(_gl_ds.get(_md, float('nan')))}, "
            f"ΔDL≈{fmt(_dl_ds.get(_md, float('nan')))}; "
            f"SM ΔGL≈{fmt(_gl_sm.get(_md, float('nan')))}"
        )
    # Datasets with extreme positive DistCorr-Local under DS for Geneformer
    _gf_dl = gaps[
        gaps["model"].eq("geneformer")
        & gaps["intervention_name"].eq("downsample")
    ].nlargest(5, "gap_DL")
    _gf_txt = ", ".join(
        f"{short_label(_r.dataset_label, 18)} (ΔDL={_r.gap_DL:.2f})"
        for _r in _gf_dl.itertuples()
    )

    _blocks.append(
        mo.md(
            f"""
    ### Reading the gaps

    - **ΔGL ≈ 0** ⇒ Local and Global RNX tell the same story. Systematic
      **ΔGL > 0** means global skeleton survives while neighborhoods degrade (or
      Local is the stricter score); **ΔGL < 0** is the reverse.
    - **ΔDL** should be read with DistCorr null floors in mind: large positive gaps
      often flag soft globals / homogeneous atlases where DistCorr is inflated
      relative to Local RNX — not a free win for the model.
    - Cohort means:
    """
            + "\n".join(_lines)
            + f"""

    - Geneformer’s largest DS DistCorr−Local gaps: {_gf_txt}.
    """
        )
    )
    mo.vstack(_blocks)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Geneformer hypothesis — collapse within, separation between

    **Hypothesis.** Geneformer maps *similar* cells toward the same embedding
    position (local / within-neighborhood collapse) while still keeping *different*
    clusters apart. Local structure scores then track **n cell types**: with more
    types, each cell’s immediate neighborhood is a tighter, more distinct pocket, so
    Local RNX / DistCorr look better even if absolute geometry is compressed.

    Absolute L2 scales differ wildly across models, so every geometric quantity here
    is **normalized by `within_ref_pairwise_l2`** (or is already a ratio to reference):

    - `spread_ratio = within_man / within_ref` — overall pairwise collapse (<1) / expansion
    - `var_ratio = var_man / var_ref`, `norm_ratio = ‖row‖_man / ‖row‖_ref`
    - `rel_disp = paired_cell_l2 / within_ref`
    - Leiden ARI / DistCorr / Local RNX — structure scores (null-corrected)

    Diagnostic signature if the hypothesis holds: Geneformer sits at **low
    spread_ratio** (collapse) with **high Leiden / DistCorr** (clusters still
    separated), and **Local RNX rises with n_types** more than Leiden does.
    """)
    return


@app.cell
def _(
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    apply_metric_ylim,
    apply_y_grid,
    avg,
    corr_heatmap,
    fmt,
    mo,
    np,
    pd,
    plt,
    shift_avg,
    stats,
):
    _blocks = []
    _FOCUS = ("geneformer", "pca", "scfoundation", "scimilarity")
    _STRUCT = ("Local RNX", "Global RNX", "DistCorr", "Leiden ARI")

    # Wide structure scores + ref-normalized geometry under downsample
    _wide = (
        avg[
            avg["intervention_name"].eq("downsample")
            & avg["canonical"].isin(_STRUCT)
        ]
        .pivot_table(
            index=["dataset", "model", "model_display", "n_cell_types", "tech_group"],
            columns="canonical",
            values="score",
            aggfunc="mean",
        )
        .reset_index()
    )
    _geom = shift_avg[shift_avg["intervention_name"].eq("downsample")][
        [
            "dataset",
            "model",
            "spread_ratio",
            "var_ratio",
            "norm_ratio",
            "rel_disp",
            "within_ref_pairwise_l2",
        ]
    ]
    _j = _wide.merge(_geom, on=["dataset", "model"], how="inner")
    _j["collapse"] = 1.0 - _j["spread_ratio"]  # >0 ⇒ man cloud tighter than ref

    # --- 1. Collapse vs separation (ref-normalized) ---
    _blocks.append(
        mo.md(
            "### Collapse vs cluster separation (downsample)\n\n"
            "x = `spread_ratio` (within_man / within_ref). "
            "y = structure score. Hypothesis: Geneformer leftward (collapsed) but "
            "still high on Leiden / DistCorr."
        )
    )
    fig_cv, _axes_cv = plt.subplots(1, 3, figsize=(11.5, 3.6), sharex=True)
    for _ax, _ycol, _ylab in zip(
        _axes_cv,
        ("Leiden ARI", "DistCorr", "Local RNX"),
        ("Leiden ARI", "DistCorr", "Local RNX"),
    ):
        for _model in MODELS:
            _s = _j[_j["model"].eq(_model)].dropna(subset=["spread_ratio", _ycol])
            _ax.scatter(
                _s["spread_ratio"],
                _s[_ycol],
                s=14,
                alpha=0.6,
                c=MODEL_PALETTE[_model],
                label=MODEL_DISPLAY_NAMES[_model],
                edgecolors="white",
                linewidths=0.15,
            )
        _ax.axvline(1.0, color="#888", ls="--", lw=0.8)
        _ax.set_xlabel("spread_ratio (man / within_ref)", fontsize=7)
        _ax.set_ylabel(_ylab, fontsize=7)
        _ax.set_title(_ylab, fontsize=8)
        apply_metric_ylim(_ax)
        apply_y_grid(_ax)
        _ax.spines[["top", "right"]].set_visible(False)
    _axes_cv[0].legend(frameon=False, fontsize=5.5, ncol=2)
    fig_cv.suptitle(
        "Ref-normalized collapse vs separation — downsample", fontsize=9, y=1.02
    )
    fig_cv.tight_layout()
    _blocks.append(fig_cv)

    # Same idea with var_ratio / norm_ratio as alternate collapse axes
    fig_alt, _axes_alt = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for _ax, _xcol, _xlab in zip(
        _axes_alt,
        ("var_ratio", "norm_ratio"),
        ("var_ratio (man / ref)", "norm_ratio (‖row‖_man / ‖row‖_ref)"),
    ):
        for _model in _FOCUS:
            _s = _j[_j["model"].eq(_model)].dropna(subset=[_xcol, "Leiden ARI"])
            _ax.scatter(
                _s[_xcol],
                _s["Leiden ARI"],
                s=16,
                alpha=0.65,
                c=MODEL_PALETTE[_model],
                label=MODEL_DISPLAY_NAMES[_model],
                edgecolors="white",
                linewidths=0.15,
            )
        _ax.axvline(1.0, color="#888", ls="--", lw=0.8)
        _ax.set_xlabel(_xlab, fontsize=6.5)
        apply_metric_ylim(_ax)
        apply_y_grid(_ax)
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.set_title("Leiden vs " + _xcol, fontsize=8)
    _axes_alt[0].set_ylabel("Leiden ARI", fontsize=7)
    _axes_alt[0].legend(frameon=False, fontsize=5.5, ncol=2)
    fig_alt.suptitle(
        "Alternate ref-normalized collapse axes (focus models)", fontsize=9, y=1.02
    )
    fig_alt.tight_layout()
    _blocks.append(fig_alt)

    # --- 2. n_types: Local rises, Leiden stays high ---
    _blocks.append(
        mo.md(
            "### n cell types vs Local / Leiden / DistCorr\n\n"
            "If collapse-within + separate-between is right, **Local RNX** (and often "
            "DistCorr) should track n_types for Geneformer, while **Leiden ARI** stays "
            "high with a weaker type slope."
        )
    )
    fig_hyp_nt, _axes_hyp_nt = plt.subplots(
        3, 3, figsize=(10.5, 8.0), sharex=True, sharey="row"
    )
    for _ri, _ycol in enumerate(("Local RNX", "Leiden ARI", "DistCorr")):
        for _ci, _model in enumerate(("geneformer", "pca", "scfoundation")):
            _ax = _axes_hyp_nt[_ri, _ci]
            _s = _j[_j["model"].eq(_model)].dropna(subset=["n_cell_types", _ycol])
            _ax.scatter(
                _s["n_cell_types"],
                _s[_ycol],
                s=18,
                alpha=0.7,
                c=MODEL_PALETTE[_model],
                edgecolors="white",
                linewidths=0.2,
            )
            if len(_s) >= 6:
                _rho, _pv = stats.spearmanr(_s["n_cell_types"], _s[_ycol])
                _rho, _pv = float(_rho), float(_pv)
            else:
                _rho, _pv = float("nan"), float("nan")
            _star = "*" if pd.notna(_pv) and _pv < 0.05 else ""
            if _ri == 0:
                _ax.set_title(MODEL_DISPLAY_NAMES[_model], fontsize=8)
            if _ci == 0:
                _ax.set_ylabel(_ycol, fontsize=7)
            if _ri == 2:
                _ax.set_xlabel("n cell types", fontsize=7)
            _ax.text(
                0.96,
                0.04,
                f"ρ={_rho:.2f}{_star}",
                transform=_ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=6,
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
            )
            apply_metric_ylim(_ax)
            apply_y_grid(_ax)
            _ax.spines[["top", "right"]].set_visible(False)
    fig_hyp_nt.suptitle(
        "Downsample: structure vs n_types (* p<0.05) — Geneformer vs PCA / scFoundation",
        fontsize=9,
        y=1.01,
    )
    fig_hyp_nt.tight_layout()
    _blocks.append(fig_hyp_nt)

    # --- 3. ρ(metric, n_types) heatmap across models ---
    _rho_rows = []
    _p_rows = []
    for _model in MODELS:
        _md = MODEL_DISPLAY_NAMES[_model]
        _s = _j[_j["model"].eq(_model)]
        _row = {"model": _md}
        _row_p = {"model": _md}
        for _metric in _STRUCT:
            _ss = _s[["n_cell_types", _metric]].dropna()
            if len(_ss) >= 6:
                _r, _pv = stats.spearmanr(_ss["n_cell_types"], _ss[_metric])
                _row[_metric] = float(_r)
                _row_p[_metric] = float(_pv)
            else:
                _row[_metric] = np.nan
                _row_p[_metric] = np.nan
        _rho_rows.append(_row)
        _p_rows.append(_row_p)
    _rho_nt = (
        pd.DataFrame(_rho_rows)
        .set_index("model")
        .reindex([MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
        .reindex(columns=list(_STRUCT))
        .round(2)
    )
    _p_nt = (
        pd.DataFrame(_p_rows)
        .set_index("model")
        .reindex([MODEL_DISPLAY_NAMES[_m] for _m in MODELS])
        .reindex(columns=list(_STRUCT))
    )
    _blocks.append(mo.md("### Spearman ρ(score, n_types) under downsample"))
    _blocks.append(
        corr_heatmap(
            _rho_nt,
            "ρ(structure, n_types) — models × metrics (downsample)",
            vmin=-1,
            vmax=1,
            cmap="RdBu_r",
            xtick_rot=20,
            pvalues=_p_nt,
        )
    )

    # --- 4. Geneformer: Local vs n_types colored by collapse ---
    _blocks.append(
        mo.md(
            "### Geneformer: does Local track types *beyond* collapse?\n\n"
            "Left: Local RNX vs n_types colored by `spread_ratio`. "
            "Right: residual Local RNX after regressing out spread_ratio, vs n_types "
            "(and vs residual Leiden)."
        )
    )
    _gf = _j[_j["model"].eq("geneformer")].dropna(
        subset=["n_cell_types", "Local RNX", "spread_ratio", "Leiden ARI"]
    )
    fig_gf, _axes_gf = plt.subplots(1, 3, figsize=(11.5, 3.6))
    _sc = _axes_gf[0].scatter(
        _gf["n_cell_types"],
        _gf["Local RNX"],
        c=_gf["spread_ratio"],
        cmap="coolwarm",
        s=28,
        alpha=0.85,
        edgecolors="white",
        linewidths=0.2,
        vmin=0.7,
        vmax=1.3,
    )
    _cb = fig_gf.colorbar(_sc, ax=_axes_gf[0], fraction=0.046, pad=0.04)
    _cb.set_label("spread_ratio", fontsize=6)
    _cb.ax.tick_params(labelsize=5)
    _r0 = float(stats.spearmanr(_gf["n_cell_types"], _gf["Local RNX"]).statistic)
    _axes_gf[0].set_title(f"Local RNX vs n_types (ρ={_r0:.2f})", fontsize=8)
    _axes_gf[0].set_xlabel("n cell types", fontsize=7)
    _axes_gf[0].set_ylabel("Local RNX", fontsize=7)
    apply_metric_ylim(_axes_gf[0])
    apply_y_grid(_axes_gf[0])
    _axes_gf[0].spines[["top", "right"]].set_visible(False)

    # Residualize Local and Leiden on spread_ratio
    _A = np.column_stack(
        [np.ones(len(_gf)), _gf["spread_ratio"].to_numpy(float)]
    )

    def _resid(_y):
        _b, *_ = np.linalg.lstsq(_A, _y, rcond=None)
        return _y - _A @ _b

    _r_local = _resid(_gf["Local RNX"].to_numpy(float))
    _r_leiden = _resid(_gf["Leiden ARI"].to_numpy(float))
    _r_types = _resid(_gf["n_cell_types"].to_numpy(float))
    _axes_gf[1].scatter(
        _gf["n_cell_types"],
        _r_local,
        s=22,
        alpha=0.75,
        c=MODEL_PALETTE["geneformer"],
        edgecolors="white",
        linewidths=0.2,
    )
    _r1 = float(stats.spearmanr(_gf["n_cell_types"], _r_local).statistic)
    _axes_gf[1].axhline(0, color="#888", lw=0.8)
    _axes_gf[1].set_title(f"Local ⊥ spread_ratio (ρ vs types={_r1:.2f})", fontsize=7.5)
    _axes_gf[1].set_xlabel("n cell types", fontsize=7)
    _axes_gf[1].set_ylabel("residual Local RNX", fontsize=7)
    apply_y_grid(_axes_gf[1])
    _axes_gf[1].spines[["top", "right"]].set_visible(False)

    _axes_gf[2].scatter(
        _r_types,
        _r_local,
        s=22,
        alpha=0.75,
        c=MODEL_PALETTE["geneformer"],
        edgecolors="white",
        linewidths=0.2,
        label="Local",
    )
    _axes_gf[2].scatter(
        _r_types,
        _r_leiden,
        s=22,
        alpha=0.55,
        c="#BAB0AC",
        edgecolors="white",
        linewidths=0.2,
        label="Leiden",
        marker="s",
    )
    _r2 = float(stats.spearmanr(_r_types, _r_local).statistic)
    _r3 = float(stats.spearmanr(_r_types, _r_leiden).statistic)
    _axes_gf[2].axhline(0, color="#888", lw=0.8)
    _axes_gf[2].set_title(
        f"Both ⊥ spread_ratio\nρ_Local={_r2:.2f}, ρ_Leiden={_r3:.2f}",
        fontsize=7,
    )
    _axes_gf[2].set_xlabel("residual n_types", fontsize=7)
    _axes_gf[2].set_ylabel("residual score", fontsize=7)
    _axes_gf[2].legend(frameon=False, fontsize=6)
    apply_y_grid(_axes_gf[2])
    _axes_gf[2].spines[["top", "right"]].set_visible(False)
    fig_gf.suptitle(
        "Geneformer downsample — type association after removing cloud collapse",
        fontsize=9,
        y=1.02,
    )
    fig_gf.tight_layout()
    _blocks.append(fig_gf)

    # --- 5. Model medians: collapse vs type-sensitivity ---
    _sum_rows = []
    for _model in MODELS:
        _s = _j[_j["model"].eq(_model)]
        _md = MODEL_DISPLAY_NAMES[_model]
        _ss_l = _s[["n_cell_types", "Local RNX"]].dropna()
        _ss_lei = _s[["n_cell_types", "Leiden ARI"]].dropna()
        _sum_rows.append(
            {
                "model": _md,
                "median_spread_ratio": float(_s["spread_ratio"].median()),
                "median_rel_disp": float(_s["rel_disp"].median()),
                "median_Leiden": float(_s["Leiden ARI"].median()),
                "median_Local": float(_s["Local RNX"].median()),
                "ρ(Local, n_types)": (
                    float(stats.spearmanr(_ss_l["n_cell_types"], _ss_l["Local RNX"]).statistic)
                    if len(_ss_l) >= 6
                    else np.nan
                ),
                "ρ(Leiden, n_types)": (
                    float(
                        stats.spearmanr(
                            _ss_lei["n_cell_types"], _ss_lei["Leiden ARI"]
                        ).statistic
                    )
                    if len(_ss_lei) >= 6
                    else np.nan
                ),
            }
        )
    _summary = pd.DataFrame(_sum_rows).set_index("model").round(3)
    _blocks.append(mo.md("### Summary — collapse + type sensitivity (downsample)"))
    _blocks.append(_summary)

    fig_sum, _ax_sum = plt.subplots(figsize=(6.8, 4.2))
    for _model in MODELS:
        _md = MODEL_DISPLAY_NAMES[_model]
        _ax_sum.scatter(
            _summary.loc[_md, "median_spread_ratio"],
            _summary.loc[_md, "ρ(Local, n_types)"],
            s=70,
            c=MODEL_PALETTE[_model],
            label=_md,
            edgecolors="white",
            zorder=3,
        )
        _ax_sum.annotate(
            _md,
            (
                _summary.loc[_md, "median_spread_ratio"],
                _summary.loc[_md, "ρ(Local, n_types)"],
            ),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=6.5,
        )
    _ax_sum.axvline(1.0, color="#888", ls="--", lw=0.8)
    _ax_sum.axhline(0.0, color="#888", ls="--", lw=0.8)
    _ax_sum.set_xlabel("median spread_ratio (man / within_ref)", fontsize=7)
    _ax_sum.set_ylabel("ρ(Local RNX, n_types)", fontsize=7)
    _ax_sum.set_title(
        "More collapse (left) ↔ stronger Local↔n_types link?", fontsize=8
    )
    apply_y_grid(_ax_sum)
    _ax_sum.spines[["top", "right"]].set_visible(False)
    fig_sum.tight_layout()
    _blocks.append(fig_sum)

    # Callouts
    _gf_row = _summary.loc[MODEL_DISPLAY_NAMES["geneformer"]]
    _pca_row = _summary.loc[MODEL_DISPLAY_NAMES["pca"]]
    _blocks.append(
        mo.md(
            f"""
    ### Reading the hypothesis test

    - **Collapse:** Geneformer median `spread_ratio` ≈ **{fmt(_gf_row['median_spread_ratio'])}**
      vs PCA ≈ **{fmt(_pca_row['median_spread_ratio'])}** (values < 1 ⇒ man pairwise
      cloud tighter than that model’s own reference, in within_ref units).
    - **Separation kept:** Geneformer median Leiden ≈ **{fmt(_gf_row['median_Leiden'])}**
      with ρ(Leiden, n_types) ≈ **{fmt(_gf_row['ρ(Leiden, n_types)'])}** — clusters still
      agree with reference; type count is not what Leiden is riding.
    - **Local tracks types:** Geneformer ρ(Local, n_types) ≈ **{fmt(_gf_row['ρ(Local, n_types)'])}**
      vs PCA ≈ **{fmt(_pca_row['ρ(Local, n_types)'])}**. After removing `spread_ratio`,
      residual Local vs n_types is ρ≈**{fmt(_r1)}** (and residual Local vs residual
      types ρ≈**{fmt(_r2)}**), while residual Leiden vs residual types is ρ≈**{fmt(_r3)}**.
    - **Interpretation:** if residual Local↔types stays strong while Leiden does not,
      the n_types correlation is about **neighborhood granularity** under a collapsed
      local geometry — not about failing to separate clusters.
    """
        )
    )
    mo.vstack(_blocks)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7. UMAP vignettes — per-dataset grids (models × extremes)

    Precomputed UMAPs from `6-analysis/<ds>/umap/` (reference-fit + Procrustes-
    aligned transform). **One figure per dataset**; **rows = models**,
    **columns = reference + mildest / harshest** for each manipulation
    (downsample, gene dropout, Poisson resampling, local smoothing).

    Shared axes within a row (same model frame). Each manipulated panel is
    annotated with null-corrected **Local / Global RNX** for that
    model × dataset × intervention (reference has no structure score — those
    metrics are man-vs-ref). Only datasets with coords on disk are plotted.

    Dataset picks (from mildest-downsample $R_{NX}(k_{\min})$):

    - **Dendritic cells** — plate; Geneformer $k_{\min}\!\approx\!0$ vs PCA ≈ 1
    - **Pancreas** — 13 types; Geneformer still lags under mild thinning
    - **Cell lines** — 2-type 10x; clean visual of type mixing under GF
    - **Immune (all human)** — many types; GF more competitive baseline
    - **Brain (D04)** — GF relatively strong Local; contrast to plate collapse
    - **spatialLIBD 151669** / **EMT** — shown once their coords finish
    """)
    return


@app.cell
def _(
    MANIPULATION_ORDER,
    MAN_EMB_ROOT,
    MODEL_DISPLAY_NAMES,
    PARAM_AXIS_LABELS,
    RUN_COLLAPSE_UMAPS,
    UMAP_COORDS_ROOT,
    long,
    mo,
    np,
    pd,
    plt,
):
    _blocks = []
    if not RUN_COLLAPSE_UMAPS:
        _blocks.append(
            mo.md(
                "_UMAP vignettes skipped_ (`RUN_COLLAPSE_UMAPS = False` in setup)."
            )
        )
        _out = mo.vstack(_blocks)
    else:
        import scanpy as _sc

        _HIGH_IS_MILD = {"downsample"}
        _UMAP_MODELS = (
            "pca",
            "scgpt",
            "geneformer",
            "scfoundation",
            "scimilarity",
            "scconcept",
        )
        _UMAP_PICKS = (
            (
                "dendritic_cells",
                "Dendritic cells",
                "plate · GF kmin≈0",
                ("cell_type", "celltype"),
            ),
            (
                "pancrm",
                "Pancreas",
                "13 types · GF lags",
                ("cell_type", "celltype"),
            ),
            (
                "cell_lines",
                "Cell lines",
                "2 types · 10x",
                ("cell_type", "celltype"),
            ),
            (
                "immune_all_human",
                "Immune all human",
                "many types · GF ok",
                ("cell_type", "celltype"),
            ),
            (
                "cellxgene__D04__e2a00644-0a48-4815-ae87-d562045114f5__brain_dataset",
                "Brain (D04)",
                "GF relatively strong",
                ("cell_type", "celltype", "author_cell_type"),
            ),
            (
                "151669",
                "spatialLIBD 151669",
                "Visium · local↓ global↑",
                ("cell_type", "Cluster"),
            ),
            (
                "emt",
                "EMT",
                "trajectory · mild thinning",
                ("cell_type", "Time", "trajectory_label"),
            ),
        )

        # Mildest / harshest intervention_id per manipulation from the loaded sweep
        _param_lu = (
            long[["intervention_id", "intervention_name", "param_value"]]
            .drop_duplicates()
            .dropna(subset=["param_value"])
        )
        _param_lu["param_value"] = pd.to_numeric(
            _param_lu["param_value"], errors="coerce"
        )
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

        # Columns: reference + (mild, harsh) × each manipulation
        _COND_COLS = [("reference", "reference", None, None)]
        _MANIP_SHORT = {
            "downsample": "DS",
            "gene_dropout": "GD",
            "poisson_resampling": "PR",
            "local_smoothing": "SM",
        }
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

        # Null-corrected Local / Global RNX keyed by (dataset, model, intervention_id)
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
        _has_local = "Local RNX" in _score_wide.columns
        _has_global = "Global RNX" in _score_wide.columns
        _score_map = {}
        for _row in _score_wide.to_dict("records"):
            _loc = (
                float(_row["Local RNX"])
                if _has_local and pd.notna(_row.get("Local RNX"))
                else np.nan
            )
            _glob = (
                float(_row["Global RNX"])
                if _has_global and pd.notna(_row.get("Global RNX"))
                else np.nan
            )
            _score_map[
                (
                    str(_row["dataset"]),
                    str(_row["model"]),
                    str(_row["intervention_id"]),
                )
            ] = (_loc, _glob)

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
            return all(
                _coords_path(dataset, _m).is_file() for _m in _UMAP_MODELS
            )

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
            for _model in _UMAP_MODELS:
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

        _picks = [
            (_ds, _t, _w, _c)
            for (_ds, _t, _w, _c) in _UMAP_PICKS
            if _has_all_coords(_ds)
        ]
        _missing = [
            _t for (_ds, _t, _w, _c) in _UMAP_PICKS if not _has_all_coords(_ds)
        ]

        if not _picks:
            _blocks.append(
                mo.md(
                    "_No precomputed UMAP coords found yet for the selected picks._"
                )
            )
            _out = mo.vstack(_blocks)
        else:
            _n_rows = len(_UMAP_MODELS)
            _n_cols = len(_COND_COLS)

            for _ds, _title, _why, _color_cands in _picks:
                _lab_map, _ = _label_map(_ds, _color_cands)
                # Shared category codes for the whole figure (same atlas)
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
                )
                for _ri, _model in enumerate(_UMAP_MODELS):
                    _lims = None  # shared frame across conditions for this model
                    _row = []
                    for _ci, (_iid, _clab, _manip, _which) in enumerate(
                        _COND_COLS
                    ):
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

                    for _ci, _clab, _sel, (_loc, _glob) in _row:
                        _ax = _axes_u[_ri, _ci]
                        if _sel is None:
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
                            _ax.set_xlim(
                                _lims[0] - _padx, _lims[1] + _padx
                            )
                            _ax.set_ylim(
                                _lims[2] - _pady, _lims[3] + _pady
                            )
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
                        _ax.spines[
                            ["top", "right", "bottom", "left"]
                        ].set_visible(False)
                        if _ri == 0:
                            _ax.set_title(_clab, fontsize=6)
                        if _ci == 0:
                            _ax.set_ylabel(
                                MODEL_DISPLAY_NAMES[_model],
                                fontsize=7,
                            )

                fig_u.suptitle(
                    f"{_title} ({_why}) — reference vs mild / harsh extremes "
                    "(Procrustes-aligned; L/G = null-corr Local / Global RNX)",
                    fontsize=9,
                    y=1.02,
                )
                fig_u.tight_layout()
                _blocks.append(fig_u)

            _note = (
                "Each figure is one dataset. **Rows = models** (PCA, scGPT, "
                "Geneformer, scFoundation, SCimilarity, scConcept); "
                "**columns = reference**, then mildest and harshest "
                "for Downsampling (DS), Gene Dropout (GD), Poisson Resampling (PR), "
                "and Local Smoothing (SM). Axes shared within a row. Overlay "
                "**L** / **G** are null-corrected Local / Global RNX for that "
                "panel’s intervention (reference has none — structure metrics are "
                "man-vs-ref)."
            )
            if _missing:
                _note += (
                    "\n\n_Pending coords (not yet on disk):_ "
                    + ", ".join(_missing)
                    + "."
                )
            _blocks.append(mo.md(_note))
            _out = mo.vstack(_blocks)

    _out
    return


if __name__ == "__main__":
    app.run()
