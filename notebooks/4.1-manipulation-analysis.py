import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manipulation analysis

    Explores **structure-preservation metrics** for manipulation embeddings that
    passed evaluation.

    **Coverage and failure triage** live in `4.0-manipulation-triage.py`. This notebook
    loads canonical metrics from `6-analysis` for dataset×model pairs with all
    **18** manipulations evaluated and a **reference** embedding on disk.

    Only datasets listed in `data/test-datasets.csv` are included; analysis
    directories (e.g. HER2ST A–D, unused dynverse sets) are ignored even if present under
    `6-analysis`.

    Figures export to `figures/figure_3/` (strength curves, model summaries, heatmaps).
    """)
    return


@app.cell
def _():
    import sys
    import warnings
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator
    import numpy as np
    import pandas as pd
    import seaborn as sns
    import yaml
    from scfm_controlled_manipulations.dataset_labels import assign_dataset_labels
    from scfm_controlled_manipulations.io import embedding_path
    from scfm_controlled_manipulations.io import intervention_id as make_intervention_id
    from scfm_controlled_manipulations.sweep_config import expand_intervention_specs

    warnings.filterwarnings("ignore", category=FutureWarning)

    REPO_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO_ROOT))

    CURATED_DATASETS_PATH = REPO_ROOT / "data" / "test-datasets.csv"
    FIGURE_3_DIR = REPO_ROOT / "figures" / "figure_3"

    VAULT = Path("/vault/amoneim/scfm-controlled-manipulations")
    ANALYSIS_ROOT = VAULT / "6-analysis"
    MANIPULATIONS_ROOT = VAULT / "4-manipulations"
    EMBEDDINGS_ROOT = VAULT / "5.2-manipulation-embeddings"

    MODELS = ("pca", "scgpt", "geneformer", "scfoundation", "scimilarity", "scconcept")
    REFERENCE_INTERVENTION_ID = "reference"

    MANIPULATION_ORDER = (
        "downsample",
        "gene_dropout",
        "poisson_resampling",
        "local_smoothing",
    )

    PROJECT_SPACE = "embedding"
    EXCLUDE_INTERVENTIONS = ("reference",)
    INTERVENTION_COL = "intervention_name"
    CANONICAL_METRICS = {
        "distcorr": "DistCorr",
        "viscore_local_sp": "Local RNX",
        "viscore_global_sp": "Global RNX",
        "leiden_ari": "Leiden ARI",
    }
    CANONICAL_ORDER = tuple(CANONICAL_METRICS.values())
    METRIC_FILE_SLUGS = {
        "DistCorr": "distcorr",
        "Local RNX": "local_rnx",
        "Global RNX": "global_rnx",
        "Leiden ARI": "leiden_ari",
    }
    PARAM_KEYS = {
        "downsample": "fraction",
        "gene_dropout": "dropout_rate",
        "local_smoothing": "k",
        "poisson_resampling": "iterations",
    }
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
    MANIPULATION_X_TICKS = {
        "downsample": (1.0, 0.8, 0.6, 0.4),
        "gene_dropout": (0.1, 0.2, 0.4, 0.6),
        "poisson_resampling": (1, 2, 3, 4),
        "local_smoothing": (5, 20, 50, 100),
    }
    FIGURE_FONT_SIZE = 8
    FIGURE_3_TITLE_FONT_SIZE = 8
    FIGURE_3_WIDTH_MM = 165
    FIGURE_3_PANEL_ASPECT = 2.0 / 2.6
    FIGURE_3_EXPORT_DPI = 300
    METRIC_CORRELATION_WIDTH_MM = 150
    DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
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
            "savefig.dpi": FIGURE_3_EXPORT_DPI,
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
    METRIC_PALETTE = {
        metric: TABLEAU_COLORBLIND10[idx % len(TABLEAU_COLORBLIND10)]
        for idx, metric in enumerate(CANONICAL_ORDER)
    }
    MODEL_SUMMARY_WIDTH_MM = 165
    MODEL_SUMMARY_FIGURE_ASPECT = 0.42
    MODEL_DISPLAY_NAMES = {
        "pca": "PCA",
        "scgpt": "scGPT",
        "geneformer": "Geneformer",
        "scfoundation": "scFoundation",
        "scimilarity": "SCimilarity",
        "scconcept": "scConcept",
    }
    return (
        ANALYSIS_ROOT,
        CANONICAL_METRICS,
        CANONICAL_ORDER,
        CURATED_DATASETS_PATH,
        DEFAULT_CONFIG_PATH,
        EMBEDDINGS_ROOT,
        EXCLUDE_INTERVENTIONS,
        FIGURE_3_DIR,
        FIGURE_3_EXPORT_DPI,
        FIGURE_3_PANEL_ASPECT,
        FIGURE_3_TITLE_FONT_SIZE,
        FIGURE_3_WIDTH_MM,
        FIGURE_FONT_SIZE,
        FixedLocator,
        FuncFormatter,
        INTERVENTION_COL,
        Line2D,
        MANIPULATIONS_ROOT,
        MANIPULATION_DISPLAY_NAMES,
        MANIPULATION_ORDER,
        MANIPULATION_X_TICKS,
        METRIC_CORRELATION_WIDTH_MM,
        METRIC_FILE_SLUGS,
        METRIC_PALETTE,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_FIGURE_STYLES,
        MODEL_SUMMARY_FIGURE_ASPECT,
        MODEL_SUMMARY_WIDTH_MM,
        MultipleLocator,
        PARAM_AXIS_LABELS,
        PARAM_KEYS,
        PROJECT_SPACE,
        REFERENCE_INTERVENTION_ID,
        assign_dataset_labels,
        embedding_path,
        expand_intervention_specs,
        make_intervention_id,
        mo,
        np,
        pd,
        plt,
        sns,
        yaml,
    )


@app.cell
def _(CURATED_DATASETS_PATH, assign_dataset_labels, pd):
    curated_datasets = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_PATH))
    for column in (
        "Downsampled",
        "Cell type task",
        "Batch task",
        "Trajectory task",
        "Perturbation task",
    ):
        curated_datasets[column] = (
            curated_datasets[column].astype(str).str.upper().eq("TRUE")
        )

    curated_dataset_names = curated_datasets["dataset"].astype(str).tolist()
    curated_dataset_set = frozenset(curated_dataset_names)
    dataset_label_map = curated_datasets.set_index("dataset")["dataset_label"].to_dict()

    def dataset_family(meta_origin: str) -> str:
        origin = str(meta_origin)
        if "spatialLIBD" in origin or "her2st" in origin:
            return "spatial"
        if "dynverse" in origin:
            return "dynverse"
        if origin == "sceval":
            return "sceval"
        if origin == "trajectory_benchmark":
            return "trajectory"
        if origin == "scfm-eval":
            return "scfm-eval"
        return "other"

    dataset_inventory = curated_datasets.assign(
        dataset_family=lambda frame: frame["Meta origin"].map(dataset_family),
    )
    return (
        curated_dataset_names,
        curated_dataset_set,
        dataset_inventory,
        dataset_label_map,
    )


@app.cell
def _(
    ANALYSIS_ROOT,
    EMBEDDINGS_ROOT,
    MANIPULATIONS_ROOT,
    MODELS,
    REFERENCE_INTERVENTION_ID,
    curated_dataset_names,
    curated_dataset_set,
    embedding_path,
    pd,
):
    analysis_dirs = {
        path.name
        for path in ANALYSIS_ROOT.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    }
    excluded_analysis_datasets = sorted(analysis_dirs - curated_dataset_set)

    complete_pairs: set[tuple[str, str]] = set()
    for _dataset in curated_dataset_names:
        if _dataset not in curated_dataset_set:
            continue
        manip_dir = MANIPULATIONS_ROOT / _dataset
        if not manip_dir.is_dir():
            continue
        expected = {path.stem for path in manip_dir.glob("*.h5ad") if path.is_file()}
        expected_manip = expected - {REFERENCE_INTERVENTION_ID}
        n_expected_manip = len(expected_manip)
        if n_expected_manip == 0:
            continue
        for _model in MODELS:
            _metrics_path = ANALYSIS_ROOT / _dataset / "evaluation" / f"{_model}_metrics.csv"
            if not _metrics_path.is_file():
                continue
            evaluated = set(
                pd.read_csv(_metrics_path, usecols=["intervention_id"])["intervention_id"].astype(str)
            )
            evaluated_manip = evaluated - {REFERENCE_INTERVENTION_ID}
            ref_path = embedding_path(
                EMBEDDINGS_ROOT / _dataset, _model, REFERENCE_INTERVENTION_ID
            )
            reference_embedded = ref_path.is_file() and ref_path.stat().st_size > 0
            manipulations_complete = len(evaluated_manip) == n_expected_manip
            if manipulations_complete and reference_embedded:
                complete_pairs.add((_dataset, _model))

    # Defense in depth: never retain pairs outside the CSV allowlist.
    complete_pairs = {
        (dataset, model)
        for dataset, model in complete_pairs
        if dataset in curated_dataset_set
    }
    n_complete_pairs = len(complete_pairs)
    n_excluded_analysis_datasets = len(excluded_analysis_datasets)
    return (
        complete_pairs,
        excluded_analysis_datasets,
        n_complete_pairs,
        n_excluded_analysis_datasets,
    )


@app.cell(hide_code=True)
def _(
    excluded_analysis_datasets,
    mo,
    n_complete_pairs,
    n_excluded_analysis_datasets,
):
    _extra = (
        f" Ignored **{n_excluded_analysis_datasets}** `6-analysis` directories not in "
        f"`data/test-datasets.csv`: `{', '.join(excluded_analysis_datasets)}`."
        if n_excluded_analysis_datasets
        else ""
    )
    mo.md(
        f"Loading metrics for **{n_complete_pairs}** complete dataset×model pairs "
        f"(allowlisted in `data/test-datasets.csv`; all manipulations evaluated + "
        f"reference embedding). "
        f"See `4.0-manipulation-triage.py` for coverage gaps and root causes."
        f"{_extra}"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Structure-preservation metrics

    Loads canonical distortion metrics (**DistCorr**, **Local/Global RNX**, **Leiden ARI**)
    from `6-analysis` for complete dataset×model pairs only.
    Higher values mean the manipulated embedding preserved more reference structure.

    Figures below cover strength curves by model, model-level distortion summaries,
    dataset×model heatmaps, and inter-metric correlation.
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    CANONICAL_METRICS,
    DEFAULT_CONFIG_PATH,
    EXCLUDE_INTERVENTIONS,
    INTERVENTION_COL,
    MODELS,
    PARAM_KEYS,
    PROJECT_SPACE,
    complete_pairs: set[tuple[str, str]],
    curated_dataset_names,
    curated_dataset_set,
    dataset_inventory,
    expand_intervention_specs,
    make_intervention_id,
    pd,
    yaml,
):
    def build_intervention_param_lookup() -> pd.DataFrame:
        config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
        specs = expand_intervention_specs(config["interventions"])
        rows = []
        for spec in specs:
            name = spec["name"]
            param_key = PARAM_KEYS[name]
            rows.append(
                {
                    "intervention_id": make_intervention_id(name, spec["kwargs"]),
                    "intervention_name": name,
                    "param_key": param_key,
                    "param_value": spec["kwargs"][param_key],
                }
            )
        return pd.DataFrame(rows)

    metric_frames = []
    for _dataset in curated_dataset_names:
        if _dataset not in curated_dataset_set:
            continue
        if not any(dataset == _dataset for dataset, _model in complete_pairs):
            continue
        evaluation_dir = ANALYSIS_ROOT / _dataset / "evaluation"
        if not evaluation_dir.is_dir():
            continue
        for _model in MODELS:
            if (_dataset, _model) not in complete_pairs:
                continue
            _metrics_path = evaluation_dir / f"{_model}_metrics.csv"
            if not _metrics_path.is_file():
                continue
            frame = pd.read_csv(_metrics_path)
            frame["dataset"] = _dataset
            metric_frames.append(frame)

    metrics_raw = (
        pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    )
    if not metrics_raw.empty:
        metrics_raw = metrics_raw[
            metrics_raw["dataset"].astype(str).isin(curated_dataset_set)
        ].copy()

    intervention_param_lookup = build_intervention_param_lookup()

    def collapse_project_values(
        main_long: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        if main_long.empty:
            return pd.DataFrame(), pd.DataFrame()

        frame = main_long[main_long["space"].astype(str).eq(PROJECT_SPACE)].copy()
        frame = frame[frame["metric_name"].isin(CANONICAL_METRICS)]
        if INTERVENTION_COL in frame.columns and EXCLUDE_INTERVENTIONS:
            frame = frame[~frame[INTERVENTION_COL].astype(str).isin(EXCLUDE_INTERVENTIONS)]
        if frame.empty:
            return pd.DataFrame(), pd.DataFrame()

        frame["canonical"] = frame["metric_name"].map(CANONICAL_METRICS)
        frame["value_mean"] = pd.to_numeric(frame["value_mean"], errors="coerce")
        frame = frame.dropna(subset=["value_mean"])

        variant_cols = [
            "dataset",
            "model",
            "canonical",
            "intervention_id",
            INTERVENTION_COL,
        ]

        per_variant = (
            frame.groupby(variant_cols, observed=True)["value_mean"]
            .mean()
            .reset_index(name="project_value")
        )
        overall = (
            per_variant.groupby(["dataset", "model", "canonical"], observed=True)[
                "project_value"
            ]
            .mean()
            .reset_index()
        )
        return per_variant, overall

    metrics_per_variant, metrics_overall = collapse_project_values(metrics_raw)
    if not metrics_per_variant.empty:
        metrics_per_variant = metrics_per_variant.merge(
            intervention_param_lookup, on=["intervention_id", "intervention_name"], how="left"
        )
        metrics_per_variant["param_value"] = pd.to_numeric(
            metrics_per_variant["param_value"], errors="coerce"
        )
        metrics_per_variant["param_label"] = (
            metrics_per_variant["intervention_name"]
            + " ("
            + metrics_per_variant["param_key"].astype(str)
            + "="
            + metrics_per_variant["param_value"].astype(str)
            + ")"
        )

    meta_cols = [
        "dataset",
        "dataset_label",
        "Meta origin",
        "dataset_family",
        "Tissues",
        "Technology",
        "Downsampled size",
    ]
    dataset_meta = dataset_inventory[meta_cols].drop_duplicates("dataset")
    # Inner join: drop any rows that somehow lack curated metadata.
    if not metrics_overall.empty:
        metrics_overall = metrics_overall.merge(dataset_meta, on="dataset", how="inner")
    if not metrics_per_variant.empty:
        metrics_per_variant = metrics_per_variant.merge(dataset_meta, on="dataset", how="inner")
    return metrics_overall, metrics_per_variant


@app.cell
def _(FIGURE_3_EXPORT_DPI):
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

    def export_figure_width_mm(
        figure, stem, width_mm: float, *, dpi: int = FIGURE_3_EXPORT_DPI
    ) -> None:
        from io import BytesIO

        from PIL import Image

        save_kwargs = {
            "bbox_inches": "tight",
            "pad_inches": 0,
            "facecolor": figure.get_facecolor(),
        }
        stem.parent.mkdir(parents=True, exist_ok=True)
        target_width_px = round(width_mm / 25.4 * dpi)
        png_buffer = BytesIO()
        figure.savefig(png_buffer, format="png", dpi=dpi, **save_kwargs)
        png_image = Image.open(png_buffer)
        target_height_px = round(png_image.height * target_width_px / png_image.width)
        png_image.resize(
            (target_width_px, target_height_px), Image.Resampling.LANCZOS
        ).save(stem.with_suffix(".png"), dpi=(dpi, dpi))

        svg_path = stem.with_suffix(".svg")
        figure.savefig(svg_path, format="svg", **save_kwargs)
        _set_svg_width_mm(svg_path, width_mm)

    return (export_figure_width_mm,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Strength curves — by model (mean over datasets)

    Same grid; each line is one **model**, averaging across datasets at each
    strength setting (±1 SD error bars). Full and bare versions export to `figures/figure_3/` (PNG, SVG, CSV).
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_3_DIR,
    FIGURE_3_EXPORT_DPI,
    FIGURE_3_PANEL_ASPECT,
    FIGURE_3_TITLE_FONT_SIZE,
    FIGURE_3_WIDTH_MM,
    FIGURE_FONT_SIZE,
    FixedLocator,
    FuncFormatter,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    MANIPULATION_X_TICKS,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_FIGURE_STYLES,
    MultipleLocator,
    PARAM_AXIS_LABELS,
    export_figure_width_mm,
    metrics_per_variant,
    mo,
    np,
    pd,
    plt,
):
    def _build_strength_curves_by_model():
        if metrics_per_variant.empty:
            return pd.DataFrame()
        return (
            metrics_per_variant.groupby(
                [
                    "canonical",
                    "intervention_name",
                    "param_key",
                    "param_value",
                    "model",
                ],
                observed=True,
            )["project_value"]
            .agg(
                project_value="mean",
                project_value_std=lambda values: float(values.std(ddof=1))
                if len(values) > 1
                else 0.0,
                n_datasets="count",
            )
            .reset_index()
            .sort_values(
                ["canonical", "intervention_name", "param_value", "model"],
                ascending=[True, True, True, True],
            )
        )

    def _plot_strength_grid_by_model(strength_curves_by_model, *, bare: bool = False):
        if strength_curves_by_model.empty:
            return None
        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial", "sans-serif"],
                "font.size": FIGURE_FONT_SIZE,
            }
        )
        n_rows = len(CANONICAL_ORDER)
        n_cols = len(MANIPULATION_ORDER)
        layout_width_in = FIGURE_3_WIDTH_MM / 25.4
        panel_width_in = layout_width_in / n_cols
        panel_height_in = panel_width_in * FIGURE_3_PANEL_ASPECT
        figure_height_in = panel_height_in * n_rows
        figure, axes_grid = plt.subplots(
            n_rows,
            n_cols,
            figsize=(layout_width_in, figure_height_in),
            squeeze=False,
            facecolor="white",
        )

        def _format_param_tick(manipulation: str, value: float) -> str:
            if manipulation == "downsample" and np.isclose(value, 1.0):
                return "1"
            if manipulation == "poisson_resampling":
                return f"{int(round(value))}"
            if manipulation == "local_smoothing":
                return f"{int(round(value))}"
            return f"{value:g}"

        def _set_panel_x_axis(
            plot_axis,
            manipulation: str,
            param_order: list[float],
            *,
            label_bottom: bool,
        ) -> None:
            x_ticks = MANIPULATION_X_TICKS[manipulation]
            plot_axis.xaxis.set_major_locator(FixedLocator(x_ticks))
            plot_axis.xaxis.set_major_formatter(
                FuncFormatter(
                    lambda value, _pos, _manipulation=manipulation: _format_param_tick(
                        _manipulation, value
                    )
                )
            )
            data_lo = min(param_order) if param_order else min(x_ticks)
            data_hi = max(param_order) if param_order else max(x_ticks)
            axis_lo = min(min(x_ticks), data_lo)
            axis_hi = max(max(x_ticks), data_hi)
            span = axis_hi - axis_lo if axis_hi > axis_lo else 1.0
            pad = span * 0.06
            if manipulation == "downsample":
                plot_axis.set_xlim(axis_lo - pad, axis_hi + pad)
                plot_axis.invert_xaxis()
            else:
                plot_axis.set_xlim(axis_lo - pad, axis_hi + pad)
            plot_axis.tick_params(
                axis="x",
                which="major",
                length=3,
                pad=3,
                labelsize=FIGURE_FONT_SIZE,
                labelbottom=label_bottom,
                bottom=True,
            )

        legend_entries: dict[str, object] = {}
        for row_idx, metric_name in enumerate(CANONICAL_ORDER):
            for col_idx, manipulation in enumerate(MANIPULATION_ORDER):
                plot_axis = axes_grid[row_idx, col_idx]
                panel_frame = strength_curves_by_model[
                    strength_curves_by_model["canonical"].eq(metric_name)
                    & strength_curves_by_model["intervention_name"].eq(manipulation)
                ]
                if panel_frame.empty:
                    plot_axis.set_axis_off()
                    continue
                param_order = sorted(panel_frame["param_value"].dropna().unique())
                is_bottom_row = row_idx == n_rows - 1
                is_left_col = col_idx == 0

                for model_name in MODELS:
                    model_frame = panel_frame[panel_frame["model"].eq(model_name)]
                    if model_frame.empty:
                        continue
                    indexed = model_frame.set_index("param_value")
                    curve = indexed["project_value"].reindex(param_order)
                    curve_std = indexed["project_value_std"].reindex(param_order).fillna(0.0)
                    if curve.dropna().empty:
                        continue
                    style = MODEL_FIGURE_STYLES[model_name]
                    x_values = curve.index.to_numpy()
                    y_values = curve.to_numpy()
                    yerr = curve_std.to_numpy()
                    artist = plot_axis.errorbar(
                        x_values,
                        y_values,
                        yerr=yerr,
                        color=style["color"],
                        linewidth=1.8,
                        marker=style["marker"],
                        markersize=5.5,
                        markerfacecolor=style["color"],
                        markeredgecolor="white",
                        markeredgewidth=0.6,
                        capsize=2.5,
                        capthick=0.8,
                        elinewidth=0.8,
                        label=MODEL_DISPLAY_NAMES[model_name],
                    )
                    legend_entries.setdefault(model_name, artist)
                _set_panel_x_axis(
                    plot_axis,
                    manipulation,
                    param_order,
                    label_bottom=is_bottom_row,
                )
                if row_idx == 0 and not bare:
                    plot_axis.set_title(
                        MANIPULATION_DISPLAY_NAMES[manipulation],
                        fontsize=FIGURE_3_TITLE_FONT_SIZE,
                        fontweight="bold",
                        pad=6,
                    )
                if is_bottom_row and not bare:
                    plot_axis.set_xlabel(
                        PARAM_AXIS_LABELS[manipulation],
                        fontsize=FIGURE_FONT_SIZE,
                        fontweight="bold",
                        labelpad=3,
                    )
                elif not is_bottom_row:
                    plot_axis.set_xlabel("")
                    plot_axis.tick_params(
                        axis="x", which="both", bottom=True, labelbottom=False
                    )
                if is_left_col and not bare:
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
                plot_axis.set_ylim(0.0, 1.08)
                plot_axis.yaxis.set_major_locator(MultipleLocator(0.2))
                plot_axis.spines["top"].set_visible(False)
                plot_axis.spines["right"].set_visible(False)
                plot_axis.spines["bottom"].set_visible(True)
                plot_axis.spines["left"].set_visible(True)
                plot_axis.spines["bottom"].set_color("#333333")
                plot_axis.spines["left"].set_color("#333333")
                plot_axis.yaxis.grid(
                    True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0
                )
                plot_axis.xaxis.grid(False)
                plot_axis.set_axisbelow(True)
        for col_idx in range(n_cols):
            bottom_axis = axes_grid[n_rows - 1, col_idx]
            if not bare and bottom_axis.xaxis.get_label().get_text():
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
                wspace=0.08,
            )
        else:
            figure.subplots_adjust(
                left=0.06,
                right=0.995,
                bottom=0.14,
                top=0.97,
                hspace=0.10,
                wspace=0.10,
            )
        return figure

    strength_curves_by_model = _build_strength_curves_by_model()
    strength_grid_model_fig = _plot_strength_grid_by_model(
        strength_curves_by_model,
        bare=False,
    )
    strength_grid_model_bare_fig = _plot_strength_grid_by_model(
        strength_curves_by_model,
        bare=True,
    )
    if strength_grid_model_fig is not None:
        FIGURE_3_DIR.mkdir(parents=True, exist_ok=True)
        _figure_stem = FIGURE_3_DIR / "strength_curves_by_model"
        _bare_figure_stem = FIGURE_3_DIR / "strength_curves_by_model_bare"
        export_figure_width_mm(
            strength_grid_model_fig,
            _figure_stem,
            FIGURE_3_WIDTH_MM,
            dpi=FIGURE_3_EXPORT_DPI,
        )
        export_figure_width_mm(
            strength_grid_model_bare_fig,
            _bare_figure_stem,
            FIGURE_3_WIDTH_MM,
            dpi=FIGURE_3_EXPORT_DPI,
        )
        strength_curves_by_model.assign(
            model=lambda frame: frame["model"].map(MODEL_DISPLAY_NAMES)
        ).to_csv(_figure_stem.with_suffix(".csv"), index=False)
    mo.vstack([strength_grid_model_fig, strength_grid_model_bare_fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model distortion and within-dataset ranks

    Left: cross-dataset metric distributions by model (grouped boxplots per metric).
    Right: within-dataset ranks (mean ± 1 SD across datasets). Combined figure exports
    at 16.5 cm width (full + bare) to `figures/figure_3/`.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_3_DIR,
    FIGURE_3_EXPORT_DPI,
    FIGURE_3_TITLE_FONT_SIZE,
    FIGURE_FONT_SIZE,
    FixedLocator,
    Line2D,
    METRIC_PALETTE,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_SUMMARY_FIGURE_ASPECT,
    MODEL_SUMMARY_WIDTH_MM,
    export_figure_width_mm,
    metrics_overall,
    mo,
    pd,
    plt,
    sns,
):
    def _build_model_distribution_export():
        if metrics_overall.empty:
            return pd.DataFrame()
        export_cols = [
            "dataset",
            "dataset_label",
            "dataset_family",
            "model",
            "canonical",
            "project_value",
        ]
        available_cols = [
            column for column in export_cols if column in metrics_overall.columns
        ]
        return (
            metrics_overall[available_cols]
            .assign(model=lambda frame: frame["model"].map(MODEL_DISPLAY_NAMES))
            .sort_values(["canonical", "model", "dataset"])
        )

    def _build_model_ranks():
        if metrics_overall.empty:
            return pd.DataFrame()
        ranked = metrics_overall.copy()
        ranked["rank"] = ranked.groupby(["dataset", "canonical"], observed=True)[
            "project_value"
        ].rank(ascending=False, method="average")
        return ranked

    _DIST_VALUE_Y_FLOOR = -0.06
    _DIST_VALUE_Y_TICKS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    _RANK_Y_PAD = 0.70

    def _build_model_ranks_export(ranked: pd.DataFrame):
        if ranked.empty:
            return pd.DataFrame()
        export_cols = [
            "dataset",
            "dataset_label",
            "dataset_family",
            "model",
            "canonical",
            "project_value",
            "rank",
        ]
        available_cols = [column for column in export_cols if column in ranked.columns]
        return (
            ranked[available_cols]
            .assign(model=lambda frame: frame["model"].map(MODEL_DISPLAY_NAMES))
            .sort_values(["canonical", "dataset", "rank", "model"])
        )

    def _style_summary_axis(plot_axis) -> None:
        plot_axis.spines["top"].set_visible(False)
        plot_axis.spines["right"].set_visible(False)
        plot_axis.spines["bottom"].set_color("#333333")
        plot_axis.spines["left"].set_color("#333333")
        plot_axis.yaxis.grid(
            True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0
        )
        plot_axis.xaxis.grid(False)
        plot_axis.set_axisbelow(True)
        plot_axis.tick_params(
            axis="both",
            which="both",
            direction="out",
            length=3,
            width=0.8,
            colors="#333333",
            labelsize=FIGURE_FONT_SIZE,
        )

    def _metric_legend_handles():
        return [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                color=METRIC_PALETTE[metric_name],
                markerfacecolor=METRIC_PALETTE[metric_name],
                markeredgecolor="white",
                markeredgewidth=0.6,
                markersize=5.5,
                label=metric_name,
            )
            for metric_name in CANONICAL_ORDER
        ]

    def _plot_model_distortion_and_ranks(ranked: pd.DataFrame, *, bare: bool = False):
        if metrics_overall.empty or ranked.empty:
            return None

        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Roboto", "DejaVu Sans", "Arial", "sans-serif"],
                "font.size": FIGURE_FONT_SIZE,
            }
        )
        width_in = MODEL_SUMMARY_WIDTH_MM / 25.4
        height_in = width_in * MODEL_SUMMARY_FIGURE_ASPECT
        figure, (ax_dist, ax_rank) = plt.subplots(
            1,
            2,
            figsize=(width_in, height_in),
            gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.16},
            facecolor="white",
        )
        model_labels = [MODEL_DISPLAY_NAMES[model_name] for model_name in MODELS]

        sns.boxplot(
            data=metrics_overall,
            x="model",
            y="project_value",
            hue="canonical",
            order=list(MODELS),
            hue_order=list(CANONICAL_ORDER),
            palette=METRIC_PALETTE,
            dodge=True,
            ax=ax_dist,
            fliersize=0,
            linewidth=0.8,
            legend=False,
        )
        ax_dist.set_xticklabels(model_labels, rotation=35, ha="right")
        ax_dist.set_ylim(_DIST_VALUE_Y_FLOOR, 1.0)
        ax_dist.yaxis.set_major_locator(FixedLocator(_DIST_VALUE_Y_TICKS))
        _style_summary_axis(ax_dist)

        sns.pointplot(
            data=ranked,
            x="model",
            y="rank",
            hue="canonical",
            order=list(MODELS),
            hue_order=list(CANONICAL_ORDER),
            palette=METRIC_PALETTE,
            dodge=0.35,
            errorbar="sd",
            markers="o",
            linestyles="",
            capsize=0.12,
            err_kws={"linewidth": 0.8},
            ax=ax_rank,
            legend=False,
        )
        ax_rank.set_xticklabels(model_labels, rotation=35, ha="right")
        ax_rank.set_ylim(1.0 - _RANK_Y_PAD, float(len(MODELS)) + _RANK_Y_PAD)
        ax_rank.yaxis.set_major_locator(
            FixedLocator(list(range(1, len(MODELS) + 1)))
        )
        ax_rank.invert_yaxis()
        _style_summary_axis(ax_rank)

        if bare:
            for plot_axis in (ax_dist, ax_rank):
                plot_axis.set_ylabel("")
                plot_axis.tick_params(
                    axis="y",
                    labelleft=True,
                    left=True,
                    labelsize=FIGURE_FONT_SIZE,
                )
                plot_axis.tick_params(
                    axis="x",
                    bottom=True,
                    labelbottom=True,
                    labelsize=FIGURE_FONT_SIZE,
                )
        else:
            ax_dist.set_title(
                "Average Distortion by Model",
                fontsize=FIGURE_3_TITLE_FONT_SIZE,
                fontweight="bold",
                pad=6,
            )
            ax_dist.set_ylabel("Metric Value", fontweight="bold")
            ax_rank.set_title(
                "Within Dataset Rank",
                fontsize=FIGURE_3_TITLE_FONT_SIZE,
                fontweight="bold",
                pad=6,
            )
            ax_rank.set_ylabel("Rank", fontweight="bold")

        ax_dist.set_xlabel("")
        ax_rank.set_xlabel("")

        legend_handles = _metric_legend_handles()
        figure.legend(
            legend_handles,
            [handle.get_label() for handle in legend_handles],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=len(CANONICAL_ORDER),
            frameon=False,
            fontsize=FIGURE_FONT_SIZE,
            handlelength=2.0,
            columnspacing=1.4,
        )
        figure.subplots_adjust(
            left=0.08,
            right=0.99,
            bottom=0.30 if bare else 0.26,
            top=0.90 if bare else 0.86,
            wspace=0.16,
        )
        return figure

    model_distribution_export = _build_model_distribution_export()
    model_ranks = _build_model_ranks()
    model_ranks_export = _build_model_ranks_export(model_ranks)
    model_summary_fig = _plot_model_distortion_and_ranks(model_ranks, bare=False)
    model_summary_bare_fig = _plot_model_distortion_and_ranks(model_ranks, bare=True)

    if not model_distribution_export.empty:
        FIGURE_3_DIR.mkdir(parents=True, exist_ok=True)
        model_distribution_export.to_csv(
            FIGURE_3_DIR / "model_performance_marginal_distribution.csv",
            index=False,
        )
    if not model_ranks_export.empty:
        FIGURE_3_DIR.mkdir(parents=True, exist_ok=True)
        model_ranks_export.to_csv(
            FIGURE_3_DIR / "within_dataset_model_ranks.csv",
            index=False,
        )
    if model_summary_fig is not None:
        _figure_stem = FIGURE_3_DIR / "model_distortion_and_ranks"
        _bare_figure_stem = FIGURE_3_DIR / "model_distortion_and_ranks_bare"
        export_figure_width_mm(
            model_summary_fig,
            _figure_stem,
            MODEL_SUMMARY_WIDTH_MM,
            dpi=FIGURE_3_EXPORT_DPI,
        )
        export_figure_width_mm(
            model_summary_bare_fig,
            _bare_figure_stem,
            MODEL_SUMMARY_WIDTH_MM,
            dpi=FIGURE_3_EXPORT_DPI,
        )
    mo.vstack([model_summary_fig, model_summary_bare_fig])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Dataset × model heatmaps

    Mean structure-preservation score across all manipulations for each dataset×model pair.
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_3_DIR,
    FIGURE_3_EXPORT_DPI,
    FIGURE_3_WIDTH_MM,
    FIGURE_FONT_SIZE,
    METRIC_FILE_SLUGS,
    MODELS,
    dataset_label_map,
    export_figure_width_mm,
    metrics_overall,
    mo,
    pd,
    plt,
    sns,
):
    def _dataset_model_matrix(metric_name: str) -> pd.DataFrame:
        metric_frame = metrics_overall[metrics_overall["canonical"].eq(metric_name)]
        if metric_frame.empty:
            return pd.DataFrame()
        matrix = metric_frame.pivot_table(
            index="dataset",
            columns="model",
            values="project_value",
            aggfunc="mean",
        )
        matrix = matrix.reindex(columns=list(MODELS))
        matrix.index = matrix.index.map(
            lambda dataset: dataset_label_map.get(dataset, dataset)
        )
        return matrix

    def _plot_dataset_model_heatmap(matrix: pd.DataFrame, *, title: str):
        n_rows = max(len(matrix), 1)
        height_in = max(2.5, 0.22 * n_rows + 0.8)
        width_in = FIGURE_3_WIDTH_MM / 25.4
        figure, heat_axis = plt.subplots(figsize=(width_in, height_in), facecolor="white")
        if matrix.empty:
            heat_axis.text(0.5, 0.5, "No data", ha="center", va="center")
            heat_axis.set_axis_off()
            return figure
        sns.heatmap(
            matrix,
            ax=heat_axis,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            linewidths=0.4,
            linecolor="white",
            cbar_kws={"label": "score", "shrink": 0.85},
        )
        heat_axis.set_title(title, fontsize=FIGURE_FONT_SIZE, fontweight="bold", pad=6)
        heat_axis.set_xlabel("")
        heat_axis.set_ylabel("")
        heat_axis.tick_params(axis="x", labelsize=FIGURE_FONT_SIZE, rotation=35)
        heat_axis.tick_params(axis="y", labelsize=FIGURE_FONT_SIZE)
        figure.tight_layout()
        return figure

    dataset_model_figures = []
    for metric_name in CANONICAL_ORDER:
        matrix = _dataset_model_matrix(metric_name)
        figure = _plot_dataset_model_heatmap(matrix, title=metric_name)
        dataset_model_figures.append(figure)
        if not matrix.empty:
            slug = METRIC_FILE_SLUGS[metric_name]
            export_figure_width_mm(
                figure,
                FIGURE_3_DIR / f"dataset_model_heatmap_{slug}",
                FIGURE_3_WIDTH_MM,
                dpi=FIGURE_3_EXPORT_DPI,
            )
            matrix.to_csv(FIGURE_3_DIR / f"dataset_model_heatmap_{slug}.csv")

    mo.vstack(dataset_model_figures)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Metric correlation

    Spearman correlation between the four structure-preservation metrics, pooling all
    dataset×model pairs (each point is one pair's manipulation-averaged score).
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_3_DIR,
    FIGURE_3_EXPORT_DPI,
    FIGURE_FONT_SIZE,
    METRIC_CORRELATION_WIDTH_MM,
    export_figure_width_mm,
    metrics_overall,
    pd,
    plt,
    sns,
):
    def _metric_correlation_matrix() -> pd.DataFrame:
        if metrics_overall.empty:
            return pd.DataFrame()
        wide = metrics_overall.pivot_table(
            index=["dataset", "model"],
            columns="canonical",
            values="project_value",
            aggfunc="mean",
        )
        return wide.reindex(columns=list(CANONICAL_ORDER)).corr(method="spearman")

    def _plot_metric_correlation_heatmap(corr: pd.DataFrame):
        width_in = METRIC_CORRELATION_WIDTH_MM / 25.4
        figure, heat_axis = plt.subplots(figsize=(width_in, width_in), facecolor="white")
        if corr.empty:
            heat_axis.text(0.5, 0.5, "No data", ha="center", va="center")
            heat_axis.set_axis_off()
            return figure
        sns.heatmap(
            corr,
            ax=heat_axis,
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            annot=True,
            fmt=".2f",
            annot_kws={"fontsize": FIGURE_FONT_SIZE},
            linewidths=0.4,
            linecolor="white",
            square=True,
            cbar_kws={"label": "Spearman r", "shrink": 0.85},
        )
        heat_axis.set_xlabel("")
        heat_axis.set_ylabel("")
        heat_axis.tick_params(axis="both", labelsize=FIGURE_FONT_SIZE, rotation=0)
        figure.tight_layout()
        return figure

    metric_correlation = _metric_correlation_matrix()
    metric_correlation_fig = _plot_metric_correlation_heatmap(metric_correlation)
    if not metric_correlation.empty:
        export_figure_width_mm(
            metric_correlation_fig,
            FIGURE_3_DIR / "metric_correlation_heatmap",
            METRIC_CORRELATION_WIDTH_MM,
            dpi=FIGURE_3_EXPORT_DPI,
        )
        metric_correlation.to_csv(FIGURE_3_DIR / "metric_correlation_heatmap.csv")

    metric_correlation_fig
    return


if __name__ == "__main__":
    app.run()
