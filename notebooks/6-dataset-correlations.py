import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Dataset metadata vs manipulation scores

    Relates **structure-preservation scores** (manipulation-averaged project metrics from
    `6-analysis`) to curated dataset labels in `data/test-datasets.csv`.

    Views: scores by **sequencing technology**, **publication year**, and **primary tissue**.
    A **tissue–technology** panel shows how strongly tissues map to specific technologies.

    Only complete dataset×model pairs (all manipulations + reference embedding) are included,
    matching `4.1-manipulation-analysis.py`. Figures export to `figures/figure_5/`.
    """)
    return


@app.cell
def _():
    import sys
    import warnings
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from scfm_controlled_manipulations.dataset_labels import assign_dataset_labels
    from scfm_controlled_manipulations.io import embedding_path

    warnings.filterwarnings("ignore", category=FutureWarning)

    REPO_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO_ROOT))

    CURATED_DATASETS_PATH = REPO_ROOT / "data" / "test-datasets.csv"
    FIGURE_5_DIR = REPO_ROOT / "figures" / "figure_5"

    VAULT = Path("/vault/amoneim/scfm-controlled-manipulations")
    ANALYSIS_ROOT = VAULT / "6-analysis"
    MANIPULATIONS_ROOT = VAULT / "4-manipulations"
    EMBEDDINGS_ROOT = VAULT / "5.2-manipulation-embeddings"

    MODELS = ("pca", "scgpt", "geneformer", "scfoundation", "scimilarity", "scconcept")
    MODEL_DISPLAY_NAMES = {
        "pca": "PCA",
        "scgpt": "scGPT",
        "geneformer": "Geneformer",
        "scfoundation": "scFoundation",
        "scimilarity": "SCimilarity",
        "scconcept": "scConcept",
    }
    REFERENCE_INTERVENTION_ID = "reference"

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
    TISSUE_MIN_OBS = 6

    FIGURE_FONT_SIZE = 8
    FIGURE_5_TITLE_FONT_SIZE = 8
    FIGURE_5_WIDTH_MM = 180
    FIGURE_5_EXPORT_DPI = 300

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
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": FIGURE_5_EXPORT_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    MODEL_PALETTE = {
        model: TABLEAU_COLORBLIND10[idx % len(TABLEAU_COLORBLIND10)]
        for idx, model in enumerate(MODELS)
    }
    return (
        ANALYSIS_ROOT,
        CANONICAL_METRICS,
        CANONICAL_ORDER,
        CURATED_DATASETS_PATH,
        EMBEDDINGS_ROOT,
        EXCLUDE_INTERVENTIONS,
        FIGURE_5_DIR,
        FIGURE_5_EXPORT_DPI,
        FIGURE_5_TITLE_FONT_SIZE,
        FIGURE_5_WIDTH_MM,
        FIGURE_FONT_SIZE,
        INTERVENTION_COL,
        MANIPULATIONS_ROOT,
        MODELS,
        MODEL_DISPLAY_NAMES,
        MODEL_PALETTE,
        PROJECT_SPACE,
        REFERENCE_INTERVENTION_ID,
        TABLEAU_COLORBLIND10,
        TISSUE_MIN_OBS,
        assign_dataset_labels,
        embedding_path,
        mo,
        pd,
        plt,
        sns,
    )


@app.cell
def _(CURATED_DATASETS_PATH, assign_dataset_labels, pd):
    def normalize_technology(technology: str) -> str:
        tech = str(technology).strip().lower()
        if "10x" in tech:
            return "10x"
        if "visium" in tech:
            return "Visium"
        if "spatial" in tech:
            return "Spatial transcriptomics"
        if "smart" in tech:
            return "Smart-seq"
        if "fluidigm" in tech:
            return "Fluidigm C1"
        if "indrops" in tech:
            return "inDrops"
        if "rhapsody" in tech:
            return "BD Rhapsody"
        if tech == "multiple":
            return "Multiple"
        if "mrna" in tech:
            return "mRNA-seq"
        return str(technology).strip()

    def primary_tissue(tissues: str) -> str:
        parts = [part.strip() for part in str(tissues).split(",") if part.strip()]
        return parts[0] if parts else "Unknown"

    curated_datasets = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_PATH))
    curated_dataset_names = curated_datasets["dataset"].astype(str).tolist()
    curated_dataset_set = frozenset(curated_dataset_names)

    dataset_inventory = curated_datasets.assign(
        technology_group=lambda frame: frame["Technology"].map(normalize_technology),
        primary_tissue=lambda frame: frame["Tissues"].map(primary_tissue),
        publication_year=pd.to_numeric(
            curated_datasets["Publication date"], errors="coerce"
        ).astype("Int64"),
    )
    return curated_dataset_names, curated_dataset_set, dataset_inventory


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
    complete_pairs: set[tuple[str, str]] = set()
    for _dataset in curated_dataset_names:
        if _dataset not in curated_dataset_set:
            continue
        manip_dir = MANIPULATIONS_ROOT / _dataset
        if not manip_dir.is_dir():
            continue
        expected = {path.stem for path in manip_dir.glob("*.h5ad") if path.is_file()}
        expected_manip = expected - {REFERENCE_INTERVENTION_ID}
        if not expected_manip:
            continue
        for _model in MODELS:
            _metrics_path = ANALYSIS_ROOT / _dataset / "evaluation" / f"{_model}_metrics.csv"
            if not _metrics_path.is_file():
                continue
            evaluated = set(
                pd.read_csv(_metrics_path, usecols=["intervention_id"])["intervention_id"].astype(
                    str
                )
            )
            evaluated_manip = evaluated - {REFERENCE_INTERVENTION_ID}
            ref_path = embedding_path(
                EMBEDDINGS_ROOT / _dataset, _model, REFERENCE_INTERVENTION_ID
            )
            if (
                len(evaluated_manip) == len(expected_manip)
                and ref_path.is_file()
                and ref_path.stat().st_size > 0
            ):
                complete_pairs.add((_dataset, _model))

    complete_pairs = {
        (dataset, model)
        for dataset, model in complete_pairs
        if dataset in curated_dataset_set
    }
    return (complete_pairs,)


@app.cell
def _(
    ANALYSIS_ROOT,
    CANONICAL_METRICS,
    EXCLUDE_INTERVENTIONS,
    INTERVENTION_COL,
    MODELS,
    PROJECT_SPACE,
    complete_pairs: set[tuple[str, str]],
    curated_dataset_names,
    curated_dataset_set,
    dataset_inventory,
    pd,
):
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
            metric_frames.append(pd.read_csv(_metrics_path).assign(dataset=_dataset))

    metrics_raw = (
        pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    )
    if metrics_raw.empty:
        scores_long = pd.DataFrame()
    else:
        frame = metrics_raw[metrics_raw["space"].astype(str).eq(PROJECT_SPACE)].copy()
        frame = frame[frame["metric_name"].isin(CANONICAL_METRICS)]
        if INTERVENTION_COL in frame.columns and EXCLUDE_INTERVENTIONS:
            frame = frame[~frame[INTERVENTION_COL].astype(str).isin(EXCLUDE_INTERVENTIONS)]
        frame["canonical"] = frame["metric_name"].map(CANONICAL_METRICS)
        frame["value_mean"] = pd.to_numeric(frame["value_mean"], errors="coerce")
        frame = frame.dropna(subset=["value_mean"])
        per_variant = (
            frame.groupby(
                ["dataset", "model", "canonical", "intervention_id", INTERVENTION_COL],
                observed=True,
            )["value_mean"]
            .mean()
            .reset_index(name="project_value")
        )
        scores_long = (
            per_variant.groupby(["dataset", "model", "canonical"], observed=True)["project_value"]
            .mean()
            .reset_index()
        )

    meta_cols = [
        "dataset",
        "dataset_label",
        "technology_group",
        "primary_tissue",
        "publication_year",
    ]
    dataset_meta = dataset_inventory[meta_cols].drop_duplicates("dataset")
    if not scores_long.empty:
        scores_long = scores_long.merge(dataset_meta, on="dataset", how="inner")
    return (scores_long,)


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_5_EXPORT_DPI,
    FIGURE_5_TITLE_FONT_SIZE,
    FIGURE_5_WIDTH_MM,
    FIGURE_FONT_SIZE,
    MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_PALETTE,
    TABLEAU_COLORBLIND10,
    TISSUE_MIN_OBS,
    pd,
    plt,
    sns,
):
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
        figure, stem, width_mm: float, *, dpi: int = FIGURE_5_EXPORT_DPI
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
        with plt.rc_context({"svg.fonttype": "path"}):
            figure.savefig(svg_path, format="svg", **save_kwargs)
        _set_svg_width_mm(svg_path, width_mm)

    def _style_axis(plot_axis) -> None:
        plot_axis.spines["top"].set_visible(False)
        plot_axis.spines["right"].set_visible(False)
        plot_axis.spines["bottom"].set_color("#333333")
        plot_axis.spines["left"].set_color("#333333")
        plot_axis.spines["bottom"].set_linewidth(1.2)
        plot_axis.spines["left"].set_linewidth(1.2)
        plot_axis.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0)
        plot_axis.xaxis.grid(False)
        plot_axis.set_axisbelow(True)
        plot_axis.tick_params(axis="both", labelsize=FIGURE_FONT_SIZE, length=3, width=0.8)

    def _model_legend_handles():
        return [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                color=MODEL_PALETTE[_model],
                markerfacecolor=MODEL_PALETTE[_model],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=4.5,
                label=MODEL_DISPLAY_NAMES[_model],
            )
            for _model in MODELS
        ]

    def _set_vertical_xlabels(plot_axis, *, show_labels: bool) -> None:
        plot_axis.tick_params(axis="x", labelbottom=show_labels)
        if show_labels:
            for tick_label in plot_axis.get_xticklabels():
                tick_label.set_rotation(90)
                tick_label.set_ha("center")
                tick_label.set_va("top")

    def _tissue_groups(frame, *, min_obs: int):
        if frame.empty:
            return pd.DataFrame(), []
        group_counts = frame.groupby("primary_tissue", observed=True).size()
        kept_groups = group_counts[group_counts >= min_obs].index.astype(str).tolist()
        plot_frame = frame[frame["primary_tissue"].astype(str).isin(kept_groups)]
        if plot_frame.empty:
            return plot_frame, []
        group_order = (
            plot_frame.groupby("primary_tissue", observed=True)["project_value"]
            .median()
            .sort_values(ascending=False)
            .index.astype(str)
            .tolist()
        )
        return plot_frame, group_order

    def _technology_palette(technologies: list[str]) -> dict[str, str]:
        return {
            technology: TABLEAU_COLORBLIND10[idx % len(TABLEAU_COLORBLIND10)]
            for idx, technology in enumerate(technologies)
        }

    def _technology_legend_handles(palette: dict[str, str]):
        return [
            plt.Line2D(
                [0],
                [0],
                marker="o",
                linestyle="",
                color=palette[technology],
                markerfacecolor=palette[technology],
                markeredgecolor="white",
                markeredgewidth=0.5,
                markersize=4.5,
                label=technology,
            )
            for technology in palette
        ]

    def plot_grouped_category_figure(
        frame,
        *,
        group_col: str,
        x_label: str,
        min_obs: int = 1,
    ):
        width_in = FIGURE_5_WIDTH_MM / 25.4
        height_in = width_in * 0.72
        figure, axes_grid = plt.subplots(
            2, 2, figsize=(width_in, height_in), squeeze=False, facecolor="white"
        )
        if frame.empty:
            axes_grid[0, 0].text(0.5, 0.5, "No data", ha="center", va="center")
            return figure

        group_counts = frame.groupby(group_col, observed=True).size()
        kept_groups = group_counts[group_counts >= min_obs].index.astype(str).tolist()
        plot_frame = frame[frame[group_col].astype(str).isin(kept_groups)]
        if plot_frame.empty:
            axes_grid[0, 0].text(0.5, 0.5, "No groups above threshold", ha="center", va="center")
            return figure

        group_order = (
            plot_frame.groupby(group_col, observed=True)["project_value"]
            .median()
            .sort_values(ascending=False)
            .index.astype(str)
            .tolist()
        )
        for axis_idx, metric_name in enumerate(CANONICAL_ORDER):
            row_idx, col_idx = divmod(axis_idx, 2)
            plot_axis = axes_grid[row_idx, col_idx]
            panel = plot_frame[plot_frame["canonical"].eq(metric_name)]
            sns.boxplot(
                data=panel,
                x=group_col,
                y="project_value",
                order=group_order,
                color="#DDDDDD",
                width=0.55,
                fliersize=0,
                linewidth=0.8,
                ax=plot_axis,
            )
            sns.stripplot(
                data=panel,
                x=group_col,
                y="project_value",
                order=group_order,
                hue="model",
                hue_order=list(MODELS),
                palette=MODEL_PALETTE,
                dodge=True,
                jitter=0.18,
                size=3.0,
                linewidth=0.4,
                edgecolor="white",
                alpha=0.9,
                ax=plot_axis,
                legend=False,
            )
            plot_axis.set_ylim(0.0, 1.08)
            _style_axis(plot_axis)
            plot_axis.set_title(
                metric_name,
                fontsize=FIGURE_5_TITLE_FONT_SIZE,
                fontweight="bold",
                pad=4,
            )
            if row_idx == 1:
                plot_axis.set_xlabel(x_label, fontweight="bold")
            else:
                plot_axis.set_xlabel("")
            _set_vertical_xlabels(plot_axis, show_labels=row_idx == 1)
            plot_axis.set_ylabel("Score" if col_idx == 0 else "", fontweight="bold")

        figure.legend(
            _model_legend_handles(),
            [MODEL_DISPLAY_NAMES[_model] for _model in MODELS],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=len(MODELS),
            frameon=False,
            fontsize=FIGURE_FONT_SIZE,
            handlelength=1.6,
            columnspacing=1.1,
        )
        figure.subplots_adjust(
            left=0.08, right=0.99, bottom=0.28, top=0.92, hspace=0.30, wspace=0.14
        )
        return figure

    def plot_technology_figure(frame):
        return plot_grouped_category_figure(
            frame,
            group_col="technology_group",
            x_label="Technology",
            min_obs=1,
        )

    def plot_tissue_figure(frame):
        return plot_grouped_category_figure(
            frame,
            group_col="primary_tissue",
            x_label="Primary tissue",
            min_obs=TISSUE_MIN_OBS,
        )

    def plot_tissue_10x_figure(frame):
        tenx_frame = frame[frame["technology_group"].eq("10x")]
        return plot_grouped_category_figure(
            tenx_frame,
            group_col="primary_tissue",
            x_label="Primary tissue (10x only)",
            min_obs=TISSUE_MIN_OBS,
        )

    def plot_tissue_technology_dependency_figure(frame):
        plot_frame, tissue_order = _tissue_groups(frame, min_obs=TISSUE_MIN_OBS)
        width_in = FIGURE_5_WIDTH_MM / 25.4
        height_in = width_in * 0.72
        figure, axes_grid = plt.subplots(
            2, 2, figsize=(width_in, height_in), squeeze=False, facecolor="white"
        )

        if plot_frame.empty:
            axes_grid[0, 0].text(0.5, 0.5, "No data", ha="center", va="center")
            return figure

        tech_order = (
            plot_frame["technology_group"]
            .value_counts()
            .index.astype(str)
            .tolist()
        )
        tech_palette = _technology_palette(tech_order)

        for axis_idx, metric_name in enumerate(CANONICAL_ORDER):
            row_idx, col_idx = divmod(axis_idx, 2)
            plot_axis = axes_grid[row_idx, col_idx]
            panel = plot_frame[plot_frame["canonical"].eq(metric_name)]
            sns.boxplot(
                data=panel,
                x="primary_tissue",
                y="project_value",
                order=tissue_order,
                color="#DDDDDD",
                width=0.55,
                fliersize=0,
                linewidth=0.8,
                ax=plot_axis,
            )
            sns.stripplot(
                data=panel,
                x="primary_tissue",
                y="project_value",
                order=tissue_order,
                hue="technology_group",
                hue_order=tech_order,
                palette=tech_palette,
                dodge=True,
                jitter=0.18,
                size=3.0,
                linewidth=0.4,
                edgecolor="white",
                alpha=0.9,
                ax=plot_axis,
                legend=False,
            )
            plot_axis.set_ylim(0.0, 1.08)
            _style_axis(plot_axis)
            plot_axis.set_title(
                metric_name,
                fontsize=FIGURE_5_TITLE_FONT_SIZE,
                fontweight="bold",
                pad=4,
            )
            if row_idx == 1:
                plot_axis.set_xlabel("Primary tissue", fontweight="bold")
            else:
                plot_axis.set_xlabel("")
            _set_vertical_xlabels(plot_axis, show_labels=row_idx == 1)
            plot_axis.set_ylabel("Score" if col_idx == 0 else "", fontweight="bold")

        figure.legend(
            _technology_legend_handles(tech_palette),
            list(tech_palette),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=min(len(tech_palette), 5),
            frameon=False,
            fontsize=FIGURE_FONT_SIZE,
            handlelength=1.6,
            columnspacing=1.1,
        )
        figure.subplots_adjust(
            left=0.08, right=0.99, bottom=0.28, top=0.92, hspace=0.30, wspace=0.14
        )
        return figure

    def plot_publication_year_figure(frame):
        year_frame = frame.dropna(subset=["publication_year"])
        width_in = FIGURE_5_WIDTH_MM / 25.4
        height_in = width_in * 0.72
        figure, axes_grid = plt.subplots(
            2, 2, figsize=(width_in, height_in), squeeze=False, facecolor="white"
        )
        if year_frame.empty:
            axes_grid[0, 0].text(0.5, 0.5, "No data", ha="center", va="center")
            return figure
        for axis_idx, metric_name in enumerate(CANONICAL_ORDER):
            row_idx, col_idx = divmod(axis_idx, 2)
            plot_axis = axes_grid[row_idx, col_idx]
            panel = year_frame[year_frame["canonical"].eq(metric_name)]
            for _model in MODELS:
                model_panel = panel[panel["model"].eq(_model)]
                if model_panel.empty:
                    continue
                plot_axis.scatter(
                    model_panel["publication_year"],
                    model_panel["project_value"],
                    c=MODEL_PALETTE[_model],
                    s=24,
                    linewidths=0.5,
                    edgecolors="white",
                    alpha=0.85,
                )
            plot_axis.set_xlim(2014.5, 2025.5)
            plot_axis.set_ylim(0.0, 1.08)
            _style_axis(plot_axis)
            plot_axis.set_title(
                metric_name,
                fontsize=FIGURE_5_TITLE_FONT_SIZE,
                fontweight="bold",
                pad=4,
            )
            if row_idx == 1:
                plot_axis.set_xlabel("Publication year", fontweight="bold")
            else:
                plot_axis.set_xlabel("")
            plot_axis.set_ylabel("Score" if col_idx == 0 else "", fontweight="bold")
        figure.legend(
            handles=_model_legend_handles(),
            labels=[MODEL_DISPLAY_NAMES[_model] for _model in MODELS],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=len(MODELS),
            frameon=False,
            fontsize=FIGURE_FONT_SIZE,
            handlelength=1.6,
            columnspacing=1.1,
        )
        figure.subplots_adjust(
            left=0.08, right=0.99, bottom=0.16, top=0.92, hspace=0.24, wspace=0.14
        )
        return figure

    return (
        export_figure_width_mm,
        plot_publication_year_figure,
        plot_technology_figure,
        plot_tissue_10x_figure,
        plot_tissue_figure,
        plot_tissue_technology_dependency_figure,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scores by technology
    """)
    return


@app.cell
def _(
    FIGURE_5_DIR,
    FIGURE_5_EXPORT_DPI,
    FIGURE_5_WIDTH_MM,
    export_figure_width_mm,
    plot_technology_figure,
    scores_long,
):
    tech_fig = plot_technology_figure(scores_long)
    if not scores_long.empty:
        export_figure_width_mm(
            tech_fig,
            FIGURE_5_DIR / "scores_by_technology",
            FIGURE_5_WIDTH_MM,
            dpi=FIGURE_5_EXPORT_DPI,
        )
        scores_long.to_csv(FIGURE_5_DIR / "scores_by_technology_data.csv", index=False)
    tech_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Publication year
    """)
    return


@app.cell
def _(
    FIGURE_5_DIR,
    FIGURE_5_EXPORT_DPI,
    FIGURE_5_WIDTH_MM,
    export_figure_width_mm,
    plot_publication_year_figure,
    scores_long,
):
    year_fig = plot_publication_year_figure(scores_long)
    if not scores_long.empty:
        export_figure_width_mm(
            year_fig,
            FIGURE_5_DIR / "scores_by_publication_year",
            FIGURE_5_WIDTH_MM,
            dpi=FIGURE_5_EXPORT_DPI,
        )
    year_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scores by primary tissue

    Uses the first tissue listed in `Tissues` (multi-tissue datasets keep only the primary label).
    Groups with fewer than six observations are omitted.
    """)
    return


@app.cell
def _(
    FIGURE_5_DIR,
    FIGURE_5_EXPORT_DPI,
    FIGURE_5_WIDTH_MM,
    export_figure_width_mm,
    plot_tissue_figure,
    scores_long,
):
    tissue_fig = plot_tissue_figure(scores_long)
    if not scores_long.empty:
        export_figure_width_mm(
            tissue_fig,
            FIGURE_5_DIR / "scores_by_tissue",
            FIGURE_5_WIDTH_MM,
            dpi=FIGURE_5_EXPORT_DPI,
        )
        scores_long.to_csv(FIGURE_5_DIR / "scores_by_tissue_data.csv", index=False)
    tissue_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scores by primary tissue (10x only)

    Same layout as above, restricted to **10x** datasets to reduce tissue–technology confounding.
    """)
    return


@app.cell
def _(
    FIGURE_5_DIR,
    FIGURE_5_EXPORT_DPI,
    FIGURE_5_WIDTH_MM,
    export_figure_width_mm,
    plot_tissue_10x_figure,
    scores_long,
):
    tissue_10x_fig = plot_tissue_10x_figure(scores_long)
    if not scores_long.empty:
        export_figure_width_mm(
            tissue_10x_fig,
            FIGURE_5_DIR / "scores_by_tissue_10x",
            FIGURE_5_WIDTH_MM,
            dpi=FIGURE_5_EXPORT_DPI,
        )
    tissue_10x_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Tissue vs technology

    Same tissue layout as above, with points colored by **technology** rather than model.
    """)
    return


@app.cell
def _(
    FIGURE_5_DIR,
    FIGURE_5_EXPORT_DPI,
    FIGURE_5_WIDTH_MM,
    export_figure_width_mm,
    plot_tissue_technology_dependency_figure,
    scores_long,
):
    tissue_tech_fig = plot_tissue_technology_dependency_figure(scores_long)
    if not scores_long.empty:
        export_figure_width_mm(
            tissue_tech_fig,
            FIGURE_5_DIR / "tissue_technology_dependency",
            FIGURE_5_WIDTH_MM,
            dpi=FIGURE_5_EXPORT_DPI,
        )
    tissue_tech_fig
    return


if __name__ == "__main__":
    app.run()
