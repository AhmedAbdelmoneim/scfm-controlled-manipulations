import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Manipulation triage

    Diagnose **why** dataset×model combinations are missing manipulation results before
    re-embedding or re-evaluating.

      **Workflow**
    1. **Coverage** — which combinations are incomplete?
    2. **Pipeline gap** — failure at embed (`5.2-manipulation-embeddings`) vs evaluate (`6-analysis`)?
    3. **Root-cause tags** — zero-count cells, low gene overlap, missing reference, etc.
    4. **Zero-count audit** — which manipulation files contain empty cells (breaks scFoundation)?
    5. **Gene vocabulary** — overlap with each FM vocab on `reference.h5ad` (dynverse vs cellxgene vs spatial).
    6. **Reference benchmarks** — scIB cell-type / batch and trajectory metrics on reference embeddings (`5.1-reference-embeddings`).
    7. **Drill-down** — pick a dataset for file-level detail.

    Known failure modes from embed logs:
    - **Zero-count cells** after `gene_dropout` / `downsample` → scFoundation `IndexError` (HER2ST A–D).
    - **&lt;5000 gene overlap** → scimilarity / scgpt hard fail (dynverse D15–D20a).
    - **Ensembl ID format** → geneformer / scconcept tokenization fail despite overlap (D13).
    - **CUDA OOM** → pancrm, D10a scFoundation (not detectable from h5ad alone).
    """)
    return


@app.cell
def _():
    from concurrent.futures import ThreadPoolExecutor
    import re
    import sys
    import warnings
    from pathlib import Path

    import anndata as ad
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import seaborn as sns
    from scfm_controlled_manipulations.dataset_labels import (
        assign_dataset_labels,
        dataset_picker_options,
        default_picker_key,
    )
    from scfm_controlled_manipulations.embed_input_validation import (
        DEFAULT_MIN_INTERSECTION_GENES,
        _normalize_ensembl_set,
        _normalize_gene_set,
        extract_ensembl_ids,
        extract_gene_symbols,
        load_bundled_model_gene_lists_from_repo,
        prepare_model_vocab_sets,
    )
    from scfm_controlled_manipulations.fm_gene_resolver import _looks_like_ensembl_id
    from scfm_controlled_manipulations.io import (
        embedding_path,
        evaluation_scib_metrics_csv_path,
        evaluation_trajectory_metrics_csv_path,
    )
    from scfm_controlled_manipulations.qc import observation_total_counts

    warnings.filterwarnings("ignore", category=FutureWarning)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.figsize"] = (12, 8)

    REPO_ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(REPO_ROOT))

    CURATED_DATASETS_PATH = REPO_ROOT / "data" / "test-datasets.csv"
    FM_REPO = Path.home() / "transcriptomic-fms"

    VAULT = Path("/vault/amoneim/scfm-controlled-manipulations")
    ANALYSIS_ROOT = VAULT / "6-analysis"
    MANIPULATIONS_ROOT = VAULT / "4-manipulations"
    EMBEDDINGS_ROOT = VAULT / "5.2-manipulation-embeddings"
    REFERENCE_EMBEDDINGS_ROOT = VAULT / "5.1-reference-embeddings"

    SCIB_CELL_TYPE_CATEGORY = "bio_conservation_metrics"
    SCIB_BATCH_CATEGORY = "batch_correction_metrics"
    TRAJECTORY_CATEGORY = "trajectory_metrics"

    MODELS = ("pca", "scgpt", "geneformer", "scfoundation", "scimilarity", "scconcept")
    REFERENCE_INTERVENTION_ID = "reference"
    INTERVENTION_NAME_RE = re.compile(r"^(.+)_[0-9a-f]{12}$")

    MANIPULATION_ORDER = (
        "downsample",
        "gene_dropout",
        "poisson_resampling",
        "local_smoothing",
    )

    CAUSE_LABELS = {
        "ok": "Complete",
        "zero_count_cells": "Zero-count cells in manipulations",
        "low_symbol_overlap": "Gene symbol overlap < 5000 (scimilarity/scgpt)",
        "low_ensembl_overlap": "Ensembl overlap too low (geneformer/scconcept)",
        "embed_failed": "Embeddings missing on disk",
        "eval_gap": "Embedded but not in metrics CSV",
        "missing_reference": "Reference embedding missing",
        "partial_unknown": "Partial / investigate manually",
    }
    return (
        ANALYSIS_ROOT,
        CURATED_DATASETS_PATH,
        EMBEDDINGS_ROOT,
        INTERVENTION_NAME_RE,
        MANIPULATIONS_ROOT,
        MODELS,
        REFERENCE_EMBEDDINGS_ROOT,
        REFERENCE_INTERVENTION_ID,
        SCIB_BATCH_CATEGORY,
        SCIB_CELL_TYPE_CATEGORY,
        TRAJECTORY_CATEGORY,
        assign_dataset_labels,
        embedding_path,
        evaluation_scib_metrics_csv_path,
        evaluation_trajectory_metrics_csv_path,
        mo,
        pd,
        plt,
        sns,
    )


@app.cell
def _(CURATED_DATASETS_PATH, assign_dataset_labels, pd):
    def _parse_task_flag(value) -> bool:
        if isinstance(value, bool):
            return value
        if pd.isna(value):
            return False
        return str(value).strip().upper() in {"TRUE", "1", "T", "YES", "Y"}

    curated_datasets = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_PATH))
    for column in (
        "Downsampled",
        "Cell type task",
        "Batch task",
        "Trajectory task",
        "Perturbation task",
    ):
        curated_datasets[column] = curated_datasets[column].map(_parse_task_flag)
    curated_dataset_names = curated_datasets["dataset"].tolist()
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

    dataset_meta = curated_datasets.assign(
        dataset_family=lambda frame: frame["Meta origin"].map(dataset_family),
    )[
        [
            "dataset",
            "dataset_label",
            "Meta origin",
            "dataset_family",
            "Tissues",
            "Technology",
            "Cell type task",
            "Batch task",
            "Trajectory task",
        ]
    ]
    return curated_dataset_names, dataset_label_map, dataset_meta


@app.cell
def _(
    ANALYSIS_ROOT,
    EMBEDDINGS_ROOT,
    INTERVENTION_NAME_RE,
    MANIPULATIONS_ROOT,
    MODELS,
    REFERENCE_INTERVENTION_ID,
    curated_dataset_names,
    embedding_path,
    pd,
):
    def parse_intervention_name(intervention_id: str) -> str:
        if intervention_id == REFERENCE_INTERVENTION_ID:
            return REFERENCE_INTERVENTION_ID
        match = INTERVENTION_NAME_RE.match(intervention_id)
        return match.group(1) if match else intervention_id

    def expected_intervention_ids(dataset: str) -> set[str]:
        manip_dir = MANIPULATIONS_ROOT / dataset
        if not manip_dir.is_dir():
            return set()
        return {path.stem for path in manip_dir.glob("*.h5ad") if path.is_file()}

    def evaluated_intervention_ids(dataset: str, model: str) -> set[str]:
        metrics_path = ANALYSIS_ROOT / dataset / "evaluation" / f"{model}_metrics.csv"
        if not metrics_path.is_file():
            return set()
        frame = pd.read_csv(metrics_path, usecols=["intervention_id"])
        return set(frame["intervention_id"].astype(str))

    def embedded_intervention_ids(dataset: str, model: str) -> dict[str, int]:
        """Map intervention_id -> file size bytes on disk."""
        embed_root = EMBEDDINGS_ROOT / dataset
        sizes: dict[str, int] = {}
        for path in embed_root.glob(f"{model}/*.h5ad"):
            if not path.is_file():
                continue
            prefix = f"{model}_"
            intervention_id = (
                path.stem[len(prefix) :] if path.stem.startswith(prefix) else path.stem
            )
            sizes[intervention_id] = path.stat().st_size
        return sizes

    def has_reference_embedding(dataset: str, model: str) -> bool:
        path = embedding_path(
            EMBEDDINGS_ROOT / dataset, model, REFERENCE_INTERVENTION_ID
        )
        return path.is_file() and path.stat().st_size > 0

    def build_coverage_table() -> pd.DataFrame:
        metrics_cache: dict[tuple[str, str], set[str]] = {}
        embed_cache: dict[tuple[str, str], dict[str, int]] = {}

        def cached_evaluated(dataset: str, model: str) -> set[str]:
            key = (dataset, model)
            if key not in metrics_cache:
                metrics_cache[key] = evaluated_intervention_ids(dataset, model)
            return metrics_cache[key]

        def cached_embedded(dataset: str, model: str) -> dict[str, int]:
            key = (dataset, model)
            if key not in embed_cache:
                embed_cache[key] = embedded_intervention_ids(dataset, model)
            return embed_cache[key]

        rows = []
        for dataset in curated_dataset_names:
            expected = expected_intervention_ids(dataset)
            expected_manip = expected - {REFERENCE_INTERVENTION_ID}
            expects_reference = REFERENCE_INTERVENTION_ID in expected
            for model in MODELS:
                evaluated = cached_evaluated(dataset, model)
                evaluated_manip = evaluated - {REFERENCE_INTERVENTION_ID}
                embedded = cached_embedded(dataset, model)
                embedded_ok = {
                    iid for iid, size in embedded.items() if size > 0
                }
                embedded_manip = embedded_ok - {REFERENCE_INTERVENTION_ID}
                reference_embedded = REFERENCE_INTERVENTION_ID in embedded_ok
                corrupt_embed = sorted(
                    iid
                    for iid, size in embedded.items()
                    if size == 0
                    and (
                        iid in expected_manip
                        or iid == REFERENCE_INTERVENTION_ID
                    )
                )
                missing_eval_manip = sorted(expected_manip - evaluated_manip)
                missing_embed_manip = sorted(expected_manip - embedded_manip)
                missing_reference = not reference_embedded and expects_reference
                missing_eval = list(missing_eval_manip)
                if missing_reference:
                    missing_eval.append(REFERENCE_INTERVENTION_ID)
                missing_embed = list(missing_embed_manip)
                if missing_reference:
                    missing_embed.append(REFERENCE_INTERVENTION_ID)
                embedded_not_eval = sorted(embedded_manip - evaluated_manip)
                n_expected_manip = len(expected_manip)
                n_expected = n_expected_manip + int(expects_reference)
                n_evaluated = len(evaluated_manip) + int(reference_embedded)
                n_embedded = len(embedded_manip) + int(reference_embedded)
                manipulations_complete = (
                    n_expected_manip > 0
                    and len(evaluated_manip) == n_expected_manip
                )
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "expected": n_expected,
                        "evaluated": n_evaluated,
                        "embedded": n_embedded,
                        "has_reference": reference_embedded,
                        "complete": manipulations_complete and reference_embedded,
                        "missing_eval": len(missing_eval),
                        "missing_embed": len(missing_embed),
                        "embedded_not_eval": len(embedded_not_eval),
                        "corrupt_embed": len(corrupt_embed),
                        "corrupt_embed_ids": ", ".join(corrupt_embed),
                        "missing_intervention_ids": ", ".join(missing_eval),
                    }
                )
        return pd.DataFrame(rows)

    coverage_long = build_coverage_table()
    return (coverage_long,)


@app.cell
def _(MODELS, coverage_long, curated_dataset_names):
    coverage_evaluated_pivot = (
        coverage_long.pivot(index="dataset", columns="model", values="evaluated")
        .reindex(index=curated_dataset_names, columns=list(MODELS))
        .fillna(0)
        .astype(int)
    )
    incomplete = coverage_long[~coverage_long["complete"]].copy()
    incomplete["missing_count"] = incomplete["expected"] - incomplete["evaluated"]
    n_complete = int(coverage_long["complete"].sum())
    n_total = len(coverage_long)
    failing_datasets = sorted(incomplete["dataset"].unique())
    return coverage_evaluated_pivot, n_complete, n_total


@app.cell(hide_code=True)
def _(mo, n_complete, n_total):
    mo.vstack(
        [
            mo.md("## 1. Coverage overview"),
            mo.md(
                f"**{n_complete} / {n_total}** dataset×model pairs are complete "
                f"(all **19** interventions with results: 18 manipulations evaluated "
                f"+ reference embedding on disk)."
            ),
        ]
    )
    return


@app.cell
def _(coverage_evaluated_pivot, dataset_label_map, plt, sns):
    def _plot_coverage_heatmap():
        display_pivot = coverage_evaluated_pivot.rename(index=dataset_label_map)
        figure, axis = plt.subplots(
            figsize=(8, max(6.0, 0.22 * len(display_pivot)))
        )
        sns.heatmap(
            display_pivot,
            cmap="tab20c",
            vmin=0,
            vmax=19,
            cbar_kws={"label": "Interventions with results (18 manip + ref)"},
            linewidths=0.3,
            linecolor="white",
            ax=axis,
        )
        axis.set_title("Interventions with results")
        axis.set_xlabel("Model")
        axis.set_ylabel("Dataset")
        axis.tick_params(axis="y", labelsize=8)
        figure.tight_layout()
        return figure

    coverage_heatmap_fig = _plot_coverage_heatmap()
    coverage_heatmap_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Reference benchmark coverage

    Reference-only evaluations (`make evaluate-scib`, `make evaluate-trajectory`) run on
    embeddings under `5.1-reference-embeddings`. A benchmark counts as **present** only when
    the reference embedding file exists **and** the metrics CSV contains valid `reference`
    rows for the expected category (not merely that the file exists).
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    MODELS,
    REFERENCE_EMBEDDINGS_ROOT,
    REFERENCE_INTERVENTION_ID,
    SCIB_BATCH_CATEGORY,
    SCIB_CELL_TYPE_CATEGORY,
    TRAJECTORY_CATEGORY,
    curated_dataset_names,
    dataset_meta,
    embedding_path,
    evaluation_scib_metrics_csv_path,
    evaluation_trajectory_metrics_csv_path,
    pd,
):
    def _reference_embedding_present(dataset: str, model: str) -> bool:
        path = embedding_path(
            REFERENCE_EMBEDDINGS_ROOT / dataset, model, REFERENCE_INTERVENTION_ID
        )
        return path.is_file() and path.stat().st_size > 0

    def _reference_metrics_present(metrics_path, *, category: str | None = None) -> bool:
        if not metrics_path.is_file() or metrics_path.stat().st_size == 0:
            return False
        try:
            frame = pd.read_csv(
                metrics_path,
                usecols=["intervention_id", "metric_category", "value_mean"],
            )
        except (ValueError, pd.errors.ParserError):
            return False
        if frame.empty:
            return False
        frame = frame[frame["intervention_id"].astype(str).eq(REFERENCE_INTERVENTION_ID)]
        if category is not None:
            frame = frame[frame["metric_category"].astype(str).eq(category)]
        if frame.empty:
            return False
        values = pd.to_numeric(frame["value_mean"], errors="coerce")
        return bool(values.notna().any())

    task_meta = dataset_meta.set_index("dataset")[
        ["Cell type task", "Batch task", "Trajectory task"]
    ]
    reference_eval_rows = []
    for dataset in curated_dataset_names:
        if dataset not in task_meta.index:
            continue
        task_row = task_meta.loc[dataset]
        expects_cell_type = bool(task_row["Cell type task"])
        expects_batch = bool(task_row["Batch task"])
        expects_trajectory = bool(task_row["Trajectory task"])
        if not (expects_cell_type or expects_batch or expects_trajectory):
            continue
        results_dir = ANALYSIS_ROOT / dataset
        for model in MODELS:
            reference_embedded = _reference_embedding_present(dataset, model)
            scib_path = evaluation_scib_metrics_csv_path(results_dir, model)
            trajectory_path = evaluation_trajectory_metrics_csv_path(results_dir, model)
            scib_cell_type_present = (
                expects_cell_type
                and reference_embedded
                and _reference_metrics_present(
                    scib_path, category=SCIB_CELL_TYPE_CATEGORY
                )
            )
            scib_batch_present = (
                expects_batch
                and reference_embedded
                and _reference_metrics_present(scib_path, category=SCIB_BATCH_CATEGORY)
            )
            trajectory_present = (
                expects_trajectory
                and reference_embedded
                and _reference_metrics_present(trajectory_path, category=TRAJECTORY_CATEGORY)
            )
            n_expected = int(expects_cell_type) + int(expects_batch) + int(expects_trajectory)
            n_present = (
                int(scib_cell_type_present)
                + int(scib_batch_present)
                + int(trajectory_present)
            )
            reference_eval_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "expects_cell_type": expects_cell_type,
                    "expects_batch": expects_batch,
                    "expects_trajectory": expects_trajectory,
                    "reference_embedded": reference_embedded,
                    "scib_cell_type_present": scib_cell_type_present,
                    "scib_batch_present": scib_batch_present,
                    "trajectory_present": trajectory_present,
                    "n_expected": n_expected,
                    "n_present": n_present,
                    "complete": n_present == n_expected,
                }
            )

    reference_eval_long = pd.DataFrame(reference_eval_rows)
    return (reference_eval_long,)


@app.cell
def _(MODELS, pd, reference_eval_long):
    def _reference_status_pivot(value_col: str, expect_col: str) -> pd.DataFrame:
        if reference_eval_long.empty:
            return pd.DataFrame()
        subset = reference_eval_long[reference_eval_long[expect_col]].copy()
        if subset.empty:
            return pd.DataFrame()
        active_datasets = sorted(subset["dataset"].unique())
        pivot = (
            subset.pivot(index="dataset", columns="model", values=value_col)
            .reindex(index=active_datasets, columns=list(MODELS))
            .fillna(False)
            .astype(int)
        )
        return pivot

    reference_datasets = sorted(reference_eval_long["dataset"].unique())
    reference_scib_celltype_pivot = _reference_status_pivot(
        "scib_cell_type_present", "expects_cell_type"
    )
    reference_scib_batch_pivot = _reference_status_pivot(
        "scib_batch_present", "expects_batch"
    )
    reference_trajectory_pivot = _reference_status_pivot(
        "trajectory_present", "expects_trajectory"
    )
    reference_eval_count_pivot = (
        reference_eval_long.pivot(index="dataset", columns="model", values="n_present")
        .reindex(index=reference_datasets, columns=list(MODELS))
        .fillna(0)
        .astype(int)
        if not reference_eval_long.empty
        else pd.DataFrame()
    )
    n_reference_complete = int(reference_eval_long["complete"].sum())
    n_reference_total = len(reference_eval_long)
    return (
        n_reference_complete,
        n_reference_total,
        reference_eval_count_pivot,
        reference_scib_batch_pivot,
        reference_scib_celltype_pivot,
        reference_trajectory_pivot,
    )


@app.cell(hide_code=True)
def _(mo, n_reference_complete, n_reference_total):
    mo.md(
        f"**{n_reference_complete} / {n_reference_total}** dataset×model pairs have all "
        f"expected reference benchmarks present."
    )
    return


@app.cell
def _(
    dataset_label_map,
    mo,
    plt,
    reference_eval_count_pivot,
    reference_scib_batch_pivot,
    reference_scib_celltype_pivot,
    reference_trajectory_pivot,
    sns,
):
    def _plot_reference_status_heatmap(
        pivot_frame,
        *,
        title: str,
        cbar_label: str,
    ):
        if pivot_frame.empty:
            return None
        display_pivot = pivot_frame.dropna(how="all").rename(index=dataset_label_map)
        if display_pivot.empty:
            return None
        figure, axis = plt.subplots(
            figsize=(8, max(4.0, 0.22 * len(display_pivot)))
        )
        sns.heatmap(
            display_pivot,
            cmap="tab20",
            vmin=0,
            vmax=1,
            cbar_kws={"label": cbar_label},
            linewidths=0.3,
            linecolor="white",
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("Model")
        axis.set_ylabel("Dataset")
        axis.tick_params(axis="y", labelsize=8)
        figure.tight_layout()
        return figure

    def _plot_reference_count_heatmap():
        if reference_eval_count_pivot.empty:
            return None
        display_pivot = reference_eval_count_pivot.rename(index=dataset_label_map)
        vmax = int(display_pivot.to_numpy().max()) if display_pivot.size else 1
        figure, axis = plt.subplots(
            figsize=(8, max(4.0, 0.22 * len(display_pivot)))
        )
        sns.heatmap(
            display_pivot,
            cmap="YlGn",
            vmin=0,
            vmax=max(vmax, 1),
            annot=True,
            fmt="d",
            cbar_kws={"label": "Reference benchmarks present"},
            linewidths=0.3,
            linecolor="white",
            ax=axis,
        )
        axis.set_title("Reference benchmarks present (count of expected types)")
        axis.set_xlabel("Model")
        axis.set_ylabel("Dataset")
        axis.tick_params(axis="y", labelsize=8)
        figure.tight_layout()
        return figure

    reference_heatmap_parts = []
    for title, fig in [
        ("scIB cell-type metrics (reference)", _plot_reference_status_heatmap(
            reference_scib_celltype_pivot,
            title="scIB cell-type metrics (reference)",
            cbar_label="1 = present, 0 = absent",
        )),
        ("scIB batch metrics (reference)", _plot_reference_status_heatmap(
            reference_scib_batch_pivot,
            title="scIB batch metrics (reference)",
            cbar_label="1 = present, 0 = absent",
        )),
        ("Trajectory metrics (reference)", _plot_reference_status_heatmap(
            reference_trajectory_pivot,
            title="Trajectory metrics (reference)",
            cbar_label="1 = present, 0 = absent",
        )),
    ]:
        if fig is not None:
            reference_heatmap_parts.append(mo.md(f"**{title}**"))
            reference_heatmap_parts.append(fig)

    if reference_heatmap_parts:
        reference_benchmark_heatmaps = mo.vstack(reference_heatmap_parts)
    else:
        reference_benchmark_heatmaps = mo.md("_No reference benchmark tasks configured._")
    reference_benchmark_heatmaps
    return


if __name__ == "__main__":
    app.run()
