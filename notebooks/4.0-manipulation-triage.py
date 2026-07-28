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
    2. **Structure nulls** — which `{model}_structure_nulls.parquet` files are present
       under `6.3-analysis` (and which metrics CSVs lack matching nulls)?
    3. **Pipeline gap** — failure at embed (`5.2-manipulation-embeddings`) vs evaluate (`6.3-analysis`)?
    4. **Root-cause tags** — zero-count cells, low gene overlap, missing reference, etc.
    5. **Zero-count audit** — which manipulation files contain empty cells (breaks scFoundation)?
    6. **Gene vocabulary** — overlap with each FM vocab on `reference.h5ad` (dynverse vs cellxgene vs spatial).
    7. **Reference benchmarks** — scIB cell-type / batch and trajectory metrics on reference embeddings (`5.1-reference-embeddings`).
    8. **Drill-down** — pick a dataset for file-level detail.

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
        evaluation_structure_nulls_parquet_path,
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
    ANALYSIS_ROOT = VAULT / "6.3-analysis"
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
        evaluation_structure_nulls_parquet_path,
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
    ## 2. Structure nulls coverage

    Permutation null draws live in `{dataset}/evaluation/{model}_structure_nulls.parquet`
    under **`6.3-analysis`**. A pair is **complete**
    when the parquet exists, is non-empty, and covers every expected manipulation
    intervention (same stems as `4-manipulations/*.h5ad`, excluding `reference`).

    Also flag **metrics-without-nulls** gaps: `{model}_metrics.csv` present but no usable
    nulls parquet (old eval / nulls skipped / write failed).
    """)
    return


@app.cell
def _(
    ANALYSIS_ROOT,
    MANIPULATIONS_ROOT,
    MODELS,
    REFERENCE_INTERVENTION_ID,
    curated_dataset_names,
    evaluation_structure_nulls_parquet_path,
    pd,
):
    STRUCTURE_NULL_CORE_METRICS = ("distcorr", "viscore_local_sp", "viscore_global_sp")

    def _nulls_path_for(dataset: str, model: str):
        return evaluation_structure_nulls_parquet_path(ANALYSIS_ROOT / dataset, model)

    def _metrics_path_for(dataset: str, model: str):
        return ANALYSIS_ROOT / dataset / "evaluation" / f"{model}_metrics.csv"

    def _expected_manip_ids(dataset: str) -> set[str]:
        manip_dir = MANIPULATIONS_ROOT / dataset
        if not manip_dir.is_dir():
            return set()
        return {
            path.stem
            for path in manip_dir.glob("*.h5ad")
            if path.is_file() and path.stem != REFERENCE_INTERVENTION_ID
        }

    def _inspect_nulls(path) -> dict:
        empty = {
            "nulls_file_present": False,
            "nulls_n_rows": 0,
            "nulls_n_interventions": 0,
            "nulls_intervention_ids": set(),
            "nulls_n_permutations": None,
            "nulls_has_structure_metrics": False,
            "nulls_has_leiden": False,
            "nulls_metric_names": "",
        }
        if path is None or not path.is_file() or path.stat().st_size == 0:
            return empty
        try:
            frame = pd.read_parquet(
                path,
                columns=[
                    "intervention_id",
                    "metric_name",
                    "n_permutations",
                ],
            )
        except Exception:
            return empty
        if frame.empty:
            return {
                **empty,
                "nulls_file_present": True,
            }
        iids = set(frame["intervention_id"].astype(str)) - {REFERENCE_INTERVENTION_ID}
        metrics = set(frame["metric_name"].astype(str))
        perms = pd.to_numeric(frame["n_permutations"], errors="coerce").dropna()
        n_perms = int(perms.mode().iloc[0]) if not perms.empty else None
        return {
            "nulls_file_present": True,
            "nulls_n_rows": int(len(frame)),
            "nulls_n_interventions": int(len(iids)),
            "nulls_intervention_ids": iids,
            "nulls_n_permutations": n_perms,
            "nulls_has_structure_metrics": all(m in metrics for m in STRUCTURE_NULL_CORE_METRICS),
            "nulls_has_leiden": "leiden_ari" in metrics,
            "nulls_metric_names": ", ".join(sorted(metrics)),
        }

    nulls_rows = []
    for nulls_dataset in curated_dataset_names:
        expected = _expected_manip_ids(nulls_dataset)
        n_expected_manips = len(expected)
        for nulls_model in MODELS:
            nulls_path = _nulls_path_for(nulls_dataset, nulls_model)
            metrics_path = _metrics_path_for(nulls_dataset, nulls_model)
            metrics_present = metrics_path.is_file() and metrics_path.stat().st_size > 0
            info = _inspect_nulls(nulls_path if nulls_path.is_file() else None)
            covered = info["nulls_intervention_ids"] & expected if expected else info["nulls_intervention_ids"]
            missing_ids = sorted(expected - info["nulls_intervention_ids"]) if expected else []
            complete = (
                n_expected_manips > 0
                and info["nulls_file_present"]
                and info["nulls_n_rows"] > 0
                and len(covered) == n_expected_manips
            )
            nulls_rows.append(
                {
                    "dataset": nulls_dataset,
                    "model": nulls_model,
                    "expected_manips": n_expected_manips,
                    "metrics_present": metrics_present,
                    "nulls_file_present": info["nulls_file_present"],
                    "nulls_n_rows": info["nulls_n_rows"],
                    "nulls_n_interventions": info["nulls_n_interventions"],
                    "nulls_n_covered": int(len(covered)),
                    "nulls_n_permutations": info["nulls_n_permutations"],
                    "nulls_has_structure_metrics": info["nulls_has_structure_metrics"],
                    "nulls_has_leiden": info["nulls_has_leiden"],
                    "nulls_metric_names": info["nulls_metric_names"],
                    "nulls_complete": complete,
                    "metrics_without_nulls": metrics_present and not complete,
                    "missing_null_intervention_ids": ", ".join(missing_ids),
                    "nulls_path": str(nulls_path),
                }
            )

    nulls_long = pd.DataFrame(nulls_rows)
    return (nulls_long,)


@app.cell
def _(MODELS, curated_dataset_names, nulls_long):
    nulls_count_pivot = (
        nulls_long.pivot(index="dataset", columns="model", values="nulls_n_covered")
        .reindex(index=curated_dataset_names, columns=list(MODELS))
        .fillna(0)
        .astype(int)
    )
    nulls_present_pivot = (
        nulls_long.pivot(index="dataset", columns="model", values="nulls_complete")
        .reindex(index=curated_dataset_names, columns=list(MODELS))
        .fillna(False)
        .astype(int)
    )
    nulls_gap_pivot = (
        nulls_long.pivot(index="dataset", columns="model", values="metrics_without_nulls")
        .reindex(index=curated_dataset_names, columns=list(MODELS))
        .fillna(False)
        .astype(int)
    )
    n_nulls_complete = int(nulls_long["nulls_complete"].sum())
    n_nulls_total = len(nulls_long)
    n_nulls_file = int(nulls_long["nulls_file_present"].sum())
    n_metrics_without_nulls = int(nulls_long["metrics_without_nulls"].sum())
    nulls_missing_table = (
        nulls_long[~nulls_long["nulls_complete"]]
        [
            [
                "dataset",
                "model",
                "expected_manips",
                "nulls_n_covered",
                "nulls_n_permutations",
                "metrics_present",
                "nulls_file_present",
                "nulls_has_structure_metrics",
                "nulls_has_leiden",
                "metrics_without_nulls",
                "missing_null_intervention_ids",
            ]
        ]
        .sort_values(["metrics_without_nulls", "dataset", "model"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    return (
        n_metrics_without_nulls,
        n_nulls_complete,
        n_nulls_file,
        n_nulls_total,
        nulls_count_pivot,
        nulls_gap_pivot,
        nulls_missing_table,
        nulls_present_pivot,
    )


@app.cell(hide_code=True)
def _(mo, n_metrics_without_nulls, n_nulls_complete, n_nulls_file, n_nulls_total):
    mo.md(
        f"**{n_nulls_complete} / {n_nulls_total}** dataset×model pairs have complete "
        f"structure nulls "
        f"({n_nulls_file} parquet files present; "
        f"**{n_metrics_without_nulls}** pairs have metrics but incomplete/missing nulls)."
    )
    return


@app.cell
def _(
    dataset_label_map,
    mo,
    nulls_count_pivot,
    nulls_gap_pivot,
    nulls_missing_table,
    nulls_present_pivot,
    plt,
    sns,
):
    def _plot_nulls_heatmap(pivot_frame, *, title, cmap, vmax, cbar_label, annot=False):
        display_pivot = pivot_frame.rename(index=dataset_label_map)
        figure, axis = plt.subplots(
            figsize=(8, max(6.0, 0.22 * len(display_pivot)))
        )
        sns.heatmap(
            display_pivot,
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            annot=annot,
            fmt="d" if annot else None,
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

    nulls_count_fig = _plot_nulls_heatmap(
        nulls_count_pivot,
        title="Structure nulls: manipulations covered",
        cmap="YlGn",
        vmax=max(int(nulls_count_pivot.to_numpy().max()) if nulls_count_pivot.size else 1, 1),
        cbar_label="# manipulation interventions with null rows",
        annot=True,
    )
    nulls_present_fig = _plot_nulls_heatmap(
        nulls_present_pivot,
        title="Structure nulls complete (1 = all expected manips covered)",
        cmap="tab20",
        vmax=1,
        cbar_label="1 = complete, 0 = missing/incomplete",
    )
    nulls_gap_fig = _plot_nulls_heatmap(
        nulls_gap_pivot,
        title="Metrics present but nulls incomplete/missing",
        cmap="OrRd",
        vmax=1,
        cbar_label="1 = metrics without complete nulls",
    )
    mo.vstack(
        [
            nulls_count_fig,
            nulls_present_fig,
            nulls_gap_fig,
            mo.md("### Incomplete / missing nulls"),
            nulls_missing_table,
        ]
    )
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
