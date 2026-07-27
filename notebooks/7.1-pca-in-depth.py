import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PCA in depth

    0. Spaghetti — raw observed + per-dataset null μ
    1. Null violins — permutation draws by dataset
    2. Geo / Euclidean vs null-corrected metrics
    3. Read depth, genes detected, n cell types vs null-corrected metrics
    3b. Stacked correlation heatmaps (geo / read depth / n cell types)
    4. Dataset ranks across manipulations and metrics
    5. Mesoderm D20 — PCA PC1 vs PC2 under gene dropout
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

    REPO_ROOT = Path(__file__).resolve().parents[1]
    CURATED_DATASETS_PATH = REPO_ROOT / "data" / "test-datasets.csv"
    DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
    VAULT_ROOT = Path("/vault/amoneim/scfm-controlled-manipulations")
    ANALYSIS_ROOT = VAULT_ROOT / "6.2-analysis"
    REF_EMB_ROOT = VAULT_ROOT / "5.1-reference-embeddings"
    MANIP_EMB_ROOT = VAULT_ROOT / "5.2-manipulation-embeddings"
    PREP_DATA_ROOT = VAULT_ROOT / "2-preprocessed_datasets"
    GEO_RATIO_CACHE_PATH = REPO_ROOT / "notebooks" / "dataset_geo_eucl_ratio.csv"
    DATASET_PROFILE_CACHE_PATH = REPO_ROOT / "notebooks" / "dataset_pca_profile.csv"
    FIGURE_PCA_DIR = REPO_ROOT / "figures" / "pca-in-depth"
    FIGURE_PCA_WIDTH_MM = 120  # 12 cm
    FIGURE_PCA_TICK_FONT_SIZE = 5  # Arial 5–7 pt range for bare exports at 12 cm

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
    PARAM_KEYS = {
        "downsample": "fraction",
        "gene_dropout": "dropout_rate",
        "local_smoothing": "k",
        "poisson_resampling": "iterations",
    }
    CANONICAL_METRICS = {
        "viscore_local_sp": "Local RNX",
        "viscore_global_sp": "Global RNX",
        "distcorr": "DistCorr",
        "leiden_ari": "Leiden ARI",
    }
    # Primary narrative metrics (nulls well-behaved); DistCorr/Leiden kept as secondary.
    CANONICAL_ORDER = tuple(CANONICAL_METRICS.values())
    PRIMARY_METRICS = ("Local RNX", "Global RNX")
    SYNTHESIS_METRIC = "Local RNX"
    MODEL_DISPLAY_NAMES = {"pca": "PCA"}
    with plt.style.context("tableau-colorblind10"):
        _tableau = list(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    PCA_STYLE = {"color": _tableau[0], "marker": "o"}
    NULL_STYLE = {"face": "#B0B0B0", "edge": "#666666", "alpha": 0.25}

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
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    def apply_y_grid(ax):
        ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color="#D9D9D9", alpha=1.0)
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        ax.spines["bottom"].set_color("#333333")
        ax.spines["left"].set_color("#333333")

    def apply_metric_ylim(ax):
        ax.set_ylim(0.0, 1.05)

    def short_label(label, max_len=22):
        text = str(label)
        for prefix in (
            "Dynverse - ",
            "scEval - ",
            "scFM-Eval - ",
            "HER2ST - ",
            "Trajectory - ",
            "spatialLIBD - ",
        ):
            text = text.replace(prefix, "")
        return text if len(text) <= max_len else text[: max_len - 1] + "…"

    return (
        ANALYSIS_ROOT,
        CANONICAL_METRICS,
        CANONICAL_ORDER,
        CURATED_DATASETS_PATH,
        DATASET_PROFILE_CACHE_PATH,
        DEFAULT_CONFIG_PATH,
        FIGURE_PCA_DIR,
        FIGURE_PCA_TICK_FONT_SIZE,
        FIGURE_PCA_WIDTH_MM,
        GEO_RATIO_CACHE_PATH,
        MANIPULATION_DISPLAY_NAMES,
        MANIPULATION_ORDER,
        MANIP_EMB_ROOT,
        MODEL_DISPLAY_NAMES,
        NULL_STYLE,
        PARAM_AXIS_LABELS,
        PARAM_KEYS,
        PCA_STYLE,
        PREP_DATA_ROOT,
        REF_EMB_ROOT,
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


@app.cell
def _(
    ANALYSIS_ROOT,
    CANONICAL_METRICS,
    CURATED_DATASETS_PATH,
    DEFAULT_CONFIG_PATH,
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
    def _dataset_family(meta_origin: str) -> str:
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

    curated = assign_dataset_labels(pd.read_csv(CURATED_DATASETS_PATH))
    curated["dataset_family"] = curated["Meta origin"].map(_dataset_family)
    load_dataset_meta = curated[
        [
            "dataset",
            "dataset_label",
            "dataset_family",
            "Meta origin",
            "Technology",
            "n_cell_types",
            "Trajectory task",
        ]
    ].copy()
    load_dataset_meta["n_cell_types"] = pd.to_numeric(
        load_dataset_meta["n_cell_types"], errors="coerce"
    )
    curated_names = set(load_dataset_meta["dataset"].astype(str))

    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    param_rows = []
    for spec in expand_intervention_specs(config["interventions"]):
        name = spec["name"]
        if name not in PARAM_KEYS:
            continue
        param_key = PARAM_KEYS[name]
        param_rows.append(
            {
                "intervention_id": make_intervention_id(name, spec["kwargs"]),
                "intervention_name": name,
                "param_key": param_key,
                "param_value": spec["kwargs"][param_key],
            }
        )
    intervention_param_lookup = pd.DataFrame(param_rows)

    def _null_summaries(values):
        arr = np.asarray(values, dtype=float).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return np.nan, np.nan, np.nan, np.nan
        return (
            float(np.mean(arr)),
            float(np.quantile(arr, 0.05)),
            float(np.quantile(arr, 0.95)),
            float(np.std(arr, ddof=0)),
        )

    metric_frames = []
    null_frames = []
    for dataset in sorted(curated_names):
        metrics_path = ANALYSIS_ROOT / dataset / "evaluation" / "pca_metrics.csv"
        if metrics_path.is_file() and metrics_path.stat().st_size > 0:
            metrics_frame = pd.read_csv(metrics_path)
            metrics_frame["dataset"] = dataset
            metric_frames.append(metrics_frame)
        nulls_path = evaluation_structure_nulls_parquet_path(
            ANALYSIS_ROOT / dataset, "pca"
        )
        if nulls_path.is_file() and nulls_path.stat().st_size > 0:
            nframe = pd.read_parquet(
                nulls_path,
                columns=[
                    "intervention_id",
                    "intervention_name",
                    "metric_name",
                    "null_values",
                    "n_permutations",
                ],
            )
            nframe["dataset"] = dataset
            null_frames.append(nframe)

    metrics_raw = (
        pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
    )
    nulls_raw = (
        pd.concat(null_frames, ignore_index=True) if null_frames else pd.DataFrame()
    )

    if not metrics_raw.empty:
        metrics_raw = metrics_raw[
            metrics_raw["metric_name"].astype(str).isin(CANONICAL_METRICS)
            & metrics_raw["space"].astype(str).eq("embedding")
            & ~metrics_raw["intervention_name"].astype(str).eq("reference")
        ].copy()
        metrics_raw["canonical"] = metrics_raw["metric_name"].map(CANONICAL_METRICS)
        metrics_raw["value_mean"] = pd.to_numeric(
            metrics_raw["value_mean"], errors="coerce"
        )
        metrics_raw = metrics_raw.dropna(subset=["value_mean"])
        pca = (
            metrics_raw.groupby(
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
            .agg(
                project_value=("value_mean", "mean"),
                n_cells=("n_cells", "first"),
            )
            .merge(
                intervention_param_lookup,
                on=["intervention_id", "intervention_name"],
                how="left",
            )
            .merge(load_dataset_meta, on="dataset", how="inner")
        )
        pca["param_value"] = pd.to_numeric(pca["param_value"], errors="coerce")
        pca["model_display"] = pca["model"].map(
            lambda m: MODEL_DISPLAY_NAMES.get(m, m)
        )
    else:
        pca = pd.DataFrame()

    if not nulls_raw.empty and not pca.empty:
        nulls_raw = nulls_raw[
            nulls_raw["metric_name"].astype(str).isin(CANONICAL_METRICS)
            & ~nulls_raw["intervention_name"].astype(str).eq("reference")
        ].copy()
        nulls_raw["canonical"] = nulls_raw["metric_name"].map(CANONICAL_METRICS)
        summaries = nulls_raw["null_values"].map(_null_summaries)
        nulls_raw["null_mean"] = summaries.map(lambda t: t[0])
        nulls_raw["null_q05"] = summaries.map(lambda t: t[1])
        nulls_raw["null_q95"] = summaries.map(lambda t: t[2])
        nulls_raw["null_std"] = summaries.map(lambda t: t[3])
        nulls_raw["n_permutations"] = pd.to_numeric(
            nulls_raw["n_permutations"], errors="coerce"
        )
        nulls_agg = nulls_raw.groupby(
            ["dataset", "canonical", "intervention_id", "intervention_name"],
            observed=True,
            as_index=False,
        ).agg(
            null_mean=("null_mean", "mean"),
            null_q05=("null_q05", "mean"),
            null_q95=("null_q95", "mean"),
            null_std=("null_std", "mean"),
            n_permutations=("n_permutations", "first"),
        )
        pca = pca.merge(
            nulls_agg,
            on=["dataset", "canonical", "intervention_id", "intervention_name"],
            how="left",
        )
    elif not pca.empty:
        for null_col in (
            "null_mean",
            "null_q05",
            "null_q95",
            "null_std",
            "n_permutations",
        ):
            pca[null_col] = np.nan

    def _null_arr(values):
        arr = np.asarray(values, dtype=float).ravel()
        return arr[np.isfinite(arr)]

    if not nulls_raw.empty:
        _nd = nulls_raw.copy()
        if "canonical" not in _nd.columns:
            _nd = _nd[
                _nd["metric_name"].astype(str).isin(CANONICAL_METRICS)
                & ~_nd["intervention_name"].astype(str).eq("reference")
            ].copy()
            _nd["canonical"] = _nd["metric_name"].map(CANONICAL_METRICS)
        _nd = _nd[_nd["dataset"].astype(str).isin(curated_names)].copy()
        _nd["null_arr"] = _nd["null_values"].map(_null_arr)
        _nd = _nd[_nd["null_arr"].map(lambda a: getattr(a, "size", 0) > 0)]
        if not _nd.empty:
            null_dist = (
                _nd.groupby(
                    ["dataset", "canonical", "intervention_name"],
                    observed=True,
                    as_index=False,
                )
                .agg(null_arr=("null_arr", lambda s: np.concatenate(list(s))))
                .merge(
                    load_dataset_meta[["dataset", "dataset_label"]],
                    on="dataset",
                    how="left",
                )
            )
        else:
            null_dist = pd.DataFrame(
                columns=[
                    "dataset",
                    "canonical",
                    "intervention_name",
                    "null_arr",
                    "dataset_label",
                ]
            )
    else:
        null_dist = pd.DataFrame(
            columns=[
                "dataset",
                "canonical",
                "intervention_name",
                "null_arr",
                "dataset_label",
            ]
        )

    if not pca.empty:
        if "null_mean" in pca.columns:
            _mu = pd.to_numeric(pca["null_mean"], errors="coerce")
            _obs = pd.to_numeric(pca["project_value"], errors="coerce")
            # Chance-corrected: (obs - null) / (1 - null); undefined if null >= 1.
            pca["null_corr"] = np.where(
                np.isfinite(_mu)
                & np.isfinite(_obs)
                & (_mu < 1.0)
                & np.isfinite(1.0 - _mu)
                & ((1.0 - _mu) != 0),
                (_obs - _mu) / (1.0 - _mu),
                np.nan,
            )
        else:
            pca["null_corr"] = np.nan
        n_cells = pca.groupby("dataset", as_index=False)["n_cells"].first()
        working = load_dataset_meta.merge(n_cells, on="dataset", how="left")
    else:
        working = load_dataset_meta.copy()
        working["n_cells"] = np.nan
    if "n_cell_types" not in working.columns:
        working["n_cell_types"] = np.nan

    # Hard gate: never keep rows outside the curated cohort.
    pca = pca[pca["dataset"].astype(str).isin(curated_names)].copy() if not pca.empty else pca
    working = working[working["dataset"].astype(str).isin(curated_names)].copy()
    n_curated = len(curated_names)
    n_pca_datasets = int(pca["dataset"].nunique()) if not pca.empty else 0
    return n_curated, n_pca_datasets, null_dist, pca


@app.cell(hide_code=True)
def _(mo, n_curated, n_pca_datasets):
    mo.md(
        f"Using **{n_pca_datasets} / {n_curated}** curated datasets from "
        f"`data/test-datasets.csv` that have PCA results under `6.3-analysis`."
    )
    return


@app.cell
def _(
    DATASET_PROFILE_CACHE_PATH,
    GEO_RATIO_CACHE_PATH,
    MODEL_DISPLAY_NAMES,
    PREP_DATA_ROOT,
    REF_EMB_ROOT,
    np,
    pca,
    pd,
):
    import scanpy as _sc
    from scipy import sparse as _sparse
    from scipy.sparse.csgraph import shortest_path as _shortest_path
    from sklearn.neighbors import NearestNeighbors as _NearestNeighbors
    from scfm_controlled_manipulations.qc import observation_total_counts

    def _as_dense(X):
        return X.toarray() if _sparse.issparse(X) else np.asarray(X, dtype=np.float64)

    def _geo_eucl_ratio(
        X, n_neighbors=15, max_vars=1200, max_cells=1500, n_pairs=2000, random_state=0
    ):
        """Mean k-NN geodesic / Euclidean over cell pairs."""
        rng = np.random.default_rng(random_state)
        n, _p = X.shape
        if _sparse.issparse(X):
            mean = np.asarray(X.mean(axis=0)).ravel()
            mean_sq = np.asarray(X.power(2).mean(axis=0)).ravel()
            var = np.maximum(mean_sq - mean**2, 0.0)
        else:
            X = np.asarray(X, dtype=np.float64)
            var = X.var(axis=0)
        keep = np.where(var > 0)[0]
        if keep.size < 5 or n < n_neighbors + 2:
            return np.nan
        top = keep[np.argsort(var[keep])[-min(max_vars, keep.size) :]]
        rows = rng.choice(n, max_cells, replace=False) if n > max_cells else np.arange(n)
        if _sparse.issparse(X):
            Xs = X[rows][:, top].toarray().astype(np.float64, copy=False)
        else:
            Xs = np.asarray(X[rows][:, top], dtype=np.float64)
        n = Xs.shape[0]
        k = int(min(n_neighbors, n - 1))
        if k < 2:
            return np.nan
        nn = _NearestNeighbors(n_neighbors=k, metric="euclidean")
        nn.fit(Xs)
        dists, idx = nn.kneighbors(Xs)
        G = _sparse.csr_matrix(
            (dists.ravel(), (np.repeat(np.arange(n), k), idx.ravel())),
            shape=(n, n),
        )
        G = G.maximum(G.T)
        geo = _shortest_path(G, directed=False, unweighted=False)
        i, j = np.triu_indices(n, k=1)
        g = geo[i, j]
        finite = np.isfinite(g) & (g > 0)
        if not finite.any():
            return np.nan
        i, j, g = i[finite], j[finite], g[finite]
        if i.size > n_pairs:
            pick = rng.choice(i.size, n_pairs, replace=False)
            i, j, g = i[pick], j[pick], g[pick]
        eucl = np.linalg.norm(Xs[i] - Xs[j], axis=1)
        ok = eucl > 1e-12
        if not ok.any():
            return np.nan
        return float(np.mean(g[ok] / eucl[ok]))

    def _cum5_from_embedding(mat):
        var = np.asarray(mat, dtype=np.float64).var(axis=0)
        total = float(var.sum())
        if total <= 0 or var.size == 0:
            return np.nan
        return float((var / total)[:5].sum())

    def _library_stats(adata):
        """mean total counts / cell and mean genes with counts > 0 / cell."""
        mean_counts = np.nan
        for col in ("total_counts", "n_counts", "sum_umi"):
            if col in adata.obs.columns:
                vals = pd.to_numeric(adata.obs[col], errors="coerce").to_numpy(float)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    mean_counts = float(vals.mean())
                    break
        if mean_counts != mean_counts:
            totals = observation_total_counts(adata).astype(float)
            totals = totals[np.isfinite(totals)]
            if totals.size:
                mean_counts = float(totals.mean())

        mean_genes = np.nan
        for col in ("n_genes_by_counts", "n_genes"):
            if col in adata.obs.columns:
                vals = pd.to_numeric(adata.obs[col], errors="coerce").to_numpy(float)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    mean_genes = float(vals.mean())
                    break
        if mean_genes != mean_genes:
            X = adata.X
            if _sparse.issparse(X):
                ng = np.asarray((X > 0).sum(axis=1)).ravel().astype(float)
            else:
                ng = (np.asarray(X) > 0).sum(axis=1).astype(float)
            ng = ng[np.isfinite(ng)]
            if ng.size:
                mean_genes = float(ng.mean())
        return mean_counts, mean_genes

    dataset_meta = pca[
        ["dataset", "dataset_label", "dataset_family"]
    ].drop_duplicates("dataset")

    # --- geo cache (mean only) ---
    geo_map = {}
    need_geo = set(dataset_meta["dataset"].astype(str))
    if GEO_RATIO_CACHE_PATH.exists():
        geo_cache = pd.read_csv(GEO_RATIO_CACHE_PATH)
        if {"dataset", "geo_eucl_ratio"}.issubset(geo_cache.columns):
            geo_map = (
                geo_cache.dropna(subset=["geo_eucl_ratio"])
                .drop_duplicates("dataset")
                .set_index("dataset")["geo_eucl_ratio"]
                .astype(float)
                .to_dict()
            )
            need_geo -= set(map(str, geo_map.keys()))

    # --- profile cache: cum5, depth, genes detected ---
    PROFILE_COLS = (
        "dataset",
        "cum5",
        "mean_total_counts",
        "mean_genes_detected",
        "n_genes",
    )
    profile_cache = {}
    if DATASET_PROFILE_CACHE_PATH.exists():
        pdf = pd.read_csv(DATASET_PROFILE_CACHE_PATH)
        # require new sparsity column; otherwise recompute
        if set(PROFILE_COLS).issubset(pdf.columns):
            profile_cache = (
                pdf.drop_duplicates("dataset")
                .set_index("dataset")[list(PROFILE_COLS[1:])]
                .to_dict(orient="index")
            )

    geo_rows = []
    profile_rows = []
    for row in dataset_meta.itertuples(index=False):
        _ds = str(row.dataset)
        geo = geo_map.get(_ds, np.nan)
        hit = profile_cache.get(_ds, {})
        cum5 = hit.get("cum5", np.nan)
        mean_c = hit.get("mean_total_counts", np.nan)
        mean_g = hit.get("mean_genes_detected", np.nan)
        n_genes = hit.get("n_genes", np.nan)

        if _ds in need_geo or pd.isna(mean_c) or pd.isna(mean_g):
            prep = PREP_DATA_ROOT / f"{row.dataset}.h5ad"
            if prep.exists():
                ad = _sc.read_h5ad(prep)
                if _ds in need_geo or pd.isna(geo):
                    geo = _geo_eucl_ratio(ad.X)
                    geo_map[_ds] = geo
                if pd.isna(mean_c) or pd.isna(mean_g) or pd.isna(n_genes):
                    mean_c, mean_g = _library_stats(ad)
                    n_genes = float(ad.n_vars)
            need_geo.discard(_ds)

        if pd.isna(cum5):
            emb = REF_EMB_ROOT / _ds / "pca" / "pca_reference.h5ad"
            if emb.exists():
                cum5 = _cum5_from_embedding(_as_dense(_sc.read_h5ad(emb).X))

        if geo == geo:
            geo_rows.append(
                {
                    "dataset": row.dataset,
                    "dataset_label": row.dataset_label,
                    "dataset_family": row.dataset_family,
                    "geo_eucl_ratio": geo,
                }
            )
        profile_rows.append(
            {
                "dataset": _ds,
                "cum5": cum5,
                "mean_total_counts": mean_c,
                "mean_genes_detected": mean_g,
                "n_genes": n_genes,
            }
        )

    if geo_map:
        pd.DataFrame(
            [{"dataset": k, "geo_eucl_ratio": v} for k, v in sorted(geo_map.items())]
        ).merge(
            dataset_meta[["dataset", "dataset_label"]], on="dataset", how="left"
        ).to_csv(GEO_RATIO_CACHE_PATH, index=False)

    profile_df = pd.DataFrame(profile_rows)
    profile_df.to_csv(DATASET_PROFILE_CACHE_PATH, index=False)

    _metric_cols = [
        "dataset",
        "dataset_label",
        "dataset_family",
        "model",
        "intervention_id",
        "intervention_name",
        "param_value",
        "canonical",
        "project_value",
    ]
    for _extra in ("null_corr",):
        if _extra in pca.columns:
            _metric_cols.append(_extra)
    metric_rows = pca[_metric_cols].drop_duplicates(
        ["dataset", "intervention_id", "canonical"]
    ).copy()
    metric_rows["model_display"] = metric_rows["model"].map(
        lambda m: MODEL_DISPLAY_NAMES.get(m, m)
    )
    for _extra in ("null_corr",):
        if _extra not in metric_rows.columns:
            metric_rows[_extra] = np.nan

    _type_cols = ["dataset"]
    if "n_cell_types" in pca.columns:
        _type_cols.append("n_cell_types")
    _n_types = pca[_type_cols].drop_duplicates("dataset")

    pca_points = (
        metric_rows.merge(pd.DataFrame(geo_rows)[["dataset", "geo_eucl_ratio"]], on="dataset")
        .merge(
            profile_df[
                ["dataset", "cum5", "mean_total_counts", "mean_genes_detected", "n_genes"]
            ],
            on="dataset",
            how="left",
        )
        .merge(_n_types, on="dataset", how="left")
        .rename(columns={"project_value": "metric_value"})
    )
    if "n_cell_types" in pca_points.columns:
        pca_points["n_cell_types"] = pd.to_numeric(
            pca_points["n_cell_types"], errors="coerce"
        )
    return (pca_points,)


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    apply_metric_ylim,
    apply_y_grid,
    np,
    pd,
    plt,
    short_label,
    stats,
):
    N_OUTLIERS_LABEL = 3
    N_OUTLIERS_TABLE = 3

    def spectrum_metric_grid(
        frame,
        x_col,
        x_label,
        title,
        y_col="metric_value",
        apply_ylim=True,
        log_x=False,
        n_outliers_label=N_OUTLIERS_LABEL,
        n_outliers_table=N_OUTLIERS_TABLE,
    ):
        metrics = [m for m in CANONICAL_ORDER if m in set(frame["canonical"].astype(str))]
        manips = [
            m for m in MANIPULATION_ORDER if m in set(frame["intervention_name"].astype(str))
        ]
        fig, axes = plt.subplots(
            len(metrics),
            len(manips),
            figsize=(2.6 * len(manips), 2.35 * len(metrics)),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        outlier_rows = []
        for i, canonical in enumerate(metrics):
            for j, manip in enumerate(manips):
                ax = axes[i, j]
                panel = frame[
                    frame["canonical"].astype(str).eq(canonical)
                    & frame["intervention_name"].astype(str).eq(manip)
                ].dropna(subset=[x_col, y_col])
                if panel.empty:
                    ax.text(0.5, 0.5, "No data", ha="center", va="center", fontsize=7)
                    ax.set_axis_off()
                    continue
                panel = panel.groupby(
                    ["dataset", "dataset_label", x_col],
                    observed=True,
                    as_index=False,
                )[y_col].mean()
                ax.scatter(
                    panel[x_col],
                    panel[y_col],
                    c="#4E79A7",
                    s=18,
                    alpha=0.7,
                    edgecolors="white",
                    linewidths=0.3,
                    zorder=2,
                )
                if len(panel) >= 4:
                    x = panel[x_col].to_numpy(float)
                    y = panel[y_col].to_numpy(float)
                    if np.unique(x).size >= 2 and np.unique(y).size >= 2:
                        slope, intercept, r, p, _se = stats.linregress(x, y)
                        rho, p_rho = stats.spearmanr(x, y)
                        resid = y - (intercept + slope * x)
                        panel = panel.assign(residual=resid, abs_residual=np.abs(resid))
                        x_line = np.linspace(float(x.min()), float(x.max()), 40)
                        ax.plot(
                            x_line,
                            intercept + slope * x_line,
                            color="#333333",
                            linewidth=0.9,
                            zorder=3,
                        )
                        ax.text(
                            0.96,
                            0.04,
                            f"r={r:.2f} (p={p:.1g})\n"
                            f"ρ={float(rho):.2f} (p={float(p_rho):.1g})",
                            transform=ax.transAxes,
                            ha="right",
                            va="bottom",
                            fontsize=5.5,
                            bbox={
                                "facecolor": "white",
                                "alpha": 0.75,
                                "edgecolor": "none",
                            },
                        )
                        top = panel.nlargest(n_outliers_table, "abs_residual")
                        for rank, (_idx, orow) in enumerate(top.iterrows(), start=1):
                            outlier_rows.append(
                                {
                                    "metric": canonical,
                                    "manipulation": MANIPULATION_DISPLAY_NAMES.get(
                                        manip, manip
                                    ),
                                    "rank": rank,
                                    "dataset": orow["dataset_label"],
                                    x_col: float(orow[x_col]),
                                    y_col: float(orow[y_col]),
                                    "residual": float(orow["residual"]),
                                }
                            )
                        for _idx, orow in top.head(n_outliers_label).iterrows():
                            ax.annotate(
                                short_label(orow["dataset_label"]),
                                (orow[x_col], orow[y_col]),
                                textcoords="offset points",
                                xytext=(4, 4),
                                fontsize=5.5,
                                color="#333333",
                                zorder=4,
                            )
                            ax.scatter(
                                [orow[x_col]],
                                [orow[y_col]],
                                c="#E15759",
                                s=28,
                                edgecolors="white",
                                linewidths=0.4,
                                zorder=4,
                            )
                if log_x:
                    ax.set_xscale("log")
                if apply_ylim:
                    apply_metric_ylim(ax)
                ax.spines[["top", "right"]].set_visible(False)
                apply_y_grid(ax)
                ax.tick_params(labelsize=6)
                if i == 0:
                    ax.set_title(MANIPULATION_DISPLAY_NAMES.get(manip, manip), fontsize=8)
                if i == len(metrics) - 1:
                    ax.set_xlabel(x_label, fontsize=7)
                if j == 0:
                    if y_col == "null_corr":
                        ylabel = f"{canonical}\n(null-corr)"
                    else:
                        ylabel = canonical
                    ax.set_ylabel(ylabel, fontsize=8)
        fig.suptitle(title, y=1.02, fontsize=9)
        fig.tight_layout()
        return fig, pd.DataFrame(outlier_rows)

    def spectrum_corr_heatmap(
        frame,
        x_col,
        title,
        y_col="metric_value",
        method="spearman",
    ):
        """Compact metric × manipulation heatmap of corr(y_col, x_col)."""
        rho, pval, metrics, manips = _corr_matrix(frame, x_col, y_col, method)

        fig, ax = plt.subplots(
            figsize=(max(4.8, 1.35 * len(manips) + 1.2), max(2.6, 0.55 * len(metrics) + 1.0))
        )
        im = ax.imshow(
            rho.to_numpy(float),
            vmin=-1,
            vmax=1,
            cmap="RdBu_r",
            aspect="auto",
            interpolation="nearest",
        )
        ax.set_xticks(range(len(manips)))
        ax.set_xticklabels(
            [MANIPULATION_DISPLAY_NAMES.get(m, m) for m in manips],
            rotation=30,
            ha="right",
            fontsize=7,
        )
        ax.set_yticks(range(len(metrics)))
        ax.set_yticklabels(metrics, fontsize=7)
        _annotate_corr_cells(ax, rho, pval)
        method_lab = "Spearman ρ" if method == "spearman" else "Pearson r"
        ax.set_title(f"{title}\n({method_lab}; * p<0.05, ** p<0.01, *** p<0.001)", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(method_lab, fontsize=7)
        fig.tight_layout()
        return fig, rho, pval

    def _corr_matrix(frame, x_col, y_col, method):
        metrics = [m for m in CANONICAL_ORDER if m in set(frame["canonical"].astype(str))]
        manips = [
            m for m in MANIPULATION_ORDER if m in set(frame["intervention_name"].astype(str))
        ]
        rho = pd.DataFrame(index=metrics, columns=manips, dtype=float)
        pval = pd.DataFrame(index=metrics, columns=manips, dtype=float)
        for canonical in metrics:
            for manip in manips:
                panel = frame[
                    frame["canonical"].astype(str).eq(canonical)
                    & frame["intervention_name"].astype(str).eq(manip)
                ].dropna(subset=[x_col, y_col])
                if panel.empty:
                    continue
                panel = panel.groupby(
                    ["dataset", x_col],
                    observed=True,
                    as_index=False,
                )[y_col].mean()
                if len(panel) < 4:
                    continue
                x = panel[x_col].to_numpy(float)
                y = panel[y_col].to_numpy(float)
                if np.unique(x).size < 2 or np.unique(y).size < 2:
                    continue
                if method == "pearson":
                    r, p = stats.pearsonr(x, y)
                else:
                    r, p = stats.spearmanr(x, y)
                rho.loc[canonical, manip] = float(r)
                pval.loc[canonical, manip] = float(p)
        return rho, pval, metrics, manips

    def _annotate_corr_cells(ax, rho, pval):
        for i in range(rho.shape[0]):
            for j in range(rho.shape[1]):
                v = rho.iloc[i, j]
                if v != v:
                    ax.text(j, i, "—", ha="center", va="center", fontsize=7, color="#666")
                    continue
                p = pval.iloc[i, j]
                star = ""
                if p == p:
                    if p < 0.001:
                        star = "***"
                    elif p < 0.01:
                        star = "**"
                    elif p < 0.05:
                        star = "*"
                ax.text(
                    j,
                    i,
                    f"{v:.2f}{star}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(v) > 0.55 else "#222",
                )

    def spectrum_corr_heatmap_stack(
        frame,
        descriptors,
        title,
        y_col="null_corr",
        method="spearman",
    ):
        """Stack descriptor heatmaps (metric × manipulation); shared x labels + colorbar."""
        rows = [
            (x_col, row_lab)
            for x_col, row_lab in descriptors
            if x_col in frame.columns
        ]
        if not rows:
            fig, ax = plt.subplots(figsize=(5, 2))
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_axis_off()
            return fig

        n_rows = len(rows)
        # Probe first available matrix for column count / layout width
        _probe = _corr_matrix(frame, rows[0][0], y_col, method)
        _manips = _probe[3]
        fig, axes = plt.subplots(
            n_rows,
            1,
            figsize=(max(5.2, 1.35 * max(len(_manips), 1) + 1.6), 1.55 * n_rows + 0.8),
            sharex=True,
            squeeze=False,
        )
        im = None
        method_lab = "Spearman ρ" if method == "spearman" else "Pearson r"
        for i, (x_col, row_lab) in enumerate(rows):
            ax = axes[i, 0]
            rho, pval, metrics, manips = _corr_matrix(frame, x_col, y_col, method)
            im = ax.imshow(
                rho.to_numpy(float),
                vmin=-1,
                vmax=1,
                cmap="RdBu_r",
                aspect="auto",
                interpolation="nearest",
            )
            ax.set_yticks(range(len(metrics)))
            ax.set_yticklabels(metrics, fontsize=7)
            ax.set_ylabel(row_lab, fontsize=8)
            _annotate_corr_cells(ax, rho, pval)
            is_bottom = i == n_rows - 1
            ax.set_xticks(range(len(manips)))
            if is_bottom:
                ax.set_xticklabels(
                    [MANIPULATION_DISPLAY_NAMES.get(m, m) for m in manips],
                    rotation=30,
                    ha="right",
                    fontsize=7,
                )
            else:
                ax.tick_params(axis="x", labelbottom=False)
        fig.suptitle(
            f"{title}\n({method_lab}; * p<0.05, ** p<0.01, *** p<0.001)",
            fontsize=9,
            y=0.995,
        )
        if im is not None:
            fig.subplots_adjust(
                left=0.18, right=0.86, top=0.88, bottom=0.14, hspace=0.18
            )
            cbar = fig.colorbar(
                im, ax=axes.ravel().tolist(), fraction=0.035, pad=0.04
            )
            cbar.set_label(method_lab, fontsize=7)
        else:
            fig.tight_layout()
        return fig

    return spectrum_corr_heatmap_stack, spectrum_metric_grid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0. Spaghetti
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    FIGURE_PCA_DIR,
    FIGURE_PCA_TICK_FONT_SIZE,
    FIGURE_PCA_WIDTH_MM,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    NULL_STYLE,
    PARAM_AXIS_LABELS,
    PCA_STYLE,
    apply_metric_ylim,
    apply_y_grid,
    np,
    pca,
    pd,
    plt,
    short_label,
):
    import xml.etree.ElementTree as ET

    SPAGHETTI_METRICS = tuple(
        _m
        for _m in ("Local RNX", "Global RNX", "DistCorr", "Leiden ARI")
        if _m in CANONICAL_ORDER
    )
    N_EACH = 3
    PER_DS_NULL_STYLE = {"color": "#C8C8C8", "alpha": 0.45, "linewidth": 0.7}

    def _z_extremes(model_df, y_col, n_each=N_EACH):
        ds_mean = model_df.groupby(
            ["dataset", "dataset_label"], observed=True, as_index=False
        )[y_col].mean()
        empty = ds_mean.iloc[0:0].assign(
            z=pd.Series(dtype=float),
            extremity=pd.Series(dtype=str),
            rank_in_extremity=pd.Series(dtype=int),
        )
        if len(ds_mean) < 2:
            return empty
        mu = float(ds_mean[y_col].mean())
        sd = float(ds_mean[y_col].std(ddof=0))
        if not (np.isfinite(sd) and sd > 0):
            return empty
        ds_mean = ds_mean.assign(z=(ds_mean[y_col] - mu) / sd)
        n_take = int(min(n_each, len(ds_mean)))
        top = ds_mean.nlargest(n_take, "z").assign(
            extremity="top", rank_in_extremity=lambda d: range(1, len(d) + 1)
        )
        bot = ds_mean.nsmallest(n_take, "z").assign(
            extremity="bottom", rank_in_extremity=lambda d: range(1, len(d) + 1)
        )
        bot = bot[~bot["dataset"].astype(str).isin(top["dataset"].astype(str))]
        return pd.concat([top, bot], ignore_index=True)

    def _draw_panel(
        ax,
        frame,
        manip,
        canonical,
        *,
        y_col,
        use_metric_ylim,
        null_mode,
        highlight_extremes=True,
        mean_markersize=5.5,
    ):
        model_df = frame[
            frame["intervention_name"].astype(str).eq(manip)
            & frame["canonical"].astype(str).eq(canonical)
        ].copy()
        if y_col != "project_value":
            model_df = model_df.dropna(subset=[y_col])
        if model_df.empty:
            ax.set_axis_off()
            return pd.DataFrame()
        hilite = (
            _z_extremes(model_df, y_col)
            if highlight_extremes
            else pd.DataFrame(
                columns=["dataset", "dataset_label", "z", "extremity", "rank_in_extremity"]
            )
        )
        hilite_ids = set(hilite["dataset"].astype(str)) if not hilite.empty else set()

        if null_mode == "raw" and {
            "null_q05",
            "null_q95",
            "null_mean",
            "param_value",
        }.issubset(model_df.columns):
            null_panel = model_df.dropna(subset=["null_q05", "null_q95", "param_value"])
            if not null_panel.empty:
                null_agg = (
                    null_panel.groupby("param_value", observed=True)
                    .agg(
                        null_q05=("null_q05", "mean"),
                        null_q95=("null_q95", "mean"),
                        null_mean=("null_mean", "mean"),
                    )
                    .reset_index()
                    .sort_values("param_value")
                )
                ax.fill_between(
                    null_agg["param_value"],
                    null_agg["null_q05"],
                    null_agg["null_q95"],
                    color=NULL_STYLE["face"],
                    alpha=NULL_STYLE["alpha"],
                    linewidth=0,
                    zorder=0,
                )
                ax.plot(
                    null_agg["param_value"],
                    null_agg["null_mean"],
                    color=NULL_STYLE["edge"],
                    linestyle="--",
                    linewidth=1.0,
                    zorder=1,
                )
        elif null_mode == "raw_per_ds" and {
            "null_mean",
            "param_value",
        }.issubset(model_df.columns):
            # One light-gray null-μ line per dataset (no aggregate band).
            null_panel = model_df.dropna(subset=["null_mean", "param_value"])
            if not null_panel.empty:
                for _, ds_null in null_panel.groupby("dataset", observed=True):
                    ds_null = ds_null.sort_values("param_value")
                    ax.plot(
                        ds_null["param_value"],
                        ds_null["null_mean"],
                        color=PER_DS_NULL_STYLE["color"],
                        alpha=PER_DS_NULL_STYLE["alpha"],
                        linewidth=PER_DS_NULL_STYLE["linewidth"],
                        zorder=0,
                    )
        elif null_mode == "corr" and {
            "null_q05",
            "null_q95",
            "null_mean",
            "param_value",
        }.issubset(model_df.columns):
            null_panel = model_df.dropna(
                subset=["null_q05", "null_q95", "null_mean", "param_value"]
            )
            null_panel = null_panel[null_panel["null_mean"] < 1.0]
            if not null_panel.empty:
                denom = 1.0 - null_panel["null_mean"]
                null_panel = null_panel.assign(
                    c_lo=(null_panel["null_q05"] - null_panel["null_mean"]) / denom,
                    c_hi=(null_panel["null_q95"] - null_panel["null_mean"]) / denom,
                )
                null_agg = (
                    null_panel.groupby("param_value", observed=True)
                    .agg(c_lo=("c_lo", "mean"), c_hi=("c_hi", "mean"))
                    .reset_index()
                    .sort_values("param_value")
                )
                ax.fill_between(
                    null_agg["param_value"],
                    null_agg["c_lo"],
                    null_agg["c_hi"],
                    color=NULL_STYLE["face"],
                    alpha=NULL_STYLE["alpha"],
                    linewidth=0,
                    zorder=0,
                )
                ax.axhline(
                    0.0,
                    color=NULL_STYLE["edge"],
                    linestyle="--",
                    linewidth=1.0,
                    zorder=1,
                )

        for dataset, ds_df in model_df.groupby("dataset", observed=True):
            if str(dataset) in hilite_ids:
                continue
            ds_df = ds_df.sort_values("param_value")
            ax.plot(
                ds_df["param_value"],
                ds_df[y_col],
                color=PCA_STYLE["color"],
                alpha=0.15,
                linewidth=0.8,
                zorder=2,
            )
        for orow in hilite.itertuples(index=False):
            ds_df = model_df[
                model_df["dataset"].astype(str).eq(str(orow.dataset))
            ].sort_values("param_value")
            if ds_df.empty:
                continue
            is_top = orow.extremity == "top"
            ax.plot(
                ds_df["param_value"],
                ds_df[y_col],
                color="#2CA02C" if is_top else "#D62728",
                alpha=0.95,
                linewidth=1.6,
                zorder=4,
            )
            mark = f"{'↑' if is_top else '↓'}{orow.rank_in_extremity}"
            ax.annotate(
                f"{short_label(orow.dataset_label, 16)} ({mark})",
                xy=(
                    float(ds_df["param_value"].iloc[-1]),
                    float(ds_df[y_col].iloc[-1]),
                ),
                xytext=(3, 3 if is_top else -3),
                textcoords="offset points",
                fontsize=5,
                color="#2CA02C" if is_top else "#D62728",
                ha="left",
                va="bottom" if is_top else "top",
                zorder=5,
            )
        mean_df = (
            model_df.groupby("param_value", observed=True)[y_col]
            .agg(["mean", "std"])
            .reset_index()
            .sort_values("param_value")
        )
        ax.plot(
            mean_df["param_value"],
            mean_df["mean"],
            color=PCA_STYLE["color"],
            linewidth=1.8,
            marker=PCA_STYLE["marker"],
            markersize=mean_markersize,
            markerfacecolor=PCA_STYLE["color"],
            markeredgecolor="white",
            markeredgewidth=0.6 if mean_markersize >= 4 else 0.35,
            zorder=6,
        )
        ax.fill_between(
            mean_df["param_value"],
            mean_df["mean"] - mean_df["std"].fillna(0),
            mean_df["mean"] + mean_df["std"].fillna(0),
            color=PCA_STYLE["color"],
            alpha=0.15,
            zorder=3,
        )
        ax.spines[["top", "right"]].set_visible(False)
        apply_y_grid(ax)
        if null_mode == "raw_per_ds":
            # Start slightly below 0 so near-zero per-dataset null lines are visible.
            ax.set_ylim(-0.05, 1.05)
        elif use_metric_ylim:
            apply_metric_ylim(ax)
        ax.tick_params(labelsize=6)
        if hilite.empty:
            return hilite
        out = hilite.copy()
        out["metric"] = canonical
        out["manipulation"] = MANIPULATION_DISPLAY_NAMES.get(manip, manip)
        return out

    def _spaghetti_grid(
        *,
        y_col,
        use_metric_ylim,
        null_mode,
        title,
        score_col_name,
        highlight_extremes=True,
        bare=False,
    ):
        n_rows = len(SPAGHETTI_METRICS)
        n_cols = len(MANIPULATION_ORDER)
        tick_fs = FIGURE_PCA_TICK_FONT_SIZE if bare else 6
        if bare:
            plt.rcParams.update(
                {
                    "font.family": "sans-serif",
                    "font.sans-serif": ["Arial", "DejaVu Sans", "sans-serif"],
                    "font.size": tick_fs,
                    "svg.fonttype": "none",
                }
            )
            width_in = FIGURE_PCA_WIDTH_MM / 25.4
            panel_w = width_in / n_cols
            panel_h = panel_w * (2.0 / 2.4)
            figsize = (width_in, panel_h * n_rows)
        else:
            figsize = (2.4 * n_cols, 2.0 * n_rows)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=figsize,
            sharex=False,
            sharey="row",
            squeeze=False,
            facecolor="white",
        )
        hilite_rows = []
        mean_ms = 2.75 if bare else 5.5  # bare: ~half the default mean marker
        for i, canonical in enumerate(SPAGHETTI_METRICS):
            for j, manip_sp in enumerate(MANIPULATION_ORDER):
                ax_sp = axes[i][j]
                panel_hilite = _draw_panel(
                    ax_sp,
                    pca,
                    manip_sp,
                    canonical,
                    y_col=y_col,
                    use_metric_ylim=use_metric_ylim,
                    null_mode=null_mode,
                    highlight_extremes=highlight_extremes,
                    mean_markersize=mean_ms,
                )
                if not panel_hilite.empty:
                    hilite_rows.append(panel_hilite)
                if manip_sp == "downsample":
                    left, right = ax_sp.get_xlim()
                    if left < right:
                        ax_sp.set_xlim(right, left)

                is_bottom = i == n_rows - 1
                is_left = j == 0
                if not bare and i == 0:
                    ax_sp.set_title(
                        MANIPULATION_DISPLAY_NAMES.get(manip_sp, manip_sp), fontsize=8
                    )
                else:
                    ax_sp.set_title("")
                if not bare and is_left:
                    if y_col == "null_corr":
                        ylabel = f"{canonical}\n(null-corr)"
                    else:
                        ylabel = canonical
                    ax_sp.set_ylabel(ylabel, fontsize=8)
                else:
                    ax_sp.set_ylabel("")
                if not bare and is_bottom:
                    ax_sp.set_xlabel(
                        PARAM_AXIS_LABELS.get(manip_sp, "strength"), fontsize=7
                    )
                else:
                    ax_sp.set_xlabel("")

                ax_sp.tick_params(
                    axis="x",
                    which="major",
                    length=3,
                    pad=2,
                    labelsize=tick_fs,
                    labelbottom=is_bottom,
                    bottom=True,
                )
                if is_left:
                    ax_sp.tick_params(
                        axis="y",
                        which="major",
                        length=3,
                        pad=2,
                        labelsize=tick_fs,
                        labelleft=True,
                        left=True,
                    )
                else:
                    ax_sp.tick_params(
                        axis="y",
                        which="both",
                        left=False,
                        labelleft=False,
                    )

        if bare:
            fig.subplots_adjust(
                left=0.07,
                right=0.995,
                bottom=0.08,
                top=0.995,
                hspace=0.08,
                wspace=0.08,
            )
        else:
            fig.suptitle(title, fontsize=10, y=1.01, color=PCA_STYLE["color"])
            fig.tight_layout()

        if hilite_rows:
            extremes = pd.concat(hilite_rows, ignore_index=True)
            extremes_table = (
                extremes.assign(
                    dataset=lambda d: d["dataset_label"].map(
                        lambda x: short_label(x, 16)
                    ),
                    end=lambda d: d["extremity"].map(
                        {"top": "↑ top", "bottom": "↓ bottom"}
                    ),
                )[
                    [
                        "metric",
                        "manipulation",
                        "end",
                        "rank_in_extremity",
                        "dataset",
                        y_col,
                        "z",
                    ]
                ]
                .rename(
                    columns={
                        "rank_in_extremity": "rank",
                        y_col: score_col_name,
                    }
                )
                .sort_values(
                    ["metric", "manipulation", "end", "rank"],
                    ascending=[True, True, False, True],
                )
                .round({score_col_name: 3, "z": 2})
                .reset_index(drop=True)
            )
        else:
            extremes_table = None
        return fig, extremes_table

    def _set_svg_width_mm(svg_path, width_mm: float) -> None:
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

    def _export_bare_svg(figure, stem):
        FIGURE_PCA_DIR.mkdir(parents=True, exist_ok=True)
        svg_path = stem.with_suffix(".svg")
        figure.savefig(
            svg_path,
            format="svg",
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor=figure.get_facecolor(),
        )
        _set_svg_width_mm(svg_path, FIGURE_PCA_WIDTH_MM)
        return svg_path

    _sp_kwargs = dict(
        y_col="project_value",
        use_metric_ylim=True,
        null_mode="raw_per_ds",
        highlight_extremes=False,
        score_col_name="mean_score",
    )
    fig_sp_raw_perds, _ = _spaghetti_grid(
        title=(
            "PCA raw metrics"
        ),
        bare=False,
        **_sp_kwargs,
    )
    fig_sp_raw_perds_bare, _ = _spaghetti_grid(
        title="",
        bare=True,
        **_sp_kwargs,
    )
    spaghetti_bare_svg = _export_bare_svg(
        fig_sp_raw_perds_bare,
        FIGURE_PCA_DIR / "spaghetti_raw_perds_bare",
    )
    _ = spaghetti_bare_svg  # exported under figures/pca-in-depth/
    fig_sp_raw_perds
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Spaghetti — lines coloured by Geo / Euclidean ratio
    """)
    return


@app.cell
def _(
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    PARAM_AXIS_LABELS,
    apply_metric_ylim,
    apply_y_grid,
    np,
    pca_points,
    plt,
):
    _GEO_METRICS = tuple(
        _m
        for _m in ("Local RNX", "Global RNX", "DistCorr", "Leiden ARI")
        if _m in set(pca_points["canonical"].astype(str))
    )

    _geo_by_ds = (
        pca_points.dropna(subset=["geo_eucl_ratio"])
        .groupby("dataset", observed=True)["geo_eucl_ratio"]
        .first()
    )
    _geo_vals = _geo_by_ds.to_numpy(dtype=float)
    _geo_vals = _geo_vals[np.isfinite(_geo_vals)]
    if _geo_vals.size:
        _vmin = float(np.nanpercentile(_geo_vals, 2))
        _vmax = float(np.nanpercentile(_geo_vals, 98))
    else:
        _vmin, _vmax = 0.0, 1.0
    if not (_vmax > _vmin):
        _vmax = _vmin + 1.0
    _cmap = plt.get_cmap("viridis")
    _norm = plt.Normalize(vmin=_vmin, vmax=_vmax)

    _n_rows = len(_GEO_METRICS)
    _n_cols = len(MANIPULATION_ORDER)
    fig_sp_geo, _axes = plt.subplots(
        _n_rows,
        _n_cols,
        figsize=(2.4 * _n_cols, 2.0 * _n_rows),
        sharex=False,
        sharey="row",
        squeeze=False,
        facecolor="white",
    )

    for _i, _canonical in enumerate(_GEO_METRICS):
        for _j, _manip in enumerate(MANIPULATION_ORDER):
            _ax = _axes[_i][_j]
            _panel = pca_points[
                pca_points["canonical"].astype(str).eq(_canonical)
                & pca_points["intervention_name"].astype(str).eq(_manip)
            ].dropna(subset=["null_corr", "param_value"])
            if _panel.empty:
                _ax.set_axis_off()
                continue

            for _dataset, _ds_df in _panel.groupby("dataset", observed=True):
                _ds_df = _ds_df.sort_values("param_value")
                _geo = float(_ds_df["geo_eucl_ratio"].iloc[0])
                _color = _cmap(_norm(_geo)) if np.isfinite(_geo) else "#B9B9B9"
                _ax.plot(
                    _ds_df["param_value"],
                    _ds_df["null_corr"],
                    color=_color,
                    alpha=0.75,
                    linewidth=0.9,
                    zorder=2,
                )

            _mean_df = (
                _panel.groupby("param_value", observed=True)["null_corr"]
                .mean()
                .reset_index()
                .sort_values("param_value")
            )
            _ax.plot(
                _mean_df["param_value"],
                _mean_df["null_corr"],
                color="black",
                linewidth=1.8,
                marker="o",
                markersize=4.0,
                markerfacecolor="black",
                markeredgecolor="white",
                markeredgewidth=0.6,
                zorder=6,
            )

            _ax.spines[["top", "right"]].set_visible(False)
            apply_y_grid(_ax)
            apply_metric_ylim(_ax)
            _ax.tick_params(labelsize=6)

            if _manip == "downsample":
                _left, _right = _ax.get_xlim()
                if _left < _right:
                    _ax.set_xlim(_right, _left)

            if _i == 0:
                _ax.set_title(
                    MANIPULATION_DISPLAY_NAMES.get(_manip, _manip), fontsize=8
                )
            if _j == 0:
                _ax.set_ylabel(f"{_canonical}\n(null-corr)", fontsize=8)
            if _i == _n_rows - 1:
                _ax.set_xlabel(
                    PARAM_AXIS_LABELS.get(_manip, "strength"), fontsize=7
                )

    fig_sp_geo.suptitle(
        "PCA null-corrected metrics — per-dataset lines coloured by Geo / Euclidean ratio",
        fontsize=10,
        y=1.01,
    )
    fig_sp_geo.tight_layout(rect=(0, 0, 0.92, 1))
    _sm = plt.cm.ScalarMappable(norm=_norm, cmap=_cmap)
    _sm.set_array([])
    _cbar = fig_sp_geo.colorbar(
        _sm,
        ax=_axes.ravel().tolist(),
        fraction=0.02,
        pad=0.02,
    )
    _cbar.set_label("Geo / Euclidean ratio", fontsize=8)
    _cbar.ax.tick_params(labelsize=6)
    fig_sp_geo
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Null violins
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    apply_y_grid,
    mo,
    np,
    null_dist,
    plt,
    short_label,
):
    VIOLIN_METRICS = tuple(
        _m
        for _m in ("Local RNX", "Global RNX", "DistCorr", "Leiden ARI")
        if _m in CANONICAL_ORDER
    )
    N_STRIP = 40
    _rng = np.random.default_rng(0)

    if null_dist.empty:
        violin_out = mo.md("_No null draws available._")
    else:
        # Stable dataset order by short label
        ds_order = (
            null_dist[["dataset", "dataset_label"]]
            .drop_duplicates()
            .assign(lab=lambda d: d["dataset_label"].map(lambda x: short_label(x, 18)))
            .sort_values("lab")
        )
        ds_ids = ds_order["dataset"].astype(str).tolist()
        ds_labs = ds_order["lab"].tolist()
        _pos = {_d: _i for _i, _d in enumerate(ds_ids)}

        fig_nv, axes_nv = plt.subplots(
            len(VIOLIN_METRICS),
            len(MANIPULATION_ORDER),
            figsize=(max(10, 0.28 * len(ds_ids)), 2.2 * len(VIOLIN_METRICS)),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for _i, _canonical in enumerate(VIOLIN_METRICS):
            for _j, _manip in enumerate(MANIPULATION_ORDER):
                _ax = axes_nv[_i][_j]
                _panel = null_dist[
                    null_dist["canonical"].astype(str).eq(_canonical)
                    & null_dist["intervention_name"].astype(str).eq(_manip)
                ]
                _data = []
                _positions = []
                for _, _row in _panel.iterrows():
                    _ds = str(_row["dataset"])
                    if _ds not in _pos:
                        continue
                    _arr = np.asarray(_row["null_arr"], dtype=float).ravel()
                    _arr = _arr[np.isfinite(_arr)]
                    if _arr.size == 0:
                        continue
                    _data.append(_arr)
                    _positions.append(_pos[_ds])
                if not _data:
                    _ax.set_axis_off()
                    continue
                _parts = _ax.violinplot(
                    _data,
                    positions=_positions,
                    widths=0.85,
                    showmeans=True,
                    showextrema=False,
                    showmedians=False,
                )
                for _body in _parts["bodies"]:
                    _body.set_facecolor("#4E79A7")
                    _body.set_alpha(0.35)
                    _body.set_edgecolor("#4E79A7")
                for _key in ("cmeans",):
                    if _key in _parts:
                        _parts[_key].set_color("#333333")
                        _parts[_key].set_linewidth(0.8)
                for _arr, _p in zip(_data, _positions):
                    _take = min(N_STRIP, _arr.size)
                    _samp = (
                        _arr
                        if _arr.size <= N_STRIP
                        else _rng.choice(_arr, size=_take, replace=False)
                    )
                    _ax.scatter(
                        np.full(_samp.size, _p)
                        + _rng.uniform(-0.12, 0.12, _samp.size),
                        _samp,
                        s=3,
                        c="#333333",
                        alpha=0.25,
                        linewidths=0,
                        zorder=3,
                    )
                _ax.set_xlim(-0.8, len(ds_ids) - 0.2)
                _ax.set_ylim(-0.05, 1.05)
                _ax.spines[["top", "right"]].set_visible(False)
                apply_y_grid(_ax)
                _ax.tick_params(labelsize=5)
                if _i == 0:
                    _ax.set_title(
                        MANIPULATION_DISPLAY_NAMES.get(_manip, _manip), fontsize=8
                    )
                if _j == 0:
                    _ax.set_ylabel(_canonical, fontsize=8)
                if _i == len(VIOLIN_METRICS) - 1:
                    _ax.set_xticks(range(len(ds_ids)))
                    _ax.set_xticklabels(ds_labs, rotation=90, fontsize=4.5)
                else:
                    _ax.set_xticks(range(len(ds_ids)))
                    _ax.set_xticklabels([])
        fig_nv.suptitle(
            "Permutation null draws by dataset (pooled over strengths)",
            fontsize=10,
            y=1.01,
        )
        fig_nv.tight_layout()
        violin_out = fig_nv
    violin_out
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Geo / Euclidean vs null-corrected metrics
    """)
    return


@app.cell
def _(pca_points, spectrum_metric_grid):
    fig_geo_c, _ = spectrum_metric_grid(
        pca_points,
        "geo_eucl_ratio",
        "Mean geodesic / Euclidean",
        "Geo/Euclidean vs null-corrected under distortion",
        y_col="null_corr",
        apply_ylim=False,
    )
    fig_geo_c
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Read depth, genes detected, n cell types
    """)
    return


@app.cell
def _(mo, pca_points, spectrum_metric_grid):
    blocks = []
    if "mean_total_counts" in pca_points.columns:
        fig_depth_c, _ = spectrum_metric_grid(
            pca_points,
            "mean_total_counts",
            "Mean total counts / cell (log)",
            "Mean read depth vs null-corrected under distortion",
            y_col="null_corr",
            apply_ylim=False,
            log_x=True,
        )
        blocks.append(fig_depth_c)
    if "mean_genes_detected" in pca_points.columns:
        fig_genes_c, _ = spectrum_metric_grid(
            pca_points,
            "mean_genes_detected",
            "Mean genes detected / cell (log)",
            "Mean genes detected vs null-corrected under distortion",
            y_col="null_corr",
            apply_ylim=False,
            log_x=True,
        )
        blocks.append(fig_genes_c)
    if "n_cell_types" in pca_points.columns:
        fig_ntypes_c, _ = spectrum_metric_grid(
            pca_points,
            "n_cell_types",
            "n cell types",
            "n cell types vs null-corrected under distortion",
            y_col="null_corr",
            apply_ylim=False,
            log_x=False,
        )
        blocks.append(fig_ntypes_c)
    mo.vstack(blocks) if blocks else None
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3b. Correlation heatmaps — geo / read depth / n cell types
    """)
    return


@app.cell
def _(mo, pca_points, spectrum_corr_heatmap_stack):
    _desc_stack = (
        ("geo_eucl_ratio", "Geo / Euclidean"),
        ("mean_total_counts", "Read depth"),
        ("n_cell_types", "n cell types"),
    )
    fig_corr_stack_sp = spectrum_corr_heatmap_stack(
        pca_points,
        _desc_stack,
        "Descriptor ↔ null-corrected (metric × manipulation)",
        y_col="null_corr",
        method="spearman",
    )
    fig_corr_stack_pe = spectrum_corr_heatmap_stack(
        pca_points,
        _desc_stack,
        "Descriptor ↔ null-corrected (metric × manipulation)",
        y_col="null_corr",
        method="pearson",
    )
    mo.vstack([fig_corr_stack_sp, fig_corr_stack_pe])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Dataset ranks across manipulations and metrics
    """)
    return


@app.cell
def _(
    CANONICAL_ORDER,
    MANIPULATION_DISPLAY_NAMES,
    MANIPULATION_ORDER,
    np,
    pca_points,
    plt,
    short_label,
):
    panel_local = (
        pca_points.groupby(
            [
                "dataset",
                "dataset_label",
                "intervention_name",
                "canonical",
            ],
            observed=True,
            as_index=False,
        )
        .agg(metric_value=("null_corr", "mean"))
    )
    panel_local["rank"] = panel_local.groupby(
        ["intervention_name", "canonical"], observed=True
    )["metric_value"].rank(ascending=False, method="average")
    panel_local["manip_label"] = panel_local["intervention_name"].map(
        lambda m: MANIPULATION_DISPLAY_NAMES.get(m, m)
    )
    panel_local["panel_id"] = (
        panel_local["canonical"].astype(str) + " · " + panel_local["manip_label"]
    )

    rank_wide = panel_local.pivot_table(
        index="dataset_label", columns="panel_id", values="rank", aggfunc="first"
    )
    panel_order = [
        f"{can} · {MANIPULATION_DISPLAY_NAMES[m]}"
        for can in CANONICAL_ORDER
        for m in MANIPULATION_ORDER
        if f"{can} · {MANIPULATION_DISPLAY_NAMES[m]}" in rank_wide.columns
    ]
    rank_wide = rank_wide.reindex(columns=panel_order)
    mean_rank = rank_wide.mean(axis=1).sort_values()
    rank_wide = rank_wide.loc[mean_rank.index]
    rank_wide.index = [short_label(i, 26) for i in rank_wide.index]

    fig_hm, ax_hm = plt.subplots(
        figsize=(
            max(8.5, 0.45 * len(panel_order)),
            max(6.5, 0.22 * len(rank_wide)),
        )
    )
    im = ax_hm.imshow(
        rank_wide.to_numpy(float),
        aspect="auto",
        cmap="viridis_r",
        interpolation="nearest",
    )
    ax_hm.set_xticks(np.arange(len(rank_wide.columns)))
    ax_hm.set_xticklabels(rank_wide.columns, rotation=90, fontsize=6)
    ax_hm.set_yticks(np.arange(len(rank_wide.index)))
    ax_hm.set_yticklabels(rank_wide.index, fontsize=6)
    ax_hm.set_title(
        "Dataset ranks (null-corrected; 1 = best; rows by mean rank)", fontsize=9
    )
    fig_hm.colorbar(im, ax=ax_hm, fraction=0.02, pad=0.02).set_label(
        "rank", fontsize=7
    )
    fig_hm.tight_layout()
    fig_hm
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Mesoderm D20 — PCA PC1 vs PC2 under gene dropout
    """)
    return


@app.cell
def _(
    DEFAULT_CONFIG_PATH,
    MANIP_EMB_ROOT,
    PARAM_KEYS,
    REF_EMB_ROOT,
    expand_intervention_specs,
    make_intervention_id,
    np,
    pca,
    plt,
    yaml,
):
    import anndata as _anndata
    from matplotlib.lines import Line2D

    _DS = "dynverse__D20__mesoderm-development_loh"
    _COLOR_KEY = "cell_type"
    _config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    _gd_specs = []
    for _spec in expand_intervention_specs(_config["interventions"]):
        if _spec["name"] != "gene_dropout":
            continue
        _rate = float(_spec["kwargs"][PARAM_KEYS["gene_dropout"]])
        _iid = make_intervention_id("gene_dropout", _spec["kwargs"])
        _gd_specs.append((_rate, _iid))
    _gd_specs = sorted(_gd_specs, key=lambda t: t[0])

    _panels = [("reference", "reference", REF_EMB_ROOT / _DS / "pca" / "pca_reference.h5ad")]
    for _rate, _iid in _gd_specs:
        _panels.append(
            (
                _rate,
                _iid,
                MANIP_EMB_ROOT / _DS / "pca" / f"pca_{_iid}.h5ad",
            )
        )

    # Global RNX per intervention for subtitle context
    _rnx = (
        pca[
            pca["dataset"].astype(str).eq(_DS)
            & pca["canonical"].astype(str).eq("Global RNX")
            & (
                pca["intervention_name"].astype(str).eq("gene_dropout")
                | pca["intervention_id"].astype(str).eq("reference")
            )
        ][["intervention_id", "project_value"]]
        .drop_duplicates("intervention_id")
        .set_index("intervention_id")["project_value"]
        .to_dict()
    )

    # Shared categorical colours from the first available embedding
    _labels_order = None
    _palette = {}
    for _rate, _iid, _path in _panels:
        if not _path.is_file():
            continue
        _a0 = _anndata.read_h5ad(_path, backed="r")
        if _COLOR_KEY in _a0.obs.columns:
            _labels_order = list(dict.fromkeys(_a0.obs[_COLOR_KEY].astype(str).tolist()))
            _cmap = plt.get_cmap("tab10")
            _palette = {
                lab: _cmap(i % 10) for i, lab in enumerate(_labels_order)
            }
        _a0.file.close()
        break

    _n = len(_panels)
    fig_d20, axes_d20 = plt.subplots(
        1, _n, figsize=(2.55 * _n, 2.7), sharex=False, sharey=False, squeeze=False
    )
    axes_d20 = axes_d20[0]

    for _j, (_rate, _iid, _path) in enumerate(_panels):
        _ax = axes_d20[_j]
        if not _path.is_file():
            _ax.set_axis_off()
            _ax.set_title(f"missing\n{_iid}", fontsize=7)
            continue
        _adata = _anndata.read_h5ad(_path)
        _X = np.asarray(_adata.X, dtype=float)
        if _X.ndim != 2 or _X.shape[1] < 2:
            _ax.set_axis_off()
            continue
        _pc_var = np.var(_X, axis=0, ddof=0)
        _pc_total = float(_pc_var.sum())
        if _pc_total > 0:
            _pc1_pct = 100.0 * float(_pc_var[0]) / _pc_total
            _pc2_pct = 100.0 * float(_pc_var[1]) / _pc_total
        else:
            _pc1_pct = _pc2_pct = float("nan")
        _cum_pct = _pc1_pct + _pc2_pct

        if _COLOR_KEY in _adata.obs.columns and _palette:
            _cols = [_palette.get(str(v), "#999999") for v in _adata.obs[_COLOR_KEY]]
        else:
            _cols = "#4C78A8"
        _ax.scatter(
            _X[:, 0],
            _X[:, 1],
            c=_cols,
            s=8,
            alpha=0.85,
            linewidths=0,
            rasterized=True,
        )
        _ax.set_xlabel(f"PC1 ({_pc1_pct:.1f}%)", fontsize=7)
        _ax.set_ylabel(f"PC2 ({_pc2_pct:.1f}%)", fontsize=7)
        _ax.spines[["top", "right"]].set_visible(False)
        _ax.tick_params(labelsize=6)

        if _rate == "reference":
            _head = "Reference"
        else:
            _head = f"Dropout {_rate:g}"
        _g = _rnx.get(_iid, np.nan)
        _g_txt = f"Global RNX={_g:.3f}" if np.isfinite(_g) else "Global RNX=—"
        _ax.set_title(
            f"{_head}\ncum PC1–2={_cum_pct:.1f}% · {_g_txt}",
            fontsize=7,
        )

    if _labels_order:
        _handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=_palette[lab],
                markersize=5,
                label=lab,
            )
            for lab in _labels_order
        ]
        fig_d20.legend(
            handles=_handles,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            fontsize=6,
            frameon=False,
            title="cell_type",
            title_fontsize=7,
        )

    fig_d20.suptitle(
        "Mesoderm Development (Loh) D20 — PCA embedding under gene dropout",
        fontsize=9,
        y=1.04,
    )
    fig_d20.tight_layout()
    fig_d20
    return


if __name__ == "__main__":
    app.run()
