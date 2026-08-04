import marimo

__generated_with = "0.23.9"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Demo results explorer

    Visualize outputs from `make demo` on dendritic cell
    """)
    return


@app.cell
def _():
    import json
    from pathlib import Path

    import anndata as ad
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import umap

    def _find_repo_root() -> Path:
        candidates = []
        try:
            here = Path(__file__).resolve().parent
            candidates.extend([here, here.parent])
        except NameError:
            pass
        cwd = Path.cwd().resolve()
        candidates.extend([cwd, *cwd.parents])
        for cand in candidates:
            if (cand / "demo" / "data" / "dendritic_cells.h5ad").is_file():
                return cand
        return cwd

    REPO_ROOT = _find_repo_root()
    DEMO_OUT = REPO_ROOT / "demo" / "out"
    METRICS_CSV = DEMO_OUT / "results" / "evaluation" / "pca_metrics.csv"
    EMB_DIR = DEMO_OUT / "embeddings" / "pca"
    return EMB_DIR, METRICS_CSV, REPO_ROOT, ad, json, mo, np, pd, plt, umap


@app.cell
def _(METRICS_CSV, REPO_ROOT, mo, pd):
    if not METRICS_CSV.is_file():
        mo.stop(
            True,
            mo.md(
                f"**Missing** `{METRICS_CSV}`. Run `make demo` from the repo root first."
            ),
        )
    metrics = pd.read_csv(METRICS_CSV)
    rel = METRICS_CSV.relative_to(REPO_ROOT)
    mo.md(f"Loaded `{rel}` ({len(metrics)} rows).")
    return (metrics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary metrics
    """)
    return


@app.cell
def _(metrics, mo, pd):
    metric_labels = {
        "viscore_local_sp": "Local RNX",
        "viscore_global_sp": "Global RNX",
        "distcorr": "DistCorr",
        "leiden_ari": "Leiden ARI",
    }
    metric_rows = metrics[metrics["metric_name"].isin(metric_labels)].copy()
    metric_rows["metric"] = metric_rows["metric_name"].map(metric_labels)
    leiden = metric_rows[metric_rows["metric_name"] == "leiden_ari"].copy()
    if "resolution" in leiden.columns and leiden["resolution"].notna().any():
        prefer = leiden[leiden["resolution"] == 1.0]
        if len(prefer):
            leiden = prefer
        leiden = leiden.drop_duplicates(subset=["intervention_id"], keep="first")
    other = metric_rows[metric_rows["metric_name"] != "leiden_ari"]
    summary = pd.concat([other, leiden], ignore_index=True)
    table = (
        summary.pivot_table(
            index="intervention_name",
            columns="metric",
            values="value_mean",
            aggfunc="mean",
        )
        .reindex(columns=["Local RNX", "Global RNX", "DistCorr", "Leiden ARI"])
        .round(3)
        .reset_index()
        .rename(columns={"intervention_name": "intervention"})
    )
    mo.ui.table(table)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R<sub>NX</sub> curves

    Neighborhood preservation vs neighborhood size (higher is better). Soft interventions stay near 1; stronger ones drop, especially at small *k*.
    """)
    return


@app.cell
def _(REPO_ROOT, json, metrics, plt):
    def _format_intervention_label(intervention_id: str, intervention_name: str) -> str:
        manip = (
            REPO_ROOT
            / "demo"
            / "out"
            / "results"
            / "manipulations"
            / f"{intervention_id}.h5ad"
        )
        if not manip.is_file():
            return str(intervention_name)
        try:
            import anndata as _ad

            adata = _ad.read_h5ad(manip, backed="r")
            meta = dict(adata.uns.get("scfm_intervention") or {})
            adata.file.close()
        except OSError:
            return str(intervention_name)
        params = meta.get(intervention_name) or next(iter(meta.values()), {})
        if not isinstance(params, dict) or not params:
            return str(intervention_name)
        parts = [
            f"{k}={v}"
            for k, v in params.items()
            if k != "seed"
        ]
        if not parts:
            return str(intervention_name)
        return f"{intervention_name} ({', '.join(parts)})"

    curve_rows = metrics[metrics["metric_name"] == "rnx_curve"].dropna(
        subset=["rnx_curve_json"]
    )
    fig_rnx, ax_rnx = plt.subplots(figsize=(7, 4))
    for _, row in curve_rows.iterrows():
        payload = json.loads(row["rnx_curve_json"])
        curve_label = _format_intervention_label(
            str(row["intervention_id"]), str(row["intervention_name"])
        )
        ax_rnx.plot(
            payload["k"],
            payload["rnx"],
            label=curve_label,
            linewidth=1.5,
        )
    ax_rnx.set_xlabel("neighborhood size k")
    ax_rnx.set_ylabel(r"$R_{\mathrm{NX}}(k)$")
    ax_rnx.set_title("PCA embeddings vs reference")
    ax_rnx.set_ylim(-0.05, 1.05)
    ax_rnx.legend(fontsize=8, frameon=False)
    ax_rnx.spines[["top", "right"]].set_visible(False)
    fig_rnx.tight_layout()
    fig_rnx
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## UMAP snapshots

    Reference PCA embedding vs a stronger perturbation (`local_smoothing`), colored by cell type.
    """)
    return


@app.cell
def _(EMB_DIR, ad, mo, np, plt, umap):
    ref_path = EMB_DIR / "pca_reference.h5ad"
    man_candidates = sorted(EMB_DIR.glob("pca_local_smoothing_*.h5ad"))
    if not man_candidates:
        man_candidates = [
            p
            for p in sorted(EMB_DIR.glob("pca_*.h5ad"))
            if p.name != "pca_reference.h5ad"
        ]
    if not ref_path.is_file() or not man_candidates:
        mo.stop(True, mo.md(f"**Missing embeddings under** `{EMB_DIR}`."))

    man_path = man_candidates[0]
    ad_ref = ad.read_h5ad(ref_path)
    ad_man = ad.read_h5ad(man_path)
    color_col = (
        "celltype" if "celltype" in ad_ref.obs.columns else str(ad_ref.obs.columns[0])
    )

    reducer = umap.UMAP(
        n_neighbors=15, min_dist=0.3, metric="euclidean", random_state=42
    )
    xy_ref = reducer.fit_transform(np.asarray(ad_ref.X, dtype=np.float64))
    # Align cells present in both (downsample interventions may drop cells).
    shared = ad_ref.obs_names.intersection(ad_man.obs_names)
    xy_man = reducer.transform(np.asarray(ad_man[shared].X, dtype=np.float64))
    cats = ad_ref.obs.loc[shared, color_col].astype("category")
    codes_ref = ad_ref.obs[color_col].astype("category").cat.codes.to_numpy()
    codes_man = cats.cat.codes.to_numpy()
    n_colors = max(int(codes_ref.max()) + 1, 1)
    cmap = plt.get_cmap("tab10", n_colors)

    fig_umap, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True)
    axes[0].scatter(
        xy_ref[:, 0], xy_ref[:, 1], c=codes_ref, cmap=cmap, s=8, linewidths=0
    )
    axes[0].set_title("reference")
    axes[1].scatter(
        xy_man[:, 0], xy_man[:, 1], c=codes_man, cmap=cmap, s=8, linewidths=0
    )
    axes[1].set_title(man_path.stem.replace("pca_", ""))
    for ax_umap in axes:
        ax_umap.set_xticks([])
        ax_umap.set_yticks([])
        ax_umap.set_xlabel("UMAP1")
        ax_umap.set_ylabel("UMAP2")
    handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            markerfacecolor=cmap(i),
            markersize=6,
            label=str(lab),
        )
        for i, lab in enumerate(
            ad_ref.obs[color_col].astype("category").cat.categories
        )
    ]
    axes[1].legend(
        handles=handles, title=color_col, fontsize=7, frameon=False, loc="best"
    )
    fig_umap.suptitle(
        "PCA embeddings (UMAP fit on reference, project manipulation)", fontsize=11
    )
    fig_umap.tight_layout()
    fig_umap
    return


if __name__ == "__main__":
    app.run()
