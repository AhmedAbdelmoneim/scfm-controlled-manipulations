# Scripts

Public entrypoints used by the Makefile.

| Script | Role |
|--------|------|
| `run_evaluate.sh` | Structure + Leiden ARI (+ DistCorr nulls) for one config |
| `run_evaluate_scib.sh` | Reference-only scIB bio/batch metrics |
| `run_evaluate_trajectory.sh` | Reference-only trajectory score |
| `run_umap.sh` | Reference-fit UMAP coordinates |
| `embed_pca.py` | Reference-fit PCA embeddings for all manipulations |
| `export_dashboard_bundle.py` | Build Streamlit Parquet bundles from an evaluation tree |
| `eval_runtime_env.sh` | Shared BLAS/OpenMP thread limits + optional uv venv |

Prefer the Makefile targets (`make evaluate`, `make embed-pca`, `make demo`, `make umap`, …) so thread limits are applied consistently.
