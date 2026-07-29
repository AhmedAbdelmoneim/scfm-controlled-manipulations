# scFM controlled manipulations

Label-free evaluation of single-cell foundation model embeddings under controlled nuisance perturbations (downsampling, gene dropout, Poisson resampling, local smoothing). Metrics: DistCorr, Local/Global R<sub>NX</sub> (ViScore), and Leiden ARI.

Interactive metrics: [Streamlit dashboard](https://scfm-controlled-manipulations.streamlit.app/).

## Setup

```bash
uv sync
```

Python 3.11. Embeddings are produced with the sibling `transcriptomic-fms` repo (Apptainer); this package handles manipulations, metrics, analysis notebooks, and the dashboard.

## Pipeline

```bash
make manipulate CONFIG=configs/default.yaml   # write perturbed count matrices
# embed with transcriptomic-fms → embeddings_root/{model}/{model}_{id}.h5ad
make evaluate CONFIG=...                     # structure + Leiden ARI (+ nulls)
make evaluate-scib CONFIG=...                # reference-only scIB bio/batch
make evaluate-trajectory CONFIG=...          # reference-only trajectory score
make umap CONFIG=...                         # reference-fit UMAP coords
make dashboard                               # local Streamlit app (Home.py)
```

Defaults live in [`configs/default.yaml`](configs/default.yaml): perturbation grids, models, `leiden_k: 15`, Leiden resolutions `{0.25, 0.5, 1.0, 2.0}`, 100 permutation nulls.

## Notebooks

| Notebook | Role |
|----------|------|
| `00-schematic.py` | Fig 1 schematic |
| `01-datasets.py` | Dataset curation + 5k-cell subsample |
| `02-sample-size.py` | Fig S1 sample-size stability |
| `03-neighbourhood-preservation.py` | Fig 2 model comparisons |
| `04-rnx-scale-dependence.py` | Fig 3 R<sub>NX</sub> curves / Geneformer scale |
| `05-scib-correlation.py` | Fig 4 vs scIB / trajectory |

Set `SCFM_ANALYSIS_ROOT` to the evaluation output tree when running notebooks.

## Tests

```bash
make test
```

## Data

Curated catalog: `data/test-datasets.csv` (39 datasets). Dashboard Parquet bundles: `data/dashboard_bundles/`.
