# scFM controlled manipulations

[![Preprint](https://img.shields.io/badge/preprint-TODO-lightgrey)](#citing-this-work) &nbsp;
[![Webapp](https://img.shields.io/website?url=https%3A%2F%2Fscfm-controlled-manipulations.streamlit.app&label=WebApp&up_message=online&up_color=brightgreen)](https://scfm-controlled-manipulations.streamlit.app/) &nbsp;
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Label-free evaluation of single-cell foundation model embeddings under controlled nuisance perturbations.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11.

```bash
uv sync
```

Copy [`configs/default.yaml`](configs/default.yaml) (or point `CONFIG=` at it) and set:

- `input_h5ad` — reference count matrix (after precheck)
- `results_dir` — where manipulations and metrics are written
- `embeddings_root` — where model embeddings will live
- `models` — which models to evaluate (must match embedding folder names)

## Usage

**0. Precheck inputs** — ensure `gene_name` / `ensembl_id` columns and symbol `var_names`:

```bash
make precheck INPUT=/path/to/raw.h5ad OUTPUT=/path/to/prepared.h5ad
# or batch: make precheck INPUT_DIR=/path/to/h5ads OUTPUT_DIR=/path/to/prepared
# or overwrite: make precheck INPUT=... IN_PLACE=1
```

**1. Generate manipulations** — writes perturbed AnnData under `results_dir`:

```bash
make manipulate CONFIG=configs/default.yaml
# → {results_dir}/manipulations/{intervention_id}.h5ad  (plus reference.h5ad)
```

**2. Embed with a model** — using [`transcriptomic-fms`](https://github.com/AhmedAbdelmoneim/transcriptomic-fms) (or your own embedder). Write one h5ad per intervention:

```text
{embeddings_root}/{model}/{model}_{intervention_id}.h5ad
# e.g. embeddings/scgpt/scgpt_reference.h5ad
#      embeddings/scgpt/scgpt_downsample_6e9bcd431d63.h5ad
```

**3. Evaluate** — compare each manipulation embedding to its reference:

```bash
make evaluate CONFIG=configs/default.yaml              # structure + Leiden ARI (+ DistCorr nulls)
make evaluate-scib CONFIG=configs/default.yaml         # optional: scIB bio/batch (reference only)
make evaluate-trajectory CONFIG=configs/default.yaml   # optional: trajectory score (reference only)
make umap CONFIG=configs/default.yaml                  # optional: UMAP coords for viz
```

Metrics land under `{results_dir}/evaluation/` (one file per model):

| Output | Format |
|--------|--------|
| `{model}_metrics.csv` | structure (R<sub>NX</sub> / DistCorr / Leiden ARI) |
| `{model}_structure_nulls.parquet` | DistCorr permutation nulls |
| `{model}_scib_metrics.csv` | scIB bio/batch (`evaluate-scib`) |
| `{model}_trajectory_metrics.csv` | trajectory score (`evaluate-trajectory`) |

UMAP coordinates: `{results_dir}/umap/{model}_umap.parquet`.

**4. Explore** — precomputed paper results are on the [Streamlit dashboard](https://scfm-controlled-manipulations.streamlit.app/); locally: `make dashboard`. Figure notebooks (`notebooks/00`–`05`) read external data trees from a repo-root [`.env`](.env.example) (see Notebooks below).

Shell wrappers for evaluate/UMAP live under [`scripts/`](scripts/) (see [`scripts/README.md`](scripts/README.md)).

## Notebooks

Analysis notebooks are [Marimo](https://marimo.io/) apps (`.py` under `notebooks/`).

| Notebook | Role |
|----------|------|
| `00-schematic.py` | Fig 1 schematic |
| `01-datasets.py` | Dataset curation + 5k-cell subsample |
| `02-sample-size.py` | Fig S1 sample-size stability |
| `03-neighbourhood-preservation.py` | Fig 2 model comparisons |
| `04-rnx-scale-dependence.py` | Fig 3 R<sub>NX</sub> curves / Geneformer scale |
| `05-scib-correlation.py` | Fig 4 vs scIB / trajectory |

## Tests

```bash
make test
```

## Data

Curated catalog: `data/test-datasets.csv` (39 datasets). Dashboard Parquet bundles: `data/dashboard_bundles/`.

## Acknowledgments

We sincerely thank the authors of the following open-source projects:

- [Scanpy](https://scanpy.readthedocs.io/) / [anndata](https://anndata.readthedocs.io/)
- [scIB](https://github.com/theislab/scib) metrics via [scib-metrics](https://github.com/YosefLab/scib-metrics)
- [ViScore](https://github.com/saeyslab/ViScore)
- [Streamlit](https://streamlit.io/)
- [Marimo](https://marimo.io/)

## Citing this work

TODO