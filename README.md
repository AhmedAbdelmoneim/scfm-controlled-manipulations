# scFM controlled manipulations

[![Preprint](https://img.shields.io/badge/preprint-TODO-lightgrey)](#citing-this-work) &nbsp;
[![Webapp](https://img.shields.io/website?url=https%3A%2F%2Fscfm-controlled-manipulations.streamlit.app&label=WebApp&up_message=online&up_color=brightgreen)](https://scfm-controlled-manipulations.streamlit.app/) &nbsp;
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Evaluate invariance of single-cell foundation models to nuisance perturbations

**Quick links:** [install + demo](#install-and-run-the-demo) · [your data](#run-on-your-own-data) · [reproduce the paper](#reproducing-manuscript-analyses) · [live dashboard](https://scfm-controlled-manipulations.streamlit.app/)

---

## Install and run the demo

Requires [uv](https://docs.astral.sh/uv/) and Python **3.11**. See [System requirements](#system-requirements) for OS, dependencies, and hardware notes.

```bash
git clone https://github.com/ahmedh-sallam/scfm-controlled-manipulations.git
cd scfm-controlled-manipulations

# Install uv if needed: https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

This creates `.venv/` from [`pyproject.toml`](pyproject.toml) / [`uv.lock`](uv.lock). You do not need to activate the venv for `make` / `uv run`. Optional: `source .venv/bin/activate`.

**Typical install time** on a normal desktop: about **3–10 minutes** for a cold `uv sync`. A warm re-run usually finishes in under a minute.

Then run the end-to-end demo on the checked-in **dendritic cells** dataset (569 cells; Villani et al. / GEO [GSE94820](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE94820)):

```bash
make demo
```

This runs, in order:

1. **Precheck** — `demo/data/dendritic_cells.h5ad` → `demo/out/dendritic_cells.prepared.h5ad`
2. **Manipulate** — controlled perturbations under `demo/out/results/manipulations/`
3. **Embed (PCA)** — reference-fit PCA embeddings under `demo/out/embeddings/pca/`
4. **Evaluate** — evaluation metrics → `demo/out/results/evaluation/pca_metrics.csv`

**Expected output:**

- `demo/out/results/manipulations/reference.h5ad` plus one h5ad per intervention (6 in the demo config)
- `demo/out/embeddings/pca/pca_reference.h5ad` and matching `pca_<intervention_id>.h5ad` files
- Non-empty `demo/out/results/evaluation/pca_metrics.csv` (header + metric rows; demo writes 36 data rows)
- `demo/out/results/evaluation/pca_structure_nulls.parquet`

**Expected run time** on a normal desktop: about **1–2 minutes**.

Explore the results in a small notebook (metrics table, R<sub>NX</sub> curves, UMAPs):

```bash
uv run marimo edit demo/explore_demo.py
```

---

## Run on your own data

### 1. Precheck the input h5ad

Ensure `gene_name` / `ensembl_id` columns and symbol `var_names`:

```bash
make precheck INPUT=/path/to/raw.h5ad OUTPUT=/path/to/prepared.h5ad
# or batch: make precheck INPUT_DIR=/path/to/h5ads OUTPUT_DIR=/path/to/prepared
# or overwrite: make precheck INPUT=... IN_PLACE=1
```

### 2. Configure

Copy [`configs/default.yaml`](configs/default.yaml) (or start from [`demo/demo.yaml`](demo/demo.yaml)) and set at least:

| Key | Meaning |
|-----|---------|
| `input_h5ad` | Prepared reference counts |
| `results_dir` | Manipulations + evaluation outputs |
| `embeddings_root` | Model embeddings root |
| `models` | Folder names under `embeddings_root` (e.g. `[pca]` or `[scgpt, geneformer, …]`) |
| `evaluation.cell_type_col` / `batch_col` | `obs` column names in your data |
| `evaluation.dataset_id` | Optional label written into metrics tables |

Edit `interventions:` to choose which perturbations and parameter grids to run.

### 3. Generate perturbations

```bash
make manipulate CONFIG=configs/your.yaml
# → {results_dir}/manipulations/{intervention_id}.h5ad  (plus reference.h5ad)
```

### 4. Generate embeddings

**PCA baseline** (included here):

```bash
make embed-pca CONFIG=configs/your.yaml
```

**Foundation models** — embed with your own model. Write one h5ad per intervention:

```text
{embeddings_root}/{model}/{model}_{intervention_id}.h5ad
# e.g. embeddings/model_name/model_name_reference.h5ad
#      embeddings/model_name/model_name_downsample_6e9bcd431d63.h5ad
```

### 5. Evaluate

```bash
make evaluate CONFIG=configs/your.yaml
```

Metrics land under `{results_dir}/evaluation/`

### 6. Explore

Precomputed paper results: [Streamlit dashboard](https://scfm-controlled-manipulations.streamlit.app/). Locally: `make dashboard`.

---

## Reproducing manuscript analyses

Full paper runs use the **39 datasets** and  external model embeddings. Those large trees are **not** shipped in this repo. High-level workflow:

### 1. Download the datasets

- Catalog (tasks, sizes, accessions): [`data/test-datasets.csv`](data/test-datasets.csv)
- Download recipes by repository: [`data/download_recipes.md`](data/download_recipes.md)

Lay out raw downloads under a root you choose (e.g. `raw_datasets/`), then run `make precheck` (file or directory mode) to produce prepared h5ads.

### 2. Configure and generate perturbations (per dataset)

For each dataset, copy [`configs/default.yaml`](configs/default.yaml) and set:

- `input_h5ad` → that dataset’s prepared h5ad
- `results_dir` → a per-dataset results directory (manipulations + evaluation)
- `embeddings_root` → where embeddings for this dataset will live
- `evaluation.dataset_id` → catalog name (e.g. `dendritic_cells`)
- `evaluation.cell_type_col` / `batch_col` / `trajectory_key` to match that dataset’s `obs`
- `models` → the models you will embed (must match folder names under `embeddings_root`)
- Keep or edit the default `interventions:` grid used in the paper

Then:

```bash
make manipulate CONFIG=configs/your_dataset.yaml
```

Repeat (or script a loop) across the 39 catalog entries. Optional: downsample large datasets to ≤5k cells before manipulate if matching the paper’s curated sizes in `test-datasets.csv`.

### 3. Generate embeddings

- **PCA:** `make embed-pca CONFIG=configs/your_dataset.yaml`
- **scFMs:** run your embedder (e.g. [`transcriptomic-fms`](https://github.com/ahmedh-sallam/transcriptomic-fms)) on every file under `{results_dir}/manipulations/`, writing:

```text
{embeddings_root}/{model}/{model}_{intervention_id}.h5ad
```

including `{model}_reference.h5ad`.

### 4. Evaluate

```bash
make evaluate CONFIG=configs/your_dataset.yaml
make evaluate-scib CONFIG=configs/your_dataset.yaml         # if cell type / batch labels exist
make evaluate-trajectory CONFIG=configs/your_dataset.yaml   # if trajectory labels exist
```

Collect per-dataset trees into the roots expected by the figure notebooks (analysis metrics, reference-only scIB/trajectory, manipulation embeddings, UMAP coords).

### 5. Point notebooks at those trees and regenerate figures

```bash
cp .env.example .env
# Set SCFM_ANALYSIS_ROOT, SCFM_REFERENCE_ROOT, SCFM_MAN_EMB_ROOT,
# SCFM_UMAP_ROOT, SCFM_PREPROCESSED_DIR / SCFM_DOWNSAMPLED_DIR, etc.
```

| Notebook | Role |
|----------|------|
| `notebooks/00-schematic.py` | Fig 1 schematic |
| `notebooks/01-datasets.py` | Dataset curation overview |
| `notebooks/02-sample-size.py` | Fig S1 sample-size stability |
| `notebooks/03-neighbourhood-preservation.py` | Fig 2 model comparisons |
| `notebooks/04-rnx-scale-dependence.py` | Fig 3 R<sub>NX</sub> curves / Geneformer scale |
| `notebooks/05-scib-correlation.py` | Fig 4 vs scIB / trajectory |

Index of data docs: [`data/README.md`](data/README.md).

---

## System requirements

| Item | Requirement |
|------|-------------|
| Python | 3.11 |
| Package manager | [uv](https://docs.astral.sh/uv/) recommended |
| Software dependencies | Defined in [`pyproject.toml](pyproject.toml) and locked in [`uv.lock`](uv.lock). Major libraries: anndata, scanpy, scib-metrics, ViScore, numpy, pandas, scikit-learn, marimo, streamlit |
| Non-standard hardware | **None** for the demo or PCA baseline. Embedding with external scFMs may require a GPU |

**Tested on:** Linux (Rocky 9.7) with Python 3.11 and uv 0.9.x

## License

This software is released under the **MIT License**. See [`LICENSE`](LICENSE) for the full text.

## Tests

```bash
make test
```

## Acknowledgments

We thank the authors of these open-source projects:

- [Scanpy](https://scanpy.readthedocs.io/) / [anndata](https://anndata.readthedocs.io/)
- [scIB](https://github.com/theislab/scib) metrics via [scib-metrics](https://github.com/YosefLab/scib-metrics)
- [ViScore](https://github.com/saeyslab/ViScore)
- [Streamlit](https://streamlit.io/)
- [Marimo](https://marimo.io/)

## Citing this work

TODO
