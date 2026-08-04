#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = scfm-controlled-manipulations
PYTHON_VERSION = 3.11
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Install Python dependencies
.PHONY: requirements
requirements:
	uv sync

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	uv run ruff format --check .
	uv run ruff check .

## Format source code with ruff
.PHONY: format
format:
	uv run ruff check --fix .
	uv run ruff format .

## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	uv venv --python $(PYTHON_VERSION)
	@echo ">>> New uv virtual environment created. Activate with:"
	@echo ">>> Windows: .\\\\.venv\\\\Scripts\\\\activate"
	@echo ">>> Unix/macOS: source ./.venv/bin/activate"

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################

CONFIG ?= configs/default.yaml

## Prepare input h5ad(s): gene_name / ensembl_id columns + symbol var_names
## Usage: make precheck INPUT=file.h5ad [OUTPUT=out.h5ad | IN_PLACE=1]
##    or: make precheck INPUT_DIR=dir/ [OUTPUT_DIR=out/ | IN_PLACE=1]
.PHONY: precheck
precheck:
	@if [ -n "$(INPUT)" ]; then \
		if [ -n "$(IN_PLACE)" ]; then \
			uv run python -m scfm_controlled_manipulations.precheck --input "$(INPUT)" --in-place; \
		elif [ -n "$(OUTPUT)" ]; then \
			uv run python -m scfm_controlled_manipulations.precheck --input "$(INPUT)" --output "$(OUTPUT)"; \
		else \
			echo "Usage: make precheck INPUT=file.h5ad OUTPUT=out.h5ad  OR  IN_PLACE=1"; exit 1; \
		fi; \
	elif [ -n "$(INPUT_DIR)" ]; then \
		if [ -n "$(IN_PLACE)" ]; then \
			uv run python -m scfm_controlled_manipulations.precheck --input-dir "$(INPUT_DIR)" --in-place; \
		elif [ -n "$(OUTPUT_DIR)" ]; then \
			uv run python -m scfm_controlled_manipulations.precheck --input-dir "$(INPUT_DIR)" --output-dir "$(OUTPUT_DIR)"; \
		else \
			echo "Usage: make precheck INPUT_DIR=dir/ OUTPUT_DIR=out/  OR  IN_PLACE=1"; exit 1; \
		fi; \
	else \
		echo "Usage: make precheck INPUT=file.h5ad ...  OR  INPUT_DIR=dir/ ..."; exit 1; \
	fi

## Run interventions on input_h5ad (writes results/manipulations/*.h5ad)
.PHONY: manipulate
manipulate:
	uv run python -m scfm_controlled_manipulations manipulate --config $(CONFIG)

## Embed manipulations with reference-fit PCA → embeddings_root/pca/pca_*.h5ad
.PHONY: embed-pca
embed-pca:
	uv run python scripts/embed_pca.py --config $(CONFIG)

## End-to-end demo on checked-in dendritic_cells (precheck → manipulate → PCA → evaluate)
.PHONY: demo
demo:
	@mkdir -p demo/out
	$(MAKE) precheck INPUT=demo/data/dendritic_cells.h5ad OUTPUT=demo/out/dendritic_cells.prepared.h5ad
	$(MAKE) manipulate CONFIG=demo/demo.yaml
	$(MAKE) embed-pca CONFIG=demo/demo.yaml
	$(MAKE) evaluate CONFIG=demo/demo.yaml
	@test -s demo/out/results/evaluation/pca_metrics.csv || \
		(echo "ERROR: demo/out/results/evaluation/pca_metrics.csv missing or empty"; exit 1)
	@echo "Demo OK → demo/out/results/evaluation/pca_metrics.csv"
	@wc -l demo/out/results/evaluation/pca_metrics.csv

## Paired structure metrics (embedding vs reference) into results_dir/evaluation
.PHONY: evaluate
evaluate:
	@scripts/run_evaluate.sh $(CONFIG)

## Reference-only scIB bio/batch metrics into results_dir/evaluation/{model}_scib_metrics.csv
.PHONY: evaluate-scib
evaluate-scib:
	@scripts/run_evaluate_scib.sh $(CONFIG)

## Reference-only trajectory metrics into results_dir/evaluation/{model}_trajectory_metrics.csv
.PHONY: evaluate-trajectory
evaluate-trajectory:
	@scripts/run_evaluate_trajectory.sh $(CONFIG)

## Reference-fit UMAP coordinates for every model/manipulation (Parquet under results_dir/umap)
.PHONY: umap
umap:
	@scripts/run_umap.sh $(CONFIG)

## Run unit tests
.PHONY: test
test:
	PYTHONPATH=metrics_dashboard uv run python -m unittest discover -s tests -v

## Export minimal Parquet dashboard bundles from SCEval dataset tree(s)
.PHONY: export-dashboard-bundle
export-dashboard-bundle:
	@test -n "$(SOURCE)" || (echo "Usage: make export-dashboard-bundle SOURCE=/path/to/sceval[/dataset] [OUTPUT=data/dashboard_bundles]" && exit 1)
	PYTHONPATH=metrics_dashboard uv run python scripts/export_dashboard_bundle.py \
		--source "$(SOURCE)" --output "$(or $(OUTPUT),$(CURDIR)/data/dashboard_bundles)"

## Streamlit metrics dashboard (metrics_dashboard/)
.PHONY: dashboard
dashboard:
	uv run --directory metrics_dashboard streamlit run Home.py

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
