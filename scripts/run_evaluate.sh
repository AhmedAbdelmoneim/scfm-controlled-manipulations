#!/usr/bin/env bash
# Run structure evaluation for one config file (used by Makefile).
#
# Usage:
#   scripts/run_evaluate.sh configs/default.yaml

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/eval_runtime_env.sh
source "${REPO_ROOT}/scripts/eval_runtime_env.sh"

CONFIG="${1:?Usage: $0 PATH/TO/config.yaml}"
cd "${REPO_ROOT}"
exec uv run python -m scfm_controlled_manipulations evaluate --config "${CONFIG}"
