#!/usr/bin/env bash
# Run reference-only trajectory evaluation for one config file (used by Makefile).
#
# Usage:
#   scripts/run_evaluate_trajectory.sh configs/default.yaml

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=scripts/eval_runtime_env.sh
source "${REPO_ROOT}/scripts/eval_runtime_env.sh"

CONFIG="${1:?Usage: $0 PATH/TO/config.yaml}"
cd "${REPO_ROOT}"
exec uv run python -m scfm_controlled_manipulations evaluate-trajectory --config "${CONFIG}"
