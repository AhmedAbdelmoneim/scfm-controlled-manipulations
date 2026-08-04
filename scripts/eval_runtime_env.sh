# Shared runtime for evaluation shell scripts (source, do not execute).
# Sets BLAS/OpenMP thread limits before Python loads numpy, and optional uv venv.

if [ -n "${BASH_SOURCE[0]:-}" ] && [ "${BASH_SOURCE[0]}" != "${0:-}" ]; then
    _EVAL_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
else
    _EVAL_ENV_DIR="$(cd "$(dirname "$0")" && pwd)"
fi
REPO_ROOT="$(cd "${_EVAL_ENV_DIR}/.." && pwd)"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export SKLEARN_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT=1
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OPENBLAS_NO_AFFINITY=1
export GOTO_NUM_THREADS=1
export UV_LINK_MODE=copy

# Optional: SCFM_UV_ENV=.venv-05  OR  echo .venv-05 > .python-env  (gitignored)
if [ -n "${SCFM_UV_ENV:-}" ]; then
    export UV_PROJECT_ENVIRONMENT="${SCFM_UV_ENV}"
elif [ -f "${REPO_ROOT}/.python-env" ]; then
    read -r _scfm_venv < "${REPO_ROOT}/.python-env" || true
    if [ -n "${_scfm_venv}" ]; then
        export UV_PROJECT_ENVIRONMENT="${_scfm_venv}"
    fi
fi
# Avoid uv warning when an activated venv path differs from UV_PROJECT_ENVIRONMENT.
if [ -n "${UV_PROJECT_ENVIRONMENT:-}" ]; then
    unset VIRTUAL_ENV
fi

unset _EVAL_ENV_DIR _scfm_venv
