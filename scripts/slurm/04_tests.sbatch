#!/bin/bash
#SBATCH --job-name=bdb27-tests
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -d "$ROOT/tests" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -d "$ROOT/tests" ]]; then
    echo "Cannot find tests/ under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
args=("$@")
set --
source scripts/setup_env.sh
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"

if (( ${#args[@]} == 0 )); then
    mkdir -p outputs/tests
    python -m pytest -q -p no:cacheprovider --basetemp="${SLURM_TMPDIR:-$(mktemp -d)}/pytest" \
        --junitxml=outputs/tests/junit.xml tests
    scripts/mark_done.sh 04_tests
else
    python -m pytest -q -p no:cacheprovider --basetemp="${SLURM_TMPDIR:-$(mktemp -d)}/pytest" "${args[@]}"
fi

echo "== done $(date -Is)"
