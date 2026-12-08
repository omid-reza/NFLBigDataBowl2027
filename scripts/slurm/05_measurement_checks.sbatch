#!/bin/bash
#SBATCH --job-name=bdb27-measurement-checks
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/src/measurement_checks.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/src/measurement_checks.py" ]]; then
    echo "Cannot find src/measurement_checks.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
args=("$@")
set --
source scripts/setup_env.sh
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "== tests (synthetic fixtures only)"
python -m pytest -q -p no:cacheprovider --basetemp="${SLURM_TMPDIR:-$(mktemp -d)}/pytest-checks" \
    tests/test_signal.py tests/test_speed.py tests/test_getoff.py tests/test_measurement_checks.py

echo "== measurement checks"
python src/measurement_checks.py "${args[@]}"

echo "== done $(date -Is)"
