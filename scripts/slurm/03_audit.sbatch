#!/bin/bash
#SBATCH --job-name=bdb27-audit
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/src/audit.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/src/audit.py" ]]; then
    echo "Cannot find src/audit.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
args=("$@")
set --
source scripts/setup_env.sh
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"

echo "== tests (synthetic fixtures only)"
python -m pytest -q -p no:cacheprovider --basetemp="${SLURM_TMPDIR:-$(mktemp -d)}/pytest-audit" tests/test_audit.py

echo "== audit"
python src/audit.py "${args[@]}"

if (( ${#args[@]} == 0 )); then
    scripts/mark_done.sh 03_audit
else
    echo "== arguments given, so outputs/.done/03_audit is not written"
fi

echo "== done $(date -Is)"
