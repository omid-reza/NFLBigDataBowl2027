#!/bin/bash
#SBATCH --job-name=bdb27-result-checks
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/src/result_checks.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/src/result_checks.py" ]]; then
    echo "Cannot find src/result_checks.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
args=("$@")
set --
source scripts/setup_env.sh
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"

python src/result_checks.py "${args[@]}"

echo "== done $(date -Is)"
