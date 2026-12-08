#!/bin/bash
#SBATCH --job-name=bdb27-report
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/src/family_report.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/src/family_report.py" ]]; then
    echo "Cannot find src/family_report.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
args=("$@")
set --
source scripts/setup_env.sh
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MPLBACKEND=Agg

echo "== results report"
python src/family_report.py "${args[@]}"

echo "== figures"
python src/figures.py

echo "== headline results"
python src/results_report.py

if (( ${#args[@]} == 0 )); then
    scripts/mark_done.sh 08_report
else
    echo "== arguments given, so outputs/.done/08_report is not written"
fi

echo "== done $(date -Is)"
