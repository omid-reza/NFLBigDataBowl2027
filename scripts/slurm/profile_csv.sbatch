#!/bin/bash
#SBATCH --job-name=bdb27-profile-csv
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/src/profile_csv.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/src/profile_csv.py" ]]; then
    echo "Cannot find src/profile_csv.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
source scripts/setup_env.sh

echo "== profile"
python src/profile_csv.py --data_dir "$DATA_DIR/original" --output "$OUTPUT_DIR/profile_csv/profile.json"

echo "== done $(date -Is)"
