#!/bin/bash
#SBATCH --job-name=bdb27-build-cache
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/src/build_cache.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/src/build_cache.py" ]]; then
    echo "Cannot find src/build_cache.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
args=("$@")
set --
source scripts/setup_env.sh

echo "== tests (synthetic fixtures only)"
python -m pytest -q -p no:cacheprovider --basetemp="${SLURM_TMPDIR:-$(mktemp -d)}/pytest-build-cache" \
    tests/test_build_cache.py

echo "== build"
python src/build_cache.py "${args[@]}"

echo "== cache size"
du -sh data/processed/parquet
echo "files: $(find data/processed/parquet -name '*.parquet' | wc -l)"

if [[ " ${args[*]} " == *" --tables"* ]]; then
    echo "== --tables given: a partial build, so outputs/.done/02_cache is not written"
else
    scripts/mark_done.sh 02_cache
fi

echo "== done $(date -Is)"
