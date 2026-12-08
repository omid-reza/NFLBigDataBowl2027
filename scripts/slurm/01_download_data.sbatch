#!/bin/bash
#SBATCH --job-name=bdb27-download-data
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=01:00:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/scripts/download_data.sh" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/scripts/download_data.sh" ]]; then
    echo "Cannot find scripts/download_data.sh under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"

echo "== outbound network"
network=1
for url in https://www.kaggle.com/ https://storage.googleapis.com/; do
    if code="$(curl -sS --max-time 20 -o /dev/null -w '%{http_code}' "$url")"; then
        echo "network: $url reachable (HTTP $code)"
    else
        echo "network: $url UNREACHABLE"
        network=0
    fi
done
if (( ! network )); then
    echo "This node cannot reach Kaggle. Run the download on the login node instead:"
    echo "  bash scripts/download_data.sh"
    exit 2
fi

echo "== download"
bash scripts/download_data.sh "$@"

echo "== done $(date -Is)"
