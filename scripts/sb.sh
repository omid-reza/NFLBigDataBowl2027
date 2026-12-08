#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ENV_FILE:-$ROOT/.env}"

if [[ -f "$ENV_FILE" ]]; then
    source "$ENV_FILE"
fi

LOG_DIR="$ROOT/outputs/slurm_logs"
mkdir -p "$LOG_DIR"

args=(--parsable --output="$LOG_DIR/%x-%j.out" --error="$LOG_DIR/%x-%j.err")
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    args+=(--account="$SLURM_ACCOUNT")
fi

out="$(sbatch "${args[@]}" "$@")"
echo "${out%%;*}"
