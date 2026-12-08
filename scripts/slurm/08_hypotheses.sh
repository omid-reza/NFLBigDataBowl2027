#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

usage() {
    cat <<'EOF'
Run the hypothesis tests (docs/PROJECT_SPEC.md Steps 5 to 10) from the repository root, on the login node:
five array jobs (growth, growing_into, payoff, fading and selection, one per config in configs/), then
stage 08 (scripts/slurm/08_report.sbatch: the max-T correction across configs/family.json,
docs/HYPOTHESIS_REPORT.md and the figures) with --dependency=afterok on all five arrays.

  scripts/slurm/08_hypotheses.sh             # submit all
  scripts/slurm/08_hypotheses.sh --dry-run   # show the plan, each array's task count and the submit commands

Since 26 Nov 2026 this is a shortcut for
  scripts/submit_all.sh --force --from growth --to 08_report
which submits these stages whatever their completion markers say. The arrays need the game trait tables
and combine.parquet (data/processed/traits/) and the Parquet cache.
EOF
}

case "${1:-}" in
    "") exec scripts/submit_all.sh --force --from growth --to 08_report ;;
    -d|--dry-run) exec scripts/submit_all.sh --force --from growth --to 08_report --dry-run ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument '$1'; use --dry-run or nothing." >&2; exit 2 ;;
esac
