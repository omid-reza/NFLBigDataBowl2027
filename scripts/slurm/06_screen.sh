#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

usage() {
    cat <<'EOF'
Run the go or no-go screen (docs/PROJECT_SPEC.md section 8) from the repository root, on the login node: the
screen array (configs/screen.json, eight tasks of src/exp_screen.py), then the report job
(scripts/slurm/06_screen_report.sbatch) with --dependency=afterok on the whole array.

  scripts/slurm/06_screen.sh             # submit both
  scripts/slurm/06_screen.sh --dry-run   # show the plan and the submit commands; submit nothing

Since 26 Nov 2026 this is a shortcut for
  scripts/submit_all.sh --force --from screen --to screen_report
which submits the two stages whatever their completion markers say. The screen needs the game trait tables
(data/processed/traits/{trait}_{season}.parquet from the game_traits experiment).
EOF
}

case "${1:-}" in
    "") exec scripts/submit_all.sh --force --from screen --to screen_report ;;
    -d|--dry-run) exec scripts/submit_all.sh --force --from screen --to screen_report --dry-run ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument '$1'; use --dry-run or nothing." >&2; exit 2 ;;
esac
