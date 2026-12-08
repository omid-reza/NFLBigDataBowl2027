#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
    cat <<'EOF'
clean.sh: remove logs and completion markers. Never touches data.

  scripts/clean.sh [--dry-run]

Removes, under outputs/:
  logs/*/                     the executor's per-task stdout and stderr (outputs/logs/NAME/)
  slurm_logs/*.out, *.err     the Slurm logs
  .done/                      the completion markers, the array tasks' records, the job IDs that
                              scripts/submit_all.sh recorded and its submissions.log
It keeps data/ (downloads, cache, trait tables), the experiment results (outputs/NAME/*.json), docs/ and
figures/, and every .placeholder file. After it, scripts/submit_all.sh finds no stage done and submits the
whole chain, and scripts/status.sh shows no job.

  --dry-run   list what would be removed; remove nothing
EOF
}

DRY_RUN=false
case "${1:-}" in
    "") ;;
    -d|--dry-run) DRY_RUN=true ;;
    -h|--help) usage; exit 0 ;;
    *) echo "clean.sh: unknown argument '$1' (use --dry-run or nothing)" >&2; exit 2 ;;
esac

if command -v squeue >/dev/null && squeue -h -u "$USER" -o '%j' 2>/dev/null | grep -q '^bdb27-'; then
    echo "clean.sh: warning: pipeline jobs (bdb27-*) are pending or running; they will write markers and logs again" >&2
fi

targets=()
while IFS= read -r -d '' path; do targets+=("$path"); done < <(
    find outputs/logs -mindepth 1 -maxdepth 1 -type d -print0 2>/dev/null
    find outputs/slurm_logs -maxdepth 1 -type f \( -name '*.out' -o -name '*.err' \) -print0 2>/dev/null
    if [[ -d outputs/.done ]]; then printf '%s\0' outputs/.done; fi
)

if (( ${#targets[@]} == 0 )); then
    echo "clean.sh: nothing to remove"
    exit 0
fi
for path in "${targets[@]}"; do
    case "$path" in
        outputs/logs/*|outputs/slurm_logs/*|outputs/.done) ;;
        *) echo "clean.sh: refusing to remove $path" >&2; exit 1 ;;
    esac
done

if [[ "$DRY_RUN" == true ]]; then
    printf 'would remove %s\n' "${targets[@]}"
    exit 0
fi
rm -rf -- "${targets[@]}"
echo "clean.sh: removed ${#targets[@]} paths (executor logs, Slurm logs, completion markers)"
