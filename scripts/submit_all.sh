#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/stages.sh

usage() {
    cat <<'EOF'
submit_all.sh: submit the whole pipeline to Slurm, in order, each stage after the ones before it.

  scripts/submit_all.sh [--from STAGE] [--to STAGE] [--force] [--dry-run]

Run it on the login node, from anywhere in the repository. It only submits: every stage runs as a Slurm
job, single jobs through scripts/sb.sh and array jobs through scripts/submit_slurm.sh. The stages and
their order are in scripts/stages.sh:

  00_env, 01_download, 02_cache, 03_audit, 04_tests;
  combine_traits, then game_traits, then player_season;
  screen (array), then screen_report;
  growth, growing_into, payoff, fading and selection, in parallel;
  08_report (figures and the results report);
  10_notebook (the Kaggle notebook run end to end and compared with RESULTS.md; the writeup's limits).

Each submitted stage waits (--dependency=afterok) for every submitted stage of the nearest earlier group,
with --kill-on-invalid-dep=yes, so a failed stage cancels every stage after it.

Completion markers: each stage writes outputs/.done/STAGE when it succeeds. A stage is skipped when its
marker exists, every expected output exists (for an array stage, every task's JSON file), and no input
(code, config) and no data dependency's marker is newer than the marker. A stage also runs when a stage it
reads from runs. Submitting a stage deletes its old marker first, so a failure leaves none.

Options:
  --from STAGE   first stage to consider: its id (03_audit, game_traits), its number (03) or its short
                 name (audit); earlier stages are not submitted, only checked
  --to STAGE     last stage to consider
  --force        ignore the completion markers: submit every stage from --from to --to
  --dry-run      print the plan and every submit command; submit nothing and change no marker
  -h, --help     show this help

It refuses to submit while a job named bdb27-* of yours is pending or running, so that two chains never
write the same outputs. Follow a chain with scripts/status.sh (at most once a minute).
EOF
}
die() { echo "submit_all.sh: $*" >&2; exit "${2:-1}"; }

FROM="" TO="" FORCE=false DRY_RUN=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --from) FROM="${2:?--from needs a stage}"; shift 2 ;;
        --from=*) FROM="${1#*=}"; shift ;;
        --to) TO="${2:?--to needs a stage}"; shift 2 ;;
        --to=*) TO="${1#*=}"; shift ;;
        --force) FORCE=true; shift ;;
        -d|--dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument '$1' (see --help)" 2 ;;
    esac
done

command -v jq >/dev/null || die "jq is not on PATH"
if [[ "$DRY_RUN" != true ]]; then
    command -v sbatch >/dev/null || die "sbatch is not on PATH; run this on a cluster login node"
fi

from_i=0
to_i=$(( ${#BDB27_STAGES[@]} - 1 ))
if [[ -n "$FROM" ]]; then from_i="$(bdb27_stage_index "$(bdb27_resolve_stage "$FROM" first)")"; fi
if [[ -n "$TO" ]]; then to_i="$(bdb27_stage_index "$(bdb27_resolve_stage "$TO" last)")"; fi
(( from_i <= to_i )) || die "--from ${BDB27_STAGES[$from_i]} comes after --to ${BDB27_STAGES[$to_i]}" 2

active=""
if command -v squeue >/dev/null; then
    active="$(squeue -h -u "$USER" -o '%i %j %T' 2>/dev/null | awk '$2 ~ /^bdb27-/' || true)"
fi
if [[ -n "$active" ]]; then
    if [[ "$DRY_RUN" == true ]]; then
        echo "submit_all.sh: note: pipeline jobs are in the queue; a real submission would refuse until they end:"
        sed 's/^/  /' <<<"$active"
        echo ""
    else
        echo "submit_all.sh: pipeline jobs (bdb27-*) are still pending or running:" >&2
        sed 's/^/  /' <<<"$active" >&2
        die "wait for them to end (scripts/status.sh), or cancel them with scancel, then submit again"
    fi
fi

for (( i = from_i; i <= to_i; i++ )); do
    id="${BDB27_STAGES[$i]}"
    target="${STAGE_TARGET[$id]}"
    if [[ "${STAGE_KIND[$id]}" == array ]]; then
        [[ -f "configs/$target.json" ]] || die "stage $id: configs/$target.json is missing"
        exec_name="$(jq -r '.executor.exec_name // empty' "configs/$target.json")"
        [[ -n "$exec_name" && -f "src/$exec_name.py" ]] || die "stage $id: src/${exec_name:-?}.py (executor.exec_name) is missing"
    else
        [[ -f "$target" ]] || die "stage $id: $target is missing"
    fi
done

declare -A SUBMIT WHY
warnings=()
for i in "${!BDB27_STAGES[@]}"; do
    id="${BDB27_STAGES[$i]}"
    if (( i < from_i )); then
        reason="$(bdb27_stale_reason "$id")"
        if [[ -n "$reason" ]]; then warnings+=("$id is not done ($reason); it comes before --from and is not submitted"); fi
        continue
    fi
    (( i <= to_i )) || continue
    reason=""
    if [[ "$FORCE" == true ]]; then
        reason="--force"
    else
        for need in ${STAGE_NEEDS[$id]}; do
            if [[ -n "${SUBMIT[$need]:-}" ]]; then reason="$need runs"; break; fi
        done
        if [[ -z "$reason" ]]; then reason="$(bdb27_stale_reason "$id")"; fi
    fi
    if [[ -n "$reason" ]]; then
        SUBMIT[$id]=1
        WHY[$id]="$reason"
    fi
done

n_submit=${#SUBMIT[@]}
echo "submit_all.sh: stages ${BDB27_STAGES[$from_i]} to ${BDB27_STAGES[$to_i]}$([[ "$FORCE" == true ]] && echo " (--force)"):" \
     "$n_submit to submit, $(( to_i - from_i + 1 - n_submit )) done$([[ "$DRY_RUN" == true ]] && echo " [dry run]")"
for w in "${warnings[@]}"; do echo "  warning: $w"; done
if (( n_submit == 0 )); then
    echo "Nothing to submit: every stage in the range is done. Use --force to run them again."
    exit 0
fi
echo ""

declare -A JOB
errlog="$(mktemp)"
trap 'rm -f "$errlog"' EXIT
submitted=()

for (( i = from_i; i <= to_i; i++ )); do
    id="${BDB27_STAGES[$i]}"
    kind="${STAGE_KIND[$id]}"
    target="${STAGE_TARGET[$id]}"
    if [[ -z "${SUBMIT[$id]:-}" ]]; then
        printf '[skip]   %-15s done (%s)\n' "$id" "$(sed -n 's/^finished=//p' "$(bdb27_marker "$id")")"
        continue
    fi

    deps=() after=()
    group="${STAGE_GROUP[$id]}"
    for (( g = group - 1; g >= 0; g-- )); do
        for other in "${BDB27_STAGES[@]}"; do
            if [[ "${STAGE_GROUP[$other]}" == "$g" && -n "${SUBMIT[$other]:-}" ]]; then
                deps+=("${JOB[$other]}")
                after+=("$other")
            fi
        done
        (( ${#deps[@]} == 0 )) || break
    done
    spec=""
    if (( ${#deps[@]} )); then spec="afterok:$(IFS=:; echo "${deps[*]}")"; fi

    if [[ "$kind" == array ]]; then
        cmd=(scripts/submit_slurm.sh -n "$target" --parsable)
        if [[ -n "$spec" ]]; then cmd+=(--dependency "$spec"); fi
    else
        cmd=(scripts/sb.sh)
        if [[ -n "$spec" ]]; then cmd+=(--dependency="$spec" --kill-on-invalid-dep=yes); fi
        cmd+=("$target")
    fi

    printf '[submit] %-15s %-6s %-22s after: %-40s why: %s\n' "$id" "$kind" "$(bdb27_resources "$id")" \
        "$( (( ${#after[@]} )) && echo "${after[*]}" || echo -)" "${WHY[$id]}"
    printf '         %s\n' "${cmd[*]}"

    if [[ "$DRY_RUN" == true ]]; then
        JOB[$id]="<$id>"
        continue
    fi

    mkdir -p "$BDB27_DONE_DIR/.jobs"
    rm -f -- "$(bdb27_marker "$id")"
    rm -rf -- "$BDB27_DONE_DIR/.tasks/$id"
    if ! jid="$("${cmd[@]}" 2>"$errlog")"; then
        cat "$errlog" >&2
        echo "submit_all.sh: submitting $id failed; nothing after it was submitted." >&2
        if (( ${#submitted[@]} )); then
            echo "Already submitted (they will run; cancel them with scancel if you do not want that): ${submitted[*]}" >&2
        fi
        exit 1
    fi
    jid="${jid%%;*}"
    [[ "$jid" =~ ^[0-9]+$ ]] || { cat "$errlog" >&2; die "could not read the job ID of $id (got '$jid')"; }
    JOB[$id]="$jid"
    submitted+=("$id=$jid")
    printf '%s\t%s\t%s\t%s\n' "$jid" "$(date -Is)" "$kind" "${spec:-none}" > "$BDB27_DONE_DIR/.jobs/$id"
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$id" "$jid" "${spec:-none}" >> "$BDB27_DONE_DIR/submissions.log"
    printf '         job %s\n' "$jid"
done

echo ""
if [[ "$DRY_RUN" == true ]]; then
    echo "Dry run: nothing was submitted and no marker changed. <stage> stands for that stage's job ID."
else
    echo "Submitted $n_submit stage$( (( n_submit == 1 )) || echo s). Follow with scripts/status.sh (no more than once a minute)."
fi
