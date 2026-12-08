#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/stages.sh

usage() {
    cat <<'EOF'
status.sh: one table of the pipeline's stages (scripts/stages.sh).

  scripts/status.sh            # with the Slurm state of each stage's last submitted job (one sacct query)
  scripts/status.sh --local    # markers and outputs only, no Slurm query (for the smoke test)

Columns: the stage; the job ID that scripts/submit_all.sh last submitted for it; its state from sacct (an
array lists its tasks' states, e.g. COMPLETED:6,FAILED:3); its elapsed time (an array: first task start to
last task end); the outputs present against the outputs expected (an array: one JSON per task); and its
completion marker: done, stale (an input or a data dependency is newer; the reason follows) or missing.
The last lines give the jobs' total core-hours (sacct CPUTimeRAW: elapsed time x allocated cores) and the
chain's wall time. Run it no more than once a minute (CLAUDE.md section 4).
EOF
}

LOCAL=false
case "${1:-}" in
    "") ;;
    --local) LOCAL=true ;;
    -h|--help) usage; exit 0 ;;
    *) echo "status.sh: unknown argument '$1' (use --local or nothing)" >&2; exit 2 ;;
esac

if [[ -z "${ENV_DIR:-}" && -f "${ENV_FILE:-.env}" ]]; then
    ENV_DIR="$(set +eu; source "${ENV_FILE:-.env}" >/dev/null 2>&1; echo "${ENV_DIR:-}")"
fi

declare -A JOBID
ids=()
for id in "${BDB27_STAGES[@]}"; do
    record="$BDB27_DONE_DIR/.jobs/$id"
    if [[ -f "$record" ]]; then
        JOBID[$id]="$(cut -f1 "$record")"
        ids+=("${JOBID[$id]}")
    fi
done

declare -A STATES START END CPU
sacct_ok=false
if [[ "$LOCAL" != true && ${#ids[@]} -gt 0 ]] && command -v sacct >/dev/null; then
    if out="$(sacct -X -n -P -j "$(IFS=,; echo "${ids[*]}")" --format=JobID,State,Start,End,CPUTimeRAW 2>/dev/null)"; then
        sacct_ok=true
        now="$(date +%s)"
        while IFS='|' read -r jobid state start end cpu; do
            [[ -n "$jobid" ]] || continue
            base="${jobid%%_*}"
            state="${state%% *}"
            STATES[$base]+="$state "
            if [[ "$start" != Unknown && "$start" != None && -n "$start" ]]; then
                s="$(date -d "$start" +%s)"
                if [[ -z "${START[$base]:-}" ]] || (( s < START[$base] )); then START[$base]="$s"; fi
                if [[ "$end" != Unknown && "$end" != None && -n "$end" ]]; then e="$(date -d "$end" +%s)"; else e="$now"; fi
                if [[ -z "${END[$base]:-}" ]] || (( e > END[$base] )); then END[$base]="$e"; fi
            fi
            CPU[$base]=$(( ${CPU[$base]:-0} + ${cpu:-0} ))
        done <<<"$out"
    fi
fi

summarise_states() {
    tr ' ' '\n' <<<"$1" | sed '/^$/d' | sort | uniq -c | awk '{ a[NR] = $2 ":" $1; n = NR }
        END { if (n == 1) { sub(/:.*/, "", a[1]); print a[1] } else { s = a[1]; for (i = 2; i <= n; i++) s = s "," a[i]; print s } }'
}

hms() { printf '%02d:%02d:%02d' $(( $1 / 3600 )) $(( $1 % 3600 / 60 )) $(( $1 % 60 )); }

fmt='%-15s %-9s %-24s %-9s %-8s %s\n'
printf "$fmt" STAGE "JOB ID" STATE ELAPSED OUTPUTS MARKER
total_cpu=0 first_start="" last_end="" counted=0
for id in "${BDB27_STAGES[@]}"; do
    jid="${JOBID[$id]:--}" state="-" elapsed="-"
    if [[ "$jid" != - ]]; then
        if [[ "$sacct_ok" == true ]]; then
            if [[ -n "${STATES[$jid]:-}" ]]; then
                state="$(summarise_states "${STATES[$jid]}")"
                counted=$((counted + 1))
            else
                state="(not in sacct)"
            fi
            if [[ -n "${START[$jid]:-}" ]]; then
                elapsed="$(hms $(( END[$jid] - START[$jid] )))"
                if [[ -z "$first_start" ]] || (( START[$jid] < first_start )); then first_start="${START[$jid]}"; fi
                if [[ -z "$last_end" ]] || (( END[$jid] > last_end )); then last_end="${END[$jid]}"; fi
            fi
            total_cpu=$(( total_cpu + ${CPU[$jid]:-0} ))
        elif [[ "$LOCAL" == true ]]; then
            state="(--local)"
        fi
    fi
    read -r present expected <<<"$(bdb27_count_outputs "$id")"
    if [[ -f "$(bdb27_marker "$id")" ]]; then
        reason="$(bdb27_stale_reason "$id")"
        finished="$(sed -n 's/^finished=//p' "$(bdb27_marker "$id")")"
        finished="$(date -d "$finished" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "$finished")"
        if [[ -z "$reason" ]]; then marker="done $finished"; else marker="stale: $reason"; fi
    else
        marker="missing"
    fi
    printf "$fmt" "$id" "$jid" "$state" "$elapsed" "$present/$expected" "$marker"
done

if [[ "$sacct_ok" == true ]]; then
    echo ""
    awk -v s="$total_cpu" -v n="$counted" 'BEGIN { printf "core-hours (sacct CPUTimeRAW, %d jobs): %.3f\n", n, s / 3600 }'
    if [[ -n "$first_start" ]]; then
        echo "wall time, first start to last end: $(hms $(( last_end - first_start )))"
    fi
elif [[ "$LOCAL" != true && ${#ids[@]} -gt 0 ]]; then
    echo ""
    echo "(sacct gave no answer; states, times and core-hours are not shown)"
fi
