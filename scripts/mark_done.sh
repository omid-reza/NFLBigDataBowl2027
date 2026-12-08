#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
source scripts/stages.sh

write_marker() {
    local id="$1" detail="$2" marker tmp commit
    marker="$(bdb27_marker "$id")"
    mkdir -p "$(dirname "$marker")"
    commit="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo none)"
    if [[ "$commit" != none ]] && ! git -C "$ROOT" diff --quiet HEAD -- . ':!docs/DATA_AUDIT.md' \
            ':!docs/SCREEN_REPORT.md' ':!docs/HYPOTHESIS_REPORT.md' 2>/dev/null; then
        commit+=" (with uncommitted changes)"
    fi
    tmp="$(mktemp "$(dirname "$marker")/.$id.XXXXXX")"
    {
        echo "stage=$id"
        echo "finished=$(date -Is)"
        echo "job=$detail"
        echo "host=$(hostname)"
        echo "commit=$commit"
    } > "$tmp"
    mv -f "$tmp" "$marker"
    echo "mark_done.sh: $id done ($marker)"
}

all_jsons_present() {
    local missing=0 path
    while IFS= read -r path; do
        if [[ ! -f "$path" ]]; then
            echo "mark_done.sh: missing $path" >&2
            missing=$((missing + 1))
        fi
    done < <(bdb27_grid_jsons "$1")
    (( missing == 0 ))
}

usage() {
    cat <<'EOF'
mark_done.sh: write a stage's completion marker, outputs/.done/STAGE (see scripts/stages.sh).

  scripts/mark_done.sh STAGE                  a one-job stage, at the end of its script
  scripts/mark_done.sh --array NAME           an array stage run without Slurm (scripts/run.sh, local mode),
                                              after every task succeeded
  scripts/mark_done.sh --task NAME JOB TASK   one task of an array stage under Slurm (scripts/run.sh, worker
                                              mode): records the task, and the last task of array job JOB to
                                              finish writes the marker

An array stage is marked done only when every task of one array job has succeeded and every task's JSON
file exists. The marker holds the time, the job, the node and the git commit; never data.

Exit status: 0 when the marker is written, or when there is nothing to mark yet (other tasks still to
finish, or NAME is not a pipeline stage); 1 when every task finished but a JSON file is missing.
EOF
}

case "${1:-}" in
    -h|--help|"")
        usage
        [[ -n "${1:-}" ]] && exit 0 || exit 2
        ;;
    --array)
        name="${2:?--array needs an experiment name}"
        if ! bdb27_is_stage "$name"; then
            echo "mark_done.sh: $name is not a pipeline stage; no marker"
            exit 0
        fi
        if ! all_jsons_present "$name"; then
            echo "mark_done.sh: $name ran, but not every task's JSON file exists; no marker" >&2
            exit 1
        fi
        write_marker "$name" "local ($(bdb27_grid_size "$name") tasks, ${SLURM_JOB_ID:+in job $SLURM_JOB_ID, }without Slurm arrays)"
        ;;
    --task)
        name="${2:?--task needs an experiment name}"
        job="${3:?--task needs the array job ID}"
        task="${4:?--task needs the task ID}"
        if ! bdb27_is_stage "$name"; then
            echo "mark_done.sh: $name is not a pipeline stage; no marker"
            exit 0
        fi
        records="$BDB27_DONE_DIR/.tasks/$name"
        mkdir -p "$records"
        echo "$job" > "$records/$task"
        n="$(bdb27_grid_size "$name")"
        done_tasks="$(grep -lx -- "$job" "$records"/* 2>/dev/null | wc -l)"
        if (( done_tasks < n )); then
            echo "mark_done.sh: $name: $done_tasks of $n tasks of array job $job have finished"
            exit 0
        fi
        if ! all_jsons_present "$name"; then
            echo "mark_done.sh: every task of $name (array job $job) finished, but a JSON file is missing; no marker" >&2
            exit 1
        fi
        write_marker "$name" "$job (array, $n tasks)"
        rm -rf -- "$records"
        ;;
    -*)
        echo "mark_done.sh: unknown option '$1'" >&2
        exit 2
        ;;
    *)
        id="$1"
        if ! bdb27_is_stage "$id"; then
            echo "mark_done.sh: unknown stage '$id'; stages: ${BDB27_STAGES[*]}" >&2
            exit 2
        fi
        write_marker "$id" "${SLURM_JOB_ID:-local}"
        ;;
esac
