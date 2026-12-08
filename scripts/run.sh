#!/bin/bash

set -e

show_help() {
    cat << 'EOF'
Usage: run.sh -n NAME [OPTIONS]

Run experiments locally (all combinations) or as a SLURM worker (single task).

Options:
  -n, --name NAME       Experiment name (required)
                        Config file is derived as configs/NAME.json
  -l, --lang LANG       Language: python or julia (default: python)
  -h, --help            Show this help message

Examples:
  run.sh -n experiment              # Run experiment
  run.sh -n my_exp -l julia         # Julia experiment

SLURM worker mode:
  When SLURM_ARRAY_TASK_ID is set (running as SLURM job),
  configuration is read from environment variables passed by sbatch.

Completion markers:
  For a pipeline stage (scripts/stages.sh), a successful run writes
  outputs/.done/NAME (scripts/mark_done.sh): in local mode after every
  combination succeeded, in worker mode from the last task to finish.
EOF
}

if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    while [[ $# -gt 0 ]]; do
        case $1 in
            -n|--name)
                ARG_NAME="$2"
                shift 2
                ;;
            --name=*)
                ARG_NAME="${1#*=}"
                shift
                ;;
            -l|--lang)
                ARG_LANG="$2"
                shift 2
                ;;
            --lang=*)
                ARG_LANG="${1#*=}"
                shift
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            -*)
                echo "Error: Unknown option $1" >&2
                echo "Try 'run.sh --help' for more information." >&2
                exit 2
                ;;
            *)
                echo "Error: Unexpected argument '$1'" >&2
                echo "Try 'run.sh --help' for more information." >&2
                exit 2
                ;;
        esac
    done

    if [ -z "$ARG_NAME" ]; then
        echo "Error: --name is required" >&2
        echo "Try 'run.sh --help' for more information." >&2
        exit 2
    fi
fi

source scripts/setup_env.sh

if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    EXPERIMENT_LANG="${EXPERIMENT_LANG:-python}"
    if [ -z "$NAME" ]; then
        echo "Error: NAME environment variable not set" >&2
        exit 1
    fi
else
    EXPERIMENT_LANG="${ARG_LANG:-python}"
    NAME="$ARG_NAME"
fi
CONFIG_FILE="configs/${NAME}.json"

if [[ ! "$EXPERIMENT_LANG" =~ ^(python|julia)$ ]]; then
    echo "Error: Invalid language '$EXPERIMENT_LANG'. Use 'python' or 'julia'." >&2
    exit 1
fi

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE" >&2
    exit 1
fi

if [ -n "$SLURM_ARRAY_TASK_ID" ] && [ "$EXPERIMENT_LANG" == "julia" ]; then
    JULIA_PATH=$(jq -r '.slurm.julia_path // empty' "$CONFIG_FILE")
    JULIA_PATH="${JULIA_PATH/#\~/$HOME}"
    if [ -n "$JULIA_PATH" ]; then
        export PATH="$JULIA_PATH:$PATH"
    fi
fi

SCRIPT_NAME=$(python3 -c "import json; print(json.load(open('$CONFIG_FILE')).get('executor', {}).get('exec_name', 'experiment'))")
if [ "$EXPERIMENT_LANG" == "python" ]; then
    SRC="${SCRIPT_NAME}.py"
elif [ "$EXPERIMENT_LANG" == "julia" ]; then
    SRC="${SCRIPT_NAME}.jl"
fi

if [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    python src/executor.py --config="$CONFIG_FILE" --name="$NAME" --index="$SLURM_ARRAY_TASK_ID" --lang="$EXPERIMENT_LANG" --source="$SRC"
    scripts/mark_done.sh --task "$NAME" "${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}" "$SLURM_ARRAY_TASK_ID"
else
    PARAM_COMBINATIONS=$(jq -r '
        to_entries
        | map(select(.value | type == "array"))
        | map(.value | length)
        | reduce .[] as $item (1; . * $item)
    ' "$CONFIG_FILE")

    echo "Running $PARAM_COMBINATIONS experiments locally..."
    FAILED=0
    for INDEX in $(seq 0 $((PARAM_COMBINATIONS - 1))); do
        echo "[$((INDEX + 1))/$PARAM_COMBINATIONS]"
        if ! python src/executor.py --config="$CONFIG_FILE" --name="$NAME" --index="$INDEX" --lang="$EXPERIMENT_LANG" --source="$SRC"; then
            FAILED=$((FAILED + 1))
        fi
    done
    if [ "$FAILED" -gt 0 ]; then
        echo "Error: $FAILED of $PARAM_COMBINATIONS experiments failed" >&2
        exit 1
    fi
    scripts/mark_done.sh --array "$NAME"
fi

if declare -F deactivate >/dev/null; then
    deactivate
fi
