#!/bin/bash

set -eo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP=".bdb27_smoke"

usage() {
    cat <<'EOF'
smoke_test.sh: run the whole pipeline on the synthetic fixture, without Slurm, with tiny settings.

  scripts/smoke_test.sh [--work DIR] [--from STAGE] [--to STAGE] [--break STAGE] [--setup-only]

Run it inside a job (tests/test_smoke.py runs it in the test suite, scripts/slurm/04_tests.sbatch), never on
the login node: it runs every stage's own script, in the order of scripts/stages.sh, one after the other,
and stops at the first stage that fails. It takes two to three minutes.

It works in a mirror of the repository, DIR (default: a new directory under $SLURM_TMPDIR, else $TMPDIR):
copies of src/, scripts/, tests/, configs/ and requirements.txt, and data/, outputs/, docs/ and figures/ of
its own, so the stages read only the fixture and write nothing in the repository. In the mirror:
  - the experiment configs use tiny settings: 10 equal-exposure draws, 40 bootstrap resamples (5 for the
    growth model), 99 permutations in configs/family.json, and 1 core, 2G, 15 min per task;
  - 00_env is skipped (the smoke test runs inside the built environment) and so is 04_tests (the smoke test
    is part of the suite);
  - 01_download writes the nine fixture CSV files and their manifest (tests/smoke_fixture.py), then runs
    scripts/download_data.sh, which verifies the manifest instead of downloading;
  - every other stage runs its own script: scripts/slurm/NN_*.sbatch with bash, or scripts/run.sh -n NAME;
  - notebooks/submission.ipynb is rebuilt from the mirror's code and tiny configs, and 10_notebook runs it on
    the fixture with BDB27_N_BOOT=20, then compares it with the mirror's RESULTS.md (the writeup check is
    skipped: the mirror has no docs/WRITEUP_DRAFT.md).
Every stage that ran must write its completion marker and every expected output. The script ends with
scripts/status.sh --local for the mirror.

Options:
  --work DIR      the mirror; created when missing, reused (without a new setup) when it is one already
  --from STAGE    first stage to run (earlier stages must be done in the mirror); --to STAGE: the last
  --break STAGE   make that stage fail on purpose (its script, or its experiment's exec_name, is replaced
                  in the mirror), to check that the stages after it do not run
  --setup-only    set up the mirror (and apply --break), run nothing
Exit status: 0 when every stage passed, 1 when one failed, 2 for a usage error.
EOF
}
die() { echo "smoke_test.sh: $*" >&2; exit "${2:-1}"; }

WORK="" FROM="" TO="" BREAK="" SETUP_ONLY=false
while [[ $# -gt 0 ]]; do
    case "$1" in
        --work) WORK="${2:?--work needs a directory}"; shift 2 ;;
        --from) FROM="${2:?--from needs a stage}"; shift 2 ;;
        --to) TO="${2:?--to needs a stage}"; shift 2 ;;
        --break) BREAK="${2:?--break needs a stage}"; shift 2 ;;
        --setup-only) SETUP_ONLY=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "unknown argument '$1' (see --help)" 2 ;;
    esac
done

if [[ -z "$WORK" ]]; then
    WORK="$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/bdb27_smoke.XXXXXX")"
fi
mkdir -p "$WORK"
WORK="$(cd "$WORK" && pwd -P)"
case "$WORK/" in
    "$(cd "$REPO" && pwd -P)/"*) die "the mirror must be outside the repository (got $WORK)" 2 ;;
esac

if [[ -z "${ENV_DIR:-}" && -f "$REPO/.env" ]]; then
    ENV_DIR="$(set +eu; source "$REPO/.env" >/dev/null 2>&1; echo "${ENV_DIR:-}")"
fi
export ENV_DIR="${ENV_DIR:-/scratch/$USER/bdb27_env}"

if [[ ! -f "$WORK/$STAMP" ]]; then
    if [[ -n "$(ls -A "$WORK")" ]]; then
        die "$WORK is not empty and is not a smoke-test mirror; give an empty or new directory" 2
    fi
    for item in src scripts tests configs requirements.txt; do
        cp -r "$REPO/$item" "$WORK/$item"
    done
    find "$WORK" \( -name __pycache__ -o -name .pytest_cache \) -prune -exec rm -rf {} +
    mkdir -p "$WORK/data/original" "$WORK/outputs" "$WORK/docs" "$WORK/figures"
    for config in "$WORK"/configs/*.json; do
        name="$(basename "$config" .json)"
        if [[ "$name" == family ]]; then
            jq '.n_perm = 99' "$config" > "$config.tmp"
        elif jq -e 'has("executor")' "$config" >/dev/null; then
            jq --arg name "$name" '
                (if has("n_draws") then .n_draws = 10 else . end)
                | (if has("n_boot") then .n_boot = (if $name == "growth" then 5 else 40 end) else . end)
                | (if has("n_boot_growth") then .n_boot_growth = 5 else . end)
                | .slurm.cores = 1 | .slurm.memory = "2G" | .slurm.time = "0-00:15"' "$config" > "$config.tmp"
        else
            continue
        fi
        mv -f "$config.tmp" "$config"
    done
    (cd "$WORK" && python3 scripts/build_kaggle_notebook.py >/dev/null)
    printf 'smoke-test mirror of %s, set up %s\n' "$REPO" "$(date -Is)" > "$WORK/$STAMP"
    echo "smoke_test.sh: set up the mirror in $WORK"
fi

cd "$WORK"
source scripts/stages.sh

from_i=0
to_i=$(( ${#BDB27_STAGES[@]} - 1 ))
if [[ -n "$FROM" ]]; then from_i="$(bdb27_stage_index "$(bdb27_resolve_stage "$FROM" first)")"; fi
if [[ -n "$TO" ]]; then to_i="$(bdb27_stage_index "$(bdb27_resolve_stage "$TO" last)")"; fi
(( from_i <= to_i )) || die "--from comes after --to" 2

if [[ -n "$BREAK" ]]; then
    BREAK="$(bdb27_resolve_stage "$BREAK" first)"
    if [[ "${STAGE_KIND[$BREAK]}" == array ]]; then
        jq '.executor.exec_name = "smoke_broken_stage"' "configs/$BREAK.json" > "configs/$BREAK.json.tmp"
        mv -f "configs/$BREAK.json.tmp" "configs/$BREAK.json"
    else
        script="${STAGE_TARGET[$BREAK]}"
        [[ "$BREAK" == 01_download ]] && script=scripts/download_data.sh
        printf '#!/bin/bash\necho "smoke_test.sh: %s is broken on purpose" >&2\nexit 1\n' "$BREAK" > "$script"
    fi
    echo "smoke_test.sh: broke $BREAK in the mirror on purpose"
fi
if [[ "$SETUP_ONLY" == true ]]; then
    echo "smoke_test.sh: --setup-only: nothing run"
    exit 0
fi

export DATA_DIR="$WORK/data" OUTPUT_DIR="$WORK/outputs" ENV_FILE=/dev/null MPLBACKEND=Agg BDB27_N_BOOT=20
unset KAGGLE_API_TOKEN KAGGLE_USERNAME KAGGLE_KEY SLURM_ARRAY_TASK_ID SLURM_ARRAY_JOB_ID SLURM_ARRAY_TASK_COUNT
PYTHONPATH="$(tr ':' '\n' <<<"${PYTHONPATH:-}" | grep -vxF "$REPO/src" | paste -sd: -)"
export PYTHONPATH

run_stage() {
    local id="$1"
    case "$id" in
        01_download)
            if [[ ! -f data/original/MANIFEST.sha256 ]]; then
                bash -c 'source scripts/setup_env.sh && python tests/smoke_fixture.py data/original' || return
            fi
            bash scripts/download_data.sh
            ;;
        *)
            if [[ "${STAGE_KIND[$id]}" == array ]]; then
                bash scripts/run.sh -n "${STAGE_TARGET[$id]}"
            else
                bash "${STAGE_TARGET[$id]}"
            fi
            ;;
    esac
}

logs="$WORK/outputs/smoke_logs"
mkdir -p "$logs"
ran=()
for (( i = from_i; i <= to_i; i++ )); do
    id="${BDB27_STAGES[$i]}"
    rm -f -- "$(bdb27_marker "$id")" "$logs/$id.log"
    rm -rf -- "$BDB27_DONE_DIR/.tasks/$id"
done

start_all=$SECONDS
for (( i = from_i; i <= to_i; i++ )); do
    id="${BDB27_STAGES[$i]}"
    case "$id" in
        00_env) printf '%-15s skipped (the smoke test runs in the built environment)\n' "$id"; continue ;;
        04_tests) printf '%-15s skipped (the smoke test is part of the test suite)\n' "$id"; continue ;;
    esac
    start=$SECONDS
    status=0
    run_stage "$id" > "$logs/$id.log" 2>&1 || status=$?
    if (( status != 0 )); then
        printf '%-15s FAILED (exit %d) after %d s; log: %s\n' "$id" "$status" $(( SECONDS - start )) "$logs/$id.log"
        tail -n 25 "$logs/$id.log" | sed 's/^/    /'
        rest=("${BDB27_STAGES[@]:$((i + 1)):$((to_i - i))}")
        if (( ${#rest[@]} )); then echo "smoke_test.sh: not run, because $id failed: ${rest[*]}"; fi
        exit 1
    fi
    printf '%-15s passed in %3d s\n' "$id" $(( SECONDS - start ))
    ran+=("$id")
done

failed=0
for id in "${ran[@]}"; do
    reason="$(bdb27_stale_reason "$id")"
    if [[ -n "$reason" ]]; then
        echo "smoke_test.sh: $id is not done after running: $reason" >&2
        failed=1
    fi
done
echo ""
bash scripts/status.sh --local
echo ""
if (( failed )); then
    die "a stage ran without leaving its marker or its outputs (see above)"
fi
echo "smoke_test.sh: ${#ran[@]} stages passed in $(( SECONDS - start_all )) s (mirror: $WORK)"
