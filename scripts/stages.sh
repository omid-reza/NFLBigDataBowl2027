#!/bin/bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "stages.sh must be sourced, not executed" >&2
    exit 2
fi

BDB27_STAGES=()
declare -gA STAGE_KIND STAGE_TARGET STAGE_GROUP STAGE_NEEDS STAGE_INPUTS STAGE_OUTPUTS STAGE_TITLE

_bdb27_stage() {
    local id="$1" kv key
    shift
    BDB27_STAGES+=("$id")
    STAGE_NEEDS[$id]=""
    for kv in "$@"; do
        key="${kv%%=*}"
        case "$key" in
            kind) STAGE_KIND[$id]="${kv#*=}" ;;
            target) STAGE_TARGET[$id]="${kv#*=}" ;;
            group) STAGE_GROUP[$id]="${kv#*=}" ;;
            needs) STAGE_NEEDS[$id]="${kv#*=}" ;;
            inputs) STAGE_INPUTS[$id]="${kv#*=}" ;;
            outputs) STAGE_OUTPUTS[$id]="${kv#*=}" ;;
            title) STAGE_TITLE[$id]="${kv#*=}" ;;
            *) echo "stages.sh: unknown stage field '$key' for $id" >&2; return 1 ;;
        esac
    done
}

_COMMON="requirements.txt scripts/setup_env.sh"
_EXPERIMENT="$_COMMON src/bdb27 src/executor.py scripts/run.sh"
_CSV="combine_results combine_tracking game_tracking_2023 game_tracking_2024 game_tracking_2025 games"
_CSV+=" player_career_successes player_play players"
_TABLES="players combine_results combine_tracking games player_career_successes player_play"

_bdb27_stage 00_env group=0 kind=job target=scripts/slurm/00_create_env.sbatch \
    title="Python environment" \
    inputs="$_COMMON scripts/slurm/00_create_env.sbatch" \
    outputs="@env/.build_complete"
_bdb27_stage 01_download group=1 kind=job target=scripts/slurm/01_download_data.sbatch \
    title="Download the competition data" \
    inputs="scripts/download_data.sh scripts/slurm/01_download_data.sbatch" \
    outputs="$(for f in $_CSV; do printf 'data/original/%s.csv ' "$f"; done)data/original/MANIFEST.sha256"
_bdb27_stage 02_cache group=2 kind=job target=scripts/slurm/02_build_cache.sbatch needs=01_download \
    title="Parquet cache" \
    inputs="$_COMMON src/build_cache.py src/bdb27 tests/test_build_cache.py scripts/slurm/02_build_cache.sbatch" \
    outputs="$(for t in $_TABLES; do printf 'data/processed/parquet/%s.parquet ' "$t"; done)$(
        for s in 2023 2024 2025; do printf 'data/processed/parquet/game_tracking/season=%s ' "$s"; done
    )data/processed/parquet/_build.json"
_bdb27_stage 03_audit group=3 kind=job target=scripts/slurm/03_audit.sbatch needs=02_cache \
    title="Data audit" \
    inputs="$_COMMON src/audit.py src/bdb27 tests/test_audit.py scripts/slurm/03_audit.sbatch" \
    outputs="outputs/audit/audit.json docs/DATA_AUDIT.md"
_bdb27_stage 04_tests group=4 kind=job target=scripts/slurm/04_tests.sbatch \
    title="Test suite (synthetic data, includes the smoke test)" \
    inputs="$_COMMON src tests scripts configs" \
    outputs="outputs/tests/junit.xml"
_bdb27_stage combine_traits group=5 kind=array target=combine_traits needs=02_cache \
    title="Combine trait table" \
    inputs="$_EXPERIMENT configs/combine_traits.json configs/measurement.json src/exp_combine_traits.py" \
    outputs="@json"
_bdb27_stage game_traits group=6 kind=array target=game_traits needs="02_cache combine_traits" \
    title="Per-play trait tables" \
    inputs="$_EXPERIMENT configs/game_traits.json configs/measurement.json src/exp_game_traits.py" \
    outputs="@json"
_bdb27_stage player_season group=7 kind=array target=player_season needs=game_traits \
    title="Player-season trait tables" \
    inputs="$_EXPERIMENT configs/player_season.json src/exp_player_season.py" \
    outputs="@json"
_bdb27_stage screen group=8 kind=array target=screen needs=game_traits \
    title="Go or no-go screen" \
    inputs="$_EXPERIMENT configs/screen.json src/exp_screen.py" \
    outputs="@json"
_bdb27_stage screen_report group=9 kind=job target=scripts/slurm/06_screen_report.sbatch needs=screen \
    title="Screen report" \
    inputs="$_COMMON src/screen_report.py src/bdb27 scripts/slurm/06_screen_report.sbatch" \
    outputs="docs/SCREEN_REPORT.md outputs/screen_report/screen_report.json"
for _name in growth growing_into payoff fading selection; do
    _bdb27_stage "$_name" group=10 kind=array target="$_name" needs="02_cache combine_traits game_traits" \
        title="Hypothesis tests: $_name" \
        inputs="$_EXPERIMENT configs/$_name.json configs/family.json src/exp_$_name.py" \
        outputs="@json"
done
STAGE_TITLE[growth]="H1, H2: growth model"
STAGE_TITLE[growing_into]="H3: growing into the Combine"
STAGE_TITLE[payoff]="H4: payoff"
STAGE_TITLE[fading]="H5: fading Combine accuracy"
STAGE_TITLE[selection]="Step 9: selection checks"
_bdb27_stage 08_report group=11 kind=job target=scripts/slurm/08_report.sbatch \
    needs="growth growing_into payoff fading selection" \
    title="Figures and results report" \
    inputs="$_COMMON src/family_report.py src/figures.py src/results_report.py src/bdb27 configs/family.json scripts/slurm/08_report.sbatch" \
    outputs="docs/HYPOTHESIS_REPORT.md outputs/family/family_report.json figures/F2_drafted_or_developed.png figures/F4_combine_accuracy.png outputs/report/RESULTS.md"
_bdb27_stage 10_notebook group=12 kind=job target=scripts/slurm/10_notebook_check.sbatch \
    needs="01_download 08_report" \
    title="Kaggle notebook: run end to end, compare with RESULTS.md" \
    inputs="$_COMMON scripts/build_kaggle_notebook.py notebooks/submission.ipynb src configs docs/WRITEUP_DRAFT.md scripts/slurm/10_notebook_check.sbatch" \
    outputs="outputs/notebook/notebook_check.json"
unset _name _COMMON _EXPERIMENT _CSV _TABLES

BDB27_DONE_DIR="outputs/.done"

bdb27_is_stage() {
    [[ -n "${STAGE_KIND[$1]:-}" ]]
}

bdb27_stage_index() {
    local i
    for i in "${!BDB27_STAGES[@]}"; do
        if [[ "${BDB27_STAGES[$i]}" == "$1" ]]; then echo "$i"; return 0; fi
    done
    return 1
}

bdb27_resolve_stage() {
    local arg="$1" which="${2:-first}" id matches=()
    for id in "${BDB27_STAGES[@]}"; do
        if [[ "$id" == "$arg" || "$id" == "${arg}_"* || ( "$id" == [0-9][0-9]_* && "${id#[0-9][0-9]_}" == "$arg" ) ]]; then
            matches+=("$id")
        fi
    done
    if (( ${#matches[@]} == 0 )); then
        echo "unknown stage '$arg'; stages: ${BDB27_STAGES[*]}" >&2
        return 1
    fi
    if [[ "$which" == last ]]; then echo "${matches[-1]}"; else echo "${matches[0]}"; fi
}

bdb27_marker() {
    echo "$BDB27_DONE_DIR/$1"
}

bdb27_grid_size() {
    jq -r 'to_entries | map(select(.value | type == "array")) | map(.value | length)
           | reduce .[] as $n (1; . * $n)' "configs/$1.json"
}

bdb27_grid_jsons() {
    local name="$1"
    jq -r --arg name "$name" '
        def py: if type == "boolean" then (if . then "True" else "False" end)
                elif type == "null" then "None" else tostring end;
        (.executor.output_dir // "outputs") as $out
        | [to_entries[] | select((.value | type == "array") and .key != "executor" and .key != "slurm"
                                 and (.key | startswith("_") | not))] as $axes
        | (reduce $axes[] as $a ([[]]; [.[] as $p | $a.value[] | $p + [($a.key + "=" + (py | gsub("/"; "_")))]])) as $combos
        | $combos[] | "\($out)/\($name)/\($name)__\(join("__")).json"
    ' "configs/$name.json"
}

bdb27_expected_outputs() {
    local id="$1" item env_dir="${ENV_DIR:-/scratch/$USER/bdb27_env}"
    for item in ${STAGE_OUTPUTS[$id]}; do
        case "$item" in
            @env/*) echo "$env_dir/${item#@env/}" ;;
            @json) bdb27_grid_jsons "${STAGE_TARGET[$id]}" ;;
            *) echo "$item" ;;
        esac
    done
}

bdb27_count_outputs() {
    local present=0 expected=0 path
    while IFS= read -r path; do
        expected=$((expected + 1))
        if [[ -e "$path" ]]; then present=$((present + 1)); fi
    done < <(bdb27_expected_outputs "$1")
    echo "$present $expected"
}

bdb27_newer_input() {
    local id="$1" marker paths=() p
    marker="$(bdb27_marker "$id")"
    for p in ${STAGE_INPUTS[$id]}; do
        if [[ -e "$p" ]]; then paths+=("$p"); fi
    done
    if (( ${#paths[@]} == 0 )); then return 0; fi
    find "${paths[@]}" \( -name __pycache__ -o -name '.pytest_cache' \) -prune -o -type f ! -name '*.pyc' \
        -newer "$marker" -print -quit 2>/dev/null
}

bdb27_newer_need() {
    local id="$1" need marker
    marker="$(bdb27_marker "$id")"
    for need in ${STAGE_NEEDS[$id]}; do
        if [[ -e "$(bdb27_marker "$need")" && "$(bdb27_marker "$need")" -nt "$marker" ]]; then
            echo "$need"
            return 0
        fi
    done
}

bdb27_stale_reason() {
    local id="$1" marker newer present expected
    marker="$(bdb27_marker "$id")"
    if [[ ! -f "$marker" ]]; then echo "no marker"; return 0; fi
    read -r present expected <<<"$(bdb27_count_outputs "$id")"
    if (( present < expected )); then echo "outputs $present/$expected"; return 0; fi
    newer="$(bdb27_newer_input "$id")"
    if [[ -n "$newer" ]]; then echo "$newer is newer"; return 0; fi
    newer="$(bdb27_newer_need "$id")"
    if [[ -n "$newer" ]]; then echo "$newer finished after it"; return 0; fi
}

bdb27_resources() {
    local id="$1" target="${STAGE_TARGET[$1]}"
    if [[ "${STAGE_KIND[$id]}" == array ]]; then
        jq -r --argjson n "$(bdb27_grid_size "$target")" \
            '"\(.slurm.cores // 1)c \(.slurm.memory // "5G") \(.slurm.time // "0-02:59") x\($n)"' \
            "configs/$target.json"
    else
        local cores mem time
        cores="$(sed -n 's/^#SBATCH --cpus-per-task=//p' "$target" | head -n 1)"
        mem="$(sed -n 's/^#SBATCH --mem=//p' "$target" | head -n 1)"
        time="$(sed -n 's/^#SBATCH --time=//p' "$target" | head -n 1)"
        echo "${cores:-1}c ${mem:-?} ${time:-?} x1"
    fi
}
