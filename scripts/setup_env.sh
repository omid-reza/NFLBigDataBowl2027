#!/bin/bash

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "setup_env.sh must be sourced, not executed: source scripts/setup_env.sh [--create]" >&2
    exit 2
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${ENV_DIR:-/scratch/$USER/bdb27_env}"
REQUIREMENTS_FILE="${REQUIREMENTS_FILE:-$PROJECT_ROOT/requirements.txt}"
ENV_FILE="${ENV_FILE:-$PROJECT_ROOT/.env}"

BDB27_MODULES=(StdEnv/2023 gcc/12.3 arrow/18.1.0 python/3.11.5 scipy-stack/2026a)

_bdb27_usage() {
    cat <<'EOF'
Usage: source scripts/setup_env.sh [--create]

  (no flag)  load modules, set variables and activate $ENV_DIR
  --create   delete and rebuild $ENV_DIR from requirements.txt, then activate
  -h|--help  show this help
EOF
}

set_runtime_config() {
    if [[ -f "$ENV_FILE" ]]; then
        local perms
        perms="$(stat -c '%a' "$ENV_FILE" 2>/dev/null)"
        if [[ "$perms" != "600" ]]; then
            echo "setup_env.sh: warning: $ENV_FILE has mode ${perms:-unknown}; run chmod 600 on it" >&2
        fi
        local had_allexport=0
        if [[ $- == *a* ]]; then had_allexport=1; fi
        set -a
        source "$ENV_FILE"
        if (( ! had_allexport )); then set +a; fi
    fi
    return 0
}

load_modules() {
    if ! type module >/dev/null 2>&1 && [[ -f /cvmfs/soft.computecanada.ca/config/profile/bash.sh ]]; then
        source /cvmfs/soft.computecanada.ca/config/profile/bash.sh
    fi
    if ! type module >/dev/null 2>&1; then
        echo "setup_env.sh: the 'module' command is not available" >&2
        return 1
    fi
    module -q purge
    if ! module -q load "${BDB27_MODULES[@]}"; then
        echo "setup_env.sh: module load failed: ${BDB27_MODULES[*]}" >&2
        return 1
    fi
}

set_env_vars() {
    export PROJECT_ROOT ENV_DIR
    case ":${PYTHONPATH:-}:" in
        *":$PROJECT_ROOT/src:"*) ;;
        *) export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
    export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
    export DATA_DIR="${DATA_DIR:-$PROJECT_ROOT/data}"
    export OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_ROOT/outputs}"
}

_bdb27_check_env_dir() {
    local dir="${ENV_DIR%/}" protected
    if [[ "$dir" != /* ]]; then
        echo "setup_env.sh: ENV_DIR must be an absolute path (got '$ENV_DIR')" >&2
        return 1
    fi
    for protected in "" "$HOME" "/home/$USER" "/scratch/$USER" "/project" "/scratch" "$PROJECT_ROOT"; do
        if [[ "$dir" == "${protected%/}" ]]; then
            echo "setup_env.sh: refusing to use '$ENV_DIR' as ENV_DIR" >&2
            return 1
        fi
    done
    if [[ -d "$dir" && -n "$(ls -A "$dir" 2>/dev/null)" && ! -f "$dir/pyvenv.cfg" ]]; then
        echo "setup_env.sh: $dir exists, is not empty and is not a virtualenv; refusing to delete it" >&2
        return 1
    fi
}

_bdb27_install_requirements() {
    : > "$ENV_DIR/.from_pypi" || return 1
    if pip install --no-index -r "$REQUIREMENTS_FILE"; then
        return 0
    fi

    echo "setup_env.sh: the wheelhouse cannot satisfy every requirement; trying them one at a time" >&2
    local line req missing=()
    while IFS= read -r line || [[ -n "$line" ]]; do
        req="${line%%#*}"
        req="${req#"${req%%[![:space:]]*}"}"
        req="${req%"${req##*[![:space:]]}"}"
        if [[ -z "$req" ]]; then continue; fi
        if ! pip install --no-index "$req"; then
            missing+=("$req")
        fi
    done < "$REQUIREMENTS_FILE"

    if (( ${#missing[@]} == 0 )); then
        return 0
    fi
    echo "setup_env.sh: not in the wheelhouse, downloading from PyPI: ${missing[*]}" >&2
    local pypi_dir="$ENV_DIR/pypi-wheels" whl
    rm -rf -- "$pypi_dir" && mkdir -p -- "$pypi_dir" || return 1
    if pip download --no-deps --only-binary=:all: --dest "$pypi_dir" "${missing[@]}" \
        && pip install --no-index "$pypi_dir"/*.whl; then
        for whl in "$pypi_dir"/*.whl; do
            whl="$(basename "$whl")"
            echo "${whl%%-*}==$(cut -d- -f2 <<< "$whl")"
        done > "$ENV_DIR/.from_pypi" || return 1
        return 0
    fi
    echo "setup_env.sh: a dependency of ${missing[*]} is not in the wheelhouse either;" \
         "resolving against PyPI" >&2
    local report="$ENV_DIR/pypi-install-report.json"
    pip install --report "$report" "${missing[@]}" || return 1
    python - "$report" > "$ENV_DIR/.from_pypi" <<'EOF' || return 1
import json, sys
for item in json.load(open(sys.argv[1])).get("install", []):
    if not item.get("download_info", {}).get("url", "").startswith("file:"):
        print(f'{item["metadata"]["name"]}=={item["metadata"]["version"]}')
EOF
}

create_env() {
    _bdb27_check_env_dir || return 1
    if [[ ! -f "$REQUIREMENTS_FILE" ]]; then
        echo "setup_env.sh: requirements file not found: $REQUIREMENTS_FILE" >&2
        return 1
    fi
    if declare -F deactivate >/dev/null; then deactivate; fi

    if [[ -e "$ENV_DIR" ]]; then
        echo "setup_env.sh: removing the previous environment at $ENV_DIR"
        rm -rf -- "$ENV_DIR" || return 1
    fi
    mkdir -p -- "$(dirname "$ENV_DIR")" || return 1

    echo "setup_env.sh: creating $ENV_DIR"
    virtualenv --no-download --python=python3.11 "$ENV_DIR" || return 1
    source "$ENV_DIR/bin/activate" || return 1
    pip install --no-index --upgrade pip || return 1
    _bdb27_install_requirements || return 1

    if ! pip check; then
        echo "setup_env.sh: warning: pip check reported problems (see above)" >&2
    fi
    pip freeze > "$ENV_DIR/pip-freeze.txt" || return 1
    {
        echo "built: $(date -Is) on $(hostname)"
        echo "modules: ${BDB27_MODULES[*]}"
        echo "python: $(python --version 2>&1)"
        echo "pip: $(pip --version | cut -d' ' -f2)"
        echo "requirements: $REQUIREMENTS_FILE"
    } > "$ENV_DIR/.build_complete" || return 1
    echo "setup_env.sh: build complete"
}

activate_env() {
    if [[ ! -f "$ENV_DIR/.build_complete" ]]; then
        echo "setup_env.sh: no completed build at $ENV_DIR ($ENV_DIR/.build_complete is missing)." >&2
        echo "  Build it in a job:   scripts/sb.sh scripts/slurm/00_create_env.sbatch" >&2
        echo "  or in an allocation: source scripts/setup_env.sh --create" >&2
        return 1
    fi
    source "$ENV_DIR/bin/activate"
}

_bdb27_setup_main() {
    local create=0 arg
    for arg in "$@"; do
        case "$arg" in
            --create) create=1 ;;
            -h|--help) _bdb27_usage; return 0 ;;
            *) echo "setup_env.sh: unknown argument '$arg'" >&2; _bdb27_usage >&2; return 2 ;;
        esac
    done
    set_runtime_config || return 1
    load_modules || return 1
    set_env_vars || return 1
    if (( create )); then
        create_env || return 1
    fi
    activate_env
}

_bdb27_setup_main "$@"
