#!/bin/bash

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

usage() {
    cat <<'EOF'
download_data.sh: download the competition files into data/original/ and verify them.

  bash scripts/download_data.sh [--force]

1. Activates the environment (source scripts/setup_env.sh), which also loads the
   Kaggle credentials from .env. Nothing here prints them.
2. Skips the download when data/original/MANIFEST.sha256 is complete: it lists
   exactly the nine expected files and every checksum matches. --force downloads
   anyway.
3. Otherwise downloads the competition archive with the kaggle CLI into a new,
   empty staging directory, checks that it holds exactly the nine expected CSV
   files, extracts them, deletes the archive, checks that exactly these nine CSV
   files are in data/original/, and writes MANIFEST.sha256.

Exit codes: 0 done (or already complete), 1 error, 3 refused with HTTP 403 (accept
the competition rules on Kaggle), 4 authentication failed.

On success (downloaded, or already complete) it writes the completion marker
outputs/.done/01_download for scripts/submit_all.sh, also when run on the login node.

Runs inside scripts/slurm/01_download_data.sbatch. If compute nodes have no network
access, run it on the login node from the repository root instead (downloading the
data is one of the two tasks allowed there, see CLAUDE.md section 4).
EOF
}

FORCE=0
for arg in "$@"; do
    case "$arg" in
        --force) FORCE=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "download_data.sh: unknown argument '$arg'" >&2; exit 2 ;;
    esac
done

source scripts/setup_env.sh

COMPETITION="nfl-big-data-bowl-2027"
DEST="$DATA_DIR/original"
MANIFEST_NAME="MANIFEST.sha256"
MANIFEST="$DEST/$MANIFEST_NAME"
STAGE="$DEST/.download"
MIN_FREE_GB=10
EXPECTED=(
    combine_results.csv
    combine_tracking.csv
    game_tracking_2023.csv
    game_tracking_2024.csv
    game_tracking_2025.csv
    games.csv
    player_career_successes.csv
    player_play.csv
    players.csv
)

log() { echo "download_data.sh: $*"; }
die() { echo "download_data.sh: ERROR: $*" >&2; exit "${2:-1}"; }

expected_sorted() { printf '%s\n' "${EXPECTED[@]}" | LC_ALL=C sort; }

manifest_complete() {
    [[ -s "$MANIFEST" ]] || return 1
    local listed
    listed="$(awk '{ sub(/^\*/, "", $2); print $2 }' "$MANIFEST" | LC_ALL=C sort)"
    [[ "$listed" == "$(expected_sorted)" ]] || return 1
    (cd "$DEST" && sha256sum --check --strict --quiet "$MANIFEST_NAME")
}

report_files() {
    local f
    for f in "${EXPECTED[@]}"; do
        printf '  %-28s %15s bytes\n' "$f" "$(stat -c '%s' "$DEST/$f")"
    done
}

mkdir -p "$DEST"

if (( ! FORCE )); then
    if manifest_complete; then
        log "$MANIFEST lists all ${#EXPECTED[@]} files and every checksum matches; skipping the download"
        report_files
        scripts/mark_done.sh 01_download
        exit 0
    fi
    if [[ -e "$MANIFEST" ]]; then
        log "$MANIFEST is incomplete or does not match the files; downloading again"
    fi
fi

if [[ -z "${KAGGLE_API_TOKEN:-}" && ( -z "${KAGGLE_USERNAME:-}" || -z "${KAGGLE_KEY:-}" ) ]]; then
    die "no Kaggle credentials: set KAGGLE_API_TOKEN (or KAGGLE_USERNAME and KAGGLE_KEY) in .env"
fi
command -v kaggle >/dev/null || die "the kaggle command is not installed in $ENV_DIR"

avail_kb="$(df --output=avail -k "$DEST" | tail -n 1 | tr -d ' ')"
if (( avail_kb < MIN_FREE_GB * 1024 * 1024 )); then
    die "only $((avail_kb / 1024 / 1024)) GB free on the filesystem holding $DEST (need ${MIN_FREE_GB} GB)"
fi

rm -rf -- "$STAGE"
mkdir -p -- "$STAGE"
ARCHIVE="$STAGE/$COMPETITION.zip"
KAGGLE_LOG="$STAGE/kaggle.log"

log "downloading $COMPETITION with $(kaggle --version 2>/dev/null) into $STAGE"
start=$SECONDS
set +e
kaggle -W competitions download "$COMPETITION" --path "$STAGE" --quiet > "$KAGGLE_LOG" 2>&1
status=$?
set -e
sed -E 's#(https?://[^?[:space:]]*)\?[^[:space:]]+#\1?<query removed>#g' "$KAGGLE_LOG"
if (( status != 0 )); then
    if grep -qE '(^|[^0-9])403([^0-9]|$)|Forbidden' "$KAGGLE_LOG"; then
        die "Kaggle refused the download with HTTP 403. Accept the competition rules at
  https://www.kaggle.com/competitions/$COMPETITION/rules
with the account that owns the token, then run this script again." 3
    fi
    if grep -qE '(^|[^0-9])401([^0-9]|$)|Unauthorized|KAGGLE_API_TOKEN=' "$KAGGLE_LOG"; then
        die "Kaggle authentication failed: check the token in .env (KAGGLE_API_TOKEN)" 4
    fi
    die "kaggle exited with status $status (see the messages above)"
fi
[[ -f "$ARCHIVE" ]] || die "the download finished but $ARCHIVE is missing"
log "archive: $(stat -c '%s' "$ARCHIVE") bytes in $((SECONDS - start)) s"

unzip -tq "$ARCHIVE" > /dev/null || die "the archive fails its CRC check: $ARCHIVE"
mapfile -t members < <(unzip -Z1 "$ARCHIVE")
files=()
for m in "${members[@]}"; do
    [[ "$m" == */ ]] && continue
    if [[ "$m" == /* || "/$m/" == */../* ]]; then
        die "archive member with an unsafe path: $m"
    fi
    files+=("$m")
done
basenames="$(for m in "${files[@]}"; do basename "$m"; done | LC_ALL=C sort)"
if [[ "$basenames" != "$(expected_sorted)" ]]; then
    echo "expected:"; expected_sorted | sed 's/^/  /'
    echo "archive holds ${#files[@]} files:"; printf '%s\n' "$basenames" | sed 's/^/  /'
    die "the archive does not hold exactly the ${#EXPECTED[@]} expected files"
fi

EXTRACT="$STAGE/extract"
mkdir -p -- "$EXTRACT"
unzip -q -o -j "$ARCHIVE" "${files[@]}" -d "$EXTRACT"
for f in "${EXPECTED[@]}"; do
    [[ -s "$EXTRACT/$f" ]] || die "$f is missing or empty after extraction"
    mv -f -- "$EXTRACT/$f" "$DEST/$f"
done
rm -f -- "$ARCHIVE"
rm -rf -- "$STAGE"
log "extracted ${#EXPECTED[@]} files and deleted the archive"

present="$(find "$DEST" -maxdepth 1 -type f -name '*.csv' -printf '%f\n' | LC_ALL=C sort)"
if [[ "$present" != "$(expected_sorted)" ]]; then
    echo "CSV files in $DEST:"; printf '%s\n' "$present" | sed 's/^/  /'
    die "$DEST does not hold exactly the ${#EXPECTED[@]} expected CSV files"
fi
(cd "$DEST" && sha256sum "${EXPECTED[@]}" > "$MANIFEST_NAME.tmp" && mv -f "$MANIFEST_NAME.tmp" "$MANIFEST_NAME")
manifest_complete || die "the new manifest does not verify"
log "wrote $MANIFEST (${#EXPECTED[@]} files)"
report_files
scripts/mark_done.sh 01_download
