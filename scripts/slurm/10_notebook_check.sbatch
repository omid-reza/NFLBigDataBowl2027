#!/bin/bash
#SBATCH --job-name=bdb27-notebook
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/scripts/build_kaggle_notebook.py" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/scripts/build_kaggle_notebook.py" ]]; then
    echo "Cannot find scripts/build_kaggle_notebook.py under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

WRITEUP_ONLY=false
case "${1:-}" in
    "") ;;
    --writeup-only) WRITEUP_ONLY=true ;;
    *) echo "10_notebook_check.sbatch: unknown argument '$1' (only --writeup-only)" >&2; exit 2 ;;
esac

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"
set --
source scripts/setup_env.sh
export MPLBACKEND=Agg

writeup_check() {
    if [[ -f docs/WRITEUP_DRAFT.md ]]; then
        echo "== writeup draft"
        python src/writeup_check.py --writeup docs/WRITEUP_DRAFT.md --results "$OUTPUT_DIR/report/RESULTS.md"
    else
        echo "== no docs/WRITEUP_DRAFT.md: the writeup check is skipped"
    fi
}

if [[ "$WRITEUP_ONLY" == true ]]; then
    writeup_check
    echo "== --writeup-only: outputs/.done/10_notebook is not written"
    echo "== done $(date -Is)"
    exit 0
fi

[[ -f "$OUTPUT_DIR/report/RESULTS.md" ]] || { echo "no $OUTPUT_DIR/report/RESULTS.md; run stage 08 first" >&2; exit 1; }

echo "== the committed notebook matches the code"
python scripts/build_kaggle_notebook.py --check

RUN="$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/bdb27_nbcheck.XXXXXX")"
mkdir -p "$RUN/nb/data"
ln -s "$DATA_DIR/original" "$RUN/nb/data/original"
cp notebooks/submission.ipynb "$RUN/nb/submission.ipynb"
export BDB27_WORK="$RUN/work"

echo "== execute the notebook (nbconvert, fresh kernel, in $RUN/nb, N_BOOT ${BDB27_N_BOOT:-default})"
start=$(date +%s)
(
    PYTHONPATH="$(tr ':' '\n' <<<"${PYTHONPATH:-}" | grep -vxF "$ROOT/src" | paste -sd: -)"
    export PYTHONPATH
    unset DATA_DIR OUTPUT_DIR
    cd "$RUN/nb"
    python -m nbconvert --to notebook --execute submission.ipynb --output executed.ipynb \
        --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3
)
wall=$(( $(date +%s) - start ))
echo "== nbconvert finished in ${wall} s"

peak_mb=""
cg="$(sed -n 's/^0:://p' /proc/self/cgroup 2>/dev/null | head -n 1)"
dir="/sys/fs/cgroup$cg"
while [[ -n "$cg" && "$dir" != "/sys/fs/cgroup" ]]; do
    if [[ "$(basename "$dir")" == job_* && -r "$dir/memory.peak" ]]; then
        peak_mb=$(( $(cat "$dir/memory.peak") / 1048576 ))
        break
    fi
    dir="$(dirname "$dir")"
done
if [[ -z "$peak_mb" ]]; then
    v1="$(sed -n 's/^[0-9]*:memory:\(.*\)$/\1/p' /proc/self/cgroup 2>/dev/null | head -n 1)"
    v1dir="/sys/fs/cgroup/memory$v1"
    while [[ -n "$v1" && "$v1dir" != "/sys/fs/cgroup/memory" ]]; do
        if [[ "$(basename "$v1dir")" == job_* && -r "$v1dir/memory.max_usage_in_bytes" ]]; then
            peak_mb=$(( $(cat "$v1dir/memory.max_usage_in_bytes") / 1048576 ))
            break
        fi
        v1dir="$(dirname "$v1dir")"
    done
fi
echo "== job peak memory (cgroup): ${peak_mb:-not readable} MB"

echo "== compare with outputs/report/RESULTS.md, scan the stored outputs, check the inlined code"
mkdir -p "$OUTPUT_DIR/notebook"
python src/notebook_check.py --executed "$RUN/nb/executed.ipynb" --work "$BDB27_WORK" \
    --reference "$OUTPUT_DIR/report/RESULTS.md" --data_dir "$DATA_DIR" \
    --output_json "$OUTPUT_DIR/notebook/notebook_check.json" --wall_seconds "$wall" ${peak_mb:+--job_peak_mb "$peak_mb"}

cp "$RUN/nb/executed.ipynb" "$OUTPUT_DIR/notebook/submission.executed.ipynb"
rm -rf "$OUTPUT_DIR/notebook/run"
cp -r "$BDB27_WORK/outputs/notebook" "$OUTPUT_DIR/notebook/run"

writeup_check

scripts/mark_done.sh 10_notebook
echo "== done $(date -Is)"
