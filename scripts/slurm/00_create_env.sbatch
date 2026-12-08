#!/bin/bash
#SBATCH --job-name=bdb27-create-env
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00

set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)"
if [[ ! -f "$ROOT/scripts/setup_env.sh" ]]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
fi
if [[ ! -f "$ROOT/scripts/setup_env.sh" ]]; then
    echo "Cannot find scripts/setup_env.sh under $ROOT; submit from the repository root." >&2
    exit 1
fi
cd "$ROOT"

echo "== host $(hostname), job ${SLURM_JOB_ID:-none (not under Slurm)}, $(date -Is)"

echo "== outbound network"
if curl -sS --max-time 20 -o /dev/null https://pypi.org/simple/pip/; then
    echo "network: yes (pypi.org reachable)"
else
    echo "network: NO (pypi.org unreachable). Only the wheelhouse can be used here;"
    echo "         if the build needs PyPI, run this script on the login node."
fi

echo "== jq"
if command -v jq >/dev/null; then
    echo "jq: $(command -v jq) ($(jq --version))"
else
    echo "jq: NOT FOUND"
fi

echo "== build"
source scripts/setup_env.sh --create

echo "== modules"
module -t list 2>&1

echo "== imports"
python - <<'EOF'
import importlib
import importlib.metadata as md
import importlib.util
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
print(f"python {sys.version.split()[0]} at {sys.executable}")

checks = [
    ("numpy", "numpy"), ("pandas", "pandas"), ("pyarrow", "pyarrow"),
    ("pyarrow.parquet", "pyarrow"), ("polars", "polars"), ("scipy", "scipy"),
    ("sklearn", "scikit-learn"), ("statsmodels", "statsmodels"),
    ("matplotlib", "matplotlib"), ("click", "click"), ("tqdm", "tqdm"),
    ("nbconvert", "nbconvert"), ("ipykernel", "ipykernel"), ("pytest", "pytest"),
    ("pdb", None), ("bdb27", None),
]
failed = []
for mod, dist in checks:
    try:
        m = importlib.import_module(mod)
        ver = md.version(dist) if dist else "-"
        where = os.path.dirname(getattr(m, "__file__", "") or "")
        print(f"ok    {mod:<16} {ver:<24} {where}")
    except Exception as exc:
        failed.append(mod)
        print(f"FAIL  {mod:<16} {type(exc).__name__}: {exc}")

for dist in ("kaggle", "kagglesdk"):
    if importlib.util.find_spec(dist) is not None:
        print(f"ok    {dist:<16} {md.version(dist):<24} (installed; not imported, importing kaggle authenticates)")
    else:
        failed.append(dist)
        print(f"FAIL  {dist:<16} not installed")

import bdb
if not hasattr(bdb, "Bdb"):
    failed.append("stdlib bdb shadowed")
    print(f"FAIL  bdb resolves to {bdb.__file__}")

if failed:
    sys.exit(f"import check failed: {', '.join(failed)}")
print("import check passed")
EOF

echo "== kaggle command"
command -v kaggle || echo "kaggle: NOT FOUND on PATH"

echo "== packages from PyPI (not from the wheelhouse or modules)"
if [[ -s "$ENV_DIR/.from_pypi" ]]; then
    cat "$ENV_DIR/.from_pypi"
else
    echo "none"
fi

scripts/mark_done.sh 00_env

echo "== done $(date -Is)"
