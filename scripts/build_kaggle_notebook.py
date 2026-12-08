#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO / "notebooks" / "submission.ipynb"
PACKAGE = "bdb27"
KAGGLE_INPUT = "/kaggle/input/nfl-big-data-bowl-2027"
PAAN_URL = "https://www.kaggle.com/code/karel22/before-you-grade-game-speed"
COMPETITION_URL = "https://www.kaggle.com/competitions/nfl-big-data-bowl-2027"
TEMPLATE_URL = "https://github.com/stsirtsis/research-project-template"
CSV_FILES = ("combine_results.csv", "combine_tracking.csv", "game_tracking_2023.csv", "game_tracking_2024.csv",
             "game_tracking_2025.csv", "games.csv", "player_career_successes.csv", "player_play.csv", "players.csv")
VERSION_PACKAGES = ("numpy", "pandas", "pyarrow", "scipy", "matplotlib", "polars", "statsmodels", "click")

STAGES: list[tuple[str, str, list[str], list[str], str]] = [
    ("Step 1. Parquet cache",
     "Convert the nine CSV files to typed Parquet (`bdb27.schema`, `bdb27.cache`). Every table's row count is checked "
     "against its CSV, and game tracking is stored one game per file.",
     [], ["build_cache.py"],
     'run_script("src/build_cache.py", "--workers", str(CORES))'),
    ("Step 2. Combine top speed",
     "One row per player: the Combine reference C, the half-second speed (SS05) in the tracked 40-yard dash averaged "
     "over valid attempts, and a check of the first-movement threshold. Experiments run through the template's "
     "executor (`src/executor.py`), one task per process, as the Slurm array tasks do.",
     ["measurement.json", "combine_traits.json"], ["executor.py", "exp_combine_traits.py"],
     'run_experiment("combine_traits")'),
    ("Step 3. Per-play trait tables",
     "For each season and trait, one row per candidate player-play: game top speed N and the ratio R = N / C (T1), "
     "the two get-off parts (T2) and receiver separation (T3), with the reason each excluded play is excluded.",
     ["game_traits.json"], ["exp_game_traits.py"],
     'run_experiment("game_traits")'),
    ("Step 4. Go or no-go screen",
     "Which traits are measured reliably enough, for enough players, to study change: player counts, odd-even "
     "reliability, year-to-year correlation and the two reads of change per experience year.",
     ["screen.json"], ["exp_screen.py", "screen_report.py"],
     'run_experiment("screen")\nrun_script("src/screen_report.py")'),
    ("Step 5. Hypothesis tests H1 to H5 and the selection checks",
     "The family of seven pre-registered tests (`configs/family.json`, fixed before any test ran on the real data): "
     "the growth model (H1 anchoring, H2 development), growing into the Combine number (H3), payoff (H4) and the "
     "fading signal (H5); then the selection checks, outside the family. Each test stores its statistic and 9,999 "
     "permutations with its own seed, so p-values do not depend on `N_BOOT`.",
     ["family.json", "growth.json", "growing_into.json", "payoff.json", "fading.json", "selection.json"],
     ["exp_growth.py", "exp_growing_into.py", "exp_payoff.py", "exp_fading.py", "exp_selection.py"],
     'for name in ("growth", "growing_into", "payoff", "fading", "selection"):\n    run_experiment(name)'),
    ("Step 6. Family-wise correction, figures and headline results",
     "The single-step max-T correction across the seven tests and a verdict per test (`HYPOTHESIS_REPORT.md`), "
     "figures F2 and F4, and `RESULTS.md`, the table of headline numbers that the writeup quotes.",
     [], ["family_report.py", "figures.py", "results_report.py"],
     'run_script("src/family_report.py")\nrun_script("src/figures.py")\nrun_script("src/results_report.py")'),
]


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def package_imports(path: Path) -> list[str]:
    tree = ast.parse(read(path), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level and path.parent.name == PACKAGE:
                base = node.module or ""
                names = [f"{PACKAGE}.{base}" if base else f"{PACKAGE}.{a.name}" for a in node.names]
            elif node.module == PACKAGE:
                names = [f"{PACKAGE}.{a.name}" for a in node.names]
            elif node.module:
                names = [node.module]
        for name in names:
            parts = name.split(".")
            if parts[0] == PACKAGE and len(parts) > 1 and parts[1] not in found:
                found.append(parts[1])
    return found


def module_path(name: str) -> Path:
    return REPO / "src" / PACKAGE / f"{name}.py"


def closure(script: Path, done: set[str]) -> list[str]:
    order: list[str] = []
    seen = set(done)

    def visit(name: str, stack: tuple[str, ...]) -> None:
        if name in seen:
            return
        if name in stack:
            raise SystemExit(f"import cycle in {PACKAGE}: {' -> '.join(stack + (name,))}")
        path = module_path(name)
        if not path.exists():
            raise SystemExit(f"{script.name} imports {PACKAGE}.{name}, but {path} does not exist")
        for dep in package_imports(path):
            visit(dep, stack + (name,))
        seen.add(name)
        order.append(name)

    for name in package_imports(script):
        visit(name, ())
    return order


def lines(text: str) -> list[str]:
    out = text.splitlines(keepends=True)
    if out and out[-1].endswith("\n"):
        out[-1] = out[-1][:-1]
    return out


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": lines(text.strip("\n"))}


def code(text: str, tags: list[str] | None = None) -> dict:
    meta = {"tags": tags} if tags else {}
    return {"cell_type": "code", "execution_count": None, "metadata": meta, "outputs": [],
            "source": lines(text.strip("\n"))}


def writefile(relpath: str, content: str) -> dict:
    if not content.endswith("\n"):
        content += "\n"
    return code(f"%%writefile {relpath}\n{content}", tags=["inlined-source"])


def expected_versions() -> dict[str, str]:
    pins = {}
    for line in read(REPO / "requirements.txt").splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_.\-]+)==([^\s#]+)", line)
        if m:
            pins[m.group(1).lower()] = m.group(2)
    missing = [p for p in VERSION_PACKAGES if p not in pins]
    if missing:
        raise SystemExit(f"requirements.txt pins no version of {missing}")
    return {"python": python_version(), **{p: pins[p] for p in VERSION_PACKAGES}}


def python_version() -> str:
    text = read(REPO / "scripts" / "setup_env.sh")
    m = re.search(r"python/(\d+\.\d+\.\d+)", text)
    if not m:
        raise SystemExit("cannot find the python module version in scripts/setup_env.sh")
    return m.group(1)


def intro(versions: dict[str, str]) -> str:
    table = "\n".join(f"| {name} | {version} |" for name, version in versions.items())
    return f"""
# Drafted or Developed? Reproducing every number in the writeup

**What this notebook reproduces.** Starting from the nine CSV files of the [NFL Big Data Bowl 2027]({COMPETITION_URL})
data, it rebuilds every result of the writeup *Drafted or Developed? Which movement traits are set by draft day, and
which change with NFL experience?*:

- game top speed as a share of Combine top speed, for every player-play of the 2023 to 2025 regular seasons, with
  get-off and receiver separation beside it;
- the go or no-go screen, which decides which traits are measured reliably enough to study change;
- the seven pre-registered hypothesis tests (H1 anchoring, H2 development, H3 growing into the Combine number, H4
  payoff, H5 fading signal) with family-wise adjusted p-values and a verdict each;
- the drafted-or-developed chart (figure F2: how much of the variation in game top speed comes from the Combine,
  from stable player differences, from experience and from noise) and the Combine's accuracy by experience year
  (figure F4);
- the selection checks (players who stayed in the league against those who left, and players whose team and role
  did not change).

The last section prints `RESULTS.md`, the table of headline numbers the writeup quotes. The code is the project's
tested package (`bdb27`) and experiment scripts, inlined below as `%%writefile` cells in pipeline order, so the
notebook needs nothing but the competition data. Each experiment runs through the same executor and configs as on
the cluster, one task per process.

**Credits.** The half-second speed (SS05, the highest average speed a player holds for half a second) follows the
definition in Team Paan's public notebook [*Before you grade game speed*]({PAAN_URL}) (Apache 2.0), which applies it
to receivers' rookie seasons; this project extends it to all five position groups and all three seasons. The
experiment executor comes from the [research-project-template]({TEMPLATE_URL}). The data are the competition's, under
CC BY-NC 4.0: this notebook prints and saves aggregates only (counts, estimates, intervals), never rows, and keeps
its intermediate tables in a scratch folder outside `/kaggle/working`. The notebook's own code is released under
the Apache 2.0 licence.

**Settings.** One variable in the next cell, `N_BOOT`, sets the player-bootstrap resamples behind every interval.
The fast default, 200, gives the same estimates, p-values and verdicts as the writeup, with intervals that differ
only by bootstrap noise; 2000 reproduces the writeup's intervals exactly and takes longer, because the growth model
is refitted once per resample. The run time and peak memory are printed at the end.

**Package versions it expects** (the versions of the run behind the writeup; the setup cell prints the installed
versions beside them, and with other versions the last digits of some numbers may differ):

| Package | Version |
|---|---|
{table}
"""


SETUP = r'''
N_BOOT = 200

import itertools
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from IPython.display import Image, Markdown, display

N_BOOT = int(os.environ.get("BDB27_N_BOOT", N_BOOT))
N_BOOT_GROWTH = max(N_BOOT // 4, 2)
EXPECTED_VERSIONS = __EXPECTED_VERSIONS__
CSV_FILES = __CSV_FILES__
KAGGLE_INPUT = Path("__KAGGLE_INPUT__")
STAMP = ".bdb27_notebook"
NOTEBOOK_START = time.time()
TIMINGS = {}
TASK_PEAKS_MB = {}


def find_input():
    if KAGGLE_INPUT.is_dir():
        root = KAGGLE_INPUT
    else:
        here = Path.cwd()
        root = next((d / "data" / "original" for d in (here, *here.parents) if (d / "data" / "original").is_dir()), None)
        if root is None:
            raise FileNotFoundError(f"no {KAGGLE_INPUT} and no data/original in {here} or its parents")
    files = {}
    for name in CSV_FILES:
        hits = sorted(p for p in root.rglob(name) if ".download" not in p.parts)
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one {name} under {root}, found {len(hits)}")
        files[name] = hits[0]
    return root, files


INPUT_ROOT, INPUT_FILES = find_input()
ON_KAGGLE = INPUT_ROOT == KAGGLE_INPUT
if os.environ.get("BDB27_WORK"):
    WORK = Path(os.environ["BDB27_WORK"])
elif ON_KAGGLE:
    WORK = Path("/tmp/bdb27")
elif os.environ.get("SLURM_TMPDIR"):
    WORK = Path(os.environ["SLURM_TMPDIR"]) / "bdb27_notebook"
else:
    WORK = INPUT_ROOT.parent / "processed" / "notebook"
RESULTS_DIR = Path("/kaggle/working") if ON_KAGGLE else WORK / "outputs" / "notebook"

if WORK.exists():
    if not (WORK / STAMP).exists() and any(WORK.iterdir()):
        raise RuntimeError(f"{WORK} exists, is not empty and was not made by this notebook; set BDB27_WORK")
    shutil.rmtree(WORK)
for sub in ("src/bdb27", "configs", "data/original", "outputs", "docs", "figures"):
    (WORK / sub).mkdir(parents=True, exist_ok=True)
(WORK / STAMP).write_text("scratch folder of the Drafted or Developed? notebook; deleted at the start of each run\n")
for name, path in INPUT_FILES.items():
    (WORK / "data" / "original" / name).symlink_to(path.resolve())
os.chdir(WORK)

CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
keep = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p and not (Path(p) / "bdb27").is_dir()]
os.environ["PYTHONPATH"] = os.pathsep.join([str(WORK / "src"), *keep])
sys.path[:] = [str(WORK / "src")] + [p for p in sys.path if not (Path(p or ".") / "bdb27").is_dir()]
os.environ.update(DATA_DIR=str(WORK / "data"), OUTPUT_DIR=str(WORK / "outputs"), MPLBACKEND="Agg",
                  POLARS_MAX_THREADS=str(CORES))
os.environ.setdefault("OMP_NUM_THREADS", str(CORES))
for name in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT"):
    os.environ.pop(name, None)

print(f"input: {INPUT_ROOT} ({len(INPUT_FILES)} CSV files, {sum(p.stat().st_size for p in INPUT_FILES.values()) / 1e9:.2f} GB)")
print(f"scratch folder: {WORK}; aggregates for the reader: {RESULTS_DIR}")
print(f"cores: {CORES}; N_BOOT = {N_BOOT} (growth model: {N_BOOT_GROWTH} refits); on Kaggle: {ON_KAGGLE}")
print(f"\n{'package':<12} {'expected':>10} {'installed':>12}")
for name, want in EXPECTED_VERSIONS.items():
    try:
        have = platform.python_version() if name == "python" else metadata.version(name)
    except metadata.PackageNotFoundError:
        have = "missing"
    print(f"{name:<12} {want:>10} {have:>12}{'' if have.split('+')[0] == want else '   <- differs'}")


def _peak_child_mb():
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024


def _show(text, limit=60):
    rows = text.rstrip("\n").splitlines()
    for row in rows[:limit]:
        print("   ", row)
    if len(rows) > limit:
        print(f"    ... {len(rows) - limit} more lines")


def run_script(path, *args):
    t0 = time.time()
    proc = subprocess.run([sys.executable, path, *args], capture_output=True, text=True)
    seconds = time.time() - t0
    TIMINGS[path] = TIMINGS.get(path, 0.0) + seconds
    print(f"{path}: exit {proc.returncode} in {seconds:.0f} s")
    _show(proc.stdout)
    if proc.returncode != 0:
        _show(proc.stderr, 40)
        raise RuntimeError(f"{path} failed")


def set_resamples(cfg):
    changed = {}
    for key, value in (("n_boot", N_BOOT_GROWTH if cfg.get("executor", {}).get("exec_name") == "exp_growth" else N_BOOT),
                       ("n_boot_growth", N_BOOT_GROWTH)):
        if key in cfg and cfg[key] != value:
            changed[key] = (cfg[key], value)
            cfg[key] = value
    return changed


def run_experiment(name):
    path = Path("configs") / f"{name}.json"
    cfg = json.loads(path.read_text())
    changed = set_resamples(cfg)
    if changed:
        path.write_text(json.dumps(cfg, indent=4) + "\n")
        print(f"{name}: N_BOOT sets " + ", ".join(f"{k} {a} -> {b}" for k, (a, b) in changed.items()))
    params = {k: v for k, v in cfg.items() if k not in ("executor", "slurm") and not k.startswith("_")}
    axes = {k: v for k, v in params.items() if isinstance(v, list)}
    combos = list(itertools.product(*axes.values()))
    t_stage = time.time()
    for index, combo in enumerate(combos):
        stem = f"{name}__" + "__".join(f"{k}={v}".replace("/", "_") for k, v in zip(axes, combo))
        t0 = time.time()
        proc = subprocess.run([sys.executable, "src/executor.py", "--config", str(path), "--name", name,
                               "--index", str(index), "--source", f"{cfg['executor']['exec_name']}.py"],
                              capture_output=True, text=True)
        log = Path(cfg["executor"].get("log_dir", "outputs/logs")) / name / stem
        out = log.with_suffix(".out").read_text() if log.with_suffix(".out").exists() else ""
        err = log.with_suffix(".err").read_text() if log.with_suffix(".err").exists() else ""
        print(f"{stem}: exit {proc.returncode} in {time.time() - t0:.0f} s")
        _show(out)
        if proc.returncode != 0:
            _show(proc.stderr + err, 40)
            raise RuntimeError(f"task {index} of {name} failed")
        if err.strip():
            print(f"    (stderr: {len(err.splitlines())} lines of warnings, in {log.with_suffix('.err')})")
        summary = json.loads((Path(cfg["executor"].get("output_dir", "outputs")) / name / f"{stem}.json").read_text())
        TASK_PEAKS_MB[stem] = summary.get("peak_memory_mb")
    TIMINGS[name] = time.time() - t_stage
    print(f"{name}: {len(combos)} task(s) in {TIMINGS[name]:.0f} s")
'''

FINISH = r'''
display(Markdown(Path("outputs/report/RESULTS.md").read_text()))
for png in ("F2_drafted_or_developed.png", "F4_combine_accuracy.png"):
    display(Image(filename=str(Path("figures") / png)))
'''

WRAP_UP = r'''
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
for src in ("outputs/report/RESULTS.md", "outputs/report/results.json", "docs/HYPOTHESIS_REPORT.md",
            "docs/SCREEN_REPORT.md", "figures/F2_drafted_or_developed.png", "figures/F2_drafted_or_developed.pdf",
            "figures/F4_combine_accuracy.png", "figures/F4_combine_accuracy.pdf"):
    if RESULTS_DIR.resolve() != (WORK / Path(src).parent).resolve():
        shutil.copy2(src, RESULTS_DIR / Path(src).name)

elapsed = time.time() - NOTEBOOK_START
kernel_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
largest = max((v for v in TASK_PEAKS_MB.values() if v), default=None)
run = {"seconds": round(elapsed, 1), "n_boot": N_BOOT, "n_boot_growth": N_BOOT_GROWTH, "cores": CORES,
       "on_kaggle": ON_KAGGLE, "peak_memory_mb": {"kernel": round(kernel_mb, 1),
                                                  "largest_child_process": round(_peak_child_mb(), 1),
                                                  "largest_experiment_task": largest},
       "stage_seconds": {k: round(v, 1) for k, v in TIMINGS.items()},
       "versions": {name: (platform.python_version() if name == "python" else metadata.version(name))
                    for name in EXPECTED_VERSIONS}}
(RESULTS_DIR / "notebook_run.json").write_text(json.dumps(run, indent=1) + "\n")
print(f"run time: {elapsed / 60:.1f} min on {CORES} cores with N_BOOT = {N_BOOT}")
print(f"peak memory: notebook kernel {kernel_mb:,.0f} MB; largest child process {_peak_child_mb():,.0f} MB")
for stage, seconds in TIMINGS.items():
    print(f"    {stage:<24} {seconds:7.0f} s")
print(f"aggregates saved in {RESULTS_DIR}: " + ", ".join(sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_file())))
print("NOTEBOOK COMPLETE")
'''


def build() -> dict:
    versions = expected_versions()
    setup = (SETUP.replace("__EXPECTED_VERSIONS__", json.dumps(versions))
             .replace("__CSV_FILES__", repr(CSV_FILES)).replace("__KAGGLE_INPUT__", KAGGLE_INPUT))
    cells = [markdown(intro(versions)), code(setup, tags=["parameters"])]
    done: set[str] = set()
    cells.append(markdown("## The package `bdb27`\n\nEach module is written just before the first step that imports "
                          "it."))
    cells.append(writefile("src/bdb27/__init__.py", read(REPO / "src" / PACKAGE / "__init__.py")))
    for title, text, configs, scripts, run in STAGES:
        cells.append(markdown(f"## {title}\n\n{text}"))
        for config in configs:
            cells.append(writefile(f"configs/{config}", read(REPO / "configs" / config)))
        for script in scripts:
            path = REPO / "src" / script
            for name in closure(path, done):
                cells.append(writefile(f"src/{PACKAGE}/{name}.py", read(module_path(name))))
                done.add(name)
            cells.append(writefile(f"src/{script}", read(path)))
        cells.append(code(run))
    cells.append(markdown("## Results\n\n`RESULTS.md`, the headline numbers the writeup quotes, then figures F2 and "
                          "F4."))
    cells.append(code(FINISH))
    cells.append(markdown("## Run time, memory and saved aggregates"))
    cells.append(code(WRAP_UP))
    unused = sorted(p.stem for p in (REPO / "src" / PACKAGE).glob("*.py") if p.stem != "__init__" and p.stem not in done)
    if unused:
        cells.insert(2, markdown("Modules of `bdb27` that no step of this notebook imports, and so not inlined: "
                                 + ", ".join(f"`{u}`" for u in unused) + "."))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": versions["python"]},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def serialise(nb: dict) -> str:
    for i, cell in enumerate(nb["cells"]):
        cell["id"] = f"cell-{i:03d}"
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble the public Kaggle notebook, notebooks/submission.ipynb, "
                                                 "from the repository's tested code.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="where to write the notebook")
    parser.add_argument("--check", action="store_true",
                        help="build in memory and exit 1 if --output differs (nothing is written)")
    args = parser.parse_args()
    text = serialise(build())
    if args.check:
        current = args.output.read_text(encoding="utf-8") if args.output.exists() else None
        if current != text:
            print(f"build_kaggle_notebook.py: {args.output} is out of date; run scripts/build_kaggle_notebook.py",
                  file=sys.stderr)
            return 1
        print(f"build_kaggle_notebook.py: {args.output} is up to date")
        return 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    nb = json.loads(text)
    inlined = [c for c in nb["cells"] if "inlined-source" in c["metadata"].get("tags", [])]
    n_lines = sum(len(c["source"]) for c in inlined)
    print(f"build_kaggle_notebook.py: wrote {args.output}: {len(nb['cells'])} cells, {len(inlined)} inlined files "
          f"({n_lines:,} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
