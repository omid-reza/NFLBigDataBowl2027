from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "smoke_test.sh"
LIMIT_S = 420
NOT_RUN = ("00_env", "04_tests")


def stages() -> list[str]:
    out = subprocess.run(["bash", "-c", "source scripts/stages.sh && printf '%s\\n' \"${BDB27_STAGES[@]}\""],
                         cwd=REPO, capture_output=True, text=True, check=True)
    return out.stdout.split()


GENERATED_DOCS = ("DATA_AUDIT.md", "SCREEN_REPORT.md", "HYPOTHESIS_REPORT.md")


def repo_files() -> dict[str, tuple[int, int]]:
    paths = [REPO / "docs" / name for name in GENERATED_DOCS] + list((REPO / "figures").glob("*"))
    paths += list((REPO / "outputs").glob("*/*.json")) + list((REPO / "outputs" / ".done").rglob("*"))
    for sub in ("data/original", "data/processed/traits", "data/processed/hypotheses"):
        paths += list((REPO / sub).glob("*"))
    paths.append(REPO / "data" / "processed" / "parquet" / "_build.json")
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in paths if p.is_file()}


def run_smoke(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_ARRAY")}
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=REPO, env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    work = tmp_path_factory.mktemp("smoke") / "mirror"
    before = repo_files()
    start = time.monotonic()
    result = run_smoke("--work", str(work))
    seconds = time.monotonic() - start
    return {"work": work, "result": result, "seconds": seconds, "before": before}


def test_the_chain_passes_on_the_fixture(smoke):
    r = smoke["result"]
    assert r.returncode == 0, f"smoke test failed:\n{r.stdout[-6000:]}\n{r.stderr[-3000:]}"
    assert "stages passed" in r.stdout


def test_the_chain_takes_under_seven_minutes(smoke):
    assert smoke["result"].returncode == 0
    assert smoke["seconds"] < LIMIT_S, f"the smoke test took {smoke['seconds']:.0f} s"


def test_every_stage_writes_its_marker_and_its_outputs(smoke):
    assert smoke["result"].returncode == 0
    done = smoke["work"] / "outputs" / ".done"
    for stage in stages():
        assert (done / stage).is_file() == (stage not in NOT_RUN), stage
    rows = {line.split()[0]: line.split() for line in smoke["result"].stdout.splitlines()
            if line.split() and line.split()[0] in stages()}
    for stage in stages():
        if stage in NOT_RUN:
            continue
        present, expected = map(int, re.match(r"(\d+)/(\d+)", rows[stage][4]).groups())
        assert present == expected and expected > 0, rows[stage]
        assert rows[stage][5] == "done", rows[stage]


def test_the_stages_write_into_the_mirror_only(smoke):
    assert smoke["result"].returncode == 0
    work = smoke["work"]
    for path in ("docs/DATA_AUDIT.md", "docs/SCREEN_REPORT.md", "docs/HYPOTHESIS_REPORT.md",
                 "figures/F2_drafted_or_developed.png", "figures/F4_combine_accuracy.png",
                 "data/processed/parquet/_build.json", "data/processed/traits/combine.parquet"):
        assert (work / path).is_file(), path
    assert repo_files() == smoke["before"], "the smoke test changed a file in the repository"


def test_a_broken_stage_stops_the_stages_after_it(smoke):
    assert smoke["result"].returncode == 0
    work, order = smoke["work"], stages()
    broken = "game_traits"
    r = run_smoke("--work", str(work), "--from", broken, "--break", broken)
    assert r.returncode == 1, r.stdout[-3000:]
    assert f"{broken:<15} FAILED" in r.stdout
    after = order[order.index(broken) + 1:]
    assert f"not run, because {broken} failed: {' '.join(after)}" in r.stdout
    done = work / "outputs" / ".done"
    logs = work / "outputs" / "smoke_logs"
    assert not (done / broken).exists()
    for stage in after:
        assert not (done / stage).exists(), stage
        assert not (logs / f"{stage}.log").exists(), stage
    for stage in order[:order.index(broken)]:
        assert (done / stage).exists() == (stage not in NOT_RUN), stage
