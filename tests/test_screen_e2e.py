from __future__ import annotations

import importlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import screen_fixture as sf

from bdb27 import screen, traits

REPO = Path(__file__).resolve().parents[1]
RESERVED = ("executor", "slurm")
EXECUTOR_OPTIONS = {"exp_name", "output_dir", "output_filename"}
STATISTICS = {"p90": lambda v: float(np.percentile(v, 90)), "median": lambda v: float(np.median(v))}


def load_config() -> dict:
    return json.loads((REPO / "configs" / "screen.json").read_text())


def grid(config: dict) -> list[dict]:
    axes = {k: v for k, v in config.items() if isinstance(v, list) and k not in RESERVED and not k.startswith("_")}
    return [dict(zip(axes, combo)) for combo in itertools.product(*axes.values())]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("screen_e2e")
    data = root / "data"
    who = sf.make_tables(data)
    config = load_config()
    config["executor"]["output_dir"] = str(root / "outputs")
    config["executor"]["log_dir"] = str(root / "logs")
    path = root / "configs" / "screen.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(config))
    env = {**os.environ, "DATA_DIR": str(data), "OUTPUT_DIR": str(root / "outputs")}
    summaries = {}
    for index, params in enumerate(grid(config)):
        result = subprocess.run(
            [sys.executable, "src/executor.py", "--config", str(path), "--name", "screen", "--index", str(index),
             "--source", "exp_screen.py"], cwd=REPO, env=env, capture_output=True, text=True)
        logs = "".join(p.read_text() for p in sorted((root / "logs" / "screen").glob("*.err")))
        assert result.returncode == 0, f"screen task {index} {params} failed:\n{result.stderr}\n{logs}"
        stem = f"screen__trait={params['trait']}__plays_per_draw={params['plays_per_draw']}"
        summaries[params["trait"], params["plays_per_draw"]] = json.loads(
            (root / "outputs" / "screen" / f"{stem}.json").read_text())
    report = subprocess.run(
        [sys.executable, "src/screen_report.py", "--input_dir", str(root / "outputs" / "screen"),
         "--output", str(root / "SCREEN_REPORT.md"), "--output_json", str(root / "screen_report.json")],
        cwd=REPO, env=env, capture_output=True, text=True)
    assert report.returncode == 0, report.stderr
    return SimpleNamespace(root=root, data=data, who=who, config=config, summaries=summaries,
                           markdown=(root / "SCREEN_REPORT.md").read_text(),
                           report=json.loads((root / "screen_report.json").read_text()))


def analysis(run, trait: str, plays_per_draw: int, size: int | None = None) -> dict:
    return run.summaries[trait, plays_per_draw]["analyses"][str(size or plays_per_draw)]


def expected_halves(run, trait: str, column: str, statistic: str) -> tuple[np.ndarray, np.ndarray]:
    table = screen.SCREEN_TRAITS[trait].table
    plays = pl.concat([pl.read_parquet(traits.game_path(run.data, table, s)) for s in sf.SEASONS])
    plays = plays.filter(pl.col(column).is_not_null())
    first, second = [], []
    for _, part in sorted(plays.group_by("nfl_id", "season"), key=lambda kv: kv[0]):
        if part.height < sf.FULL:
            continue
        games = sorted(part["game_id"].unique().to_list())
        odd = part.filter(pl.col("game_id").is_in(games[0::2]))[column].to_numpy()
        even = part.filter(pl.col("game_id").is_in(games[1::2]))[column].to_numpy()
        first.append(STATISTICS[statistic](odd))
        second.append(STATISTICS[statistic](even))
    return np.array(first), np.array(second)


def test_config_follows_the_template_contract():
    config = load_config()
    slurm = config["slurm"]
    assert slurm["partition"] == "" and slurm["account"] == ""
    assert grid(config) == [{"trait": t, "plays_per_draw": n} for t in screen.SCREEN_TRAITS for n in (50, 100)]
    assert not any(isinstance(v, list) for k, v in config.items() if k.startswith("_"))
    keys = {k for k in config if k not in RESERVED and not k.startswith("_")}
    assert {"master_seed", "num_seeds"} <= keys
    module = importlib.import_module(config["executor"]["exec_name"])
    assert {p.name for p in module.main.params} == keys | EXECUTOR_OPTIONS


def test_every_task_ran_and_wrote_only_aggregates(run):
    assert len(run.summaries) == 8
    for (trait, n), s in run.summaries.items():
        expected = {str(n)} | ({"20", "30", "50"} if trait == "separation" else set())
        assert set(s["analyses"]) == expected, (trait, n)
        text = json.dumps(s)
        assert '"nfl_id"' not in text and '"game_id"' not in text
    sep = run.summaries["separation", 100]["reference"]
    assert sep["reference_players"] == 3 * sum(sf.GROUPS[g] for g in sf.RECEIVERS)
    assert sep["routes_without_reference"] == 0 and sep["seasons_pooled"]


def test_counts_match_the_design(run):
    speed = analysis(run, "speed", 100)["counts"]
    assert speed["players"] == 240
    assert speed["two_or_more"] == {**{g: 2 * n for g, n in sf.GROUPS.items()}, "all": 160}
    assert speed["three"]["all"] == 80
    assert speed["two_or_more_by_class"]["all"] == {"2023": 80, "2024": 80, "2025": 0, "all": 160}
    assert speed["players_by_qualifying_seasons"]["all"] == {"0": 10, "1": 70, "2": 80, "3": 80}
    assert analysis(run, "speed", 50)["counts"]["players_by_qualifying_seasons"]["all"]["1"] == 80
    assert analysis(run, "getoff_reaction", 100)["counts"]["two_or_more"] == {"DL": 48, "all": 48}
    assert analysis(run, "getoff_acceleration", 100)["counts"]["two_or_more"]["all"] == 0
    assert analysis(run, "getoff_acceleration", 50)["counts"]["two_or_more"]["all"] == 48
    receivers = {size: analysis(run, "separation", 100, size)["counts"]["two_or_more"]["all"]
                 for size in (100, 50, 30, 20)}
    assert receivers == {100: 12, 50: 12, 30: 24, 20: 44}
    for key in ("counts", "reliability", "year_to_year", "change"):
        assert analysis(run, "separation", 50)[key] == analysis(run, "separation", 100, 50)[key]


@pytest.mark.parametrize("trait", ["speed", "getoff_reaction"])
def test_reliability_matches_the_halves_of_the_design(run, trait):
    spec = screen.SCREEN_TRAITS[trait]
    first, second = expected_halves(run, trait, spec.column, spec.statistic)
    r = float(np.corrcoef(first, second)[0, 1])
    rel = analysis(run, trait, 100)["reliability"]
    assert rel["units"] == first.size
    assert rel["pooled"]["r"] == pytest.approx(r, abs=1e-9)
    assert rel["pooled"]["estimate"] == pytest.approx(2 * r / (1 + r), abs=1e-9)
    assert rel["pooled"]["ci_low"] < rel["pooled"]["estimate"] < rel["pooled"]["ci_high"]


def test_change_reads_recover_the_built_change(run):
    speed = analysis(run, "speed", 100)["change"]
    for read in ("read1", "read2"):
        block = speed[read]["pooled"]
        assert block["estimate"] == pytest.approx(sf.SPEED_DELTA, abs=1e-9), read
        assert block["ci_low"] > 0, read
    assert speed["agreement"] == "agree: shift"
    assert speed["read1"]["pairs"] == 2 * 80 + 80

    fixed = analysis(run, "getoff_reaction", 100)
    r1 = fixed["change"]["read1"]["pooled"]
    assert (r1["estimate"], r1["ci_low"], r1["ci_high"]) == (0.0, 0.0, 0.0)
    r2 = fixed["change"]["read2"]["pooled"]
    assert r2["estimate"] == pytest.approx(0.0, abs=1e-12) and r2["ci_low"] < 0 < r2["ci_high"]
    assert fixed["year_to_year"]["pooled"]["estimate"] == pytest.approx(1.0)
    assert not fixed["year_to_year"]["clearly_below"]

    sep = analysis(run, "separation", 100, 20)
    assert sep["change"]["agreement"] == "agree: no shift"
    assert sep["year_to_year"]["clearly_below"]
    assert sep["reliability"]["pooled"]["estimate"] >= 0.7


def test_report_labels_each_trait(run):
    v = run.report["verdicts"]
    assert run.report["conflicts"] == []
    assert (v["speed"]["verdict"], v["speed"]["draw_size"], v["speed"]["agreement"]) == (
        screen.CHANGES, 100, "agree: shift")
    assert (v["getoff_reaction"]["verdict"], v["getoff_reaction"]["draw_size"]) == (screen.FIXED, 100)
    assert v["getoff_reaction"]["agreement"] == "agree: no shift"
    assert (v["getoff_acceleration"]["verdict"], v["getoff_acceleration"]["draw_size"],
            v["getoff_acceleration"]["failed"]) == (screen.NOT_MEASURABLE, 50, "reliability")
    assert (v["separation"]["verdict"], v["separation"]["draw_size"], v["separation"]["fallback"]) == (
        screen.CHANGES, 20, True)
    assert v["separation"]["evidence"] == {"read1_shift": 0, "read2_shift": 0, "correlation_below_reliability": True}

    md = run.markdown
    verdict_rows = md.split("## Verdicts", 1)[1].split("\n\n", 2)[1].splitlines()
    for trait, expected in [("speed", screen.CHANGES), ("getoff_reaction", screen.FIXED),
                            ("getoff_acceleration", screen.NOT_MEASURABLE), ("separation", screen.CHANGES)]:
        line = next(r for r in verdict_rows if r.startswith(f"| {trait} |"))
        assert line.rstrip().endswith(f"**{expected}** |"), line
        assert f"**{trait}: {expected}.**" in md
    assert "20 routes (fallback)" in md and "The two reads agree: both show an average shift up" in md
    paragraphs = {line.split(":", 1)[0].strip("*"): line for line in md.splitlines() if line.startswith("**")}
    for trait in ("speed", "getoff_reaction", "separation"):
        assert "disagree" not in paragraphs[trait], paragraphs[trait]
    assert "Evidence of change" in paragraphs["speed"] and "No evidence of change" in paragraphs["getoff_reaction"]
    assert "below 0.7" in paragraphs["getoff_acceleration"]
    for heading in ("## Checks 1 and 2", "## Check 3", "## Year-to-year correlation", "## Check 4"):
        assert heading in md
