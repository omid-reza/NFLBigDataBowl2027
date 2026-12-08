from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import hypothesis_fixture as hf
import polars as pl
import pytest

from bdb27 import family

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("growth", "growing_into", "payoff", "fading", "selection")
SOURCES = {"growth": "exp_growth.py", "growing_into": "exp_growing_into.py", "payoff": "exp_payoff.py",
           "fading": "exp_fading.py", "selection": "exp_selection.py"}
N_PERM = 199


def grid(config: dict) -> list[dict]:
    axes = {k: v for k, v in config.items() if isinstance(v, list) and not k.startswith("_")
            and k not in ("executor", "slurm")}
    return [dict(zip(axes, combo)) for combo in itertools.product(*axes.values())]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("hypotheses_e2e")
    data = root / "data"
    who = hf.make_fixture(data)
    work = root / "work"
    (work / "configs").mkdir(parents=True)
    (work / "src").symlink_to(REPO / "src")
    fam = json.loads((REPO / "configs" / "family.json").read_text())
    fam["n_perm"] = N_PERM
    (work / "configs" / "family.json").write_text(json.dumps(fam, indent=1))
    env = {**os.environ, "DATA_DIR": str(data), "OUTPUT_DIR": str(root / "outputs")}
    outputs = {}
    for name in EXPERIMENTS:
        config = json.loads((REPO / "configs" / f"{name}.json").read_text())
        config["executor"]["output_dir"] = str(root / "outputs")
        config["executor"]["log_dir"] = str(root / "logs")
        for key, small in (("n_boot", 60), ("n_boot_growth", 20)):
            if key in config:
                config[key] = 20 if name == "growth" else small
        (work / "configs" / f"{name}.json").write_text(json.dumps(config, indent=1))
        for index, params in enumerate(grid(config)):
            result = subprocess.run(
                [sys.executable, "src/executor.py", "--config", f"configs/{name}.json", "--name", name,
                 "--index", str(index), "--source", SOURCES[name]], cwd=work, env=env, capture_output=True, text=True)
            logs = "".join(p.read_text() for p in sorted((root / "logs" / name).glob("*.err")))
            assert result.returncode == 0, f"{name} task {index} {params} failed:\n{result.stderr}\n{logs[-4000:]}"
        outputs[name] = {p.name: json.loads(p.read_text()) for p in sorted((root / "outputs" / name).glob("*.json"))}
        assert len(outputs[name]) == len(grid(config))
    report = subprocess.run(
        [sys.executable, "src/family_report.py", "--family_config", str(work / "configs" / "family.json"),
         "--outputs_dir", str(root / "outputs"), "--output_json", str(root / "family_report.json"),
         "--output_md", str(root / "HYPOTHESIS_REPORT.md")], cwd=work, env=env, capture_output=True, text=True)
    assert report.returncode == 0, report.stderr
    return SimpleNamespace(root=root, data=data, who=who, outputs=outputs, fam=fam,
                           report=json.loads((root / "family_report.json").read_text()),
                           markdown=(root / "HYPOTHESIS_REPORT.md").read_text())


def verdicts(run) -> dict[str, dict]:
    return {t["test"]: t for t in run.report["tests"]}


def test_every_output_carries_sample_estimate_interval_and_exact_config(run):
    for name, outs in run.outputs.items():
        for fname, out in outs.items():
            assert out["config"]["content"]["executor"]["exec_name"] == f"exp_{name}", fname
            assert out["family_config"]["sha256"] == family.sha256(run.root / "work" / "configs" / "family.json")
            assert out["headline"], fname
            for h in out["headline"].values():
                assert h["sample"] and h["estimate"] is not None and h["ci_low"] is not None, (fname, h)
                assert h["ci_low"] <= h["ci_high"], (fname, h)


def test_the_family_report_covers_every_test_once(run):
    v = verdicts(run)
    assert set(v) == set(run.fam["tests"])
    for t in v.values():
        assert t["verdict"] in family.VERDICTS
        assert t["p_adjusted"] >= t["p_raw"]
    assert "## Verdicts" in run.markdown and "| H1 Anchoring" in run.markdown


def test_planted_effects_are_supported(run):
    v = verdicts(run)
    for tid in ("H1_speed", "H3_speed_fit2023_test2024", "H3_speed_fit2024_test2023", "H4_speed_vs_separation",
                "H5_separation"):
        assert v[tid]["verdict"] == family.SUPPORTED, (tid, v[tid]["reasons"])
        assert v[tid]["p_adjusted"] <= 0.05


def test_planted_nulls_are_not_supported(run):
    v = verdicts(run)
    for tid in ("H2_speed", "H5_pressure_rate"):
        assert v[tid]["verdict"] != family.SUPPORTED, (tid, v[tid]["reasons"])
        assert v[tid]["p_adjusted"] > 0.05, tid
    e = v["H2_speed"]["estimate"]
    assert e["ci_low"] < 0 < e["ci_high"]


def test_growth_shares_and_anchoring_follow_the_design(run):
    g = next(iter(run.outputs["growth"].values()))["growth"]
    for k, b in g["combine_slope_by_experience_year"].items():
        assert b["estimate"] == pytest.approx(hf.RHO, abs=0.12), k
    assert g["shares"]["combine"]["estimate"] > 0.3
    assert sum(g["shares"][k]["estimate"] for k in ("combine", "player", "experience", "age", "noise")) == \
        pytest.approx(1.0)


def test_growing_into_projections_stay_under_data(run):
    for out in run.outputs["growing_into"].values():
        table = Path(out["projections_table"]["path"])
        assert table.is_relative_to(run.data / "processed") and table.exists()
        assert pl.read_parquet(table).height == out["growing_into"]["n_test"]
        assert out["growing_into"]["first_stage"]["r_odd_even"] > 0.9


def test_selection_finds_the_planted_leaver_gap_and_drops_team_changers(run):
    sel = {o["parameters"]["analysis"]: o for o in run.outputs["selection"].values()}
    d = sel["stayers_vs_leavers"]["headline"]["speed"]
    assert d["ci_low"] > 0 and 0.1 < d["estimate"] < 0.45
    changers = run.who.filter(pl.col("changes_team") & ~pl.col("leaver")).height
    assert sel["growth"]["stable_players"]["team_changed"] == changers
    assert sel["growth"]["repeats"]["speed"]["input"]["players"] == (
        run.who.height - run.who.filter(pl.col("changes_team") & ~pl.col("leaver")).height)
    assert {h for h in sel["growing_into"]["headline"]} == {"H3_speed_fit2023_test2024", "H3_speed_fit2024_test2023"}
