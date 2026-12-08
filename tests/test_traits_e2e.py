from __future__ import annotations

import datetime as dt
import importlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import make_fixture as fx
import numpy as np
import polars as pl
import pytest

from bdb27 import exposure, traits

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("combine_traits", "game_traits", "player_season")
RESERVED = ("executor", "slurm")
EXECUTOR_OPTIONS = {"exp_name", "output_dir", "output_filename"}
STATISTICS = {"p90": lambda v: float(np.percentile(v, 90)), "median": lambda v: float(np.median(v)),
              "mean": lambda v: float(np.mean(v))}
Key = tuple[int, int, int]


def load_config(name: str) -> dict:
    return json.loads((REPO / "configs" / f"{name}.json").read_text())


def grid(config: dict) -> list[dict]:
    axes = {k: v for k, v in config.items() if isinstance(v, list) and k not in RESERVED and not k.startswith("_")}
    return [dict(zip(axes, combo)) for combo in itertools.product(*axes.values())]


def run_experiment(name: str, root: Path, env: dict) -> dict[str, dict]:
    config = load_config(name)
    config["executor"]["output_dir"] = str(root / "outputs")
    config["executor"]["log_dir"] = str(root / "logs")
    path = root / "configs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config))
    summaries = {}
    for index, params in enumerate(grid(config)):
        result = subprocess.run(
            [sys.executable, "src/executor.py", "--config", str(path), "--name", name, "--index", str(index),
             "--source", f"{config['executor']['exec_name']}.py"],
            cwd=REPO, env=env, capture_output=True, text=True)
        logs = "".join(p.read_text() for p in sorted((root / "logs" / name).glob("*.err")))
        assert result.returncode == 0, f"{name} task {index} {params} failed:\n{result.stderr}\n{logs}"
        stem = f"{name}__{'__'.join(f'{k}={v}' for k, v in params.items())}"
        summaries[stem] = json.loads((root / "outputs" / name / f"{stem}.json").read_text())
    return summaries


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("traits_e2e")
    data_dir = root / "data"
    design = fx.make_fixture(data_dir)
    env = {**os.environ, "DATA_DIR": str(data_dir), "OUTPUT_DIR": str(root / "outputs")}
    summaries = {name: run_experiment(name, root, env) for name in EXPERIMENTS}
    theta = json.loads((REPO / "configs" / "measurement.json").read_text())["movement_threshold_yds"]
    return SimpleNamespace(root=root, data=data_dir, design=design, summaries=summaries, theta=theta)


def game_table(run, trait: str, season: int) -> pl.DataFrame:
    return pl.read_parquet(traits.game_path(run.data, trait, season))


def regular(run, season: int) -> list[dict]:
    return [r for r in run.design.to_dicts()
            if r["season"] == season and r["season_type"] == "REG" and not r["nullified"]]


def key(r: dict) -> Key:
    return r["game_id"], r["play_id"], r["nfl_id"]


def expected_rows(run, trait: str, season: int) -> dict[Key, dict]:
    c = fx.combine_reference()
    out: dict[Key, dict] = {}
    for r in regular(run, season):
        group = fx.PLAYERS[r["nfl_id"]][0]
        track = r["track"]
        if trait == "speed":
            reason = ("no_tracking" if track is None else "speed_out_of_range" if track == "glitch"
                      else "no_combine_reference" if r["nfl_id"] not in c else None)
            n = fx.expected_ss05(track, r["v"])
            out[key(r)] = {"exclusion_reason": reason, "game_ss05": n, "combine_ss05": c.get(r["nfl_id"]),
                           "speed_ratio": n / c[r["nfl_id"]] if reason is None else None}
        elif trait == "getoff":
            if group != "DL" or not r["dropback"] or not r["blitzing"]:
                continue
            reason = {None: "no_tracking", "glitch": "speed_out_of_range", "moving": "moving_at_snap",
                      "stop": "short_of_distance", "start": None}[track]
            out[key(r)] = {"exclusion_reason": reason, "player_get_off": r["player_get_off"],
                           "reaction_s": r["reaction_s"] if reason in (None, "short_of_distance") else None,
                           "accel_part_s": r["accel_part_s"] if reason is None else None}
        else:
            if group not in fx.RECEIVERS or (r["route_ran"] is None and r["separation"] is None):
                continue
            reason = "no_route" if r["route_ran"] is None else "no_separation" if r["separation"] is None else None
            out[key(r)] = {"exclusion_reason": reason, "route_ran": r["route_ran"],
                           "separation_at_pass_forward": r["separation"] if reason is None else None}
    return out


def assert_close(actual, expected, what: str) -> None:
    if expected is None:
        assert actual is None, f"{what}: expected null, got {actual}"
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, abs=1e-9), what
    else:
        assert actual == expected, what


def test_configs_follow_the_template_contract():
    resources = {"combine_traits": (2, "16G", "0-01:00", 1), "game_traits": (4, "48G", "0-02:00", 9),
                 "player_season": (2, "16G", "0-01:00", 6)}
    for name, (cores, memory, time, tasks) in resources.items():
        config = load_config(name)
        slurm = config["slurm"]
        assert (slurm["cores"], slurm["memory"], slurm["time"]) == (cores, memory, time), name
        assert slurm["partition"] == "" and slurm["account"] == "", name
        assert len(grid(config)) == tasks, name
        assert not any(isinstance(v, list) for k, v in config.items() if k.startswith("_")), name
        keys = {k for k in config if k not in RESERVED and not k.startswith("_")}
        assert {"master_seed", "num_seeds"} <= keys, name
        module = importlib.import_module(config["executor"]["exec_name"])
        assert {p.name for p in module.main.params} == keys | EXECUTOR_OPTIONS, name
    assert not (REPO / "src" / "experiment.py").exists() and not (REPO / "configs" / "experiment.json").exists()


def test_every_task_writes_its_summary_and_its_table(run):
    assert list(run.summaries["combine_traits"]) == ["combine_traits__"]
    assert sorted(run.summaries["game_traits"]) == sorted(
        f"game_traits__season={s}__trait={t}" for s in fx.SEASONS for t in traits.TRAITS)
    assert sorted(run.summaries["player_season"]) == sorted(
        f"player_season__trait={t}__plays_per_draw={n}" for t in traits.TRAITS for n in (50, 100))
    assert traits.combine_path(run.data).exists()
    for trait in traits.TRAITS:
        for season in fx.SEASONS:
            assert traits.game_path(run.data, trait, season).exists()
        for n in (50, 100):
            assert traits.player_season_path(run.data, trait, n).exists()


def test_combine_table_has_c_attempts_range_and_the_threshold_check(run):
    t = pl.read_parquet(traits.combine_path(run.data))
    assert t.columns == list(traits.COMBINE_COLUMNS)
    assert t["nfl_id"].to_list() == sorted(fx.PLAYERS)
    rows = {r["nfl_id"]: r for r in t.to_dicts()}
    c = fx.combine_reference()
    for nfl_id, row in rows.items():
        assert row["position_group"] == fx.PLAYERS[nfl_id][0] and row["draft_year"] == fx.PLAYERS[nfl_id][1]
        assert_close(row["combine_ss05"], c.get(nfl_id), f"C of {nfl_id}")
        valid = [v for kind, v in fx.FORTY.get(nfl_id, ()) if kind in fx.VALID_FORTY]
        assert row["n_valid_attempts"] == len(valid)
        assert_close(row["ss05_range"], float(max(valid) - min(valid)) if valid else None, f"range of {nfl_id}")
        assert row["rest_frames"] == 20 and row["rest_share_below_threshold"] == 1.0
    assert rows[201]["forty_attempts"] == 2
    assert (rows[205]["forty_attempts"], rows[205]["forty_rejected"]) == (2, 1)
    assert {p: rows[p]["exclusion_reason"] for p in (202, 208, 209)} == {
        202: "no_tracked_forty", 208: "no_full_window", 209: "rejected_by_signal_checks"}
    assert all(rows[p]["exclusion_reason"] is None for p in c)
    assert rows[201]["combine_accel_part_s"] == pytest.approx((2 / 9.0 + 2 / 8.0) / 2)
    assert rows[206]["combine_accel_part_s"] == pytest.approx((2 / 7.5 + 2 / 8.0) / 2)
    assert rows[204]["combine_accel_part_s"] is None and rows[204]["n_start_at_rest"] == 0
    assert rows[208]["combine_accel_part_s"] is None and rows[208]["n_start_at_rest"] == 1

    s = run.summaries["combine_traits"]["combine_traits__"]
    assert s["players"]["total"] == 9 and s["players"]["with_reference"] == len(c)
    assert s["exclusions"]["by_reason"]["no_tracked_forty"]["rows"] == 1
    check = s["threshold_check"]
    assert check["configured_yds"] == run.theta
    assert 0 < check["recomputed_yds"] < 0.25
    assert check["rest_frames"] == 20 * 9 and check["share_of_rest_frames_below_threshold"] == 1.0
    assert check["forty_attempts_start_at_rest"] == sum(rows[p]["n_start_at_rest"] for p in rows)


@pytest.mark.parametrize("trait", traits.TRAITS)
def test_game_tables_match_the_design(run, trait):
    births = {p: fx.birth_date(p) for p in fx.PLAYERS}
    for season in fx.SEASONS:
        table = game_table(run, trait, season)
        assert table.columns == [*traits.CONTEXT, *traits.VALUES[trait], traits.REASON]
        expected = expected_rows(run, trait, season)
        got = {(r["game_id"], r["play_id"], r["nfl_id"]): r for r in table.to_dicts()}
        assert set(got) == set(expected), f"{trait} {season}: candidate rows differ"
        assert table.height == len(expected) and table["season"].unique().to_list() == [season]
        for k, row in got.items():
            for column, value in expected[k].items():
                assert_close(row[column], value, f"{trait} {season} {k} {column}")
            group, draft_year, alignment, _ = fx.PLAYERS[row["nfl_id"]]
            assert (row["position_group"], row["alignment"], row["draft_year"]) == (group, alignment, draft_year)
            assert row["experience_year"] == season - draft_year + 1
            game_date = dt.datetime.strptime(str(row["game_id"] // 100), "%Y%m%d").date()
            assert row["age"] == pytest.approx((game_date - births[row["nfl_id"]]).days / 365.25)
        if trait == "speed":
            above = sum(1 for e in expected.values() if e["speed_ratio"] is not None and e["speed_ratio"] > 1)
            assert (table["speed_ratio"] > 1).sum() == above == (1 if season == 2023 else 0)


def test_game_summaries_count_their_tables(run):
    for trait in traits.TRAITS:
        for season in fx.SEASONS:
            s = run.summaries["game_traits"][f"game_traits__season={season}__trait={trait}"]
            table = game_table(run, trait, season)
            counts = dict(table.group_by(traits.REASON).len().iter_rows())
            assert s["rows"] == table.height and s["eligible_rows"] == counts.get(None, 0)
            assert s["players"] == table["nfl_id"].n_unique()
            for reason, entry in s["exclusions"]["by_reason"].items():
                assert entry["rows"] == counts.get(reason, 0), (trait, season, reason)
                assert entry["note"] == traits.REASON_NOTES[reason]
            over = {r for r, n in counts.items() if r is not None and n / table.height > s["max_reason_share"]}
            assert set(s["reasons_over_max_share"]) == over, (trait, season)
            for m in traits.MEASURES[trait]:
                assert s["measures"][m.column]["eligible_rows"] == table[m.column].is_not_null().sum()
    s = run.summaries["game_traits"]["game_traits__season=2025__trait=separation"]
    assert list(s["reasons_over_max_share"]) == ["no_separation"]
    assert s["reasons_over_max_share"]["no_separation"]["share"] == pytest.approx(60 / 160)
    assert s["largest_exclusion"]["reason"] == "no_separation"
    assert run.summaries["game_traits"]["game_traits__season=2023__trait=speed"]["tracking"][
        "games_without_tracking"] == 0


@pytest.mark.parametrize("trait", traits.TRAITS)
def test_player_season_tables(run, trait):
    config = load_config("player_season")
    plays = pl.concat([game_table(run, trait, s) for s in fx.SEASONS])
    for n in config["plays_per_draw"]:
        table = pl.read_parquet(traits.player_season_path(run.data, trait, n))
        assert table.select("nfl_id", "season").rows() == sorted(plays.select("nfl_id", "season").unique().rows())
        assert (table["plays_per_draw"] == n).all() and (table["n_draws"] == config["n_draws"]).all()
        rows = {(r["nfl_id"], r["season"]): r for r in table.to_dicts()}
        summary = run.summaries["player_season"][f"player_season__trait={trait}__plays_per_draw={n}"]
        for m in traits.MEASURES[trait]:
            eligible = plays.filter(pl.col(m.column).is_not_null())
            exact = 0
            for (nfl_id, season), part in eligible.group_by("nfl_id", "season"):
                row = rows[(nfl_id, season)]
                assert row[f"{m.name}_n_plays"] == part.height
                assert row[f"{m.name}_n_games"] == part["game_id"].n_unique()
                assert row[f"{m.name}_qualified"] == (part.height >= n)
                if part.height == n:
                    exact += 1
                    assert row[m.name] == pytest.approx(STATISTICS[m.statistic](part[m.column].to_numpy()))
                    assert row[f"{m.name}_sd"] == pytest.approx(0.0, abs=1e-12)
            assert exact >= 1, f"the fixture should give {trait} a player-season with exactly {n} eligible plays"
            again = exposure.equal_exposure(eligible, m.column, seed=config["master_seed"], n_plays=n,
                                            n_draws=config["n_draws"], statistic=m.statistic,
                                            order_by=("game_id", "play_id"))
            for r in again.to_dicts():
                assert rows[(r["nfl_id"], r["season"])][m.name] == r["stat_mean"]
                assert rows[(r["nfl_id"], r["season"])][f"{m.name}_sd"] == r["stat_sd"]
            unqualified = table.filter(~pl.col(f"{m.name}_qualified"))
            assert unqualified[m.name].is_null().all() and (unqualified[f"{m.name}_n_plays"] < n).all()
            per_player = table.group_by("nfl_id").agg(pl.col("position_group").first(),
                                                      pl.col(f"{m.name}_qualified").sum().alias("k"))
            got = summary["measures"][m.name]["players_by_qualifying_seasons"]
            for (group,), part in per_player.group_by("position_group"):
                want = {str(k): int((part["k"] == k).sum()) for k in range(len(fx.SEASONS) + 1)}
                assert got[group] == want, (trait, n, m.name, group)
            assert summary["measures"][m.name]["players_with_two_or_more"]["all"] == int((per_player["k"] >= 2).sum())
            assert summary["measures"][m.name]["players_with_three"]["all"] == int((per_player["k"] == 3).sum())
        check = summary["seed_check"]
        assert len(check["extra_seeds"]) == config["num_seeds"]

