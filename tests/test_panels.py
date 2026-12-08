from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from bdb27 import panels, selection


def speed_plays(n_games: int = 6, per_game: int = 10) -> pl.DataFrame:
    rows = []
    for nfl_id, c in ((1, 10.0), (2, 8.0)):
        for season in (2023, 2024):
            for g in range(n_games):
                for p in range(per_game):
                    rows.append({"nfl_id": nfl_id, "season": season, "game_id": season * 1_000_000 + 90100 + g,
                                 "play_id": p + 1, "draft_year": 2023, "experience_year": season - 2022,
                                 "position_group": "WR", "speed_ratio": 0.7 + 0.01 * p, "combine_ss05": c,
                                 "age": 22.0 + (season - 2023) + 0.01 * g})
    rows.append({**rows[0], "play_id": 99, "speed_ratio": None})
    return pl.DataFrame(rows)


def test_speed_values_are_the_ratio_times_c():
    rows = panels.speed_rows(speed_plays())
    assert rows.height == 2 * 2 * 60
    values = panels.speed_values(rows, draw_size=50, seed=1, n_draws=20)
    assert values["qualified"].all()
    np.testing.assert_allclose(values["value"].to_numpy(), (values["ratio"] * values["combine_ss05"]).to_numpy())
    assert values.filter(pl.col("nfl_id") == 1)["age"].to_list() == pytest.approx([22.025, 23.025])
    halves = panels.speed_halves(rows, draw_size=50, seed=1, n_draws=20)
    assert halves["first"].is_not_null().all() and halves["second"].is_not_null().all()
    assert (halves.filter(pl.col("nfl_id") == 2)["first"] < 8.0).all()


def test_pressure_rows_mark_time_to_pressure():
    df = pl.DataFrame({"nfl_id": [1, 1, 1], "season": [2024] * 3, "game_id": [1, 1, 2], "play_id": [1, 2, 1],
                       "draft_year": [2024] * 3, "experience_year": [1] * 3, "position_group": ["DL"] * 3,
                       "time_to_pressure": [2.1, None, 3.0]})
    assert panels.pressure_rows(df)["value"].to_list() == [1.0, 0.0, 1.0]


def test_separation_rows_take_references_from_the_named_players_only():
    rows = []
    for nfl_id, sep in ((1, 2.0), (2, 4.0), (3, 10.0)):
        for k in range(4):
            rows.append({"nfl_id": nfl_id, "season": 2024, "game_id": 1, "play_id": 10 * nfl_id + k,
                         "draft_year": 2023 if nfl_id < 3 else 2024, "experience_year": 1, "position_group": "WR",
                         "route_ran": "GO", "separation_at_pass_forward": sep})
    out = panels.separation_rows(pl.DataFrame(rows), [1, 2])
    by = dict(out.group_by("nfl_id").agg(pl.col("value").mean()).iter_rows())
    assert by[1] == pytest.approx(-2.0) and by[2] == pytest.approx(2.0) and by[3] == pytest.approx(7.0)


def test_roles_stable_players_and_later_seasons():
    plays = pl.DataFrame({
        "nfl_id":            [1, 1, 1, 1, 2, 2, 2, 3],
        "season":            [2023, 2023, 2024, 2024, 2023, 2024, 2024, 2025],
        "team_abbr":         ["A", "A", "A", "B", "C", "D", "D", "E"],
        "lined_up_position": ["WR", "WR", "SLOT_WR", "WR", "EDGE", "EDGE", "EDGE", "CB"],
    })
    roles = panels.season_roles(plays)
    one = roles.filter((pl.col("nfl_id") == 1) & (pl.col("season") == 2024))
    assert one["team"].item() == "A" and one["alignment"].item() == "SLOT_WR"
    stable = dict(panels.stable_players(roles).select("nfl_id", "stable").iter_rows())
    assert stable == {1: False, 2: False, 3: True}
    later = dict(((a, b), c) for a, b, c in panels.later_seasons(roles).iter_rows())
    assert later[(1, 2023)] is True and later[(1, 2024)] is False and later[(3, 2025)] is False


def test_stayers_vs_leavers_recovers_a_planted_difference():
    rng = np.random.default_rng(0)
    n = 200
    group = np.array(["WR", "DL"])[np.arange(n) % 2]
    stayer = rng.random(n) < 0.7
    value = np.where(group == "WR", 9.0, 7.5) + 0.3 * stayer + rng.normal(0, 0.2, n)
    df = pl.DataFrame({"nfl_id": np.arange(n), "draft_year": 2023 + np.arange(n) % 2, "position_group": group,
                       "value": value, "has_later": stayer})
    res = selection.stayers_vs_leavers(df, n_boot=300, seed=1, ci=0.95)
    d = res["difference_stayers_minus_leavers"]
    assert d["ci_low"] < 0.3 < d["ci_high"] and d["ci_low"] > 0.1
    assert res["stayers"] + res["leavers"] == n
    null = df.with_columns(value=pl.Series(np.where(group == "WR", 9.0, 7.5) + rng.normal(0, 0.2, n)))
    d0 = selection.stayers_vs_leavers(null, n_boot=300, seed=1, ci=0.95)["difference_stayers_minus_leavers"]
    assert d0["ci_low"] < 0 < d0["ci_high"]
