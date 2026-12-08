from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from bdb27 import screen, stats, traits


def season_table(rows: list[tuple]) -> pl.DataFrame:
    df = pl.DataFrame(rows, schema={"nfl_id": pl.Int32, "position_group": pl.String, "draft_year": pl.Int16,
                                    "season": pl.Int16, "qualified": pl.Boolean, "value": pl.Float64}, orient="row")
    return df.with_columns(experience_year=(pl.col("season") - pl.col("draft_year") + 1).cast(pl.Int16))


def play_rows(spec: list[tuple], value) -> pl.DataFrame:
    out = []
    for nfl_id, season, draft_year, group, games, per_game in spec:
        for g in range(games):
            for p in range(per_game):
                out.append({"nfl_id": nfl_id, "season": season, "game_id": season * 1_000_000 + 90101 + 100 * g,
                            "play_id": p + 1, "draft_year": draft_year, "experience_year": season - draft_year + 1,
                            "position_group": group, "value": float(value(nfl_id, g, p))})
    return pl.DataFrame(out, schema={"nfl_id": pl.Int32, "season": pl.Int16, "game_id": pl.Int64, "play_id": pl.Int32,
                                     "draft_year": pl.Int16, "experience_year": pl.Int16, "position_group": pl.String,
                                     "value": pl.Float64})


def test_consecutive_pairs_and_counts():
    v = season_table([
        (1, "DL", 2023, 2023, True, 1.0), (1, "DL", 2023, 2024, True, 1.5), (1, "DL", 2023, 2025, True, 2.5),
        (2, "WR", 2023, 2023, True, 1.0), (2, "WR", 2023, 2024, False, None), (2, "WR", 2023, 2025, True, 4.0),
        (3, "WR", 2024, 2024, True, 3.0), (3, "WR", 2024, 2025, True, 2.0),
        (4, "DL", 2025, 2025, True, 1.0),
        (5, "TE", 2024, 2024, False, None), (5, "TE", 2024, 2025, True, 1.0),
    ])
    pairs = screen.consecutive_pairs(v)
    assert pairs.select("nfl_id", "year_from", "year_to", "delta").rows() == [
        (1, 1, 2, pytest.approx(0.5)), (1, 2, 3, pytest.approx(1.0)), (3, 1, 2, pytest.approx(-1.0))]
    counts = screen.qualifying_counts(v, 3)
    assert counts["players"] == 5
    assert counts["two_or_more"] == {"DL": 1, "TE": 0, "WR": 2, "all": 3}
    assert counts["three"] == {"DL": 1, "TE": 0, "WR": 0, "all": 1}
    assert counts["two_or_more_by_class"]["WR"] == {"2023": 1, "2024": 1, "2025": 0, "all": 2}
    assert counts["two_or_more_by_class"]["all"] == {"2023": 2, "2024": 1, "2025": 0, "all": 3}
    assert counts["three_by_class"]["all"] == {"2023": 1, "2024": 0, "2025": 0, "all": 1}
    assert counts["players_by_qualifying_seasons"]["all"] == {"0": 0, "1": 2, "2": 2, "3": 1}


def test_half_values_split_odd_and_even_games_at_half_the_draw_size():
    rows = play_rows([(1, 2024, 2023, "DL", 6, 4), (2, 2024, 2024, "DL", 1, 10)],
                     lambda nfl_id, g, p: 1.0 + (g % 2) if nfl_id == 1 else 5.0)
    halves = screen.half_values(rows, statistic="mean", draw_size=8, seed=1, n_draws=5)
    got = {r["nfl_id"]: r for r in halves.to_dicts()}
    assert (got[1]["first"], got[1]["second"], got[1]["n_first"], got[1]["n_second"]) == (1.0, 2.0, 12, 12)
    assert (got[2]["first"], got[2]["second"], got[2]["n_second"]) == (5.0, None, 0)
    big = screen.half_values(rows, statistic="mean", draw_size=30, seed=1, n_draws=5)
    assert big.filter(pl.col("nfl_id") == 1)["first"].to_list() == [None]
    assert screen.half_draw_size(25) == 13


def test_season_values_equal_the_player_season_tables():
    rng = np.random.default_rng(0)
    spec = [(11, 2023, 2023, "WR", 8, 9), (11, 2024, 2023, "WR", 12, 10), (12, 2024, 2024, "DL", 5, 9),
            (13, 2025, 2023, "OL", 7, 5)]
    rows = play_rows(spec, lambda *_: rng.uniform(0.3, 0.9))
    table = pl.concat([rows.rename({"value": "speed_ratio"}),
                       rows.head(7).rename({"value": "speed_ratio"}).with_columns(
                           play_id=pl.col("play_id") + 50, speed_ratio=pl.lit(None, dtype=pl.Float64))])
    stored = traits.player_season(table, "speed", plays_per_draw=50, seed=7, n_draws=20)
    mine = screen.season_values(screen.eligible_rows(table, "speed_ratio"), statistic="p90", draw_size=50, seed=7,
                                n_draws=20)
    assert mine["nfl_id", "season"].rows() == stored["nfl_id", "season"].rows()
    assert mine["value"].to_list() == stored["speed_ratio_p90"].to_list()
    assert mine["qualified"].to_list() == stored["speed_ratio_p90_qualified"].to_list() == [True, True, False, False]
    assert mine["n_plays"].to_list() == [72, 120, 45, 35]


def test_shared_bootstrap_weights_give_the_player_bootstrap():
    rng = np.random.default_rng(2)
    df = pl.DataFrame({"nfl_id": np.repeat([7, 3, 9, 4, 12, 5], [2, 1, 2, 1, 1, 2]).astype(np.int32),
                       "a": rng.normal(size=9), "b": rng.normal(size=9)})
    boot = screen.PlayerBootstrap(df["nfl_id"], seed=11, n_boot=60)
    w = boot.weights(df["nfl_id"])
    assert w.shape == (61, 9) and (w[0] == 1).all()
    mean = stats.player_bootstrap(df, lambda d: float(d["a"].mean()), seed=11, n_boot=60)
    got = screen.weighted_mean(df["a"].to_numpy(), w)
    assert got[0] == pytest.approx(mean.estimate)
    np.testing.assert_allclose(got[1:], mean.samples)

    def corr(d):
        return float(np.corrcoef(d["a"], d["b"])[0, 1]) if d.height > 2 and d["a"].std() > 0 else math.nan

    r = stats.player_bootstrap(df, corr, seed=11, n_boot=60)
    got = stats.weighted_pearson(df["a"].to_numpy(), df["b"].to_numpy(), w)
    np.testing.assert_allclose(got[1:], r.samples, equal_nan=True)
    with pytest.raises(KeyError):
        boot.weights([99])


def test_read2_pools_adjacent_years_with_precision_weights():
    units = season_table([(1, "DL", 2025, 2025, True, 1.0), (2, "DL", 2025, 2025, True, 2.0),
                          (3, "DL", 2024, 2025, True, 4.0), (4, "WR", 2025, 2025, True, 0.0),
                          (5, "WR", 2025, 2025, True, 0.0), (6, "WR", 2025, 2025, True, 0.0),
                          (7, "WR", 2024, 2025, True, 1.0), (8, "DL", 2024, 2024, True, 10.0)])
    boot = screen.PlayerBootstrap(units["nfl_id"], seed=0, n_boot=200)
    c = screen.read2_contrasts(units, boot)
    assert c.keys == [(2025, "DL", 1), (2025, "WR", 1)]
    expected = (2 / 3 * 2.5 + 3 / 4 * 1.0) / (2 / 3 + 3 / 4)
    assert c.pooled()[0] == pytest.approx(expected)
    summary = screen.read2(c, 0.95, units.height)
    assert summary["pooled"]["estimate"] == pytest.approx(expected)
    assert summary["by_type"]["1-2"]["contrasts"] == 2 and summary["by_season"]["2025"]["contrasts"] == 2
    assert [d["difference"] for d in summary["by_contrast"]] == [None, None]
    assert [d["weight"] for d in summary["by_contrast"]] == [pytest.approx(2 / 3), pytest.approx(3 / 4)]
    assert np.isfinite(c.pooled()[1:]).mean() > 0.75


def test_direction_and_agreement():
    up, down, zero = {"ci_low": 0.1, "ci_high": 0.3}, {"ci_low": -0.3, "ci_high": -0.1}, {"ci_low": -0.1, "ci_high": 0.1}
    assert [screen.direction(b) for b in (up, down, zero, None, {"ci_low": None, "ci_high": 1})] == [1, -1, 0, None,
                                                                                                    None]
    assert screen.direction({"ci_low": 0.0, "ci_high": 0.0}) == 0
    assert screen.agreement(zero, zero) == "agree: no shift"
    assert screen.agreement(up, up) == "agree: shift"
    assert screen.agreement(up, down) == "disagree: opposite directions"
    assert screen.agreement(up, zero) == "disagree: only read 1 shows a shift"
    assert screen.agreement(zero, down) == "disagree: only read 2 shows a shift"
    assert screen.agreement(None, up) == "incomplete"


def analysis(*, players: int = 200, dl: int = 50, reliability: float | None = 0.8,
             read1: tuple[float, float] = (-0.1, 0.1), read2: tuple[float, float] = (-0.1, 0.1),
             below: bool = False) -> dict:
    def interval(ci):
        return {"estimate": sum(ci) / 2, "ci_low": ci[0], "ci_high": ci[1]}

    r1, r2 = interval(read1), interval(read2)
    return {"counts": {"two_or_more": {"all": players, "DL": dl}},
            "reliability": {"pooled": {"estimate": reliability}},
            "year_to_year": {"clearly_below": below},
            "change": {"read1": {"pooled": r1}, "read2": {"pooled": r2}, "agreement": screen.agreement(r1, r2)}}


def test_verdict_applies_the_thresholds_in_order():
    v = screen.verdict("speed", {100: analysis(players=150), 50: analysis()})
    assert (v["verdict"], v["draw_size"], v["fallback"]) == (screen.FIXED, 100, False)
    v = screen.verdict("speed", {100: analysis(players=149), 50: analysis(players=160)})
    assert (v["verdict"], v["draw_size"], v["fallback"]) == (screen.FIXED, 50, True)
    assert [c["players"] for c in v["count_checks"]] == [149, 160]
    v = screen.verdict("speed", {100: analysis(players=120), 50: analysis(players=149)})
    assert (v["verdict"], v["failed"], v["draw_size"]) == (screen.NOT_MEASURABLE, "players", None)
    v = screen.verdict("getoff_reaction", {100: analysis(players=0, dl=39), 50: analysis(players=0, dl=40)})
    assert (v["verdict"], v["draw_size"]) == (screen.FIXED, 50)
    v = screen.verdict("separation", {30: analysis(players=39), 20: analysis(players=40)})
    assert (v["verdict"], v["draw_size"], v["fallback"]) == (screen.FIXED, 20, True)
    with pytest.raises(KeyError):
        screen.verdict("separation", {100: analysis()})


def test_verdict_reliability_and_evidence_of_change():
    levels = (100, 50)

    def run(**kw):
        return screen.verdict("speed", {n: analysis(**kw) for n in levels})

    assert run(reliability=0.7)["verdict"] == screen.FIXED
    v = run(reliability=0.699)
    assert (v["verdict"], v["failed"]) == (screen.NOT_MEASURABLE, "reliability")
    assert run(reliability=None)["verdict"] == screen.NOT_MEASURABLE
    v = run(read1=(0.01, 0.2))
    assert v["verdict"] == screen.CHANGES and v["agreement"] == "disagree: only read 1 shows a shift"
    assert v["evidence"] == {"read1_shift": 1, "read2_shift": 0, "correlation_below_reliability": False}
    v = run(read2=(-0.3, -0.01))
    assert v["verdict"] == screen.CHANGES and v["evidence"]["read2_shift"] == -1
    v = run(below=True)
    assert v["verdict"] == screen.CHANGES and v["agreement"] == "agree: no shift"
    assert run(read1=(0.0, 0.2))["verdict"] == screen.FIXED


def test_screen_traits_use_the_trait_tables_definitions():
    assert list(screen.SCREEN_TRAITS) == ["speed", "getoff_reaction", "getoff_acceleration", "separation"]
    by_column = {m.column: m.statistic for ms in traits.MEASURES.values() for m in ms}
    for spec in screen.SCREEN_TRAITS.values():
        assert spec.table in traits.TRAITS
        if spec.name != "separation":
            assert spec.statistic == by_column[spec.column]
    assert screen.SCREEN_TRAITS["separation"].column == "route_adjusted_separation"
    t = screen.THRESHOLDS
    assert (t.min_players, t.min_dl, t.min_receivers, t.plays_per_draw, t.route_minimums, t.reliability) == (
        150, 40, 40, (100, 50), (30, 20), 0.7)
