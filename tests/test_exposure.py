from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from bdb27 import exposure


def plays(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for i, (player, season, n) in enumerate([(1, 2023, 150), (1, 2024, 300), (2, 2023, 120), (2, 2024, 50),
                                              (3, 2025, 100), (4, 2025, 230)]):
        parts.append(pl.DataFrame({"nfl_id": [player] * n, "season": [season] * n,
                                   "game_id": np.repeat(np.arange(n // 10 + 1), 10)[:n] + 1000 * i,
                                   "play_id": np.arange(n), "value": rng.normal(8.0, 1.0, n)}))
    return pl.concat(parts)


def test_draws_repeat_exactly_for_a_fixed_seed():
    df = plays()
    a = exposure.equal_exposure(df, "value", seed=7, n_plays=100, n_draws=50)
    b = exposure.equal_exposure(df, "value", seed=7, n_plays=100, n_draws=50)
    assert a.equals(b)
    c = exposure.equal_exposure(df, "value", seed=8, n_plays=100, n_draws=50)
    assert not a["stat_mean"].equals(c["stat_mean"])
    assert a.columns == ["nfl_id", "season", "n_available", "qualified", "stat_mean", "stat_sd", "n_plays", "n_draws"]


def test_a_groups_draws_do_not_depend_on_the_other_groups_or_the_row_order():
    df = plays()
    full = exposure.equal_exposure(df, "value", seed=3, n_plays=100, n_draws=40, order_by=["game_id", "play_id"])
    without = exposure.equal_exposure(df.filter(pl.col("nfl_id") != 1), "value", seed=3, n_plays=100, n_draws=40,
                                      order_by=["game_id", "play_id"])
    assert full.filter(pl.col("nfl_id") != 1).equals(without)
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=11)
    again = exposure.equal_exposure(shuffled, "value", seed=3, n_plays=100, n_draws=40, order_by=["game_id", "play_id"])
    assert full.equals(again)


def test_groups_with_too_few_plays_do_not_qualify():
    out = exposure.equal_exposure(plays(), "value", seed=1, n_plays=100, n_draws=10)
    short = out.filter((pl.col("nfl_id") == 2) & (pl.col("season") == 2024)).row(0, named=True)
    assert short["n_available"] == 50 and short["qualified"] is False
    assert short["stat_mean"] is None and short["stat_sd"] is None
    assert out.filter(pl.col("qualified"))["n_available"].min() >= 100


def test_a_group_with_exactly_n_plays_uses_every_play_in_every_draw():
    df = plays()
    out = exposure.equal_exposure(df, "value", seed=1, n_plays=100, n_draws=20, statistic="max")
    row = out.filter(pl.col("nfl_id") == 3).row(0, named=True)
    assert row["stat_sd"] == pytest.approx(0.0, abs=1e-12)
    assert row["stat_mean"] == pytest.approx(df.filter(pl.col("nfl_id") == 3)["value"].max())


def test_draws_are_without_replacement():
    values = np.arange(30, dtype=float)
    rng = exposure.group_generator(5, (1, 2023))
    distinct = exposure.draw_statistic(values, rng, n_plays=30, n_draws=25, statistic=lambda d: len(set(d)))
    assert (distinct == 30).all()
    with pytest.raises(ValueError):
        exposure.draw_statistic(values, rng, n_plays=31, n_draws=2, statistic="mean")


def test_named_and_callable_statistics():
    a = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 4.0, 4.0, 4.0]])
    assert exposure.statistic_function("mean")(a).tolist() == [2.5, 4.0]
    assert exposure.statistic_function("median")(a).tolist() == [2.5, 4.0]
    assert exposure.statistic_function("max")(a).tolist() == [4.0, 4.0]
    assert exposure.statistic_function("min")(a).tolist() == [1.0, 4.0]
    assert exposure.statistic_function("sd")(a)[1] == 0.0
    assert exposure.statistic_function("p90")(a)[0] == pytest.approx(np.percentile([1, 2, 3, 4], 90))
    assert exposure.statistic_function(np.ptp)(a).tolist() == [3.0, 0.0]
    for bad in ("p0", "p101", "best", "pXX"):
        with pytest.raises(ValueError):
            exposure.statistic_function(bad)


def test_missing_and_nonfinite_values_are_not_eligible():
    df = pl.DataFrame({"nfl_id": [1] * 6, "season": [2023] * 6, "value": [1.0, None, float("nan"), 4.0, 5.0, 6.0]})
    out = exposure.equal_exposure(df, "value", seed=0, n_plays=4, n_draws=5, statistic="mean")
    assert out["n_available"][0] == 4
    assert out["stat_mean"][0] == pytest.approx(4.0)


def test_smaller_draws_are_the_start_of_larger_draws_for_the_same_seed():
    values = np.arange(300, dtype=float)
    draws: dict[int, list[np.ndarray]] = {50: [], 100: []}
    for n in draws:
        exposure.draw_statistic(values, exposure.group_generator(9, (1, 2024)), n_plays=n, n_draws=20,
                                statistic=lambda d, n=n: draws[n].append(d.copy()) or 0.0)
    assert len(draws[50]) == len(draws[100]) == 20
    for small, large in zip(draws[50], draws[100]):
        assert np.array_equal(small, large[:50])
