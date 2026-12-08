from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest

from bdb27 import stats


def test_spearman_brown():
    assert stats.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert stats.spearman_brown(0.5, factor=3) == pytest.approx(0.75)
    assert stats.spearman_brown(1.0) == 1.0
    assert stats.spearman_brown(0.0) == 0.0
    assert math.isnan(stats.spearman_brown(math.nan))
    assert math.isnan(stats.spearman_brown(-1.0))


def test_split_half_reliability_on_a_known_correlation():
    res = stats.split_half_reliability([1, 2, 3, 4, np.nan], [1, 3, 2, 4, 7])
    assert res.n == 4
    assert res.r == pytest.approx(0.8)
    assert res.r_sb == pytest.approx(1.6 / 1.8)
    assert math.isnan(stats.split_half_reliability([1, 2], [2, 1]).r)
    assert math.isnan(stats.split_half_reliability([1, 1, 1], [1, 2, 3]).r)


def test_odd_even_halves_alternate_through_each_units_games():
    df = pl.DataFrame({
        "nfl_id":  [1, 1, 1, 1, 1, 1, 1, 2],
        "season":  [2023, 2023, 2023, 2023, 2023, 2024, 2024, 2023],
        "game_id": [2023092401, 2023091001, 2023091701, 2023091001, 2023092401, 2024091501, 2024090801, 2023091701],
    })
    out = stats.odd_even_halves(df)
    halves = dict(zip(zip(out["nfl_id"], out["season"], out["game_id"]), out["half"]))
    assert halves == {
        (1, 2023, 2023091001): 0, (1, 2023, 2023091701): 1, (1, 2023, 2023092401): 0,
        (1, 2024, 2024090801): 0, (1, 2024, 2024091501): 1,
        (2, 2023, 2023091701): 0,
    }


def player_values(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    sizes = rng.integers(1, 5, size=12)
    return pl.DataFrame({"nfl_id": np.repeat(np.arange(100, 112), sizes),
                         "value": rng.normal(0.0, 1.0, int(sizes.sum()))})


def test_player_bootstrap_resamples_whole_players():
    df = player_values()
    res = stats.player_bootstrap(df, lambda d: float(d["value"].mean()), seed=4, n_boot=200)
    again = stats.player_bootstrap(df, lambda d: float(d["value"].mean()), seed=4, n_boot=200)
    np.testing.assert_array_equal(res.samples, again.samples)
    rng = np.random.default_rng(4)
    ids = sorted(set(df["nfl_id"].to_list()))
    by_player = {p: df.filter(pl.col("nfl_id") == p)["value"].to_numpy() for p in ids}
    for b in range(200):
        draw = rng.integers(0, len(ids), size=len(ids))
        assert res.samples[b] == pytest.approx(np.concatenate([by_player[ids[d]] for d in draw]).mean())
    assert res.estimate == pytest.approx(df["value"].mean())
    assert res.ci_low <= res.estimate <= res.ci_high
    assert res.se == pytest.approx(np.std(res.samples, ddof=1))


def test_player_bootstrap_counts_a_player_drawn_twice_as_two_players():
    df = player_values()
    res = stats.player_bootstrap(df, lambda d: float(d["nfl_id"].n_unique()), seed=1, n_boot=50)
    assert set(res.samples.tolist()) == {12.0}
    kept = stats.player_bootstrap(df, lambda d: float(d["nfl_id_original"].is_in(list(range(100, 112))).all()),
                                  seed=1, n_boot=20)
    assert set(kept.samples.tolist()) == {1.0}
    constant = df.with_columns(value=pl.lit(5.0))
    flat = stats.player_bootstrap(constant, lambda d: float(d["value"].mean()), seed=2, n_boot=50)
    assert (flat.ci_low, flat.ci_high, flat.se) == (pytest.approx(5.0), pytest.approx(5.0), pytest.approx(0.0))


def test_bootstrap_counts_are_the_draws_of_player_bootstrap():
    draws = stats.bootstrap_draws(5, seed=9, n_boot=40)
    rng = np.random.default_rng(9)
    for b in range(40):
        np.testing.assert_array_equal(draws[b], rng.integers(0, 5, size=5))
    counts = stats.bootstrap_counts(5, seed=9, n_boot=40)
    assert counts.shape == (40, 5) and (counts.sum(axis=1) == 5).all()
    for b in range(40):
        np.testing.assert_array_equal(counts[b], np.bincount(draws[b], minlength=5))
    assert stats.bootstrap_counts(0, seed=1, n_boot=3).shape == (3, 0)


def test_weighted_pearson_equals_corrcoef_on_repeated_rows():
    rng = np.random.default_rng(3)
    x, y = rng.normal(size=6), rng.normal(size=6)
    w = np.array([[1, 1, 1, 1, 1, 1], [2, 0, 1, 3, 0, 1], [0, 0, 4, 0, 1, 1]], dtype=float)
    got = stats.weighted_pearson(x, y, w)
    for row, value in zip(w.astype(int), got):
        assert value == pytest.approx(np.corrcoef(np.repeat(x, row), np.repeat(y, row))[0, 1])
    assert got[0] == pytest.approx(stats.split_half_reliability(x, y).r)
    assert np.isnan(stats.weighted_pearson(x, y, [[1, 1, 0, 0, 0, 0]])).all()
    assert np.isnan(stats.weighted_pearson(np.full(6, 0.1), y, np.ones((1, 6)))).all()
    lo, hi = stats.percentile_interval([np.nan, *range(101)], 0.9)
    assert (lo, hi) == (pytest.approx(5.0), pytest.approx(95.0))


def test_maxt_pvalues_on_a_hand_made_null():
    observed = [3.0, 0.5]
    null = [[1.0, 0.2], [0.1, 4.0], [2.0, 0.3]]
    p_raw, p_adj = stats.maxt_pvalues(observed, null, standardize=False)
    np.testing.assert_allclose(p_raw, [0.25, 0.5])
    np.testing.assert_allclose(p_adj, [0.5, 1.0])
    p_raw, _ = stats.maxt_pvalues(observed, null, standardize=False, alternative="less")
    np.testing.assert_allclose(p_raw, [1.0, 0.75])
    with pytest.raises(ValueError):
        stats.maxt_pvalues(observed, [[1.0, 2.0, 3.0]])


def test_permutation_test_finds_a_real_effect_and_never_adjusts_downwards():
    rng = np.random.default_rng(0)
    x = np.arange(30, dtype=float)
    data = {"x": x, "y1": x + rng.normal(0, 1, 30), "y2": (x - x.mean()) ** 2}

    def statistic(d):
        return [np.corrcoef(d["x"], d["y1"])[0, 1], np.corrcoef(d["x"], d["y2"])[0, 1]]

    def permute(d, g):
        return {**d, "x": g.permutation(d["x"])}

    res = stats.permutation_test(data, statistic, permute, seed=5, n_perm=999)
    assert res.p_raw[0] == pytest.approx(1 / 1000)
    assert res.p_adjusted[0] == pytest.approx(1 / 1000)
    assert res.p_raw[1] > 0.05
    assert (res.p_adjusted >= res.p_raw).all()
    assert res.null.shape == (999, 2)
    again = stats.permutation_test(data, statistic, permute, seed=5, n_perm=999)
    np.testing.assert_array_equal(res.null, again.null)


def mean_model(X, y):
    m = float(np.mean(y))
    return lambda X_new: np.full(len(np.atleast_1d(X_new)), m)


def test_jackknife_plus_on_a_hand_computed_case():
    X, y = np.zeros(4), np.array([0.0, 1.0, 2.0, 3.0])
    res = stats.jackknife_plus(X, y, [0.0], alpha=0.4, fit=mean_model)
    assert (res.lower[0], res.upper[0], res.prediction[0]) == (pytest.approx(0.0), pytest.approx(3.0), 1.5)
    res = stats.jackknife_plus(X, y, [0.0], alpha=0.2, fit=mean_model)
    assert (res.lower[0], res.upper[0]) == (pytest.approx(-1.0), pytest.approx(4.0))
    res = stats.jackknife_plus(X, y, [0.0], alpha=0.05, fit=mean_model)
    assert (res.lower[0], res.upper[0]) == (-np.inf, np.inf)


def test_jackknife_plus_with_an_exact_linear_model_has_zero_width():
    X = np.arange(10, dtype=float)
    res = stats.jackknife_plus(X, 2 * X + 1, [20.0, -3.0], alpha=0.1)
    np.testing.assert_allclose(res.prediction, [41.0, -5.0])
    np.testing.assert_allclose(res.lower, [41.0, -5.0], atol=1e-8)
    np.testing.assert_allclose(res.upper, [41.0, -5.0], atol=1e-8)
    two = np.column_stack([X, X ** 2])
    predict = stats.linear_fit(two, 1 + 2 * X - 3 * X ** 2)
    np.testing.assert_allclose(predict([[2.0, 4.0]]), [1 + 4 - 12])
