from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from bdb27 import holdout, stats


def p_value(perm: dict) -> float:
    null = np.asarray(perm["null"])
    return float((1 + (null >= perm["observed"]).sum()) / (1 + null.size))


def h3_class(rng: np.random.Generator, n: int, *, gamma: float, error_sd: float, draft_year: int,
             first_id: int) -> pl.DataFrame:
    groups = np.array(["WR", "DL", "OL", "DB"])[np.arange(n) % 4]
    c = 9.0 + rng.normal(0.0, 0.5, n)
    t = 0.8 * c + rng.normal(0.0, 0.25, n)
    y2 = t + gamma * (c - 9.0) + rng.normal(0.0, 0.05, n)
    x1, z1 = t + rng.normal(0.0, error_sd, n), t + rng.normal(0.0, error_sd, n)
    return pl.DataFrame({"nfl_id": np.arange(first_id, first_id + n), "draft_year": draft_year,
                         "position_group": groups, "combine": c, "x1": x1, "z1": z1, "y1": (x1 + z1) / 2, "y2": y2})


def test_tsls_and_ols_on_exact_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    z = x + 0.0
    y = 1.0 + 2.0 * x
    np.testing.assert_allclose(holdout.tsls(y, np.ones((50, 1)), x, z), [1.0, 2.0])
    t = rng.normal(size=20000)
    y = 3.0 * t
    x, z = t + rng.normal(size=20000), t + rng.normal(size=20000)
    assert holdout.ols(y, np.column_stack([np.ones(20000), x]))[1] == pytest.approx(1.5, abs=0.05)
    assert holdout.tsls(y, np.ones((20000, 1)), x, z)[1] == pytest.approx(3.0, abs=0.08)


def test_h3_planted_effect_is_detected():
    rng = np.random.default_rng(1)
    train = h3_class(rng, 80, gamma=0.5, error_sd=0.05, draft_year=2023, first_id=1)
    test = h3_class(rng, 80, gamma=0.5, error_sd=0.05, draft_year=2024, first_id=1001)
    res, proj = holdout.growing_into(train, test, n_boot=200, seed=3, ci=0.95, alpha=0.1, n_perm=199, perm_seed=4)
    rel = res["held_out"]["relative_mse_change"]
    assert rel["ci_high"] < -0.2
    assert res["coefficients"]["combine_2sls"]["ci_low"] > 0.3
    assert p_value(res["permutation"]) == pytest.approx(1 / 200)
    assert proj.height == 80 and set(proj.columns) >= {"pred_b", "lower_b", "upper_b"}
    assert res["jackknife_plus"]["model_b"]["n"] == 80


def test_jackknife_plus_with_tsls_covers_at_the_nominal_rate_on_average():
    coverage = []
    for seed in range(10):
        rng = np.random.default_rng(100 + seed)
        tr = holdout.holdout_arrays(h3_class(rng, 80, gamma=0.5, error_sd=0.05, draft_year=2023, first_id=1))
        te = holdout.holdout_arrays(h3_class(rng, 80, gamma=0.5, error_sd=0.05, draft_year=2024, first_id=1001))

        res = stats.jackknife_plus(holdout.jackknife_columns(tr, True), tr.y2, holdout.jackknife_columns(te, True),
                                   alpha=0.1, fit=holdout.tsls_fitter(True))
        coverage.append(np.mean((te.y2 >= res.lower) & (te.y2 <= res.upper)))
    assert 0.85 <= np.mean(coverage) <= 0.96


def test_h3_planted_null_fools_least_squares_but_not_2sls():
    rng = np.random.default_rng(2)
    train = h3_class(rng, 150, gamma=0.0, error_sd=0.3, draft_year=2023, first_id=1)
    test = h3_class(rng, 150, gamma=0.0, error_sd=0.3, draft_year=2024, first_id=1001)
    res, _ = holdout.growing_into(train, test, n_boot=200, seed=3, ci=0.95, alpha=0.1)
    assert res["coefficients"]["combine_ols"]["ci_low"] > 0.2
    c = res["coefficients"]["combine_2sls"]
    assert c["ci_low"] < 0 < c["ci_high"]
    assert res["held_out_uncorrected_ols"]["relative_mse_change"]["estimate"] < 0
    assert "permutation" not in res


def test_h3_permutation_is_close_to_calibrated_under_planted_nulls():
    p = []
    for seed in range(40):
        rng = np.random.default_rng(500 + seed)
        tr = holdout.holdout_arrays(h3_class(rng, 80, gamma=0.0, error_sd=0.1, draft_year=2023, first_id=1))
        te = holdout.holdout_arrays(h3_class(rng, 80, gamma=0.0, error_sd=0.1, draft_year=2024, first_id=1001))
        p.append(p_value(holdout.growing_into_permutation(tr, te, n_perm=99, seed=seed)))
    p = np.array(p)
    assert np.mean(p <= 0.05) <= 0.15
    assert 0.35 < p.mean() < 0.65


def test_combine_split_keeps_the_predictor_error_out_of_the_fitted_part():
    rng = np.random.default_rng(9)
    n = 20000
    c = 9.0 + rng.normal(0.0, 0.5, n)
    t = 0.8 * c + rng.normal(0.0, 0.25, n)
    e1, e2 = rng.normal(0.0, 0.3, n), rng.normal(0.0, 0.3, n)
    h = holdout.Holdout(t + e1, t + e2, t + (e1 + e2) / 2, t, c, np.array(["WR", "DL"])[np.arange(n) % 2],
                        np.arange(n))
    fitted, resid = holdout.combine_residual_parts(h)
    np.testing.assert_allclose(fitted + resid, h.combine)
    assert np.cov(fitted, t)[0, 1] == pytest.approx(np.cov(c, t)[0, 1], rel=0.05)
    assert abs(np.corrcoef(fitted, e1)[0, 1]) < 0.03
    assert abs(np.corrcoef(resid, t)[0, 1]) < 0.03
    X = np.column_stack([np.ones(n), h.y1, holdout.group_dummies(h.group)])
    assert np.corrcoef(X @ holdout.ols(h.combine, X), e1)[0, 1] > 0.15


def fading_class(rng: np.random.Generator, n: int, *, signal: tuple[float, float], first_id: int) -> holdout.Fading:
    X = rng.normal(size=(n, 3))
    s = X @ np.array([1.0, -0.5, 0.25])
    Y = np.column_stack([signal[k] * s + rng.normal(0.0, 0.5, n) for k in range(2)])
    return holdout.Fading(X, Y, np.arange(first_id, first_id + n))


def test_ridge_without_penalty_is_least_squares():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 3))
    y = 1.0 + X @ np.array([0.5, -1.0, 2.0])
    np.testing.assert_allclose(holdout.ridge_fit(X, y, 0.0)(X), y, atol=1e-10)
    assert holdout.r_squared(y, y) == 1.0


def test_fading_planted_effect_is_detected_and_a_null_is_not():
    rng = np.random.default_rng(4)
    fade = {"fit2023_test2024": (fading_class(rng, 40, signal=(1.0, 0.3), first_id=1),
                                 fading_class(rng, 40, signal=(1.0, 0.3), first_id=101))}
    fade["fit2024_test2023"] = (fade["fit2023_test2024"][1], fade["fit2023_test2024"][0])
    res = holdout.fading(fade, alpha=1.0, n_boot=200, seed=5, ci=0.95, n_perm=199, perm_seed=6)
    assert res["r2_drop"]["ci_low"] > 0.2
    assert p_value(res["permutation"]) == pytest.approx(1 / 200)
    assert res["n_test_players"] == 80

    flat = {"fit2023_test2024": (fading_class(rng, 40, signal=(1.0, 1.0), first_id=1),
                                 fading_class(rng, 40, signal=(1.0, 1.0), first_id=101))}
    flat["fit2024_test2023"] = (flat["fit2023_test2024"][1], flat["fit2023_test2024"][0])
    res = holdout.fading(flat, alpha=1.0, n_boot=200, seed=5, ci=0.95, n_perm=199, perm_seed=6)
    assert p_value(res["permutation"]) > 0.05
    assert res["r2_drop"]["ci_low"] < 0 < res["r2_drop"]["ci_high"]


def test_leave_one_out_r2_uses_each_players_own_fold():
    rng = np.random.default_rng(7)
    n = 30
    X = rng.normal(size=(n, 2))
    base = pl.DataFrame({"nfl_id": np.arange(n), "a": X[:, 0], "b": X[:, 1], "y1": 2 * X[:, 0] + rng.normal(0, 0.1, n),
                         "y2": rng.normal(0, 1, n)})
    calls = []

    def fold(i):
        calls.append(i)
        return base

    res = holdout.leave_one_out_r2(fold, ["a", "b"], (1, 2), alpha=0.1, n_boot=50, seed=1, ci=0.95)
    assert calls[0] is None and sorted(calls[1:]) == list(range(n))
    assert res["r2_year1"]["estimate"] > 0.9
    assert res["r2_year2"]["estimate"] < 0.1
    assert res["r2_drop_year1_minus_year2"]["ci_low"] > 0.5
