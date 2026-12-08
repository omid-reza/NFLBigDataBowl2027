from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from bdb27 import payoff


def panel(rng: np.random.Generator, *, beta: float, n_players: int = 60) -> pl.DataFrame:
    rows = []
    season_shift = {2023: 0.0, 2024: 0.4, 2025: -0.2}
    for i in range(n_players):
        seasons = (2023, 2024, 2025) if i % 2 == 0 else (2024, 2025)
        level = rng.normal(0.0, 2.0)
        for s in seasons:
            x = level + season_shift[s] + rng.normal(0.0, 0.5)
            rows.append({"nfl_id": i, "season": s, "trait": x,
                         "result": 3.0 * level + 5.0 * season_shift[s] + beta * (x - level - season_shift[s])
                         + rng.normal(0.0, 0.3)})
    rows.append({"nfl_id": 999, "season": 2025, "trait": 1.0, "result": 1.0})
    return pl.DataFrame(rows)


def p_value(perm: dict) -> float:
    null = np.asarray(perm["null"])
    return float((1 + (null >= perm["observed"]).sum()) / (1 + null.size))


def test_annihilator_removes_both_sets_of_fixed_effects():
    unit = np.array([0, 0, 1, 1, 1, 2, 2])
    season = np.array([1, 2, 1, 2, 3, 2, 3])
    M = payoff.annihilator(unit, season)
    v = np.array([1.0, 2.0, 0.5, 4.0, 2.0, 1.0, 3.0])
    r = M @ v
    for u in np.unique(unit):
        assert r[unit == u].sum() == pytest.approx(0.0, abs=1e-10)
    for s in np.unique(season):
        assert r[season == s].sum() == pytest.approx(0.0, abs=1e-10)
    np.testing.assert_allclose(M @ (np.array([5.0, -1, 2])[unit] + np.array([0.0, 1, 3, 7])[season]), 0.0, atol=1e-10)


def test_planted_payoff_is_recovered_and_detected():
    df = panel(np.random.default_rng(1), beta=0.8)
    res = payoff.payoff(df, n_boot=300, seed=2, ci=0.95, n_perm=199, perm_seed=3)
    assert res["n_players"] == 60
    assert res["slope"]["ci_low"] < 0.8 < res["slope"]["ci_high"]
    assert res["within_correlation"]["ci_low"] > 0.5
    assert p_value(res["permutation"]) == pytest.approx(1 / 200)


def test_planted_null_payoff_stays_null():
    df = panel(np.random.default_rng(4), beta=0.0)
    res = payoff.payoff(df, n_boot=300, seed=2, ci=0.95)
    r = res["within_correlation"]
    assert r["ci_low"] < 0 < r["ci_high"]
    assert abs(res["slope"]["estimate"]) < 0.2


def test_payoff_permutation_is_calibrated_under_planted_nulls():
    p = []
    for seed in range(40):
        w = payoff.within_arrays(panel(np.random.default_rng(1000 + seed), beta=0.0))
        p.append(p_value(payoff.payoff_permutation(w, n_perm=199, seed=seed)))
    p = np.array(p)
    assert np.mean(p <= 0.05) <= 0.15
    assert 0.35 < p.mean() < 0.65
