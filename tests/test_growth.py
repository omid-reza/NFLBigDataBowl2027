from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from bdb27 import growth

GROUPS = {"WR": 9.0, "DB": 9.2, "DL": 8.2, "OL": 7.2}


def make_values(*, beta_c: float, beta_e: float, seed: int, n_per_group: int = 40, tau0: float = 0.3,
                tau1: float = 0.08, sigma: float = 0.1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows, nfl_id = [], 1
    for group, mean in GROUPS.items():
        for i in range(n_per_group):
            draft_year = 2023 + i % 3
            c = 10.0 + 0.25 * (mean - 8.0) + rng.normal(0.0, 0.3)
            u0, u1 = rng.normal(0.0, tau0), rng.normal(0.0, tau1)
            age0 = 22.0 + rng.normal(0.0, 1.0)
            for season in range(draft_year, 2026):
                e = season - draft_year
                rows.append({"nfl_id": nfl_id, "season": season, "experience_year": e + 1, "position_group": group,
                             "combine": c, "age": age0 + e,
                             "value": mean + beta_c * (c - 10.0 - 0.25 * (mean - 8.0)) + beta_e * e + u0 + u1 * e
                             + rng.normal(0.0, sigma)})
            nfl_id += 1
    return pl.DataFrame(rows)


def p_value(perm: dict) -> float:
    null = np.asarray(perm["null"])
    return float((1 + (null >= perm["observed"]).sum()) / (1 + null.size))


def test_planted_combine_effect_is_recovered_and_detected():
    values = make_values(beta_c=0.8, beta_e=0.0, seed=1)
    res = growth.analyse(values, n_boot=30, seed=7)
    b = res["fixed_effects"]["combine"]
    assert b["ci_low"] < 0.8 < b["ci_high"]
    assert b["estimate"] == pytest.approx(0.8, abs=0.15)
    assert res["variances"]["combine"]["estimate"] == pytest.approx(0.64 * 0.09, rel=0.35)
    assert res["shares"]["combine"]["ci_low"] > 0.1
    assert all(v["ci_low"] > 0 for v in res["combine_slope_by_experience_year"].values())
    assert sum(res["shares"][k]["estimate"] for k in growth.COMPONENTS) == pytest.approx(1.0)
    perm = growth.combine_permutation(values, n_perm=199, seed=3)
    assert p_value(perm) == pytest.approx(1 / 200)
    assert perm["observed"] > 5


def test_planted_null_combine_effect_stays_null():
    values = make_values(beta_c=0.0, beta_e=0.0, seed=2)
    perm = growth.combine_permutation(values, n_perm=199, seed=3)
    assert p_value(perm) > 0.05
    assert abs(np.mean(perm["null"])) < 0.3
    assert 0.7 < np.std(perm["null"]) < 1.4
    res = growth.analyse(values, n_boot=30, seed=7)
    assert res["shares"]["combine"]["estimate"] < 0.05


def test_planted_development_is_detected_and_a_null_is_not():
    up = make_values(beta_c=0.5, beta_e=0.15, seed=4)
    perm = growth.experience_permutation(up, n_perm=199, seed=5)
    assert p_value(perm) == pytest.approx(1 / 200)
    res = growth.analyse(up, n_boot=30, seed=7)
    assert res["fixed_effects"]["experience"]["estimate"] == pytest.approx(0.15, abs=0.06)
    assert res["shares"]["experience"]["estimate"] > 0.0
    flat = make_values(beta_c=0.5, beta_e=0.0, seed=6)
    assert p_value(growth.experience_permutation(flat, n_perm=199, seed=5)) > 0.05


def test_variance_components_recover_the_planted_ones():
    values = make_values(beta_c=0.5, beta_e=0.0, seed=8, n_per_group=80, tau0=0.3, tau1=0.0, sigma=0.1)
    res = growth.analyse(values, n_boot=10, seed=7)
    assert res["random_effects"]["tau00"]["estimate"] == pytest.approx(0.09, rel=0.3)
    assert res["random_effects"]["sigma2"]["estimate"] == pytest.approx(0.01, rel=0.3)
    assert res["n_players"] == 320
    assert res["players_by_seasons"] == {"1": 104, "2": 108, "3": 108}


def test_within_block_permutations_stay_within_blocks():
    codes = np.array([2, 0, 0, 1, 2, 2, 1, 0])
    rng = np.random.default_rng(0)
    idx = growth.within_block_permutations(codes, rng, 50)
    for j in range(idx.shape[1]):
        assert sorted(idx[:, j].tolist()) == list(range(codes.size))
        assert np.array_equal(codes[idx[:, j]], codes)


def test_reversal_indices_reverse_whole_units():
    units = np.array([0, 0, 0, 1, 2, 2])
    idx = growth.reversal_indices(units, np.random.default_rng(1), 200)
    seen = {tuple(idx[:, j]) for j in range(200)}
    assert seen == {(0, 1, 2, 3, 4, 5), (2, 1, 0, 3, 4, 5), (0, 1, 2, 3, 5, 4), (2, 1, 0, 3, 5, 4)}
    with pytest.raises(ValueError):
        growth.reversal_indices(np.array([1, 0]), np.random.default_rng(1), 2)


def test_whitener_whitens_the_block_covariance():
    units = np.array([0, 0, 1, 2, 2, 2])
    Z = np.column_stack([np.ones(6), [-1.0, 0.0, 0.5, -1.0, 0.0, 1.0]])
    G = np.array([[0.4, 0.05], [0.05, 0.1]])
    W = growth.whitener(units, Z, G, 0.2)
    V = np.zeros((6, 6))
    for u in range(3):
        idx = np.flatnonzero(units == u)
        V[np.ix_(idx, idx)] = Z[idx] @ G @ Z[idx].T + 0.2 * np.eye(idx.size)
    np.testing.assert_allclose(W @ V @ W.T, np.eye(6), atol=1e-12)
