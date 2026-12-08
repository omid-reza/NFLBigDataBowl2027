from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

from bdb27 import analyses, family

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("growth", "growing_into", "payoff", "fading")
STATISTICS = {"growth": {"combine_gls_z", "experience_gls_z"}, "growing_into": {"neg_relative_mse_change"},
              "payoff": {"within_t"}, "fading": {"r2_drop_year1_minus_year2"}}


def grid(config: dict) -> list[dict]:
    axes = {k: v for k, v in config.items() if isinstance(v, list) and not k.startswith("_")
            and k not in ("executor", "slurm")}
    return [dict(zip(axes, combo)) for combo in itertools.product(*axes.values())]


def test_the_family_file_names_valid_tasks_once_each():
    fam = family.load(REPO / "configs" / "family.json")
    assert fam["n_perm"] == 9999 and fam["alpha"] == 0.05 and fam["alternative"] == "greater"
    hosted = {}
    for tid, spec in fam["tests"].items():
        config = json.loads((REPO / "configs" / f"{spec['experiment']}.json").read_text())
        assert config["family_config"] == "configs/family.json"
        tasks = [t for t in grid(config) if all(str(t.get(k)) == str(v) for k, v in spec["task"].items())]
        assert len(tasks) == 1, f"{tid} must match exactly one task of {spec['experiment']}"
        hosted.setdefault((spec["experiment"], json.dumps(tasks[0], sort_keys=True)), []).append(tid)
        assert spec["statistic"] in STATISTICS[spec["experiment"]]
        assert spec["direction"] in ("positive", "negative") and spec["sesoi"] > 0
        for c in spec["conditions"].values():
            assert c["kind"] in ("all_above_zero", "interval_includes_zero")
    for name in EXPERIMENTS:
        config = json.loads((REPO / "configs" / f"{name}.json").read_text())
        for t in grid(config):
            assert (name, json.dumps(t, sort_keys=True)) in hosted
    assert json.loads((REPO / "configs" / "growth.json").read_text())["trait"] == list(analyses.TRAITS) == ["speed"]
    assert json.loads((REPO / "configs" / "payoff.json").read_text())["pairing"] == ["speed_vs_separation"]
    assert len(fam["tests"]) == 7


def test_tests_for_matches_on_task_values_and_seeds_differ():
    fam = family.load(REPO / "configs" / "family.json")
    assert set(family.tests_for(fam, "growth", {"trait": "speed"})) == {"H1_speed", "H2_speed"}
    assert set(family.tests_for(fam, "growing_into", {"trait": "speed", "direction": "fit2024_test2023"})) == {
        "H3_speed_fit2024_test2023"}
    assert family.tests_for(fam, "growth", {"trait": "getoff"}) == {}
    seeds = {family.seed_for(2027, t) for t in fam["tests"]}
    assert len(seeds) == len(fam["tests"])
    assert family.seed_for(2027, "H1_speed") == family.seed_for(2027, "H1_speed")


def test_adjusted_p_values_are_max_t():
    rng = np.random.default_rng(0)
    nulls = [rng.normal(size=999), rng.normal(size=999) * 3 + 1, rng.normal(size=999)]
    observed = np.array([3.5, 1.0 + 3 * 0.5, 0.1])
    raw, adj = family.adjust(observed, nulls)
    assert np.all(adj >= raw)
    assert raw[0] < 0.01 and adj[0] < 0.05
    assert adj[2] > 0.5
    broken = [np.where(np.arange(999) < 100, np.nan, n) for n in nulls]
    raw2, _ = family.adjust(observed, broken)
    assert raw2[0] >= 100 / 1000
    with pytest.raises(ValueError):
        family.adjust(observed, [nulls[0], nulls[1][:10], nulls[2]])


SPEC = {"direction": "positive", "null_value": 0, "sesoi": 0.1}


@pytest.mark.parametrize("estimate, p, conditions, expected", [
    ({"estimate": 0.3, "ci_low": 0.2, "ci_high": 0.4}, 0.01, {}, family.SUPPORTED),
    ({"estimate": 0.3, "ci_low": 0.2, "ci_high": 0.4}, 0.20, {}, family.INCONCLUSIVE),
    ({"estimate": 0.02, "ci_low": -0.03, "ci_high": 0.06}, 0.30, {}, family.NOT_SUPPORTED),
    ({"estimate": -0.3, "ci_low": -0.4, "ci_high": -0.2}, 0.99, {}, family.NOT_SUPPORTED),
    ({"estimate": 0.05, "ci_low": -0.1, "ci_high": 0.2}, 0.30, {}, family.INCONCLUSIVE),
    ({"estimate": 0.3, "ci_low": 0.2, "ci_high": 0.4}, 0.01, {"c": False}, family.NOT_SUPPORTED),
    ({"estimate": 0.3, "ci_low": 0.2, "ci_high": 0.4}, 0.01, {"c": None}, family.INCONCLUSIVE),
    ({"estimate": 0.3, "ci_low": 0.2, "ci_high": 0.4}, 0.01, {"c": True}, family.SUPPORTED),
    ({"estimate": 0.3, "ci_low": None, "ci_high": None}, 0.01, {}, family.INCONCLUSIVE),
])
def test_verdict_rule(estimate, p, conditions, expected):
    assert family.verdict(SPEC, estimate, p, conditions, 0.05)[0] == expected


def test_verdict_rule_for_a_negative_direction():
    spec = {"direction": "negative", "null_value": 0, "sesoi": 0.05}
    assert family.verdict(spec, {"ci_low": -0.4, "ci_high": -0.2}, 0.01, {}, 0.05)[0] == family.SUPPORTED
    assert family.verdict(spec, {"ci_low": -0.02, "ci_high": 0.10}, 0.5, {}, 0.05)[0] == family.NOT_SUPPORTED
    assert family.verdict(spec, {"ci_low": -0.2, "ci_high": 0.10}, 0.5, {}, 0.05)[0] == family.INCONCLUSIVE


def test_conditions():
    years = {"1": {"ci_low": 0.1, "ci_high": 0.5}, "2": {"ci_low": 0.2, "ci_high": 0.4}}
    assert family.condition("all_above_zero", years) is True
    assert family.condition("all_above_zero", {**years, "3": {"ci_low": -0.1, "ci_high": 0.3}}) is None
    assert family.condition("all_above_zero", {**years, "3": {"ci_low": -0.5, "ci_high": -0.1}}) is False
    assert family.condition("interval_includes_zero", {"ci_low": -0.1, "ci_high": 0.2}) is True
    assert family.condition("interval_includes_zero", {"ci_low": 0.1, "ci_high": 0.2}) is False
    with pytest.raises(ValueError):
        family.condition("unknown", {})


def test_attach_needs_a_permutation_per_hosted_test():
    fam = family.load(REPO / "configs" / "family.json")
    tests = family.tests_for(fam, "payoff", {"pairing": "speed_vs_separation"})
    result = {"payoff": {"within_correlation": {"estimate": 0.2, "ci_low": 0.1, "ci_high": 0.3}},
              "permutations": {"H4_speed_vs_separation": {"statistic": "within_t", "observed": 0.2,
                                                          "null": [0.0, 0.1, -0.1], "n_perm": 3, "seed": 1}}}
    out = family.attach(result, tests, {"players": 10})
    assert out["headline"]["H4_speed_vs_separation"]["estimate"] == 0.2
    assert out["family_tests"]["H4_speed_vs_separation"]["null"] == [0.0, 0.1, -0.1]
    with pytest.raises(RuntimeError):
        family.attach({"payoff": result["payoff"], "permutations": {}}, tests, {})
    assert family.parse_csv("a, b,c") == ["a", "b", "c"]
    assert family.parse_csv("2023,2024", int) == [2023, 2024]
