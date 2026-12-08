from __future__ import annotations

import hashlib
import json
import math
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from bdb27 import stats

SUPPORTED = "supported"
NOT_SUPPORTED = "not supported"
INCONCLUSIVE = "inconclusive"
VERDICTS: tuple[str, ...] = (SUPPORTED, NOT_SUPPORTED, INCONCLUSIVE)


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(exp_name: str, family_config: str | Path, repo: Path | None = None) -> dict:
    root = repo or Path.cwd()
    config = root / "configs" / f"{exp_name}.json"
    out: dict[str, Any] = {"family_config": {"path": str(family_config), "sha256": sha256(family_config)}}
    if config.exists():
        out["config"] = {"path": str(config.relative_to(root)) if config.is_relative_to(root) else str(config),
                         "sha256": sha256(config), "content": json.loads(config.read_text())}
    else:
        out["config"] = {"path": str(config), "missing": True}
    return out


def tests_for(family: Mapping, experiment: str, params: Mapping[str, Any]) -> dict[str, dict]:
    out = {}
    for test_id, spec in family["tests"].items():
        if spec["experiment"] != experiment:
            continue
        if all(str(params.get(k)) == str(v) for k, v in spec["task"].items()):
            out[test_id] = dict(spec)
    return out


def seed_for(master_seed: int, test_id: str, purpose: str = "permutation") -> int:
    seq = np.random.SeedSequence(int(master_seed), spawn_key=(zlib.crc32(test_id.encode()), zlib.crc32(purpose.encode())))
    return int(seq.generate_state(1)[0])


def family_entry(test_id: str, spec: Mapping, permutation: Mapping) -> dict:
    sign = 1.0 if spec.get("orientation", "as_is") == "as_is" else -1.0
    null = np.asarray(permutation["null"], dtype=float) * sign
    return {"hypothesis": spec["hypothesis"], "statistic": permutation["statistic"],
            "observed": float(permutation["observed"]) * sign, "null": null.tolist(),
            "n_perm": int(permutation["n_perm"]), "seed": int(permutation["seed"]),
            "scheme": permutation.get("scheme"), "null_mean": float(np.nanmean(null)),
            "null_sd": float(np.nanstd(null, ddof=1)) if null.size > 1 else None,
            "null_non_finite": int((~np.isfinite(null)).sum())}


def get_path(obj: Any, path: str) -> Any:
    for key in path.split("."):
        obj = obj[key]
    return obj


def perm_specs(family: Mapping, tests: Mapping[str, Mapping]) -> dict[str, dict]:
    return {tid: {"statistic": spec["statistic"], "n_perm": int(family["n_perm"]),
                  "seed": seed_for(family["master_seed"], tid)} for tid, spec in tests.items()}


def attach(result: dict, tests: Mapping[str, Mapping], sample: Mapping[str, Any]) -> dict:
    permutations = result.pop("permutations", {}) or {}
    missing = sorted(set(tests) - set(permutations))
    if missing:
        raise RuntimeError(f"the task hosts tests {missing} but computed no permutation for them")
    result["family_tests"] = {tid: family_entry(tid, tests[tid], permutations[tid]) for tid in sorted(tests)}
    headline = {}
    for tid, spec in sorted(tests.items()):
        block = get_path(result, spec["estimate"])
        headline[tid] = {"hypothesis": spec["hypothesis"], "trait": spec["trait"], "quantity": spec["estimate_label"],
                         "path": spec["estimate"], "sample": dict(sample), "estimate": block.get("estimate"),
                         "ci_low": block.get("ci_low"), "ci_high": block.get("ci_high"),
                         "observed_statistic": result["family_tests"][tid]["observed"]}
    result["headline"] = headline
    return result


def parse_csv(text: str, cast: type = str) -> list:
    values = [cast(v.strip()) for v in str(text).split(",") if v.strip()]
    if not values:
        raise ValueError(f"empty comma-separated setting: {text!r}")
    return values


def adjust(observed: np.ndarray, nulls: list[np.ndarray], *, standardize: bool = True
           ) -> tuple[np.ndarray, np.ndarray]:
    lengths = {np.asarray(n).size for n in nulls}
    if len(lengths) != 1:
        raise ValueError(f"every test needs the same number of permutations, got {sorted(lengths)}")
    null = np.column_stack([np.asarray(n, dtype=float) for n in nulls])
    obs = np.asarray(observed, dtype=float)
    finite = np.isfinite(null)
    if standardize:
        masked = np.where(finite, null, np.nan)
        center, scale = np.nanmean(masked, axis=0), np.nanstd(masked, axis=0, ddof=1)
        scale = np.where(scale > 0, scale, 1.0)
        obs, null = (obs - center) / scale, (null - center) / scale
    null = np.where(finite, null, np.inf)
    return stats.maxt_pvalues(obs, null, alternative="greater", standardize=False)


def condition(kind: str, block: Any) -> bool | None:
    if kind == "all_above_zero":
        blocks = list(block.values()) if isinstance(block, Mapping) and "estimate" not in block else [block]
        lows = [b.get("ci_low") for b in blocks]
        highs = [b.get("ci_high") for b in blocks]
        if any(h is not None and h < 0 for h in highs):
            return False
        if lows and all(lo is not None and lo > 0 for lo in lows):
            return True
        return None
    if kind == "interval_includes_zero":
        lo, hi = block.get("ci_low"), block.get("ci_high")
        if lo is None or hi is None:
            return None
        return bool(lo <= 0 <= hi)
    raise ValueError(f"unknown condition kind {kind!r}")


def verdict(spec: Mapping, estimate: Mapping, p_adjusted: float, conditions: Mapping[str, bool | None],
            alpha: float) -> tuple[str, list[str]]:
    sign = 1.0 if spec["direction"] == "positive" else -1.0
    null, sesoi = float(spec.get("null_value", 0.0)), float(spec["sesoi"])
    low, high = estimate.get("ci_low"), estimate.get("ci_high")
    reasons: list[str] = []
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return INCONCLUSIVE, ["the estimate has no interval"]
    near, far = (low, high) if sign > 0 else (high, low)
    excludes_null = sign * (near - null) > 0
    rules_out_sesoi = sign * (far - null) < sesoi
    significant = p_adjusted is not None and p_adjusted <= alpha
    failed = [k for k, v in conditions.items() if v is False]
    unsettled = [k for k, v in conditions.items() if v is None]
    reasons.append(f"adjusted p = {p_adjusted:.4f} {'<=' if significant else '>'} {alpha}")
    reasons.append(f"interval [{low:.4g}, {high:.4g}] {'excludes' if excludes_null else 'includes'} {null:g}"
                   f"{' on the predicted side' if excludes_null else ''}")
    if rules_out_sesoi:
        reasons.append(f"the interval rules out an effect of {sesoi:g} or more in the predicted direction")
    for k in failed:
        reasons.append(f"condition {k} fails")
    for k in unsettled:
        reasons.append(f"condition {k} is unsettled")
    if significant and excludes_null and not failed and not unsettled:
        return SUPPORTED, reasons
    if rules_out_sesoi or (significant and failed):
        return NOT_SUPPORTED, reasons
    return INCONCLUSIVE, reasons
