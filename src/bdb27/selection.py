from __future__ import annotations

import math

import numpy as np
import polars as pl

from bdb27 import stats
from bdb27._frames import require
from bdb27.holdout import group_dummies, interval


def _difference(value: np.ndarray, stayer: np.ndarray, group: np.ndarray) -> float:
    if stayer.all() or not stayer.any():
        return math.nan
    X = np.column_stack([np.ones(value.size), stayer.astype(float), group_dummies(group)])
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return math.nan
    return float(np.linalg.lstsq(X, value, rcond=None)[0][1])


def stayers_vs_leavers(year1: pl.DataFrame, *, n_boot: int, seed: int, ci: float) -> dict:
    require(year1, ["nfl_id", "draft_year", "position_group", "value", "has_later"], "stayers_vs_leavers")
    df = year1.sort("nfl_id")
    value = df["value"].to_numpy().astype(float)
    stayer = df["has_later"].to_numpy().astype(bool)
    group = df["position_group"].to_numpy().astype(str)
    estimate = _difference(value, stayer, group)
    draws = stats.bootstrap_draws(df.height, seed=seed, n_boot=n_boot)
    samples = np.array([_difference(value[d], stayer[d], group[d]) for d in draws])
    by_class = {}
    for (c,), part in sorted(df.group_by("draft_year"), key=lambda kv: kv[0][0]):
        s = part["has_later"].to_numpy().astype(bool)
        by_class[str(int(c))] = {"players": part.height, "stayers": int(s.sum()), "leavers": int((~s).sum())}
    groups = {}
    for (g,), part in sorted(df.group_by("position_group"), key=lambda kv: str(kv[0][0])):
        s = part["has_later"].to_numpy().astype(bool)
        v = part["value"].to_numpy().astype(float)
        groups[str(g)] = {"stayers": int(s.sum()), "leavers": int((~s).sum()),
                          "mean_stayers": float(v[s].mean()) if s.sum() >= 5 else None,
                          "mean_leavers": float(v[~s].mean()) if (~s).sum() >= 5 else None}
    return {"n_players": df.height, "stayers": int(stayer.sum()), "leavers": int((~stayer).sum()),
            "difference_stayers_minus_leavers": interval(estimate, samples, ci),
            "by_class": by_class, "by_group": groups,
            "bootstrap": {"n_boot": n_boot, "seed": seed, "ci": ci}}
