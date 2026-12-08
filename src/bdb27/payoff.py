from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import polars as pl

from bdb27 import stats
from bdb27._frames import require
from bdb27.growth import reversal_indices
from bdb27.holdout import interval


class Within(NamedTuple):
    x: np.ndarray
    y: np.ndarray
    unit: np.ndarray
    season: np.ndarray
    player: np.ndarray


def within_arrays(df: pl.DataFrame) -> Within:
    require(df, ["nfl_id", "season", "trait", "result"], "within_arrays")
    multi = df.group_by("nfl_id").len().filter(pl.col("len") >= 2).select("nfl_id")
    d = df.join(multi, on="nfl_id", how="semi").sort("nfl_id", "season")
    player = d["nfl_id"].to_numpy().astype(np.int64)
    return Within(d["trait"].to_numpy().astype(float), d["result"].to_numpy().astype(float),
                  np.unique(player, return_inverse=True)[1].astype(np.int64), d["season"].to_numpy().astype(np.int64),
                  player)


def annihilator(unit: np.ndarray, season: np.ndarray) -> np.ndarray:
    units = np.unique(unit)
    seasons = np.unique(season)
    D = np.column_stack([(unit == u).astype(float) for u in units] + [(season == s).astype(float) for s in seasons[1:]])
    return np.eye(unit.size) - D @ np.linalg.pinv(D)


def slope(x: np.ndarray, y: np.ndarray, unit: np.ndarray, season: np.ndarray) -> tuple[float, float]:
    M = annihilator(unit, season)
    xr, yr = M @ x, M @ y
    sxx, syy = float(xr @ xr), float(yr @ yr)
    if sxx <= 0 or syy <= 0:
        return math.nan, math.nan
    sxy = float(xr @ yr)
    return sxy / sxx, sxy / math.sqrt(sxx * syy)


def payoff(df: pl.DataFrame, *, n_boot: int, seed: int, ci: float, n_perm: int = 0,
           perm_seed: int | None = None) -> dict:
    w = within_arrays(df)
    n_players = int(w.unit.max()) + 1 if w.unit.size else 0
    if n_players < 5:
        raise ValueError(f"payoff: need at least 5 players with two or more seasons, have {n_players}")
    b, r = slope(w.x, w.y, w.unit, w.season)
    rows_of = [np.flatnonzero(w.unit == u) for u in range(n_players)]
    sizes = np.array([idx.size for idx in rows_of])
    boot_b, boot_r = [], []
    for draw in stats.bootstrap_draws(n_players, seed=seed, n_boot=n_boot):
        index = np.concatenate([rows_of[i] for i in draw])
        units = np.repeat(np.arange(draw.size), sizes[draw])
        bb, rr = slope(w.x[index], w.y[index], units, w.season[index])
        boot_b.append(bb)
        boot_r.append(rr)
    M = annihilator(w.unit, w.season)
    out = {
        "n_players": n_players,
        "n_player_seasons": int(w.unit.size),
        "players_by_seasons": {str(k): int((sizes == k).sum()) for k in sorted(set(sizes.tolist()))},
        "player_seasons_by_season": {str(s): int((w.season == s).sum()) for s in sorted(set(w.season.tolist()))},
        "within_correlation": interval(r, np.array(boot_r), ci),
        "slope": interval(b, np.array(boot_b), ci),
        "within_sd": {"trait": float(np.std(M @ w.x)), "result": float(np.std(M @ w.y))},
        "degrees_of_freedom": degrees_of_freedom(w),
        "bootstrap": {"n_boot": n_boot, "seed": seed, "ci": ci},
    }
    if n_perm:
        out["permutation"] = payoff_permutation(w, n_perm=n_perm, seed=perm_seed)
    return out


def degrees_of_freedom(w: Within) -> int:
    return int(w.unit.size - (int(w.unit.max()) + 1) - (np.unique(w.season).size - 1) - 1)


def t_statistic(r: np.ndarray | float, df: int) -> np.ndarray | float:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.asarray(r) * math.sqrt(df) / np.sqrt(1.0 - np.asarray(r) ** 2)


def payoff_permutation(w: Within, *, n_perm: int, seed: int) -> dict:
    M = annihilator(w.unit, w.season)
    xr, yr = M @ w.x, M @ w.y
    norm_y = float(np.sqrt(yr @ yr))
    df = degrees_of_freedom(w)
    r_obs = float(xr @ yr) / (float(np.sqrt(xr @ xr)) * norm_y)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    start = 0
    while start < n_perm:
        stop = min(n_perm, start + 1000)
        X = M @ xr[reversal_indices(w.unit, rng, stop - start)]
        with np.errstate(invalid="ignore", divide="ignore"):
            null[start:stop] = t_statistic((yr @ X) / (np.sqrt((X ** 2).sum(axis=0)) * norm_y), df)
        start = stop
    return {"statistic": "within_t", "observed": float(t_statistic(r_obs, df)), "null": null, "n_perm": n_perm,
            "seed": seed, "observed_r": r_obs, "df": df,
            "scheme": "each player's sequence of trait residuals (player and season fixed effects) reversed with "
                      "probability 1/2, then projected again (Freedman-Lane); statistic t = r sqrt(df) / sqrt(1 - r^2)"}
