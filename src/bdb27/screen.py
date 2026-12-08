from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import polars as pl

from bdb27 import exposure, separation, stats, traits
from bdb27._frames import Frame, as_frame, require
from bdb27.report import summary

VALUE = "value"
BY: tuple[str, ...] = ("nfl_id", "season")
ROW_COLUMNS: tuple[str, ...] = ("nfl_id", "season", "game_id", "play_id", "draft_year", "experience_year",
                                "position_group")
NO_GROUP = "(none)"
MIN_CELL: int = 5

CHANGES = "changes with experience"
FIXED = "fixed by draft day"
NOT_MEASURABLE = "not measurable"
VERDICTS: tuple[str, ...] = (CHANGES, FIXED, NOT_MEASURABLE)


@dataclass(frozen=True)
class Thresholds:
    min_players: int = 150
    min_dl: int = 40
    min_receivers: int = 40
    plays_per_draw: tuple[int, ...] = (100, 50)
    route_minimums: tuple[int, ...] = (30, 20)
    reliability: float = stats.RELIABILITY_THRESHOLD


THRESHOLDS = Thresholds()


@dataclass(frozen=True)
class ScreenTrait:
    name: str
    table: str
    column: str
    statistic: str
    unit: str
    higher: str
    label: str
    gate: str


def _statistic(column: str) -> str:
    for measures in traits.MEASURES.values():
        for m in measures:
            if m.column == column:
                return m.statistic
    raise KeyError(f"no player-season measure uses column {column!r}")


SCREEN_TRAITS: dict[str, ScreenTrait] = {
    "speed": ScreenTrait(
        "speed", "speed", "speed_ratio", _statistic("speed_ratio"), "share of Combine speed",
        "closer to Combine speed", "T1, game speed as a share of Combine speed (90th percentile of R per draw)",
        "all"),
    "getoff_reaction": ScreenTrait(
        "getoff_reaction", "getoff", "reaction_s", _statistic("reaction_s"), "s", "slower",
        "T2b, get-off reaction part, snap to first movement (median per draw)", "DL"),
    "getoff_acceleration": ScreenTrait(
        "getoff_acceleration", "getoff", "accel_part_s", _statistic("accel_part_s"), "s", "slower",
        "T2a, get-off acceleration part, first movement to 2 yards (median per draw)", "DL"),
    "separation": ScreenTrait(
        "separation", "separation", separation.ADJUSTED, _statistic(separation.SEPARATION), "yd",
        "more separation",
        "T3, route-adjusted separation, leave-one-player-out route references (mean per draw)", "receivers"),
}


def gate_levels(gate: str, thresholds: Thresholds = THRESHOLDS) -> tuple[int, ...]:
    return thresholds.route_minimums if gate == "receivers" else thresholds.plays_per_draw


def gate_threshold(gate: str, thresholds: Thresholds = THRESHOLDS) -> int:
    return {"all": thresholds.min_players, "DL": thresholds.min_dl, "receivers": thresholds.min_receivers}[gate]


def gate_count(analysis: Mapping, gate: str) -> int:
    two = analysis["counts"]["two_or_more"]
    return int(two.get("DL", 0) if gate == "DL" else two.get("all", 0))


def half_draw_size(draw_size: int) -> int:
    return math.ceil(draw_size / 2)


def eligible_rows(plays: Frame, column: str) -> pl.DataFrame:
    df = as_frame(plays)
    require(df, [*ROW_COLUMNS, column], "eligible_rows")
    v = pl.col(column).cast(pl.Float64)
    return (df.filter(v.is_not_null() & v.is_finite())
            .select(*ROW_COLUMNS, v.alias(VALUE))
            .with_columns(pl.col("position_group").fill_null(NO_GROUP))
            .sort("nfl_id", "season", "game_id", "play_id"))


def adjusted_separation(plays: Frame) -> tuple[pl.DataFrame, dict]:
    routes = separation.route_rows(as_frame(plays)).collect()
    players = sorted(int(p) for p in routes["nfl_id"].unique())
    if not players:
        out = routes.with_columns(reference_mean=pl.lit(None, dtype=pl.Float64),
                                  reference_n=pl.lit(0, dtype=pl.Int64),
                                  **{separation.ADJUSTED: pl.lit(None, dtype=pl.Float64)})
    else:
        out = separation.route_adjusted_separation(routes, players)
    info = {
        "reference_group": "every receiver (WR, TE) with a route in the tables",
        "reference_players": len(players),
        "seasons_pooled": True,
        "leave_own_player_out": True,
        "routes": out.height,
        "route_types": int(out[separation.ROUTE].n_unique()) if out.height else 0,
        "routes_without_reference": int(out[separation.ADJUSTED].is_null().sum()),
    }
    return out, info


def _context(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.group_by(list(BY)).agg(pl.col("draft_year").first(), pl.col("experience_year").first(),
                                       pl.col("position_group").first())


def season_values(rows: pl.DataFrame, *, statistic: str, draw_size: int, seed: int,
                  n_draws: int = exposure.DEFAULT_DRAWS) -> pl.DataFrame:
    require(rows, [*ROW_COLUMNS, VALUE], "season_values")
    by = list(BY)
    ex = exposure.equal_exposure(rows, VALUE, seed=seed, by=by, n_plays=draw_size, n_draws=n_draws,
                                 statistic=statistic, order_by=("game_id", "play_id"))
    games = rows.group_by(by).agg(n_games=pl.col("game_id").n_unique().cast(pl.Int64))
    return (_context(rows).join(games, on=by)
            .join(ex.select(*by, pl.col("n_available").cast(pl.Int64).alias("n_plays"), "qualified",
                            pl.col("stat_mean").alias(VALUE)), on=by, how="left")
            .sort(by))


def half_values(rows: pl.DataFrame, *, statistic: str, draw_size: int, seed: int,
                n_draws: int = exposure.DEFAULT_DRAWS) -> pl.DataFrame:
    require(rows, [*ROW_COLUMNS, VALUE], "half_values")
    by = list(BY)
    halves = stats.odd_even_halves(rows, unit=by)
    ex = exposure.equal_exposure(halves, VALUE, seed=seed, by=[*by, "half"], n_plays=half_draw_size(draw_size),
                                 n_draws=n_draws, statistic=statistic, order_by=("game_id", "play_id"))

    def side(half: int, name: str) -> pl.DataFrame:
        return ex.filter(pl.col("half") == half).select(
            *by, pl.col("stat_mean").alias(name), pl.col("n_available").cast(pl.Int64).alias(f"n_{name}"))

    return (_context(rows).join(side(0, "first"), on=by, how="left").join(side(1, "second"), on=by, how="left")
            .with_columns(pl.col("n_first", "n_second").fill_null(0))
            .sort(by))


def consecutive_pairs(values: pl.DataFrame) -> pl.DataFrame:
    q = values.filter(pl.col("qualified"))
    first = q.select("nfl_id", "position_group", "draft_year", pl.col("season").alias("season_from"),
                     pl.col("experience_year").alias("year_from"), pl.col(VALUE).alias("value_from"))
    second = q.select("nfl_id", pl.col("season").alias("season_to"), pl.col("experience_year").alias("year_to"),
                      pl.col(VALUE).alias("value_to"))
    return (first.join(second, on="nfl_id")
            .filter(pl.col("year_to") == pl.col("year_from") + 1)
            .with_columns(delta=pl.col("value_to") - pl.col("value_from"))
            .sort("nfl_id", "year_from"))


def qualifying_counts(values: pl.DataFrame, n_seasons: int) -> dict:
    per_player = values.group_by("nfl_id").agg(pl.col("position_group").first(), pl.col("draft_year").first(),
                                                k=pl.col("qualified").sum().cast(pl.Int64))
    groups = sorted(str(g) for g in per_player["position_group"].unique())
    classes = sorted(int(c) for c in per_player["draft_year"].unique())
    parts = {**{g: per_player.filter(pl.col("position_group") == g) for g in groups}, "all": per_player}

    def at_least(df: pl.DataFrame, k: int) -> int:
        return int((df["k"] >= k).sum())

    def by_class(df: pl.DataFrame, k: int) -> dict:
        return {**{str(c): at_least(df.filter(pl.col("draft_year") == c), k) for c in classes}, "all": at_least(df, k)}

    return {
        "players": per_player.height,
        "players_by_qualifying_seasons": {g: {str(k): int((d["k"] == k).sum()) for k in range(n_seasons + 1)}
                                          for g, d in parts.items()},
        "two_or_more": {g: at_least(d, 2) for g, d in parts.items()},
        "three": {g: at_least(d, 3) for g, d in parts.items()},
        "two_or_more_by_class": {g: by_class(d, 2) for g, d in parts.items()},
        "three_by_class": {g: by_class(d, 3) for g, d in parts.items()},
    }


class PlayerBootstrap:
    def __init__(self, players: Iterable[int], *, seed: int, n_boot: int = stats.DEFAULT_BOOTSTRAPS):
        self.ids = np.unique(np.asarray(list(players), dtype=np.int64))
        self.n_boot = int(n_boot)
        self.counts = stats.bootstrap_counts(self.ids.size, seed=seed, n_boot=self.n_boot).astype(float)

    def weights(self, players: Sequence[int] | pl.Series | np.ndarray) -> np.ndarray:
        p = np.asarray(players.to_numpy() if isinstance(players, pl.Series) else players, dtype=np.int64)
        index = np.searchsorted(self.ids, p)
        if p.size and (index.max() >= self.ids.size or not np.array_equal(self.ids[index], p)):
            raise KeyError("PlayerBootstrap.weights: a unit's player is not in the resampled population")
        return np.vstack([np.ones((1, p.size)), self.counts[:, index]])


def weighted_mean(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
    total = weights.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (weights * x).sum(axis=1) / total


def _codes(df: pl.DataFrame, columns: Sequence[str]) -> np.ndarray:
    if not df.height:
        return np.empty(0, dtype=np.int64)
    return (df.select(pl.struct(list(columns)).rank("dense")).to_series().to_numpy() - 1).astype(np.int64)


def _centre(x: np.ndarray, cells: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if not x.size:
        return np.zeros_like(weights)
    onehot = np.zeros((x.size, int(cells.max()) + 1))
    onehot[np.arange(x.size), cells] = 1.0
    with np.errstate(invalid="ignore", divide="ignore"):
        means = ((weights * x) @ onehot) / (weights @ onehot)
    centred = x[None, :] - means[:, cells]
    return np.where(weights > 0, centred, 0.0)


def _spearman_brown(r: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(1.0 + r != 0, 2.0 * r / (1.0 + r), np.nan)


def _interval(values: np.ndarray, ci: float, **extra) -> dict:
    values = np.asarray(values, dtype=float)
    estimate = float(values[0]) if values.size else math.nan
    if not math.isfinite(estimate):
        return {"estimate": None, "ci_low": None, "ci_high": None, "se": None, "n_boot_finite": 0, **extra}
    b = stats.bootstrap_summary(estimate, values[1:], ci)
    return {"estimate": estimate, "ci_low": b.ci_low, "ci_high": b.ci_high, "se": b.se,
            "n_boot_finite": int(np.isfinite(values[1:]).sum()), **extra}


def direction(interval: Mapping | None) -> int | None:
    if not interval:
        return None
    low, high = interval.get("ci_low"), interval.get("ci_high")
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return None
    return 1 if low > 0 else -1 if high < 0 else 0


def agreement(read1: Mapping | None, read2: Mapping | None) -> str:
    d1, d2 = direction(read1), direction(read2)
    if d1 is None or d2 is None:
        return "incomplete"
    if d1 == d2:
        return "agree: no shift" if d1 == 0 else "agree: shift"
    if d1 and d2:
        return "disagree: opposite directions"
    return "disagree: only read 1 shows a shift" if d1 else "disagree: only read 2 shows a shift"


def _split_half(part: pl.DataFrame) -> dict:
    res = stats.split_half_reliability(part["first"].to_numpy(), part["second"].to_numpy())
    return {"units": res.n, "r": res.r, "r_sb": res.r_sb}


def reliability(units: pl.DataFrame, boot: PlayerBootstrap, ci: float) -> dict:
    w = boot.weights(units["nfl_id"])
    a, b = units["first"].to_numpy(), units["second"].to_numpy()
    r = stats.weighted_pearson(a, b, w)
    cells = _codes(units, ["position_group", "season"])
    r_within = stats.weighted_pearson(_centre(a, cells, w), _centre(b, cells, w), w)
    return {
        "units": units.height,
        "players": int(units["nfl_id"].n_unique()),
        "pooled": _interval(_spearman_brown(r), ci, r=float(r[0])),
        "within_group": _interval(_spearman_brown(r_within), ci, r=float(r_within[0])),
        "by_season": {str(s): _split_half(part) for (s,), part in sorted(units.group_by("season"))},
        "by_group": {str(g): _split_half(part) for (g,), part in sorted(units.group_by("position_group"))},
    }


def year_to_year(pairs: pl.DataFrame, units: pl.DataFrame, boot: PlayerBootstrap, ci: float) -> dict:
    w = boot.weights(pairs["nfl_id"])
    x, y = pairs["value_from"].to_numpy(), pairs["value_to"].to_numpy()
    r = stats.weighted_pearson(x, y, w)
    r_within = stats.weighted_pearson(_centre(x, _codes(pairs, ["position_group", "season_from", "year_from"]), w),
                                      _centre(y, _codes(pairs, ["position_group", "season_to", "year_to"]), w), w)
    seasons = pl.concat([pairs.select("nfl_id", pl.col("season_from").alias("season")),
                         pairs.select("nfl_id", pl.col("season_to").alias("season"))]).unique()
    paired = units.join(seasons, on=list(BY), how="semi")
    wp = boot.weights(paired["nfl_id"])
    a, b = paired["first"].to_numpy(), paired["second"].to_numpy()
    rho = _spearman_brown(stats.weighted_pearson(a, b, wp))
    cells = _codes(paired, ["position_group", "season"])
    rho_within = _spearman_brown(stats.weighted_pearson(_centre(a, cells, wp), _centre(b, cells, wp), wp))
    difference = _interval(r - rho, ci)
    within_difference = _interval(r_within - rho_within, ci)
    by_transition = {}
    for (k,), part in sorted(pairs.group_by("year_from")):
        rk = stats.weighted_pearson(part["value_from"].to_numpy(), part["value_to"].to_numpy(),
                                    boot.weights(part["nfl_id"]))
        by_transition[f"{int(k)}-{int(k) + 1}"] = _interval(rk, ci, pairs=part.height)
    return {
        "pairs": pairs.height,
        "players": int(pairs["nfl_id"].n_unique()),
        "pooled": _interval(r, ci),
        "within_group": _interval(r_within, ci),
        "by_transition": by_transition,
        "reliability_of_paired_seasons": _interval(rho, ci, units=paired.height),
        "within_group_reliability_of_paired_seasons": _interval(rho_within, ci, units=paired.height),
        "difference": difference,
        "within_group_difference": within_difference,
        "clearly_below": direction(difference) == -1,
        "within_group_clearly_below": direction(within_difference) == -1,
        "stability": (float(r[0] / rho[0]) if pairs.height and math.isfinite(r[0] / rho[0]) else None),
    }


def _mean_block(part: pl.DataFrame, boot: PlayerBootstrap, ci: float) -> dict:
    if part.height < MIN_CELL:
        return {"pairs": part.height, "estimate": None, "suppressed": True}
    return _interval(weighted_mean(part["delta"].to_numpy(), boot.weights(part["nfl_id"])), ci, pairs=part.height)


class _Contrasts(NamedTuple):
    keys: list[tuple[int, str, int]]
    difference: np.ndarray
    weight: np.ndarray
    n_from: np.ndarray
    n_to: np.ndarray

    def pooled(self, mask: np.ndarray | None = None) -> np.ndarray:
        mask = np.ones(len(self.keys), dtype=bool) if mask is None else mask
        h = self.weight[:, mask]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(h > 0, h * self.difference[:, mask], 0.0).sum(axis=1) / h.sum(axis=1)


def read2_contrasts(units: pl.DataFrame, boot: PlayerBootstrap) -> _Contrasts:
    keys = ["season", "position_group", "experience_year"]
    cells = units.select(keys).unique().sort(keys)
    index = {tuple(c): i for i, c in enumerate(cells.iter_rows())}
    found = [(s, g, k) for (s, g, k) in cells.iter_rows() if (s, g, k + 1) in index]
    lo = np.array([index[(s, g, k)] for s, g, k in found], dtype=np.int64)
    hi = np.array([index[(s, g, k + 1)] for s, g, k in found], dtype=np.int64)
    w = boot.weights(units["nfl_id"])
    code = np.array([index[tuple(c)] for c in units.select(keys).iter_rows()], dtype=np.int64)
    onehot = np.zeros((units.height, len(index)))
    onehot[np.arange(units.height), code] = 1.0
    n = w @ onehot
    with np.errstate(invalid="ignore", divide="ignore"):
        means = ((w * units[VALUE].to_numpy()) @ onehot) / n
        difference = means[:, hi] - means[:, lo]
        weight = np.where((n[:, lo] > 0) & (n[:, hi] > 0), n[:, lo] * n[:, hi] / (n[:, lo] + n[:, hi]), 0.0)
    return _Contrasts([(int(s), str(g), int(k)) for s, g, k in found], difference, weight,
                      n[0, lo].astype(np.int64), n[0, hi].astype(np.int64))


def read2(contrasts: _Contrasts, ci: float, player_seasons: int) -> dict:
    kinds = np.array([k for _, _, k in contrasts.keys], dtype=np.int64)
    seasons = np.array([s for s, _, _ in contrasts.keys], dtype=np.int64)
    details = []
    for j, (s, g, k) in enumerate(contrasts.keys):
        small = int(min(contrasts.n_from[j], contrasts.n_to[j])) < MIN_CELL
        details.append({"season": s, "position_group": g, "from_year": k, "to_year": k + 1,
                        "n_from": int(contrasts.n_from[j]), "n_to": int(contrasts.n_to[j]),
                        "weight": float(contrasts.weight[0, j]),
                        "difference": None if small else float(contrasts.difference[0, j]), "suppressed": small})
    return {
        "player_seasons": player_seasons,
        "contrasts": len(contrasts.keys),
        "pooled": _interval(contrasts.pooled(), ci),
        "by_type": {f"{k}-{k + 1}": _interval(contrasts.pooled(kinds == k), ci, contrasts=int((kinds == k).sum()))
                    for k in sorted(set(kinds.tolist()))},
        "by_season": {str(s): _interval(contrasts.pooled(seasons == s), ci, contrasts=int((seasons == s).sum()))
                      for s in sorted(set(seasons.tolist()))},
        "by_contrast": details,
    }


def change(pairs: pl.DataFrame, qualified: pl.DataFrame, boot: PlayerBootstrap, ci: float) -> dict:
    m1 = weighted_mean(pairs["delta"].to_numpy(), boot.weights(pairs["nfl_id"]))
    r1 = {
        "pairs": pairs.height,
        "players": int(pairs["nfl_id"].n_unique()),
        "pooled": _interval(m1, ci),
        "by_transition": {f"{int(k)}-{int(k) + 1}": _mean_block(part, boot, ci)
                          for (k,), part in sorted(pairs.group_by("year_from"))},
        "by_group": {str(g): _mean_block(part, boot, ci) for (g,), part in sorted(pairs.group_by("position_group"))},
    }
    contrasts = read2_contrasts(qualified, boot)
    r2 = read2(contrasts, ci, qualified.height)
    return {"read1": r1, "read2": r2, "read1_minus_read2": _interval(m1 - contrasts.pooled(), ci),
            "agreement": agreement(r1["pooled"], r2["pooled"])}


def screen_measure(rows: pl.DataFrame, *, statistic: str, draw_size: int, seed: int,
                   n_draws: int = exposure.DEFAULT_DRAWS, n_boot: int = stats.DEFAULT_BOOTSTRAPS,
                   ci: float = 0.95, n_seasons: int = 3) -> dict:
    if draw_size < 2:
        raise ValueError(f"draw_size must be at least 2 (each half takes half of it), got {draw_size}")
    require(rows, [*ROW_COLUMNS, VALUE], "screen_measure")
    by = list(BY)
    values = season_values(rows, statistic=statistic, draw_size=draw_size, seed=seed, n_draws=n_draws)
    qualified = values.filter(pl.col("qualified"))
    halves = half_values(rows.join(qualified.select(by), on=by, how="semi"), statistic=statistic,
                         draw_size=draw_size, seed=seed, n_draws=n_draws)
    units = halves.filter(pl.col("first").is_not_null() & pl.col("second").is_not_null())
    pairs = consecutive_pairs(values)
    boot = PlayerBootstrap(qualified["nfl_id"], seed=seed, n_boot=n_boot)

    by_group_season: dict[str, dict[str, int]] = {}
    for g, s, n in qualified.group_by("position_group", "season").len().sort("position_group", "season").iter_rows():
        by_group_season.setdefault(str(g), {})[str(s)] = int(n)
    return {
        "draw_size": draw_size,
        "half_draw_size": half_draw_size(draw_size),
        "n_draws": n_draws,
        "n_boot": n_boot,
        "ci": ci,
        "seed": seed,
        "bootstrap_players": int(boot.ids.size),
        "player_seasons": {
            "with_eligible_plays": values.height,
            "qualified": qualified.height,
            "qualified_by_season": {str(s): int(n) for s, n in
                                    qualified.group_by("season").len().sort("season").iter_rows()},
            "qualified_by_group_and_season": by_group_season,
            "eligible_plays": summary(values["n_plays"]),
        },
        "counts": qualifying_counts(values, n_seasons),
        "reliability": {"half_draw_size": half_draw_size(draw_size),
                        "qualified_without_both_halves": qualified.height - units.height,
                        **reliability(units, boot, ci)},
        "year_to_year": year_to_year(pairs, units, boot, ci),
        "change": change(pairs, qualified, boot, ci),
        "value_by_experience_year": {str(int(y)): {"player_seasons": part.height, "mean": float(part[VALUE].mean()),
                                                   "sd": float(part[VALUE].std()) if part.height > 1 else None}
                                     for (y,), part in sorted(qualified.group_by("experience_year"))
                                     if part.height >= MIN_CELL},
    }


def verdict(trait: str, analyses: Mapping[int, Mapping], thresholds: Thresholds = THRESHOLDS) -> dict:
    spec = SCREEN_TRAITS[trait]
    need = gate_threshold(spec.gate, thresholds)
    checks, chosen = [], None
    for level in gate_levels(spec.gate, thresholds):
        if level not in analyses:
            raise KeyError(f"{trait}: no screen summary at draw size {level}; have {sorted(analyses)}")
        n = gate_count(analyses[level], spec.gate)
        checks.append({"draw_size": level, "players": n, "threshold": need, "passes": n >= need})
        if n >= need:
            chosen = level
            break
    out: dict = {"trait": trait, "gate": spec.gate, "count_checks": checks, "draw_size": chosen,
                 "fallback": chosen is not None and chosen != gate_levels(spec.gate, thresholds)[0],
                 "reliability_threshold": thresholds.reliability, "evidence": None, "agreement": None}
    if chosen is None:
        return {**out, "verdict": NOT_MEASURABLE, "failed": "players"}
    a = analyses[chosen]
    rel = a["reliability"]["pooled"].get("estimate")
    out["reliability"] = rel
    out["agreement"] = a["change"]["agreement"]
    if rel is None or not math.isfinite(rel) or rel < thresholds.reliability:
        return {**out, "verdict": NOT_MEASURABLE, "failed": "reliability"}
    evidence = {
        "read1_shift": direction(a["change"]["read1"]["pooled"]) or 0,
        "read2_shift": direction(a["change"]["read2"]["pooled"]) or 0,
        "correlation_below_reliability": bool(a["year_to_year"].get("clearly_below")),
    }
    changed = bool(evidence["read1_shift"] or evidence["read2_shift"] or evidence["correlation_below_reliability"])
    return {**out, "evidence": evidence, "verdict": CHANGES if changed else FIXED, "failed": None}
