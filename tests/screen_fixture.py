from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import polars as pl

from bdb27 import traits

SEASONS: tuple[int, ...] = (2023, 2024, 2025)
CLASSES: tuple[int, ...] = (2023, 2024, 2025)
GROUPS: dict[str, int] = {"WR": 14, "TE": 8, "OL": 14, "DL": 24, "DB": 20}
ALIGNMENT: dict[str, str] = {"WR": "WR", "TE": "TE", "OL": "OL", "DL": "EDGE", "DB": "CB"}
RECEIVERS: tuple[str, ...] = ("WR", "TE")
GAMES = 10
PLAYS_PER_GAME = 10
FULL = GAMES * PLAYS_PER_GAME
SHORT = 60
NO_COMBINE: dict[int, int] = {5001: 2023, 5002: 2024}

SPEED_MEAN: dict[str, float] = {"WR": 0.86, "TE": 0.80, "OL": 0.55, "DL": 0.68, "DB": 0.84}
SPEED_LEVEL, SPEED_DELTA, SPEED_SLOPE, SPEED_NOISE = 0.04, 0.03, 0.01, 0.06
REACTION_MEAN, REACTION_LEVEL, REACTION_NOISE = 0.15, 0.03, 0.04
SHORT_OF_DISTANCE = 5
ACCEL_MEAN, ACCEL_NOISE = 1.0, 0.08
SEPARATION_MEAN: dict[str, float] = {"WR": 2.9, "TE": 2.6}
SEPARATION_LEVEL, SEPARATION_SLOPE, SEPARATION_NOISE = 0.5, 0.9, 0.5
ROUTE_EFFECT: dict[str, float] = {"GO": 0.6, "HITCH": -0.3, "OUT": 0.2, "SLANT": -0.5}
ROUTES: tuple[str, ...] = tuple(ROUTE_EFFECT)
TIER_ROUTES: dict[str, int] = {"A": 110, "B": 40, "C": 25}
TIER_OF_PAIR: dict[str, str] = {"WR": "ABCABCC", "TE": "ABCC"}

CONTEXT_SCHEMA: dict[str, pl.DataType] = {
    "nfl_id": pl.Int32, "game_id": pl.Int64, "play_id": pl.Int32, "season": pl.Int16, "draft_year": pl.Int16,
    "experience_year": pl.Int16, "age": pl.Float64, "position_group": pl.String, "alignment": pl.String}
VALUE_SCHEMA: dict[str, dict[str, pl.DataType]] = {
    "speed": {"game_ss05": pl.Float64, "combine_ss05": pl.Float64, "speed_ratio": pl.Float64,
              "window_type": pl.String, "window_frames": pl.Int32, "window_s": pl.Float64},
    "getoff": {"reaction_s": pl.Float64, "accel_part_s": pl.Float64, "player_get_off": pl.Float64},
    "separation": {"separation_at_pass_forward": pl.Float64, "route_ran": pl.String},
}


def game_ids(season: int) -> list[int]:
    first = dt.date(season, 9, 10)
    return [int(f"{first + dt.timedelta(days=7 * k):%Y%m%d}01") for k in range(GAMES)]


def grid(n: int) -> np.ndarray:
    return np.linspace(-1.0, 1.0, n)


def partner_permutation(n: int) -> np.ndarray:
    half = n // 2
    sigma = np.empty(n, dtype=int)
    for p in range(half):
        q = (p + max(1, half // 2)) % half
        sigma[p] = q if p % 2 == 0 else n - 1 - q
        sigma[n - 1 - p] = n - 1 - sigma[p]
    return sigma


def players() -> pl.DataFrame:
    rows = []
    nfl_id = 1000
    for draft_year in CLASSES:
        for group, n in GROUPS.items():
            u, sigma = grid(n), partner_permutation(n)
            for i in range(n):
                pair = min(i, n - 1 - i)
                rows.append({"nfl_id": nfl_id, "position_group": group, "draft_year": draft_year, "index": i,
                             "level": float(u[i]), "slope": float(u[sigma[i]]),
                             "tier": TIER_OF_PAIR[group][pair] if group in RECEIVERS else None,
                             "short": draft_year == 2025 and pair == 0})
                nfl_id += 1
    return pl.DataFrame(rows, schema={"nfl_id": pl.Int32, "position_group": pl.String, "draft_year": pl.Int16,
                                      "index": pl.Int32, "level": pl.Float64, "slope": pl.Float64,
                                      "tier": pl.String, "short": pl.Boolean})


def _slots(n: int) -> tuple[np.ndarray, np.ndarray]:
    per_game = [n // GAMES + (1 if g < n % GAMES else 0) for g in range(GAMES)]
    game = np.repeat(np.arange(GAMES), per_game)
    play = np.concatenate([np.arange(1, k + 1) for k in per_game])
    return game, play


class _Table:
    def __init__(self, trait: str):
        self.trait = trait
        self.columns: dict[str, list] = {c: [] for c in [*traits.CONTEXT, *traits.VALUES[trait], traits.REASON]}

    def add(self, context: dict, games: list[int], game: np.ndarray, play: np.ndarray, **values) -> None:
        n = len(game)
        self.columns["game_id"] += [games[g] for g in game]
        self.columns["play_id"] += [int(p) for p in play]
        for c in traits.CONTEXT:
            if c not in ("game_id", "play_id"):
                self.columns[c] += [context[c]] * n
        for c in [*traits.VALUES[self.trait], traits.REASON]:
            v = values.get(c)
            self.columns[c] += list(v) if isinstance(v, (list, np.ndarray)) else [v] * n

    def frame(self) -> pl.DataFrame:
        schema = {**CONTEXT_SCHEMA, **VALUE_SCHEMA[self.trait], traits.REASON: pl.String}
        values = {c: [None if isinstance(x, float) and np.isnan(x) else x for x in v] for c, v in self.columns.items()}
        df = pl.DataFrame(values, schema={c: schema[c] for c in self.columns})
        traits.check_eligibility(df, self.trait)
        return df.sort(list(traits.ROW_ORDER))


def make_tables(data_dir: Path, seed: int = 20271125) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    who = players()
    speed_noise = {g: rng.normal(0.0, SPEED_NOISE, FULL) for g in GROUPS}
    reaction_noise = np.clip(rng.normal(0.0, REACTION_NOISE, FULL), -2.5 * REACTION_NOISE, 2.5 * REACTION_NOISE)
    tables = {(t, s): _Table(t) for t in traits.TRAITS for s in SEASONS}

    for p in who.iter_rows(named=True):
        group, draft_year = p["position_group"], p["draft_year"]
        combine = 9.0 + 0.01 * (p["nfl_id"] % 97)
        for season in SEASONS:
            if season < draft_year:
                continue
            year = season - draft_year + 1
            games = game_ids(season)
            context = {"nfl_id": p["nfl_id"], "season": season, "draft_year": draft_year, "experience_year": year,
                       "age": 21.5 + (season - draft_year) + 0.01 * (p["nfl_id"] % 50),
                       "position_group": group, "alignment": ALIGNMENT[group]}
            n = SHORT if p["short"] else FULL

            ratio = (SPEED_MEAN[group] + SPEED_LEVEL * p["level"] + (SPEED_DELTA + SPEED_SLOPE * p["slope"]) * (year - 1)
                     + speed_noise[group][:n])[rng.permutation(n)]
            game, play = _slots(n)
            tables["speed", season].add(context, games, game, play, game_ss05=ratio * combine, combine_ss05=combine,
                                        speed_ratio=ratio, window_type="snap_to_pass_forward", window_frames=26,
                                        window_s=2.5, exclusion_reason=None)
            tables["speed", season].add(context, games, np.zeros(4, dtype=int), np.arange(90, 94),
                                        combine_ss05=combine, window_type="snap_to_pass_forward", window_frames=4,
                                        window_s=0.3, exclusion_reason="window_too_short")

            if group == "DL":
                reaction = (REACTION_MEAN + REACTION_LEVEL * p["level"] + reaction_noise[:n])[rng.permutation(n)]
                k = SHORT_OF_DISTANCE if n == FULL else 3
                accel = np.concatenate([np.full(k, np.nan), ACCEL_MEAN + rng.normal(0.0, ACCEL_NOISE, n - k)])
                reason = ["short_of_distance"] * k + [None] * (n - k)
                tables["getoff", season].add(context, games, game, play, reaction_s=reaction, accel_part_s=accel,
                                             player_get_off=0.5 + reaction, exclusion_reason=reason)
                tables["getoff", season].add(context, games, np.ones(3, dtype=int), np.arange(90, 93),
                                             exclusion_reason="moving_at_snap")

            if group in RECEIVERS:
                m = TIER_ROUTES[p["tier"]]
                rgame, rplay = _slots(m)
                route = [ROUTES[j % len(ROUTES)] for j in range(m)]
                sep = (SEPARATION_MEAN[group] + SEPARATION_LEVEL * p["level"]
                       + SEPARATION_SLOPE * p["slope"] * (year - 1)
                       + np.array([ROUTE_EFFECT[r] for r in route]) + rng.normal(0.0, SEPARATION_NOISE, m))
                tables["separation", season].add(context, games, rgame, rplay, separation_at_pass_forward=sep,
                                                 route_ran=route, exclusion_reason=None)
                tables["separation", season].add(context, games, np.full(2, 2), np.arange(90, 92),
                                                 route_ran="GO", exclusion_reason="no_separation")

    for nfl_id, draft_year in NO_COMBINE.items():
        for season in SEASONS:
            if season < draft_year:
                continue
            context = {"nfl_id": nfl_id, "season": season, "draft_year": draft_year,
                       "experience_year": season - draft_year + 1, "age": 23.0, "position_group": "OL",
                       "alignment": "OL"}
            game, play = _slots(FULL)
            tables["speed", season].add(context, game_ids(season), game, play, game_ss05=6.0,
                                        window_type="snap_to_end", window_frames=50, window_s=5.0,
                                        exclusion_reason="no_combine_reference")

    for (trait, season), t in tables.items():
        traits.write_table(t.frame(), traits.game_path(data_dir, trait, season))
    return who
