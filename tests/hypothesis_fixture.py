from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
from synthetic import write_cache

from bdb27 import traits

SEASONS: tuple[int, ...] = (2023, 2024, 2025)
CLASSES: tuple[int, ...] = (2023, 2024, 2025)
GROUPS: dict[str, tuple[int, int]] = {"WR": (12, 6), "TE": (6, 4), "OL": (8, 6), "DL": (20, 6), "DB": (8, 6)}
ALIGNMENT: dict[str, str] = {"WR": "WR", "TE": "TE", "OL": "G", "DL": "EDGE", "DB": "CB"}
GROUP_C: dict[str, float] = {"WR": 10.2, "TE": 9.4, "OL": 8.2, "DL": 9.0, "DB": 10.0}
GROUP_HEIGHT: dict[str, float] = {"WR": 72.5, "TE": 76.5, "OL": 77.0, "DL": 75.5, "DB": 71.5}
GROUP_WEIGHT: dict[str, float] = {"WR": 200, "TE": 250, "OL": 315, "DL": 285, "DB": 195}
GAMES, PLAYS_PER_GAME = 6, 10
ROUTES_PER_GAME = 7
RHO, RHO_SD, LAMBDA, RATIO_NOISE, LEAVER_GAP = 0.80, 0.03, 0.5, 0.01, 0.03
A1, V_SD, KAPPA, ROUTE_NOISE = 0.8, 0.8, 5.0, 0.4
ROUTE_EFFECT: dict[str, float] = {"GO": 0.6, "HITCH": -0.3, "OUT": 0.2, "SLANT": -0.5}
PRESSURE_BASE, PRESSURE_WEIGHT = -2.0, 0.9
RECEIVERS = ("WR", "TE")


def game_ids(season: int) -> list[int]:
    first = dt.date(season, 9, 10)
    return [int(f"{first + dt.timedelta(days=7 * k):%Y%m%d}01") for k in range(GAMES)]


def game_date(game_id: int) -> dt.date:
    return dt.datetime.strptime(str(game_id // 100), "%Y%m%d").date()


def population(rng: np.random.Generator) -> pl.DataFrame:
    rows, nfl_id = [], 3000
    for draft_year in CLASSES:
        for group, (n_early, n_2025) in GROUPS.items():
            n = n_2025 if draft_year == 2025 else n_early
            for i in range(n):
                leaver = draft_year < 2025 and i % 6 == 5
                c = GROUP_C[group] + rng.normal(0.0, 0.3)
                rows.append({
                    "nfl_id": nfl_id, "position_group": group, "draft_year": draft_year, "index": i,
                    "combine": c, "rho1": RHO + rng.normal(0.0, RHO_SD) - (LEAVER_GAP if leaver else 0.0),
                    "leaver": leaver, "changes_team": draft_year < 2025 and i % 6 == 1,
                    "birth": dt.date(draft_year - 22, 1, 1) + dt.timedelta(days=int(rng.integers(0, 700))),
                    "height": GROUP_HEIGHT[group] + rng.normal(0.0, 1.5),
                    "weight": GROUP_WEIGHT[group] + rng.normal(0.0, 12.0),
                    "forty": None if i % 9 == 3 else 4.4 + 0.35 * (10.6 - c) + rng.normal(0.0, 0.02),
                })
                nfl_id += 1
    df = pl.DataFrame(rows)
    return df.with_columns(ten_yd_split=pl.col("forty") * 0.36)


def make_fixture(data_dir: Path, seed: int = 20271126) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    who = population(rng)
    receivers = who.filter(pl.col("position_group").is_in(list(RECEIVERS)))
    c_mean, c_sd = float(receivers["combine"].mean()), float(receivers["combine"].std())
    dl = who.filter(pl.col("position_group") == "DL")
    w_mean, w_sd = float(dl["weight"].mean()), float(dl["weight"].std())

    speed = {s: [] for s in SEASONS}
    sep = {s: [] for s in SEASONS}
    pp: dict[str, list] = {k: [] for k in ("game_id", "play_id", "team_abbr", "nfl_id", "lined_up_position",
                                           "pass_result", "play_nullified_by_penalty", "blitzing", "time_to_pressure",
                                           "route_ran", "separation_at_pass_forward", "quarter", "down")}
    for p in who.iter_rows(named=True):
        group, draft_year, c = p["position_group"], p["draft_year"], p["combine"]
        last = draft_year if p["leaver"] else max(SEASONS)
        rho = p["rho1"]
        y1 = rho * c
        v = 0.0
        z = (c - c_mean) / c_sd
        rate = 1.0 / (1.0 + math.exp(-(PRESSURE_BASE + PRESSURE_WEIGHT * (p["weight"] - w_mean) / w_sd)))
        for season in range(draft_year, last + 1):
            year = season - draft_year + 1
            if year > 1:
                rho = rho + LAMBDA * (RHO - rho)
                v = rng.normal(0.0, V_SD)
            y = rho * c
            team = f"T{(p['nfl_id'] + (1 if p['changes_team'] and year > 1 else 0)) % 8}"
            sep_mean = 2.5 + A1 * z + v + KAPPA * (y - y1)
            for g, game_id in enumerate(game_ids(season)):
                age = (game_date(game_id) - p["birth"]).days / 365.25
                ctx = {"nfl_id": p["nfl_id"], "game_id": game_id, "season": season, "draft_year": draft_year,
                       "experience_year": year, "age": age, "position_group": group, "alignment": ALIGNMENT[group]}
                for play_id in range(1, PLAYS_PER_GAME + 3):
                    eligible = play_id <= PLAYS_PER_GAME
                    ratio = rho + rng.normal(0.0, RATIO_NOISE) if eligible else None
                    speed[season].append({**ctx, "play_id": play_id, "game_ss05": None if ratio is None else ratio * c,
                                          "combine_ss05": c, "speed_ratio": ratio,
                                          "window_type": "snap_to_pass_forward", "window_frames": 26 if eligible else 4,
                                          "window_s": 2.5 if eligible else 0.3,
                                          "exclusion_reason": None if eligible else "window_too_short"})
                    route = sep_value = None
                    if group in RECEIVERS and play_id <= ROUTES_PER_GAME:
                        route = list(ROUTE_EFFECT)[(play_id + g) % len(ROUTE_EFFECT)]
                        sep_value = sep_mean + ROUTE_EFFECT[route] + rng.normal(0.0, ROUTE_NOISE)
                        sep[season].append({**ctx, "play_id": play_id, "separation_at_pass_forward": sep_value,
                                            "route_ran": route, "exclusion_reason": None})
                    pressure = group == "DL" and rng.random() < rate
                    for k, val in (("game_id", game_id), ("play_id", play_id), ("team_abbr", team),
                                   ("nfl_id", p["nfl_id"]), ("lined_up_position", ALIGNMENT[group]),
                                   ("pass_result", "C"), ("play_nullified_by_penalty", False),
                                   ("blitzing", True if group == "DL" else None),
                                   ("time_to_pressure", 2.4 if pressure else None), ("route_ran", route),
                                   ("separation_at_pass_forward", sep_value), ("quarter", 1), ("down", 1)):
                        pp[k].append(val)

    games = {"game_id": [], "game_key": [], "season": [], "season_type": [], "week": [], "home_team_abbr": [],
             "visitor_team_abbr": []}
    for season in SEASONS:
        for k, game_id in enumerate(game_ids(season)):
            for col, val in (("game_id", game_id), ("game_key", 1000 * season + k), ("season", season),
                             ("season_type", "REG"), ("week", k + 1), ("home_team_abbr", "T0"),
                             ("visitor_team_abbr", "T1")):
                games[col].append(val)
    write_cache(data_dir, {
        "players": {"nfl_id": who["nfl_id"].to_list(), "display_name": [f"P{i}" for i in who["nfl_id"]],
                    "draft_year": who["draft_year"].to_list(), "nfl_position": who["position_group"].to_list(),
                    "birth_date": who["birth"].to_list()},
        "combine_results": {"draft_year": who["draft_year"].to_list(), "nfl_id": who["nfl_id"].to_list(),
                            "combine_position": who["position_group"].to_list(),
                            "combine_height": who["height"].to_list(),
                            "combine_weight": [int(round(w)) for w in who["weight"]],
                            "forty": who["forty"].to_list(), "ten_yd_split": who["ten_yd_split"].to_list()},
        "games": games,
        "player_play": pp,
    })

    schema = {"nfl_id": pl.Int32, "game_id": pl.Int64, "play_id": pl.Int32, "season": pl.Int16, "draft_year": pl.Int16,
              "experience_year": pl.Int16, "age": pl.Float64, "position_group": pl.String, "alignment": pl.String}
    speed_schema = {**schema, "game_ss05": pl.Float64, "combine_ss05": pl.Float64, "speed_ratio": pl.Float64,
                    "window_type": pl.String, "window_frames": pl.Int32, "window_s": pl.Float64,
                    "exclusion_reason": pl.String}
    sep_schema = {**schema, "separation_at_pass_forward": pl.Float64, "route_ran": pl.String,
                  "exclusion_reason": pl.String}
    for season in SEASONS:
        s = pl.DataFrame(speed[season], schema=speed_schema).select(*traits.CONTEXT, *traits.VALUES["speed"],
                                                                     traits.REASON)
        traits.check_eligibility(s, "speed")
        traits.write_table(s.sort(list(traits.ROW_ORDER)), traits.game_path(data_dir, "speed", season))
        r = pl.DataFrame(sep[season], schema=sep_schema).select(*traits.CONTEXT, *traits.VALUES["separation"],
                                                                 traits.REASON)
        traits.write_table(r.sort(list(traits.ROW_ORDER)), traits.game_path(data_dir, "separation", season))
    combine = who.select(pl.col("nfl_id").cast(pl.Int32), pl.col("draft_year").cast(pl.Int16), "position_group",
                         pl.col("combine").alias("combine_ss05"), exclusion_reason=pl.lit(None, dtype=pl.String))
    traits.write_table(combine, traits.combine_path(data_dir))
    return who
