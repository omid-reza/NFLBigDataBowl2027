from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import numpy as np
import polars as pl
from synthetic import STEP_S, frame_times, standing_start, straight, write_cache

SEASONS: tuple[int, ...] = (2023, 2024, 2025)
REG_GAMES: dict[int, tuple[int, ...]] = {
    2023: (2023091001, 2023091701, 2023092401),
    2024: (2024090801, 2024091501, 2024092201),
    2025: (2025090701, 2025091401, 2025092101),
}
PRE_GAMES: dict[int, int] = {2023: 2023081201, 2024: 2024081001, 2025: 2025080901}
PLAYS_PER_GAME = 40
NULLIFIED_PLAY = 41
PRE_PLAYS = 3
UNLISTED_PLAY = 99
TRACK_FRAMES = 30
SNAP_FRAME = 5
PASS_FRAME = 20
STOP_AFTER_S = 0.5
STOP_SPEED = 3.0
ROUTES: tuple[str, ...] = ("GO", "HITCH", "OUT", "SLANT")
RECEIVERS: tuple[str, ...] = ("WR", "TE")

PLAYERS: dict[int, tuple[str, int, str, str]] = {
    201: ("WR", 2023, "WR", "WR"),
    202: ("WR", 2024, "SLOT", "WR"),
    203: ("DL", 2023, "EDGE", "DE"),
    204: ("DL", 2025, "INTERIOR_LINE", "DT"),
    205: ("TE", 2024, "TE", "TE"),
    206: ("OL", 2023, "OL", "T"),
    207: ("DB", 2025, "CB", "CB"),
    208: ("OL", 2025, "OL", "G"),
    209: ("DB", 2024, "SS", "SS"),
}
FORTY: dict[int, tuple[tuple[str, float], ...]] = {
    201: (("start", 9.0), ("start", 8.0)),
    203: (("start", 7.5), ("start", 7.5)),
    204: (("moving", 7.0),),
    205: (("start", 8.0), ("gap", 8.0)),
    206: (("start", 7.5), ("start", 8.0)),
    207: (("start", 9.0), ("start", 9.0)),
    208: (("short", 7.0),),
    209: (("gap", 8.0),),
}
VALID_FORTY = ("start", "moving")

PLAN: dict[tuple[int, int], dict[str, int]] = {
    (201, 2023): {"dropbacks": 90, "runs": 10, "fast": 1},
    (201, 2024): {"dropbacks": 55, "runs": 5, "no_separation": 5},
    (201, 2025): {"dropbacks": 40},
    (202, 2024): {"dropbacks": 100, "runs": 10},
    (202, 2025): {"dropbacks": 60, "no_route": 1},
    (203, 2023): {"dropbacks": 105, "runs": 12, "untracked": 1, "glitch": 1, "moving": 4, "stop": 2},
    (203, 2024): {"dropbacks": 60, "runs": 10, "moving": 10},
    (204, 2025): {"dropbacks": 100, "runs": 10},
    (205, 2024): {"dropbacks": 70, "runs": 12},
    (205, 2025): {"dropbacks": 60, "no_separation": 60},
    (206, 2023): {"dropbacks": 45, "runs": 5},
    (206, 2024): {"dropbacks": 108, "runs": 12, "routes": 2},
    (206, 2025): {"dropbacks": 108, "runs": 12},
    (207, 2025): {"dropbacks": 60, "blitz": 10},
}
TRACK_SPECIALS: tuple[str, ...] = ("untracked", "glitch", "moving", "stop", "fast")
DESIGN_SCHEMA: dict[str, pl.DataType] = {
    "game_id": pl.Int64, "play_id": pl.Int32, "nfl_id": pl.Int32, "season": pl.Int16, "season_type": pl.String,
    "nullified": pl.Boolean, "dropback": pl.Boolean, "track": pl.String, "v": pl.Float64, "move_frame": pl.Int32,
    "blitzing": pl.Boolean, "route_ran": pl.String, "separation": pl.Float64, "player_get_off": pl.Float64,
    "reaction_s": pl.Float64, "accel_part_s": pl.Float64,
}
ROW_SPECIALS: tuple[str, ...] = ("no_separation", "no_route", "blitz", "routes")


def combine_reference() -> dict[int, float]:
    out = {}
    for nfl_id, attempts in FORTY.items():
        speeds = [v for kind, v in attempts if kind in VALID_FORTY]
        if speeds:
            out[nfl_id] = float(np.mean(speeds))
    return out


def expected_ss05(track: str | None, v: float) -> float | None:
    if track in ("start", "moving"):
        return v
    if track == "stop":
        return 0.9 * v
    return None


def game_start(game_id: int) -> dt.datetime:
    return dt.datetime.strptime(str(game_id // 100), "%Y%m%d").replace(hour=13)


def birth_date(nfl_id: int) -> dt.date:
    return dt.date(2000, 1, 1) + dt.timedelta(days=37 * (nfl_id - 200))


def _attempt(nfl_id: int, event_id: str, drill: str, number: int, x, y, times, entity: str = "PLAYER") -> dict:
    n = len(times)
    return {"draft_year": [PLAYERS[nfl_id][1]] * n, "event_id": [event_id] * n, "nfl_id": [nfl_id] * n,
            "entity_type": [entity] * n, "time": list(times), "drill_type": [drill] * n, "drill_name": [drill] * n,
            "attempt": [number] * n, "x": np.asarray(x, float).tolist(), "y": np.asarray(y, float).tolist()}


def _rest_then_jog(n_rest: int = 30, n: int = 40) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n)
    x = np.where(i < n_rest, 10.0 + 0.01 * np.sin(1.7 * i), 10.0 + 0.3 * (i - n_rest + 1))
    y = np.where(i < n_rest, 20.0 + 0.01 * np.cos(1.3 * i), 20.0)
    return x, y


def combine_tracking() -> dict[str, list]:
    parts = []
    for nfl_id in PLAYERS:
        start = dt.datetime(PLAYERS[nfl_id][1], 3, 1, 9, 0) + dt.timedelta(minutes=nfl_id - 200)
        for k, (kind, v) in enumerate(FORTY.get(nfl_id, ()), 1):
            t0 = start + dt.timedelta(hours=k)
            if kind == "start":
                (x, y), times = standing_start(50, 3, v), frame_times(50, start=t0)
            elif kind == "moving":
                (x, y), times = straight(50, v), frame_times(50, start=t0)
            elif kind == "short":
                (x, y), times = standing_start(5, 3, v), frame_times(5, start=t0)
            else:
                (x, y), times = standing_start(40, 3, v), frame_times(41, start=t0)
                del times[20]
            parts.append(_attempt(nfl_id, f"{nfl_id}-40-{k}", "FORTY_YARD_DASH", k, x, y, times))
        x, y = _rest_then_jog()
        parts.append(_attempt(nfl_id, f"{nfl_id}-rest", "SKILL_DRILLS_DB", 1, x, y,
                              frame_times(len(x), start=start + dt.timedelta(hours=5))))
    x, y = straight(50, 12.0)
    parts.append(_attempt(201, "201-ball", "FORTY_YARD_DASH", 9, x, y, frame_times(50), entity="BALL"))
    return {k: [v for p in parts for v in p[k]] for k in parts[0]}


def _track_xy(kind: str, v: float, move_frame: int) -> tuple[np.ndarray, np.ndarray]:
    n = TRACK_FRAMES
    if kind == "start":
        return standing_start(n, move_frame, v)
    if kind == "moving":
        return straight(n, v)
    if kind == "glitch":
        x, y = straight(n, 2.0)
        x = x.copy()
        x[10:] += 3.0
        return x, y
    if kind == "stop":
        t = np.arange(n) * STEP_S
        return 10.0 + v * np.clip(t - move_frame * STEP_S, 0.0, STOP_AFTER_S), np.full(n, 20.0)
    raise ValueError(kind)


def _row(nfl_id: int, season: int, game_id: int, play_id: int, i: int, *, season_type: str = "REG",
         nullified: bool = False, special: str | None = None, flag: str | None = None) -> dict:
    group = PLAYERS[nfl_id][0]
    dropback = play_id % 10 != 0
    c = combine_reference().get(nfl_id)
    track = None if special == "untracked" else ("start" if special in (None, "fast") else special)
    move_frame = SNAP_FRAME + 1 + i % 3
    v = STOP_SPEED if special == "stop" else (c + 1.0 if special == "fast" else 4.0 + 0.5 * (i % 7))
    runs_routes = dropback and (group in RECEIVERS or flag == "routes")
    blitzing = None if not dropback else (group == "DL" or flag == "blitz")
    reaction = (move_frame - SNAP_FRAME) * STEP_S if track in ("start", "stop") else None
    return {
        "game_id": game_id, "play_id": play_id, "nfl_id": nfl_id, "season": season, "season_type": season_type,
        "nullified": nullified, "dropback": dropback, "track": track, "v": v, "move_frame": move_frame,
        "blitzing": blitzing,
        "route_ran": ROUTES[i % len(ROUTES)] if runs_routes and flag != "no_route" else None,
        "separation": 1.0 + 0.5 * (i % 5) if runs_routes and flag != "no_separation" else None,
        "player_get_off": round(0.5 + reaction, 3) if group == "DL" and dropback and reaction is not None else None,
        "reaction_s": reaction if group == "DL" else None,
        "accel_part_s": 2.0 / v if group == "DL" and track == "start" else None,
    }


def design() -> pl.DataFrame:
    rows = []
    for (nfl_id, season), plan in PLAN.items():
        plays = [(g, p) for g in REG_GAMES[season] for p in range(1, PLAYS_PER_GAME + 1)]
        dropbacks = [gp for gp in plays if gp[1] % 10 != 0][:plan.get("dropbacks", 0)]
        runs = [gp for gp in plays if gp[1] % 10 == 0][:plan.get("runs", 0)]
        specials = [s for s in TRACK_SPECIALS for _ in range(plan.get(s, 0))]
        flags = [s for s in ROW_SPECIALS for _ in range(plan.get(s, 0))]
        special_of = dict(zip(reversed(dropbacks), specials))
        flag_of = dict(zip(dropbacks, flags))
        for i, (g, p) in enumerate(sorted(dropbacks + runs)):
            rows.append(_row(nfl_id, season, g, p, i, special=special_of.get((g, p)), flag=flag_of.get((g, p))))
        for p in range(1, PRE_PLAYS + 1):
            rows.append(_row(nfl_id, season, PRE_GAMES[season], p, p, season_type="PRE"))
        rows.append(_row(nfl_id, season, REG_GAMES[season][0], NULLIFIED_PLAY, 0, nullified=True))
    return pl.DataFrame(rows, schema=DESIGN_SCHEMA).sort("game_id", "play_id", "nfl_id")


def _track(row: dict) -> dict:
    n = TRACK_FRAMES
    x, y = _track_xy(row["track"], row["v"], row["move_frame"])
    events = [None] * n
    events[SNAP_FRAME] = "ball_snap"
    if row["dropback"]:
        events[PASS_FRAME] = "pass_forward"
    start = game_start(row["game_id"]) + dt.timedelta(seconds=40 * row["play_id"])
    return {"play_id": [row["play_id"]] * n, "nfl_id": [row["nfl_id"]] * n, "time": frame_times(n, start=start),
            "x": np.asarray(x, float).tolist(), "y": np.asarray(y, float).tolist(), "event": events}


def make_fixture(data_dir: Path) -> pl.DataFrame:
    d = design()
    rows = d.to_dicts()
    tracking: dict[tuple[int, int], list[dict]] = {}
    for row in rows:
        if row["track"] is not None:
            tracking.setdefault((row["season"], row["game_id"]), []).append(_track(row))
    extra = {**rows[0], "game_id": REG_GAMES[2023][0], "play_id": UNLISTED_PLAY, "nfl_id": 201, "track": "start",
             "dropback": True}
    tracking.setdefault((2023, REG_GAMES[2023][0]), []).append(_track(extra))

    games = [(g, s, "REG", k + 1) for s in SEASONS for k, g in enumerate(REG_GAMES[s])]
    games += [(PRE_GAMES[s], s, "PRE", 1) for s in SEASONS]
    ids = sorted(PLAYERS)
    side = {"WR": "OFF", "TE": "OFF", "OL": "OFF", "DL": "DEF", "DB": "DEF"}
    write_cache(
        data_dir,
        tables={
            "players": {"nfl_id": ids, "display_name": [f"Player {p}" for p in ids],
                        "draft_year": [PLAYERS[p][1] for p in ids], "nfl_position": [PLAYERS[p][3] for p in ids],
                        "birth_date": [birth_date(p) for p in ids]},
            "combine_results": {"nfl_id": ids, "draft_year": [PLAYERS[p][1] for p in ids],
                                "combine_position": [PLAYERS[p][0] for p in ids]},
            "combine_tracking": combine_tracking(),
            "games": {"game_id": [g[0] for g in games], "game_key": list(range(1, len(games) + 1)),
                      "season": [g[1] for g in games], "season_type": [g[2] for g in games],
                      "week": [g[3] for g in games], "home_team_abbr": ["OFF"] * len(games),
                      "visitor_team_abbr": ["DEF"] * len(games)},
            "player_career_successes": {"nfl_id": ids},
            "player_play": {
                "game_id": [r["game_id"] for r in rows], "play_id": [r["play_id"] for r in rows],
                "nfl_id": [r["nfl_id"] for r in rows],
                "team_abbr": [side[PLAYERS[r["nfl_id"]][0]] for r in rows],
                "lined_up_position": [PLAYERS[r["nfl_id"]][2] for r in rows],
                "pass_result": [("C" if r["play_id"] % 3 else "I") if r["dropback"] else None for r in rows],
                "play_nullified_by_penalty": [r["nullified"] for r in rows],
                "blitzing": [r["blitzing"] for r in rows],
                "route_ran": [r["route_ran"] for r in rows],
                "separation_at_pass_forward": [r["separation"] for r in rows],
                "player_get_off": [r["player_get_off"] for r in rows],
            },
        },
        tracking={key: {k: [v for part in parts for v in part[k]] for k in parts[0]}
                  for key, parts in tracking.items()},
    )
    return d


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python tests/make_fixture.py DATA_DIR")
    out = make_fixture(Path(sys.argv[1]))
    print(f"wrote the fixture under {sys.argv[1]}: {out.height} player_play rows, "
          f"{out['nfl_id'].n_unique()} players with plays, {len(PLAYERS)} players")
