from __future__ import annotations

import datetime as dt
import hashlib
import math
import sys
from pathlib import Path

import hypothesis_fixture as hf
import numpy as np
import polars as pl

from bdb27 import schema

TRACK_FRAMES = 30
SNAP_FRAME = 5
PASS_FRAME = 20
SHORT_PASS_FRAME = 8
PLAYS_PER_GAME = 12
ROUTE_PLAYS = 7
STEP_MS = 100
NFL_POSITION = {"WR": "WR", "TE": "TE", "OL": "G", "DL": "DE", "DB": "CB"}
DESCRIPTION = '(13:20) Pass short right, with a comma\nand a "quoted" second line'


def _game_start(game_id: int) -> dt.datetime:
    return dt.datetime.combine(hf.game_date(game_id), dt.time(13, 0))


def plays_and_tracks(rng: np.random.Generator, who: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    receivers = who.filter(pl.col("position_group").is_in(list(hf.RECEIVERS)))
    c_mean, c_sd = float(receivers["combine"].mean()), float(receivers["combine"].std())
    dl = who.filter(pl.col("position_group") == "DL")
    w_mean, w_sd = float(dl["weight"].mean()), float(dl["weight"].std())
    rows, tracks = [], []
    for p in who.iter_rows(named=True):
        group, draft_year, c = p["position_group"], p["draft_year"], p["combine"]
        last = draft_year if p["leaver"] else max(hf.SEASONS)
        rho, v_part, y1 = p["rho1"], 0.0, p["rho1"] * c
        z = (c - c_mean) / c_sd
        rate = 1.0 / (1.0 + math.exp(-(hf.PRESSURE_BASE + hf.PRESSURE_WEIGHT * (p["weight"] - w_mean) / w_sd)))
        for season in range(draft_year, last + 1):
            year = season - draft_year + 1
            if year > 1:
                rho = rho + hf.LAMBDA * (hf.RHO - rho)
                v_part = rng.normal(0.0, hf.V_SD)
            team = f"T{(p['nfl_id'] + (1 if p['changes_team'] and year > 1 else 0)) % 8}"
            sep_mean = 2.5 + hf.A1 * z + v_part + hf.KAPPA * (rho * c - y1)
            for g, game_id in enumerate(hf.game_ids(season)):
                for play_id in range(1, PLAYS_PER_GAME + 1):
                    ratio = rho + rng.normal(0.0, hf.RATIO_NOISE)
                    move = SNAP_FRAME + 1 + (play_id + p["nfl_id"]) % 3
                    route = sep = None
                    if group in hf.RECEIVERS and play_id <= ROUTE_PLAYS:
                        route = list(hf.ROUTE_EFFECT)[(play_id + g) % len(hf.ROUTE_EFFECT)]
                        sep = round(sep_mean + hf.ROUTE_EFFECT[route] + rng.normal(0.0, hf.ROUTE_NOISE), 2)
                    rusher = group == "DL"
                    rows.append({
                        "game_id": game_id, "play_id": play_id, "team_abbr": team, "nfl_id": p["nfl_id"],
                        "lined_up_position": hf.ALIGNMENT[group],
                        "play_description": DESCRIPTION if (play_id == 1 and g == 0) else None,
                        "quarter": 1 + (play_id - 1) // 3, "down": 1 + (play_id - 1) % 3, "yards_to_go": 10,
                        "possession_team": team, "pass_result": "C", "play_nullified_by_penalty": False,
                        "blitzing": True if rusher else None,
                        "player_get_off": round(0.5 + 0.1 * (move - SNAP_FRAME), 3) if rusher else None,
                        "time_to_pressure": 2.4 if rusher and rng.random() < rate else None,
                        "route_ran": route, "separation_at_pass_forward": sep,
                    })
                    tracks.append({"season": season, "game_id": game_id, "play_id": play_id, "nfl_id": p["nfl_id"],
                                   "v": ratio * c, "move": move,
                                   "pass_frame": PASS_FRAME if play_id <= 10 else SHORT_PASS_FRAME})
    plays = pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("game_id").cast(pl.Int64), pl.col("play_id", "nfl_id").cast(pl.Int32))
    return plays, pl.DataFrame(tracks)


def game_tracking(tracks: pl.DataFrame, season: int) -> pl.DataFrame:
    t = tracks.filter(pl.col("season") == season).sort("game_id", "play_id", "nfl_id")
    n, k = t.height, np.arange(TRACK_FRAMES)
    v = t["v"].to_numpy()[:, None]
    move = t["move"].to_numpy()[:, None]
    moving = k[None, :] > move
    x = 10.0 + v * np.clip((k[None, :] - move) * STEP_MS / 1000, 0.0, None)
    s = np.where(moving, v, np.where(k[None, :] == move, v / 2, 0.0))
    starts = np.array([np.datetime64(_game_start(g), "ms") + np.timedelta64(40_000 * p, "ms")
                       for g, p in zip(t["game_id"], t["play_id"])])
    times = starts[:, None] + (k * STEP_MS).astype("timedelta64[ms]")[None, :]
    events = np.full((n, TRACK_FRAMES), None, dtype=object)
    events[:, SNAP_FRAME] = "ball_snap"
    events[np.arange(n), t["pass_frame"].to_numpy()] = "pass_forward"
    rep = lambda col: np.repeat(t[col].to_numpy(), TRACK_FRAMES)
    return pl.DataFrame({
        "game_id": rep("game_id"), "play_id": rep("play_id"), "nfl_id": rep("nfl_id"),
        "time": pl.Series(times.ravel(), dtype=pl.Datetime("ms")),
        "x": x.ravel(), "y": np.full(n * TRACK_FRAMES, 20.0), "s": s.ravel(), "a": np.zeros(n * TRACK_FRAMES),
        "dis": s.ravel() * STEP_MS / 1000, "o": np.full(n * TRACK_FRAMES, 90.0), "dir": np.full(n * TRACK_FRAMES, 90.0),
        "event": pl.Series(events.ravel().tolist(), dtype=pl.String),
    })


def combine_tracking(who: pl.DataFrame) -> pl.DataFrame:
    parts = []
    for p in who.iter_rows(named=True):
        start = dt.datetime(p["draft_year"], 3, 1, 9, 0) + dt.timedelta(minutes=p["nfl_id"] - 3000)
        clips = []
        for attempt in (1, 2):
            n = 50
            i = np.arange(n)
            x = 5.0 + p["combine"] * np.clip((i - 3) * STEP_MS / 1000, 0.0, None)
            clips.append((f"{p['nfl_id']}-40-{attempt}", "FORTY_YARD_DASH", attempt, x, np.full(n, 26.0),
                          start + dt.timedelta(hours=attempt)))
        i = np.arange(40)
        x = np.where(i < 30, 10.0 + 0.01 * np.sin(1.7 * i), 10.0 + 0.3 * (i - 29))
        y = np.where(i < 30, 20.0 + 0.01 * np.cos(1.3 * i), 20.0)
        clips.append((f"{p['nfl_id']}-rest", "SKILL_DRILLS_DB", 1, x, y, start + dt.timedelta(hours=5)))
        for event_id, drill, attempt, x, y, t0 in clips:
            n = len(x)
            parts.append(pl.DataFrame({
                "draft_year": [p["draft_year"]] * n, "event_id": [event_id] * n, "nfl_id": [p["nfl_id"]] * n,
                "entity_type": ["PLAYER"] * n,
                "time": pl.Series([t0 + dt.timedelta(milliseconds=STEP_MS * j) for j in range(n)],
                                  dtype=pl.Datetime("ms")),
                "drill_type": [drill] * n, "drill_name": [drill] * n, "attempt": [attempt] * n,
                "x": np.asarray(x, float), "y": np.asarray(y, float),
            }))
    return pl.concat(parts)


def tables(seed: int = 20271126) -> dict[str, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    who = hf.population(rng)
    plays, tracks = plays_and_tracks(rng, who)
    games = pl.DataFrame([
        {"game_id": g, "game_key": 1000 * s + k, "season": s, "season_type": "REG", "week": k + 1,
         "home_team_abbr": "T0", "visitor_team_abbr": "T1"}
        for s in hf.SEASONS for k, g in enumerate(hf.game_ids(s))])
    out = {
        "players": who.select("nfl_id", display_name=pl.format("Player {}", "nfl_id"), draft_year="draft_year",
                              nfl_position=pl.col("position_group").replace_strict(NFL_POSITION),
                              birth_date="birth"),
        "combine_results": who.select("draft_year", "nfl_id", combine_position="position_group",
                                      combine_height=pl.col("height").round(2),
                                      combine_weight=pl.col("weight").round(0).cast(pl.Int32),
                                      forty=pl.col("forty").round(2), ten_yd_split=pl.col("ten_yd_split").round(2)),
        "combine_tracking": combine_tracking(who),
        "games": games,
        "player_career_successes": who.select("nfl_id"),
        "player_play": plays,
    }
    for season in hf.SEASONS:
        out[f"game_tracking_{season}"] = game_tracking(tracks, season)
    return out


def _as_text(df: pl.DataFrame, spec: schema.TableSpec) -> pl.DataFrame:
    cols = []
    for col in spec.columns:
        if col.name not in df.columns:
            cols.append(pl.lit("NA").alias(col.name))
            continue
        e, dtype = pl.col(col.name), df.schema[col.name]
        if dtype == pl.Boolean:
            yes, no = ("Y", "N") if col.name == "play_nullified_by_penalty" else ("TRUE", "FALSE")
            e = pl.when(e.is_null()).then(pl.lit(None, dtype=pl.String)).when(e).then(pl.lit(yes)).otherwise(pl.lit(no))
        elif dtype == pl.Datetime:
            e = e.dt.strftime("%Y-%m-%dT%H:%M:%S%.3f")
        elif dtype == pl.Date:
            e = e.dt.strftime("%Y-%m-%d")
        else:
            e = e.cast(pl.String)
        cols.append(e.fill_null("" if col.name == "pass_result" else "NA").alias(col.name))
    return df.select(cols)


def write_fixture(out_dir: Path, seed: int = 20271126) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, manifest = {}, []
    for name, df in tables(seed).items():
        spec = schema.TABLES[name]
        path = out_dir / spec.csv
        _as_text(df, spec).write_csv(path, quote_style="necessary")
        counts[spec.csv] = df.height
        manifest.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {spec.csv}\n")
    (out_dir / "MANIFEST.sha256").write_text("".join(sorted(manifest, key=lambda line: line.split()[1])))
    return counts


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python tests/smoke_fixture.py DIR")
    rows = write_fixture(Path(sys.argv[1]))
    print(f"smoke_fixture: wrote {len(rows)} CSV files and MANIFEST.sha256 to {sys.argv[1]}: "
          + ", ".join(f"{k} {v:,}" for k, v in rows.items()))
