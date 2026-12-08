from __future__ import annotations

import json
import os
import time
from pathlib import Path

import click
import polars as pl

from bdb27 import cache, schema

REPO = Path(__file__).resolve().parents[1]
GROUPS = ("DB", "DL", "OL", "TE", "WR")
YEARS = (2023, 2024, 2025)
SEASON_TYPES = ("PRE", "REG", "POST")
MIN_PLAYS = 100
MIN_ROUTES = 30

PLAN = {
    "csv_files": 9,
    "size_gb": 2.3,
    "players": 510,
    "player_play_rows": 316_338,
    "combine_drill_attempts": 6_310,
    "games": 1_002,
    "receivers_30_routes": {2023: 36, 2024: 30, 2025: 28},
    "study_route_rows": 38_030,
    "check1_receivers": 40,
    "check2_players": 150,
    "check2_dl": 40,
}


def records(df: pl.DataFrame) -> list[dict]:
    return df.to_dicts()


def pct(part: float, whole: float, digits: int = 1) -> str:
    return f"{100 * part / whole:.{digits}f}%" if whole else "n/a"


def fmt(v) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{int(v):,}" if v.is_integer() else f"{v:,.2f}"
    return "" if v is None else str(v)


def md_table(headers: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(headers) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    out += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(out)


def files_section(data_dir: Path, record: dict) -> dict:
    out = {}
    tracking = cache.scan(cache.TRACKING_DATASET, data_dir)
    for name, spec in schema.TABLES.items():
        cols = [c.name for c in spec.columns]
        lf = cache.scan(name, data_dir) if spec.season is None else tracking.filter(pl.col("season") == spec.season)
        exprs = [pl.len().alias("__rows__")] + [pl.col(c).null_count().alias(c) for c in cols]
        if name == "player_play":
            exprs.append((pl.col("lined_up_position") == "NA").sum().alias("__literal_NA__"))
        res = lf.select(exprs).collect().to_dicts()[0]
        rows = res.pop("__rows__")
        entry = {
            "csv": spec.csv,
            "csv_bytes": record[name]["source_bytes"],
            "csv_rows": record[name]["csv_rows"],
            "csv_physical_lines": record[name].get("csv_physical_lines", record[name]["csv_rows"]),
            "parquet_rows": record[name]["parquet_rows"],
            "scanned_rows": rows,
            "n_columns": len(cols),
            "columns": [
                {"name": c.name, "type": str(c.type), "missing": res[c.name],
                 "missing_rate": res[c.name] / rows if rows else None}
                for c in spec.columns
            ],
        }
        if name == "player_play":
            entry["lined_up_position_literal_NA"] = res["__literal_NA__"]
        out[name] = entry
    return out


def player_groups(data_dir: Path) -> pl.DataFrame:
    players = cache.scan("players", data_dir).collect()
    combine = cache.scan("combine_results", data_dir).select(
        "nfl_id", pl.col("combine_position").alias("group"), pl.col("draft_year").alias("combine_draft_year")
    ).collect()
    return players.join(combine, on="nfl_id", how="left")


def players_section(pg: pl.DataFrame) -> dict:
    by = pg.group_by("draft_year", "group").agg(pl.len().alias("players")).sort("draft_year", "group")
    drafted = pg.group_by("draft_year").agg(
        pl.len().alias("players"),
        pl.col("draft_round").is_not_null().sum().alias("drafted"),
        pl.col("draft_round").is_null().sum().alias("signed_not_drafted"),
    ).sort("draft_year")
    cross = pg.group_by("nfl_position", "group").agg(pl.len().alias("players")).sort("group", "nfl_position")
    return {
        "players": pg.height,
        "by_class_and_group": records(by),
        "drafted_vs_signed_by_class": records(drafted),
        "nfl_position_by_group": records(cross),
        "checks": {
            "players_without_combine_results_row": int(pg["group"].null_count()),
            "draft_year_differs_between_players_and_combine_results": int(
                pg.filter(pl.col("draft_year") != pl.col("combine_draft_year")).height),
            "players_with_draft_year_missing": int(pg["draft_year"].null_count()),
        },
    }


def seasons_section(data_dir: Path, pg: pl.DataFrame) -> dict:
    games = cache.scan("games", data_dir).select("game_id", "season", "season_type")
    pp = (cache.scan("player_play", data_dir)
          .select("game_id", "play_id", "nfl_id", "play_nullified_by_penalty", "route_ran")
          .join(games, on="game_id", how="left").collect())
    dup = int(pp.select(pl.struct("game_id", "play_id", "nfl_id").is_duplicated().sum()).item())
    reg = pp.filter((pl.col("season_type") == "REG") & ~pl.col("play_nullified_by_penalty"))
    per_ps = reg.group_by("nfl_id", "season").agg(pl.len().alias("plays"),
                                                   pl.col("route_ran").is_not_null().sum().alias("routes"))
    per_player = per_ps.group_by("nfl_id").agg(
        pl.len().alias("seasons"),
        (pl.col("plays") >= MIN_PLAYS).sum().alias("seasons_min_plays"),
        (pl.col("routes") >= MIN_ROUTES).sum().alias("seasons_min_routes"),
        pl.col("routes").sum().alias("routes_total"),
    )
    tbl = pg.select("nfl_id", "draft_year", "group").join(per_player, on="nfl_id", how="left").with_columns(
        pl.col("seasons", "seasons_min_plays", "seasons_min_routes", "routes_total").fill_null(0))

    def dist(col: str) -> list[dict]:
        return records(tbl.group_by("draft_year", "group", col).agg(pl.len().alias("players"))
                       .rename({col: "seasons"}).sort("draft_year", "group", "seasons"))

    before_class = reg.join(pg.select("nfl_id", "draft_year"), on="nfl_id", how="left").filter(
        pl.col("season") < pl.col("draft_year")).height
    per_season = per_ps.join(pg.select("nfl_id", "group"), on="nfl_id", how="left").group_by("season", "group").agg(
        pl.len().alias("player_seasons"),
        (pl.col("plays") >= MIN_PLAYS).sum().alias(f"with_{MIN_PLAYS}_plays"),
        pl.col("plays").median().alias("median_plays"),
    ).sort("season", "group")
    receivers = {}
    for groups in (["WR"], ["WR", "TE"]):
        sub = tbl.filter(pl.col("group").is_in(groups))
        receivers["+".join(groups)] = {
            "routes_total_at_least_30": records(sub.filter(pl.col("routes_total") >= MIN_ROUTES)
                                                .group_by("draft_year").agg(pl.len().alias("players")).sort("draft_year")),
            "season_with_at_least_30": records(sub.filter(pl.col("seasons_min_routes") >= 1)
                                               .group_by("draft_year").agg(pl.len().alias("players")).sort("draft_year")),
            "two_seasons_with_at_least_30": records(sub.filter(pl.col("seasons_min_routes") >= 2)
                                                    .group_by("draft_year").agg(pl.len().alias("players")).sort("draft_year")),
        }
    return {
        "definition": "player_play rows in games with season_type REG and play_nullified_by_penalty false",
        "player_play_rows": pp.height,
        "player_play_rows_regular_not_nullified": reg.height,
        "player_play_rows_by_season_type": records(pp.group_by("season_type").agg(pl.len().alias("rows")).sort("season_type")),
        "player_play_rows_nullified": int(pp["play_nullified_by_penalty"].sum()),
        "player_play_rows_without_game": int(pp["season"].null_count()),
        "duplicate_player_play_keys": dup,
        "rows_in_seasons_before_draft_class": before_class,
        "players_by_seasons_with_plays": dist("seasons"),
        f"players_by_seasons_with_{MIN_PLAYS}_plays": dist("seasons_min_plays"),
        "player_seasons_by_season_and_group": records(per_season),
        "route_rows_regular_not_nullified": int(reg["route_ran"].is_not_null().sum()),
        "receivers_with_30_routes": receivers,
    }


def combine_section(data_dir: Path, pg: pl.DataFrame) -> dict:
    ct = cache.scan("combine_tracking", data_dir).select(
        "nfl_id", pl.col("draft_year").alias("year"), "event_id", "drill_type", "drill_name", "entity_type")
    ct = ct.join(pg.select("nfl_id", "group", "draft_year").lazy(), on="nfl_id", how="left").collect()
    per_player = ct.group_by("group", "year", "drill_type", "drill_name", "nfl_id").agg(
        pl.col("event_id").n_unique().alias("attempts"))
    drills = per_player.group_by("group", "year", "drill_type", "drill_name").agg(
        pl.len().alias("players"),
        pl.col("attempts").sum().alias("attempts"),
        pl.col("attempts").mean().alias("attempts_per_player_mean"),
        pl.col("attempts").min().alias("attempts_per_player_min"),
        pl.col("attempts").max().alias("attempts_per_player_max"),
    ).sort("drill_type", "drill_name", "group", "year")
    by_type = ct.group_by("drill_type").agg(pl.col("event_id").n_unique().alias("attempts"),
                                            pl.col("nfl_id").n_unique().alias("players")).sort("drill_type")
    by_year = ct.group_by("year").agg(pl.col("event_id").n_unique().alias("attempts"),
                                      pl.col("nfl_id").n_unique().alias("players")).sort("year")
    ev = ct.group_by("event_id").agg(pl.col("nfl_id").n_unique().alias("ids"),
                                     pl.col("drill_name").n_unique().alias("names"))
    forty = (per_player.filter(pl.col("drill_type") == "FORTY_YARD_DASH")
             .group_by("group", "year").agg(pl.col("nfl_id").n_unique().alias("players_with_tracked_40")))
    class_size = pg.group_by("group", pl.col("draft_year").alias("year")).agg(pl.len().alias("players"))
    forty = class_size.join(forty, on=["group", "year"], how="left").with_columns(
        pl.col("players_with_tracked_40").fill_null(0)).sort("group", "year")
    return {
        "rows": ct.height,
        "attempts": int(ct["event_id"].n_unique()),
        "players": int(ct["nfl_id"].n_unique()),
        "drill_names": int(ct["drill_name"].n_unique()),
        "drill_types": int(ct["drill_type"].n_unique()),
        "rows_by_entity_type": records(ct.group_by("entity_type").agg(pl.len().alias("rows")).sort("entity_type")),
        "by_drill_type": records(by_type),
        "by_year": records(by_year),
        "drills": records(drills),
        "players_with_tracked_forty": records(forty),
        "checks": {
            "attempts_with_more_than_one_player": int(ev.filter(pl.col("ids") > 1).height),
            "attempts_with_more_than_one_drill_name": int(ev.filter(pl.col("names") > 1).height),
            "rows_whose_year_differs_from_draft_class": int(ct.filter(pl.col("year") != pl.col("draft_year")).height),
            "rows_without_position_group": int(ct["group"].null_count()),
        },
    }


def events_section(data_dir: Path) -> dict:
    games = cache.scan("games", data_dir).select("game_id", "season_type")
    trk = cache.scan(cache.TRACKING_DATASET, data_dir).select(
        "season", "game_id", "play_id", "nfl_id", "time", "event", "a")
    plays = (trk.group_by("season", "game_id", "play_id").agg(
        pl.col("time").filter(pl.col("event") == "ball_snap").n_unique().alias("snap"),
        pl.col("time").filter(pl.col("event") == "pass_forward").n_unique().alias("pass_forward"),
        pl.col("nfl_id").n_unique().alias("players"),
    ).join(games, on="game_id", how="left").collect())
    tracks = trk.group_by("season", "game_id", "play_id", "nfl_id").agg(
        (pl.col("event") == "ball_snap").sum().alias("snap"),
        (pl.col("event") == "pass_forward").sum().alias("pass_forward"),
    ).collect()

    def summary(df: pl.DataFrame, keys: list[str]) -> list[dict]:
        return records(df.group_by(keys).agg(
            pl.len().alias("total"),
            (pl.col("snap") == 1).sum().alias("one_snap"),
            (pl.col("pass_forward") == 1).sum().alias("one_pass_forward"),
            ((pl.col("snap") == 1) & (pl.col("pass_forward") == 1)).sum().alias("one_of_each"),
            (pl.col("snap") == 0).sum().alias("no_snap"),
            (pl.col("snap") >= 2).sum().alias("several_snaps"),
            (pl.col("pass_forward") == 0).sum().alias("no_pass_forward"),
            (pl.col("pass_forward") >= 2).sum().alias("several_pass_forwards"),
        ).sort(keys))

    names = trk.group_by("season", "event").agg(
        pl.len().alias("rows"), pl.struct("game_id", "play_id").n_unique().alias("plays")).collect()
    signal = trk.group_by("season").agg(
        pl.len().alias("rows"), pl.col("a").min().alias("a_min"), pl.col("a").max().alias("a_max"),
        (pl.col("a") < 0).sum().alias("a_negative_rows"),
        pl.col("nfl_id").n_unique().alias("players"),
        pl.struct("game_id", "play_id").n_unique().alias("plays"),
        pl.col("game_id").n_unique().alias("games"),
    ).sort("season").collect()
    both = plays.filter((pl.col("snap") == 1) & (pl.col("pass_forward") == 1)).height
    return {
        "unit": "a play is one (game_id, play_id) in game tracking; an event is counted once per distinct frame time",
        "plays": plays.height,
        "plays_with_one_snap_and_one_pass_forward": both,
        "plays_by_season": summary(plays, ["season"]),
        "plays_by_season_and_type": summary(plays, ["season", "season_type"]),
        "player_tracks_by_season": summary(tracks, ["season"]),
        "event_names": records(names.sort("season", "event", nulls_last=True)),
        "tracking_by_season": records(signal),
    }


def games_section(data_dir: Path) -> dict:
    games = cache.scan("games", data_dir).collect()
    by = games.group_by("season", "season_type").agg(
        pl.len().alias("games"), pl.col("week").min().alias("week_min"), pl.col("week").max().alias("week_max"))
    trk_games = cache.scan(cache.TRACKING_DATASET, data_dir).select("season", "game_id").unique().collect()
    trk_games = trk_games.join(games.select("game_id", pl.col("season").alias("games_season"), "season_type"),
                               on="game_id", how="left")
    pp_games = cache.scan("player_play", data_dir).select("game_id").unique().collect()
    teams = set(games["home_team_abbr"].to_list()) | set(games["visitor_team_abbr"].to_list())
    return {
        "games": games.height,
        "by_season_and_type": records(by.sort("season", "season_type")),
        "tracking_games_by_season_and_type": records(
            trk_games.group_by("season", "season_type").agg(pl.len().alias("games")).sort("season", "season_type")),
        "tracking_games_missing_from_games_csv": int(trk_games["games_season"].null_count()),
        "tracking_games_in_another_season_file": int(
            trk_games.filter(pl.col("games_season") != pl.col("season")).height),
        "games_without_tracking": int(games.join(trk_games, on="game_id", how="anti").height),
        "games_without_player_play": int(games.join(pp_games, on="game_id", how="anti").height),
        "team_abbreviations": len(teams),
        "both_LA_and_LAR": "LA" in teams and "LAR" in teams,
    }


def coverage_section(data_dir: Path) -> dict:
    games = cache.scan("games", data_dir).select("game_id", "season", "season_type")
    pp = (cache.scan("player_play", data_dir).select("game_id", "play_id", "nfl_id", "play_nullified_by_penalty")
          .join(games, on="game_id", how="left")
          .filter((pl.col("season_type") == "REG") & ~pl.col("play_nullified_by_penalty")))
    tracked = cache.scan(cache.TRACKING_DATASET, data_dir).select("game_id", "play_id", "nfl_id").unique()
    tracked = tracked.with_columns(pl.lit(True).alias("tracked"))
    joined = pp.join(tracked, on=["game_id", "play_id", "nfl_id"], how="left").collect()
    return {"regular_not_nullified_rows_with_tracking": records(
        joined.group_by("season").agg(pl.len().alias("rows"), pl.col("tracked").is_not_null().sum().alias("with_tracking"))
        .sort("season"))}


def differences(a: dict) -> list[dict]:
    files, pl_, ss, cb, gm, ev = a["files"], a["players"], a["seasons"], a["combine"], a["games"], a["events"]
    total_bytes = sum(f["csv_bytes"] for f in files.values())
    pp = files["player_play"]
    by_class = {r["draft_year"]: r["players"] for r in pl_["drafted_vs_signed_by_class"]}
    signed = {r["draft_year"]: r["signed_not_drafted"] for r in pl_["drafted_vs_signed_by_class"]}
    gtype = {}
    for r in gm["by_season_and_type"]:
        gtype.setdefault(r["season_type"], {})[r["season"]] = r["games"]
    pre = gtype.get("PRE", {})
    wr = {r["draft_year"]: r["players"] for r in ss["receivers_with_30_routes"]["WR"]["routes_total_at_least_30"]}
    wr_season = {r["draft_year"]: r["players"] for r in ss["receivers_with_30_routes"]["WR"]["season_with_at_least_30"]}
    wrte = {r["draft_year"]: r["players"] for r in ss["receivers_with_30_routes"]["WR+TE"]["routes_total_at_least_30"]}
    plan_wr = PLAN["receivers_30_routes"]
    groups = sorted({r["group"] for r in pl_["by_class_and_group"] if r["group"]})
    tracking_rows = {r["season"]: r for r in ev["tracking_by_season"]}
    neg = {s: r["a_negative_rows"] for s, r in tracking_rows.items()}
    two_seasons = [r for r in ss[f"players_by_seasons_with_{MIN_PLAYS}_plays"] if r["seasons"] >= 2]
    two_by_class = {y: sum(r["players"] for r in two_seasons if r["draft_year"] == y) for y in YEARS}
    two_dl = sum(r["players"] for r in two_seasons if r["group"] == "DL")
    dl_positions = sorted({r["nfl_position"] for r in pl_["nfl_position_by_group"] if r["group"] == "DL"})
    rec_two = {g: {r["draft_year"]: r["players"] for r in ss["receivers_with_30_routes"][g]["two_seasons_with_at_least_30"]}
               for g in ("WR", "WR+TE")}

    def classes(d: dict) -> str:
        return ", ".join(f"{y}: {d.get(y, 0)}" for y in YEARS)

    rows = [
        {"item": "CSV files and size", "plan": f"{PLAN['csv_files']} files, about {PLAN['size_gb']} GB",
         "audit": f"{len(files)} files, {total_bytes:,} bytes ({total_bytes / 1e9:.2f} GB)",
         "status": "matches" if len(files) == PLAN["csv_files"] and abs(total_bytes / 1e9 - PLAN["size_gb"]) < 0.1 else "differs"},
        {"item": "Prospects", "plan": f"{PLAN['players']} drafted or signed 2023-2025; class sizes not given",
         "audit": f"{pl_['players']} ({classes(by_class)})",
         "status": "matches" if pl_["players"] == PLAN["players"] else "differs"},
        {"item": "Signed rather than drafted (Q8)", "plan": "how draft_year is set is [open]",
         "audit": f"{sum(signed.values())} players have no draft round or pick ({classes(signed)}); "
                  f"draft_year is missing for {pl_['checks']['players_with_draft_year_missing']}",
         "status": "new information"},
        {"item": "player_play.csv rows", "plan": f"{PLAN['player_play_rows']:,}",
         "audit": f"{pp['csv_rows']:,} records ({pp['csv_physical_lines']:,} physical lines: "
                  f"some play descriptions hold line breaks)",
         "status": "matches" if pp["csv_rows"] == PLAN["player_play_rows"] else
                   f"differs by {pp['csv_rows'] - PLAN['player_play_rows']:+,} "
                   f"({100 * (pp['csv_rows'] - PLAN['player_play_rows']) / PLAN['player_play_rows']:+.2f}%)"},
        {"item": "Combine drill attempts", "plan": f"{PLAN['combine_drill_attempts']:,}",
         "audit": f"{cb['attempts']:,} distinct event_id in combine_tracking.csv ({cb['rows']:,} rows)",
         "status": "matches" if cb["attempts"] == PLAN["combine_drill_attempts"] else
                   f"differs by {cb['attempts'] - PLAN['combine_drill_attempts']:+,}"},
        {"item": "Games", "plan": f"{PLAN['games']:,}", "audit": f"{gm['games']:,}",
         "status": "matches" if gm["games"] == PLAN["games"] else f"differs by {gm['games'] - PLAN['games']:+,}"},
        {"item": "Pre-season games", "plan": "Step 1 keeps regular-season plays; the marking field was [open] (Q12)",
         "audit": (f"present: {sum(pre.values())} PRE games ({classes(pre)}), "
                   f"{sum(gtype.get('POST', {}).values())} POST, {sum(gtype.get('REG', {}).values())} REG; "
                   "games.season_type marks them") if pre else "absent",
         "status": "present: filter on games.season_type == 'REG'" if pre else "absent"},
        {"item": "Receivers with at least 30 routes (study [13])",
         "plan": f"{sum(plan_wr.values())} ({classes(plan_wr)})",
         "audit": f"WR, 30+ regular-season routes over all seasons: {sum(wr.values())} ({classes(wr)}); "
                  f"WR with 30+ in one season: {sum(wr_season.values())} ({classes(wr_season)}); "
                  f"WR and TE over all seasons: {sum(wrte.values())} ({classes(wrte)})",
         "status": "approximate: the study's route filters are not in this repository (Q13)"},
        {"item": "Route rows (study [13])", "plan": f"{PLAN['study_route_rows']:,} in the study's route file",
         "audit": f"{ss['route_rows_regular_not_nullified']:,} player_play rows with route_ran in regular-season, "
                  "not-nullified plays",
         "status": "for reference (different source and filters)"},
        {"item": "Go/no-go check 1, early read",
         "plan": f"at least {PLAN['check1_receivers']} receivers with {MIN_ROUTES}+ routes in each of two seasons "
                 "[proposed]; fallback: 20 routes",
         "audit": f"WR with {MIN_ROUTES}+ regular-season routes in two or more seasons: {sum(rec_two['WR'].values())} "
                  f"({classes(rec_two['WR'])}); WR and TE: {sum(rec_two['WR+TE'].values())}",
         "status": ("meets" if sum(rec_two["WR+TE"].values()) >= PLAN["check1_receivers"] else "below") +
                   f" {PLAN['check1_receivers']} with TE included; " +
                   ("meets" if sum(rec_two["WR"].values()) >= PLAN["check1_receivers"] else "below") +
                   " with WR only. Counted from player_play, not from the study's route file"},
        {"item": "Go/no-go check 2, early read",
         "plan": f"at least {PLAN['check2_players']} players, {PLAN['check2_dl']} of them defensive linemen, with "
                 f"{MIN_PLAYS}+ sampled plays in each of two seasons [proposed]",
         "audit": f"{sum(two_by_class.values())} players with {MIN_PLAYS}+ regular-season plays in two or more seasons "
                  f"({classes(two_by_class)}); DL group ({', '.join(dl_positions)}): {two_dl}",
         "status": ("below" if sum(two_by_class.values()) < PLAN["check2_players"] else "meets") +
                   f" {PLAN['check2_players']}; " + ("below" if two_dl < PLAN["check2_dl"] else "meets") +
                   f" {PLAN['check2_dl']}. All plays count here; a trait's eligible plays (pass rushes for T2) are fewer"},
        {"item": "Position groups (Q5)", "plan": "\"all five position groups\", not named",
         "audit": f"combine_results.combine_position has {len(groups)} levels: {', '.join(groups)}",
         "status": "five groups" if len(groups) == 5 else f"{len(groups)} groups"},
        {"item": "Named fields (section 3)", "plan": "which file holds blitzing, player_get_off, time_to_pressure, "
                                                     "route_ran, separation_at_pass_forward was [open]",
         "audit": "all five are columns of player_play.csv; season is in games.csv; draft_year and birth_date in "
                  "players.csv; ball_snap is a value of game tracking's event column",
         "status": "settled"},
        {"item": "Frame index in game tracking", "plan": "10 Hz frames (spec section 3)",
         "audit": "no frame_id or season column: frames are keyed by time, the season by the file (and games.csv)",
         "status": "differs: order frames by time"},
        {"item": "Acceleration a in game tracking", "plan": "Step 2 derives signed acceleration from speed",
         "audit": "; ".join(f"{s}: min {tracking_rows[s]['a_min']:.2f}, {neg[s]:,} negative rows" for s in sorted(neg)),
         "status": "differs between seasons" if len({n > 0 for n in neg.values()}) > 1 else "consistent"},
    ]
    return rows


def render(a: dict) -> str:
    L: list[str] = []
    add = L.append
    meta = a["meta"]
    ev, ss, pl_, cb, gm, files = a["events"], a["seasons"], a["players"], a["combine"], a["games"], a["files"]
    add("# Data audit")
    add("")
    add(f"Generated by `src/audit.py` on {meta['generated']} (Slurm job {meta['job_id']}), from the Parquet cache "
        f"built from the download recorded in `data/original/MANIFEST.sha256`. **Counts and aggregates only**: no "
        f"rows of the competition data appear here. Do not edit by hand; change `src/audit.py` and re-run "
        f"`scripts/slurm/03_audit.sbatch`. Every number is also in `outputs/audit/audit.json`.")
    add("")
    add("Definitions used throughout:")
    add("")
    add("- **Draft class** is `players.draft_year`. **Position group** is `combine_results.combine_position` "
        f"({', '.join(GROUPS)}).")
    add("- **Regular-season play**: a `player_play` row whose game has `games.season_type == 'REG'` and whose "
        "`play_nullified_by_penalty` is false (spec Step 1).")
    add("- **Missing** means null in the cache: `NA` and empty fields in the CSV, except `NA` in "
        "`player_play.lined_up_position`, which is a value.")
    add("")

    tracking_total = sum(r["rows"] for r in ev["tracking_by_season"])
    add("## Headline numbers")
    add("")
    by_class = {r["draft_year"]: r["players"] for r in pl_["drafted_vs_signed_by_class"]}
    head = [
        ["CSV files", len(files)],
        ["Players (prospects)", pl_["players"]],
        *[[f"Draft class {y}", by_class.get(y, 0)] for y in YEARS],
        ["Games", gm["games"]],
        ["player_play rows", files["player_play"]["csv_rows"]],
        ["player_play rows, regular season, not nullified", ss["player_play_rows_regular_not_nullified"]],
        ["Combine drill attempts (distinct event_id)", cb["attempts"]],
        ["Combine tracking rows", cb["rows"]],
        ["Game tracking rows (three seasons)", tracking_total],
        ["Tracked plays", ev["plays"]],
        ["Tracked plays with exactly one ball_snap and one pass_forward", ev["plays_with_one_snap_and_one_pass_forward"]],
    ]
    add(md_table(["Quantity", "Count"], head))
    add("")

    add("## 1. Files: rows, columns and missing rates")
    add("")
    rows = []
    for name, f in files.items():
        rows.append([f["csv"], f["csv_bytes"], f["csv_rows"], f["parquet_rows"],
                     "yes" if f["csv_rows"] == f["parquet_rows"] == f["scanned_rows"] else "NO", f["n_columns"]])
    add(md_table(["File", "Bytes", "CSV rows", "Parquet rows", "Equal", "Columns"], rows))
    add("")
    add(f"`player_play.csv` has {files['player_play']['csv_physical_lines']:,} physical lines for "
        f"{files['player_play']['csv_rows']:,} records, because some quoted play descriptions contain line breaks; "
        f"its CSV row count is the number of records. `lined_up_position` holds the literal value `NA` in "
        f"{files['player_play']['lined_up_position_literal_NA']:,} rows, kept as a value.")
    add("")
    for name, f in files.items():
        add(f"### {f['csv']}")
        add("")
        add(md_table(["Column", "Type", "Missing", "Missing rate"],
                     [[c["name"], f"`{c['type']}`", c["missing"], pct(c["missing"], f["scanned_rows"], 2)]
                      for c in f["columns"]], align="llrr"))
        add("")

    add("## 2. Players per draft class and position group")
    add("")
    grid = {(r["draft_year"], r["group"]): r["players"] for r in pl_["by_class_and_group"]}
    rows = [[g, *[grid.get((y, g), 0) for y in YEARS], sum(grid.get((y, g), 0) for y in YEARS)] for g in GROUPS]
    rows.append(["All", *[sum(grid.get((y, g), 0) for g in GROUPS) for y in YEARS], pl_["players"]])
    add(md_table(["Group", *map(str, YEARS), "All"], rows))
    add("")
    add(md_table(["Class", "Players", "Drafted", "Signed, not drafted"],
                 [[str(r["draft_year"]), r["players"], r["drafted"], r["signed_not_drafted"]]
                  for r in pl_["drafted_vs_signed_by_class"]]))
    add("")
    add("NFL position (`players.nfl_position`) within each position group:")
    add("")
    cross: dict[str, list[str]] = {}
    for r in pl_["nfl_position_by_group"]:
        cross.setdefault(r["group"] or "none", []).append(f"{r['nfl_position']} {r['players']}")
    add(md_table(["Group", "NFL positions (players)"], [[g, ", ".join(v)] for g, v in sorted(cross.items())], align="ll"))
    add("")
    c = pl_["checks"]
    add(f"Checks: players without a `combine_results` row: {c['players_without_combine_results_row']}; "
        f"`draft_year` differs between `players` and `combine_results`: "
        f"{c['draft_year_differs_between_players_and_combine_results']}; `draft_year` missing: "
        f"{c['players_with_draft_year_missing']}.")
    add("")

    add("## 3. Players with regular-season plays in one, two and three seasons")
    add("")
    add(f"Seasons in which the player has at least one regular-season play ({ss['definition']}). The 2025 class can "
        "only have one season and the 2024 class two.")
    add("")
    for key, title in (("players_by_seasons_with_plays", "at least one play"),
                       (f"players_by_seasons_with_{MIN_PLAYS}_plays", f"at least {MIN_PLAYS} plays (the proposed equal-exposure draw)")):
        grid = {(r["draft_year"], r["group"], r["seasons"]): r["players"] for r in ss[key]}
        add(f"Seasons with {title}:")
        add("")
        rows = []
        for y in YEARS:
            for g in GROUPS:
                counts = [grid.get((y, g, k), 0) for k in range(4)]
                rows.append([str(y), g, *counts, sum(counts)])
            counts = [sum(grid.get((y, g, k), 0) for g in GROUPS) for k in range(4)]
            rows.append([str(y), "All", *counts, sum(counts)])
        add(md_table(["Class", "Group", "0 seasons", "1 season", "2 seasons", "3 seasons", "Players"], rows, align="llrrrrr"))
        add("")
    add(md_table(["Season", "Group", "Player-seasons", f"With {MIN_PLAYS}+ plays", "Median plays"],
                 [[str(r["season"]), r["group"], r["player_seasons"], r[f"with_{MIN_PLAYS}_plays"], r["median_plays"]]
                  for r in ss["player_seasons_by_season_and_group"]], align="llrrr"))
    add("")
    st = {r["season_type"]: r["rows"] for r in ss["player_play_rows_by_season_type"]}
    add(f"`player_play` rows by season type: " + ", ".join(f"{k} {v:,}" for k, v in st.items()) +
        f"; nullified by a penalty: {ss['player_play_rows_nullified']:,}; regular season and not nullified: "
        f"{ss['player_play_rows_regular_not_nullified']:,}. Checks: duplicated (game_id, play_id, nfl_id) keys: "
        f"{ss['duplicate_player_play_keys']}; rows whose game is not in `games.csv`: "
        f"{ss['player_play_rows_without_game']}; regular-season rows in a season before the player's draft class: "
        f"{ss['rows_in_seasons_before_draft_class']}.")
    add("")
    cov = a["coverage"]["regular_not_nullified_rows_with_tracking"]
    add("Regular-season, not-nullified `player_play` rows that have game-tracking frames for the same player: " +
        "; ".join(f"{r['season']}: {r['with_tracking']:,} of {r['rows']:,} ({pct(r['with_tracking'], r['rows'])})"
                  for r in cov) + ".")
    add("")

    add("## 4. Combine drills per position group and year")
    add("")
    add(f"`combine_tracking.csv`: {cb['rows']:,} rows, {cb['attempts']:,} drill attempts (distinct `event_id`), "
        f"{cb['players']:,} players, {cb['drill_types']} drill types, {cb['drill_names']} drill names. Year is the "
        f"file's `draft_year` (the Combine precedes the draft). Rows by entity: " +
        ", ".join(f"{r['entity_type']} {r['rows']:,}" for r in cb["rows_by_entity_type"]) + ".")
    add("")
    add(md_table(["Drill type", "Attempts", "Players"], [[r["drill_type"], r["attempts"], r["players"]] for r in cb["by_drill_type"]]))
    add("")
    add("Every drill name, with the players who ran it and attempts per player as mean (min to max):")
    add("")
    grid = {(r["drill_type"], r["drill_name"], r["group"], r["year"]): r for r in cb["drills"]}
    keys = sorted({(r["drill_type"], r["drill_name"], r["group"]) for r in cb["drills"]}, key=lambda k: tuple(map(str, k)))
    rows = []
    for dtype, dname, g in keys:
        cells = []
        for y in YEARS:
            r = grid.get((dtype, dname, g, y))
            cells.append(f"{r['players']} / {r['attempts_per_player_mean']:.1f} ({r['attempts_per_player_min']}-"
                         f"{r['attempts_per_player_max']})" if r else "")
        rows.append([dtype, dname, g, *cells])
    add(md_table(["Drill type", "Drill name", "Group", *[f"{y}: players / attempts per player" for y in YEARS]],
                 rows, align="lll" + "r" * len(YEARS)))
    add("")
    add("Players with at least one tracked 40-yard dash (needed for T1), out of the group's class size:")
    add("")
    grid = {(r["group"], r["year"]): r for r in cb["players_with_tracked_forty"]}
    add(md_table(["Group", *map(str, YEARS)],
                 [[g, *[f"{grid[(g, y)]['players_with_tracked_40']} of {grid[(g, y)]['players']}" if (g, y) in grid else ""
                        for y in YEARS]] for g in GROUPS]))
    add("")
    c = cb["checks"]
    add(f"Checks: attempts with more than one player: {c['attempts_with_more_than_one_player']}; with more than "
        f"one drill name: {c['attempts_with_more_than_one_drill_name']}; rows whose year differs from the player's "
        f"draft class: {c['rows_whose_year_differs_from_draft_class']}; rows without a position group: "
        f"{c['rows_without_position_group']}.")
    add("")

    add("## 5. Snap and pass-forward events in game tracking")
    add("")
    add(f"A play is a `(game_id, play_id)` in game tracking; an event counts once per distinct frame time on the play "
        f"(every tracked player's row carries the tag). {ev['plays']:,} tracked plays; "
        f"**{ev['plays_with_one_snap_and_one_pass_forward']:,}** have exactly one `ball_snap` and exactly one "
        f"`pass_forward`.")
    add("")
    hdr = ["Total", "1 snap", "1 pass_forward", "1 of each", "0 snaps", "2+ snaps", "0 pass_forward", "2+ pass_forward"]
    keys = ["total", "one_snap", "one_pass_forward", "one_of_each", "no_snap", "several_snaps", "no_pass_forward",
            "several_pass_forwards"]
    add(md_table(["Season", "Type", *hdr], [[str(r["season"]), r["season_type"], *[r[k] for k in keys]]
                                            for r in ev["plays_by_season_and_type"]], align="ll" + "r" * len(hdr)))
    add("")
    add("The same per player track (one player on one play, counting tagged rows):")
    add("")
    add(md_table(["Season", *hdr], [[str(r["season"]), *[r[k] for k in keys]] for r in ev["player_tracks_by_season"]]))
    add("")
    add("Game tracking by season:")
    add("")
    add(md_table(["Season", "Rows", "Players", "Games", "Plays", "Min a", "Max a", "Rows with a < 0"],
                 [[str(r["season"]), r["rows"], r["players"], r["games"], r["plays"], r["a_min"], r["a_max"], r["a_negative_rows"]]
                  for r in ev["tracking_by_season"]]))
    add("")
    add("Event tags (rows, and plays carrying the tag), by season:")
    add("")
    grid = {(r["event"], r["season"]): r for r in ev["event_names"]}
    names = sorted({r["event"] for r in ev["event_names"] if r["event"] is not None})
    rows = [[n, *[f"{grid[(n, y)]['rows']:,} / {grid[(n, y)]['plays']:,}" if (n, y) in grid else "" for y in YEARS]] for n in names]
    rows.append(["(none)", *[f"{grid[(None, y)]['rows']:,} rows" if (None, y) in grid else "" for y in YEARS]])
    add(md_table(["Event", *[f"{y}: rows / plays" for y in YEARS]], rows))
    add("")

    add("## 6. Games")
    add("")
    add(md_table(["Season", "Type", "Games", "Weeks"],
                 [[str(r["season"]), r["season_type"], r["games"], f"{r['week_min']}-{r['week_max']}"] for r in gm["by_season_and_type"]],
                 align="llrr"))
    add("")
    tg = {(r["season"], r["season_type"]): r["games"] for r in gm["tracking_games_by_season_and_type"]}
    add("Games with game tracking: " + "; ".join(
        f"{y}: " + ", ".join(f"{t} {tg.get((y, t), 0)}" for t in SEASON_TYPES) for y in YEARS) +
        f". Checks: tracked games missing from `games.csv`: {gm['tracking_games_missing_from_games_csv']}; "
        f"tracked games filed under another season: {gm['tracking_games_in_another_season_file']}; games without "
        f"tracking: {gm['games_without_tracking']}; games without `player_play` rows: "
        f"{gm['games_without_player_play']}. Team abbreviations: {gm['team_abbreviations']}"
        + (" (the Rams appear as both `LA` and `LAR`)." if gm["both_LA_and_LAR"] else "."))
    add("")

    add("## Differences from the plan")
    add("")
    add("Compared with `docs/PROJECT_SPEC.md` (drawn from `Proposal.pdf`).")
    add("")
    add(md_table(["Item", "Plan", "Audit", "Status"], [[d["item"], d["plan"], d["audit"], d["status"]] for d in a["differences"]],
                 align="llll"))
    add("")
    return "\n".join(L)


@click.command()
@click.option("--data_dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="data root (default: $DATA_DIR)")
@click.option("--output_json", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="default: $OUTPUT_DIR/audit/audit.json")
@click.option("--output_md", type=click.Path(path_type=Path, dir_okay=False), default=REPO / "docs" / "DATA_AUDIT.md",
              show_default=True)
def main(data_dir: Path | None, output_json: Path | None, output_md: Path) -> None:
    data_dir = data_dir or cache.default_data_dir()
    output_json = output_json or Path(os.environ.get("OUTPUT_DIR", REPO / "outputs")) / "audit" / "audit.json"
    t0 = time.time()
    record = cache.load_build_record(data_dir)
    pg = player_groups(data_dir)
    audit = {
        "meta": {"generated": time.strftime("%Y-%m-%d %H:%M %Z"), "job_id": os.environ.get("SLURM_JOB_ID", "none"),
                 "data_dir": str(data_dir)},
        "plan": {k: v for k, v in PLAN.items()},
        "files": files_section(data_dir, record),
        "players": players_section(pg),
        "seasons": seasons_section(data_dir, pg),
        "combine": combine_section(data_dir, pg),
        "events": events_section(data_dir),
        "games": games_section(data_dir),
        "coverage": coverage_section(data_dir),
    }
    audit["differences"] = differences(audit)
    audit["meta"]["seconds"] = round(time.time() - t0, 1)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(audit, indent=1, default=str))
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render(audit))
    print(f"audit: wrote {output_json} and {output_md} in {audit['meta']['seconds']} s")
    for d in audit["differences"]:
        print(f"  {d['item']}: plan {d['plan']} | audit {d['audit']} | {d['status']}")


if __name__ == "__main__":
    main()
