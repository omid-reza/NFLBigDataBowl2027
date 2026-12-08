from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import polars as pl

from bdb27 import exposure, getoff, signal, speed
from bdb27 import io as bio
from bdb27._frames import Frame, as_frame, as_lazy, null_string, require
from bdb27.separation import ROUTE, SEPARATION

TRAITS: tuple[str, ...] = ("speed", "getoff", "separation")
DL_GROUP = "DL"
RECEIVER_GROUPS: tuple[str, ...] = ("WR", "TE")

KEYS: tuple[str, ...] = signal.GAME_KEYS
ROW_ORDER: tuple[str, ...] = ("game_id", "play_id", "nfl_id")
CONTEXT: tuple[str, ...] = ("nfl_id", "game_id", "play_id", "season", "draft_year", "experience_year", "age",
                            "position_group", "alignment")
REASON = "exclusion_reason"

NO_TRACKING = "no_tracking"
NO_COMBINE_REFERENCE = "no_combine_reference"
NO_ROUTE = "no_route"
NO_SEPARATION = "no_separation"

REASONS: dict[str, tuple[str, ...]] = {
    "speed": (NO_TRACKING, *signal.REASONS, *speed.REASONS, NO_COMBINE_REFERENCE),
    "getoff": (NO_TRACKING, *signal.REASONS, *getoff.REASONS),
    "separation": (NO_ROUTE, NO_SEPARATION),
}
VALUES: dict[str, tuple[str, ...]] = {
    "speed": ("game_ss05", "combine_ss05", "speed_ratio", "window_type", "window_frames", "window_s"),
    "getoff": ("reaction_s", "accel_part_s", "player_get_off"),
    "separation": (SEPARATION, ROUTE),
}
_CANDIDATE_EXTRA: dict[str, tuple[str, ...]] = {
    "speed": (), "getoff": ("player_get_off",), "separation": (SEPARATION, ROUTE)}

REASON_NOTES: dict[str, str] = {
    NO_TRACKING: "The player has no game-tracking frames on this play.",
    "too_few_frames": "Signal check: the track has fewer than 3 frames.",
    "missing_values": "Signal check: a time or position is missing or not finite.",
    "duplicate_time": "Signal check: two frames share a time.",
    "time_gap": "Signal check: consecutive frames are more than 0.11 s apart.",
    "irregular_spacing": "Signal check: consecutive frames are less than 0.09 s apart.",
    "speed_out_of_range": "Signal check: a speed recomputed from positions lies outside 0 to 13 yd/s, which "
                          "rejects the whole track.",
    "no_snap": "The track has no ball_snap frame, so the play window is undefined.",
    "multiple_snaps": "The track has more than one ball_snap frame.",
    "window_too_short": "Fewer than six frames from the snap to the pass forward (or the end of the track): "
                        "no half-second window.",
    NO_COMBINE_REFERENCE: "The player has no Combine reference C (no valid tracked 40-yard dash), so R = N / C "
                          "is undefined; N is still stored. About 18% of players have no tracked 40.",
    "no_frame_before_snap": "The snap is the first frame of the track, so the speed before the snap is unknown.",
    "moving_at_snap": "The speed at the frame before the snap already reaches the first-movement threshold: the "
                      "player was moving, so first movement is undefined.",
    "no_movement": "The speed never reaches the first-movement threshold after the snap.",
    "short_of_distance": "First movement is found, so the reaction part is kept, but the path never reaches "
                         "2 yards, so the acceleration part is missing.",
    NO_ROUTE: "separation_at_pass_forward is set but route_ran is not, so the play has no route label.",
    NO_SEPARATION: "route_ran is set but separation_at_pass_forward is not: no pass was thrown (a sack or a "
                   "scramble, pass_result S or R).",
}

COMBINE_REASONS: tuple[str, ...] = ("no_tracked_forty", "rejected_by_signal_checks", "no_full_window")
COMBINE_COLUMNS: tuple[str, ...] = (
    "nfl_id", "draft_year", "position_group",
    "combine_ss05", "n_valid_attempts", "ss05_min", "ss05_max", "ss05_range",
    "forty_attempts", "forty_rejected",
    "first_frame_speed_min", "n_start_at_rest", "combine_accel_part_s", "n_getoff_attempts",
    "rest_frames", "rest_speed_p99", "rest_share_below_threshold",
    REASON,
)


@dataclass(frozen=True)
class Measure:
    name: str
    column: str
    statistic: str
    also_eligible: tuple[str, ...] = ()


MEASURES: dict[str, tuple[Measure, ...]] = {
    "speed": (Measure("speed_ratio_p90", "speed_ratio", "p90"),),
    "getoff": (Measure("reaction_s_median", "reaction_s", "median", also_eligible=("short_of_distance",)),
               Measure("accel_part_s_median", "accel_part_s", "median")),
    "separation": (Measure("separation_mean", SEPARATION, "mean"),),
}


def check_trait(trait: str) -> str:
    if trait not in TRAITS:
        raise ValueError(f"unknown trait {trait!r}; known: {list(TRAITS)}")
    return trait


def traits_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "processed" / "traits"


def combine_path(data_dir: Path) -> Path:
    return traits_dir(data_dir) / "combine.parquet"


def game_path(data_dir: Path, trait: str, season: int) -> Path:
    return traits_dir(data_dir) / f"{check_trait(trait)}_{int(season)}.parquet"


def player_season_path(data_dir: Path, trait: str, plays_per_draw: int) -> Path:
    return traits_dir(data_dir) / f"player_season_{check_trait(trait)}_{int(plays_per_draw)}.parquet"


def write_table(table: pl.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    table.write_parquet(tmp, compression="zstd")
    os.replace(tmp, path)
    return path


def read_game_tables(data_dir: Path, trait: str, seasons: Iterable[int]) -> pl.DataFrame:
    paths = [game_path(data_dir, trait, s) for s in seasons]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing game trait tables (run the game_traits experiment first): {missing}")
    return pl.concat([pl.read_parquet(p) for p in paths], how="vertical")


def season_plays(player_play: Frame, games: Frame, players: Frame, combine_results: Frame,
                 season: int) -> pl.LazyFrame:
    plays = bio.regular_season_plays(player_play, games).filter(pl.col("season") == int(season))
    plays = bio.add_player_context(plays, players)
    return (plays.join(bio.position_groups(combine_results), on="nfl_id", how="left")
            .with_columns(alignment=pl.col("lined_up_position")))


def candidate_plays(plays: Frame, trait: str) -> pl.LazyFrame:
    check_trait(trait)
    lf = as_lazy(plays)
    if trait == "getoff":
        lf = getoff.pass_rush_plays(lf).filter(pl.col("position_group") == DL_GROUP)
    elif trait == "separation":
        lf = lf.filter(pl.col("position_group").is_in(list(RECEIVER_GROUPS))
                       & (pl.col(ROUTE).is_not_null() | pl.col(SEPARATION).is_not_null()))
    return lf.select(*CONTEXT, *_CANDIDATE_EXTRA[trait]).sort(list(ROW_ORDER))


def _key_schema(candidates: pl.DataFrame) -> dict[str, pl.DataType]:
    return {k: candidates.schema[k] for k in KEYS}


def _tracking_status(candidates: pl.DataFrame, frames: pl.DataFrame | None
                     ) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    keys = list(KEYS)
    key_schema = _key_schema(candidates)
    if frames is None or frames.height == 0:
        tracked = pl.DataFrame(schema=key_schema)
        rejected = pl.DataFrame(schema={**key_schema, "reason": pl.String})
        accepted = None
    else:
        clean = signal.clean_tracks(frames, keys)
        tracked = frames.select(keys).unique()
        rejected = clean.rejected.select(*keys, "reason")
        accepted = clean.frames if clean.frames.height else None
    status = (candidates
              .join(tracked.with_columns(_tracked=pl.lit(True)), on=keys, how="left")
              .join(rejected.rename({"reason": "_signal_reason"}), on=keys, how="left"))
    return status, accepted


def _first_reason(*more: pl.Expr) -> pl.Expr:
    expr = (pl.when(pl.col("_tracked").is_null()).then(pl.lit(NO_TRACKING))
            .when(pl.col("_signal_reason").is_not_null()).then(pl.col("_signal_reason")))
    for condition, value in zip(more[::2], more[1::2]):
        expr = expr.when(condition).then(value)
    return expr.otherwise(null_string())


def _finish(rows: pl.DataFrame, trait: str) -> pl.DataFrame:
    table = rows.select(*CONTEXT, *VALUES[trait], REASON).sort(list(ROW_ORDER))
    check_eligibility(table, trait)
    return table


def eligible(measure: Measure) -> pl.Expr:
    reason = pl.col(REASON)
    return reason.is_null() | reason.is_in(list(measure.also_eligible))


def check_eligibility(table: pl.DataFrame, trait: str) -> None:
    for m in MEASURES[trait]:
        v = pl.col(m.column)
        finite = (v.is_not_null() & v.is_finite()).fill_null(False)
        bad = table.filter(finite != eligible(m).fill_null(False)).height
        if bad:
            raise RuntimeError(f"{trait}: {bad} rows where {m.column} disagrees with {REASON}")


def speed_rows(candidates: pl.DataFrame, frames: pl.DataFrame | None, reference: pl.DataFrame) -> pl.DataFrame:
    require(candidates, CONTEXT, "speed_rows")
    require(reference, ["nfl_id", "combine_ss05"], "speed_rows")
    keys = list(KEYS)
    status, accepted = _tracking_status(candidates, frames)
    if accepted is None:
        per_track = pl.DataFrame(schema={**_key_schema(candidates), "ss05": pl.Float64, "window_type": pl.String,
                                         "window_frames": pl.Int32, "window_s": pl.Float64,
                                         "_trait_reason": pl.String})
    else:
        per_track = (speed.game_half_second_speed(accepted, keys)
                     .select(*keys, "ss05", "window_type", pl.col("window_frames").cast(pl.Int32), "window_s",
                             pl.col("reason").alias("_trait_reason")))
    ref = reference.select("nfl_id", pl.col("combine_ss05").cast(pl.Float64))
    rows = status.join(per_track, on=keys, how="left").join(ref, on="nfl_id", how="left")
    rows = rows.with_columns(**{REASON: _first_reason(
        pl.col("_trait_reason").is_not_null(), pl.col("_trait_reason"),
        pl.col("combine_ss05").is_null(), pl.lit(NO_COMBINE_REFERENCE))})
    rows = rows.with_columns(
        game_ss05=pl.col("ss05"),
        speed_ratio=pl.when(pl.col(REASON).is_null()).then(pl.col("ss05") / pl.col("combine_ss05")),
    )
    return _finish(rows, "speed")


def getoff_rows(candidates: pl.DataFrame, frames: pl.DataFrame | None, threshold: float) -> pl.DataFrame:
    require(candidates, [*CONTEXT, "player_get_off"], "getoff_rows")
    keys = list(KEYS)
    status, accepted = _tracking_status(candidates, frames)
    if accepted is None:
        per_track = pl.DataFrame(schema={**_key_schema(candidates), "reaction_s": pl.Float64,
                                         "accel_part_s": pl.Float64, "_trait_reason": pl.String})
    else:
        per_track = (getoff.game_getoff(accepted, threshold, keys=keys)
                     .select(*keys, "reaction_s", "accel_part_s", pl.col("reason").alias("_trait_reason")))
    rows = status.join(per_track, on=keys, how="left")
    rows = rows.with_columns(**{REASON: _first_reason(
        pl.col("_trait_reason").is_not_null(), pl.col("_trait_reason"))})
    return _finish(rows, "getoff")


def separation_rows(candidates: pl.DataFrame) -> pl.DataFrame:
    require(candidates, [*CONTEXT, SEPARATION, ROUTE], "separation_rows")
    sep = pl.col(SEPARATION)
    reason = (pl.when(pl.col(ROUTE).is_null()).then(pl.lit(NO_ROUTE))
              .when(sep.is_null() | sep.is_nan()).then(pl.lit(NO_SEPARATION))
              .otherwise(null_string()))
    rows = candidates.with_columns(**{REASON: reason})
    rows = rows.with_columns(**{SEPARATION: pl.when(pl.col(REASON).is_null()).then(sep)})
    return _finish(rows, "separation")


class CombineTables(NamedTuple):
    players: pl.DataFrame
    attempts: pl.DataFrame
    rest: pl.DataFrame


def combine_tables(frames: Frame, players: Frame, threshold: float) -> CombineTables:
    keys = list(signal.COMBINE_KEYS)
    df = as_frame(frames)
    require(df, [*keys, "drill_type", "time", "x", "y"], "combine_tables")
    who = as_frame(players)
    require(who, ["nfl_id", "draft_year", "position_group"], "combine_tables")
    is_forty = pl.col("drill_type") == speed.FORTY_YARD_DASH

    clean = signal.clean_tracks(df.select(*keys, "drill_type", "time", "x", "y"), keys)
    forty = clean.frames.filter(is_forty)
    per_attempt_getoff = getoff.combine_getoff(clean.frames, threshold)
    attempts = (df.filter(is_forty).select(keys).unique()
                .join(clean.rejected.select(*keys, pl.col("reason").alias("signal_reason")), on=keys, how="left")
                .join(speed.half_second_speed(forty, keys).select(*keys, "ss05"), on=keys, how="left")
                .join(forty.sort([*keys, "t"]).group_by(keys).agg(first_frame_speed=pl.col("speed").first()),
                      on=keys, how="left")
                .join(per_attempt_getoff.select(*keys, "accel_part_s", pl.col("reason").alias("getoff_reason")),
                      on=keys, how="left")
                .sort(keys))

    per_player = attempts.group_by("nfl_id").agg(
        forty_attempts=pl.len().cast(pl.Int32),
        forty_rejected=pl.col("signal_reason").is_not_null().sum().cast(pl.Int32),
        ss05_min=pl.col("ss05").min(),
        ss05_max=pl.col("ss05").max(),
        first_frame_speed_min=pl.col("first_frame_speed").min(),
        n_start_at_rest=(pl.col("first_frame_speed") < threshold).sum().cast(pl.Int32),
    )
    reference = speed.combine_reference(clean.frames).select(
        "nfl_id", "combine_ss05", pl.col("n_attempts").cast(pl.Int32).alias("n_valid_attempts"))
    getoff_reference = getoff.combine_getoff_reference(per_attempt_getoff).select(
        "nfl_id", "combine_accel_part_s", pl.col("n_attempts").cast(pl.Int32).alias("n_getoff_attempts"))

    rest = getoff.rest_frames(clean.frames, keys).select(*keys, "drill_type", "speed")
    per_player_rest = rest.group_by("nfl_id").agg(
        rest_frames=pl.len().cast(pl.Int32),
        rest_speed_p99=pl.col("speed").quantile(getoff.THRESHOLD_QUANTILE, interpolation="linear"),
        rest_share_below_threshold=(pl.col("speed") < threshold).mean(),
    )

    counts = ("forty_attempts", "forty_rejected", "n_start_at_rest", "n_valid_attempts", "n_getoff_attempts",
              "rest_frames")
    table = (who.select("nfl_id", "draft_year", "position_group")
             .join(per_player, on="nfl_id", how="left")
             .join(reference, on="nfl_id", how="left")
             .join(getoff_reference, on="nfl_id", how="left")
             .join(per_player_rest, on="nfl_id", how="left")
             .with_columns([pl.col(c).fill_null(0) for c in counts]))
    table = table.with_columns(
        ss05_range=pl.col("ss05_max") - pl.col("ss05_min"),
        **{REASON: pl.when(pl.col("forty_attempts") == 0).then(pl.lit("no_tracked_forty"))
           .when(pl.col("forty_rejected") == pl.col("forty_attempts")).then(pl.lit("rejected_by_signal_checks"))
           .when(pl.col("combine_ss05").is_null()).then(pl.lit("no_full_window"))
           .otherwise(null_string())},
    )
    return CombineTables(players=table.select(list(COMBINE_COLUMNS)).sort("nfl_id"), attempts=attempts, rest=rest)


def player_season(plays: Frame, trait: str, *, plays_per_draw: int, seed: int,
                  n_draws: int = exposure.DEFAULT_DRAWS) -> pl.DataFrame:
    check_trait(trait)
    df = as_frame(plays)
    by = ["nfl_id", "season"]
    measures = MEASURES[trait]
    require(df, [*by, "game_id", "play_id", "draft_year", "experience_year", "position_group",
                 *(m.column for m in measures)], "player_season")
    table = df.group_by(by).agg(
        pl.col("draft_year").first(), pl.col("experience_year").first(), pl.col("position_group").first(),
        n_candidate_plays=pl.len().cast(pl.Int64), n_candidate_games=pl.col("game_id").n_unique().cast(pl.Int64))
    blocks: list[str] = []
    for m in measures:
        v = pl.col(m.column).cast(pl.Float64)
        rows = df.filter(v.is_not_null() & v.is_finite())
        ex = exposure.equal_exposure(rows, m.column, seed=seed, by=by, n_plays=plays_per_draw, n_draws=n_draws,
                                     statistic=m.statistic, order_by=("game_id", "play_id"))
        games = rows.group_by(by).agg(pl.col("game_id").n_unique().cast(pl.Int64).alias(f"{m.name}_n_games"))
        table = (table
                 .join(ex.select(*by, pl.col("stat_mean").alias(m.name), pl.col("stat_sd").alias(f"{m.name}_sd"),
                                 pl.col("n_available").cast(pl.Int64).alias(f"{m.name}_n_plays"),
                                 pl.col("qualified").alias(f"{m.name}_qualified")), on=by, how="left")
                 .join(games, on=by, how="left")
                 .with_columns(pl.col(f"{m.name}_n_plays", f"{m.name}_n_games").fill_null(0),
                               pl.col(f"{m.name}_qualified").fill_null(False)))
        blocks += [m.name, f"{m.name}_sd", f"{m.name}_n_plays", f"{m.name}_n_games", f"{m.name}_qualified"]
    table = table.with_columns(plays_per_draw=pl.lit(int(plays_per_draw), dtype=pl.Int64),
                               n_draws=pl.lit(int(n_draws), dtype=pl.Int64))
    return table.select(*by, "draft_year", "experience_year", "position_group", "n_candidate_plays",
                        "n_candidate_games", *blocks, "plays_per_draw", "n_draws").sort(by)


def qualifying_seasons(table: pl.DataFrame, measure: str) -> pl.DataFrame:
    qualified = f"{measure}_qualified"
    require(table, ["nfl_id", "position_group", qualified], "qualifying_seasons")
    return (table.group_by("nfl_id")
            .agg(pl.col("position_group").first(),
                 n_qualifying_seasons=pl.col(qualified).sum().cast(pl.Int64))
            .sort("nfl_id"))
