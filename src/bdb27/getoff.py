from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from bdb27._frames import Frame, as_frame, as_lazy, null_string, require
from bdb27.io import is_dropback
from bdb27.signal import COMBINE_KEYS, GAME_KEYS

GETOFF_DISTANCE_YDS: float = 2.0
REST_RADIUS_YDS: float = 0.25
REST_HALF_WINDOW_FRAMES: int = 5
THRESHOLD_QUANTILE: float = 0.99
THRESHOLD_CONFIG_KEY = "movement_threshold_yds"

BALL_SNAP = "ball_snap"
FORTY_YARD_DASH = "FORTY_YARD_DASH"

REASONS: tuple[str, ...] = (
    "no_snap", "multiple_snaps", "no_frame_before_snap", "moving_at_snap", "no_movement", "short_of_distance")
COMBINE_REASONS: tuple[str, ...] = ("moving_at_start", "no_movement", "short_of_distance")


def pass_rush_plays(plays: Frame) -> pl.LazyFrame:
    return as_lazy(plays).filter(pl.col("blitzing").fill_null(False) & is_dropback())


def _check_threshold(threshold: float) -> float:
    value = float(threshold)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"the first-movement threshold must be a positive number of yd/s, got {threshold!r}")
    return value


def _movement(
    df: pl.DataFrame,
    keys: list[str],
    start: pl.Expr,
    threshold: float,
    distance: float,
    extra: Mapping[str, pl.Expr] | None = None,
) -> pl.DataFrame:
    t, s, x, y = pl.col("t"), pl.col("speed"), pl.col("x"), pl.col("y")
    df = df.with_columns(_start=start)
    df = df.with_columns(
        _move=t.filter((t > pl.col("_start")) & (s >= threshold)).first().over(keys),
        _step=((x - x.shift(1)) ** 2 + (y - y.shift(1)) ** 2).sqrt().fill_null(0.0).over(keys),
    )
    df = df.with_columns(
        _path=pl.when(t > pl.col("_move")).then(pl.col("_step")).otherwise(0.0).cum_sum().over(keys))
    df = df.with_columns(_path_prev=pl.col("_path").shift(1).over(keys), _t_prev=t.shift(1).over(keys))
    reached = (t > pl.col("_move")) & (pl.col("_path") >= distance)
    crossing = pl.col("_t_prev") + (distance - pl.col("_path_prev")) / (
        pl.col("_path") - pl.col("_path_prev")) * (t - pl.col("_t_prev"))
    return df.group_by(keys, maintain_order=True).agg(
        start_t=pl.col("_start").first(),
        speed_at_start=s.filter(t == pl.col("_start")).first(),
        speed_before_start=s.filter(t < pl.col("_start")).last(),
        move_t=pl.col("_move").first(),
        reach_t=crossing.filter(reached).first(),
        **dict(extra or {}),
    )


def game_getoff(
    frames: Frame,
    threshold: float,
    *,
    keys: Sequence[str] = GAME_KEYS,
    event: str = "event",
    distance: float = GETOFF_DISTANCE_YDS,
) -> pl.DataFrame:
    threshold = _check_threshold(threshold)
    keys = list(keys)
    df = as_frame(frames)
    require(df, [*keys, "t", "x", "y", "speed", event], "game_getoff")
    df = df.sort([*keys, "t"], maintain_order=True)
    is_snap = pl.col(event) == BALL_SNAP
    per = _movement(df, keys, pl.col("t").filter(is_snap).first().over(keys), threshold, distance,
                    {"n_snaps": is_snap.sum()})
    reason = (
        pl.when(pl.col("n_snaps") == 0).then(pl.lit("no_snap"))
        .when(pl.col("n_snaps") > 1).then(pl.lit("multiple_snaps"))
        .when(pl.col("speed_before_start").is_null()).then(pl.lit("no_frame_before_snap"))
        .when(pl.col("speed_before_start") >= threshold).then(pl.lit("moving_at_snap"))
        .when(pl.col("move_t").is_null()).then(pl.lit("no_movement"))
        .when(pl.col("reach_t").is_null()).then(pl.lit("short_of_distance"))
        .otherwise(null_string())
    )
    per = per.with_columns(reason=reason)
    moved = pl.col("reason").is_null() | (pl.col("reason") == "short_of_distance")
    return per.select(
        *keys,
        reaction_s=pl.when(moved).then(pl.col("move_t") - pl.col("start_t")),
        accel_part_s=pl.when(pl.col("reason").is_null()).then(pl.col("reach_t") - pl.col("move_t")),
        snap_t=pl.col("start_t"),
        move_t=pl.col("move_t"),
        reach_t=pl.col("reach_t"),
        reason=pl.col("reason"),
    )


def combine_getoff(
    frames: Frame,
    threshold: float,
    *,
    keys: Sequence[str] = COMBINE_KEYS,
    drill: str = "drill_type",
    drill_type: str = FORTY_YARD_DASH,
    distance: float = GETOFF_DISTANCE_YDS,
) -> pl.DataFrame:
    threshold = _check_threshold(threshold)
    keys = list(keys)
    df = as_frame(frames)
    require(df, [*keys, "t", "x", "y", "speed", drill], "combine_getoff")
    df = df.filter(pl.col(drill) == drill_type).sort([*keys, "t"], maintain_order=True)
    per = _movement(df, keys, pl.col("t").first().over(keys), threshold, distance)
    reason = (
        pl.when(pl.col("speed_at_start") >= threshold).then(pl.lit("moving_at_start"))
        .when(pl.col("move_t").is_null()).then(pl.lit("no_movement"))
        .when(pl.col("reach_t").is_null()).then(pl.lit("short_of_distance"))
        .otherwise(null_string())
    )
    per = per.with_columns(reason=reason)
    return per.select(
        *keys,
        accel_part_s=pl.when(pl.col("reason").is_null()).then(pl.col("reach_t") - pl.col("move_t")),
        move_t=pl.col("move_t"),
        reach_t=pl.col("reach_t"),
        reason=pl.col("reason"),
    )


def combine_getoff_reference(per_attempt: pl.DataFrame, *, player: str = "nfl_id") -> pl.DataFrame:
    require(per_attempt, [player, "accel_part_s"], "combine_getoff_reference")
    return (per_attempt.filter(pl.col("accel_part_s").is_not_null())
            .group_by(player)
            .agg(combine_accel_part_s=pl.col("accel_part_s").mean(), n_attempts=pl.len())
            .sort(player))


def rest_frames(
    frames: Frame,
    keys: Sequence[str] = COMBINE_KEYS,
    *,
    radius: float = REST_RADIUS_YDS,
    half_window: int = REST_HALF_WINDOW_FRAMES,
    x: str = "x",
    y: str = "y",
) -> pl.DataFrame:
    keys = list(keys)
    df = as_frame(frames)
    require(df, [*keys, "t", x, y], "rest_frames")
    df = df.sort([*keys, "t"], maintain_order=True)
    distances = [
        ((pl.col(x).shift(k) - pl.col(x)) ** 2 + (pl.col(y).shift(k) - pl.col(y)) ** 2).sqrt().over(keys)
        for k in [*range(1, half_window + 1), *range(-half_window, 0)]
    ]
    present = pl.all_horizontal([d.is_not_null() for d in distances])
    within = pl.all_horizontal([d <= radius for d in distances])
    return df.filter(present & within)


def movement_threshold(rest_speeds: npt.ArrayLike, quantile: float = THRESHOLD_QUANTILE) -> float:
    s = np.asarray(rest_speeds, dtype=float)
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError("movement_threshold: no finite rest-frame speeds")
    if not 0 < quantile < 1:
        raise ValueError(f"movement_threshold: quantile must be in (0, 1), got {quantile}")
    return float(np.quantile(s, quantile))


def movement_threshold_from_config(config: Mapping[str, Any]) -> float:
    value = config.get(THRESHOLD_CONFIG_KEY)
    if value is None:
        raise ValueError(f"the config has no {THRESHOLD_CONFIG_KEY}; choose it from Combine data first "
                         "(docs/RUNBOOK.md, measurement checks)")
    return _check_threshold(value)
