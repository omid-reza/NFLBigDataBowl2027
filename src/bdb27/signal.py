from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import polars as pl

from bdb27._frames import Frame, as_frame, null_string, require

FRAME_INTERVAL_S: float = 0.1
SPACING_TOLERANCE_S: float = 0.01
SPEED_MIN_YDS: float = 0.0
SPEED_MAX_YDS: float = 13.0
SMOOTHING_FRAMES: int = 3
MIN_FRAMES: int = 3

GAME_KEYS: tuple[str, ...] = ("game_id", "play_id", "nfl_id")
COMBINE_KEYS: tuple[str, ...] = ("nfl_id", "event_id")
DERIVED: tuple[str, ...] = ("t", "speed", "accel", "heading")

REASONS: tuple[str, ...] = (
    "too_few_frames",
    "missing_values",
    "duplicate_time",
    "time_gap",
    "irregular_spacing",
    "speed_out_of_range",
)

_TEMP: tuple[str, ...] = ("_ms", "_dt", "_vx", "_vy", "_smooth", "_reason")


class CleanTracks(NamedTuple):
    frames: pl.DataFrame
    rejected: pl.DataFrame


def sort_frames(frames: Frame, keys: Sequence[str], time: str = "time") -> pl.DataFrame:
    df = as_frame(frames)
    require(df, [*keys, time], "sort_frames")
    return df.sort([*keys, time], nulls_last=True, maintain_order=True)


def clean_tracks(
    frames: Frame,
    keys: Sequence[str],
    *,
    time: str = "time",
    x: str = "x",
    y: str = "y",
    interval_s: float = FRAME_INTERVAL_S,
    tolerance_s: float = SPACING_TOLERANCE_S,
    speed_range: tuple[float, float] = (SPEED_MIN_YDS, SPEED_MAX_YDS),
) -> CleanTracks:
    keys = list(keys)
    df = sort_frames(frames, keys, time)
    require(df, [x, y], "clean_tracks")
    clash = [c for c in (*DERIVED, *_TEMP) if c in df.columns]
    if clash:
        raise ValueError(f"clean_tracks: the input already has columns {clash}, which it would overwrite")
    original = df.columns

    df = _kinematics(df, keys, time, x, y)

    lo_ms = round(1000 * (interval_s - tolerance_s))
    hi_ms = round(1000 * (interval_s + tolerance_s))
    lo_speed, hi_speed = speed_range
    bad_position = (pl.col(time).is_null() | pl.col(x).is_null() | pl.col(y).is_null()
                    | pl.col(x).is_finite().not_() | pl.col(y).is_finite().not_())
    bad_speed = ((pl.col("speed") < lo_speed) | (pl.col("speed") > hi_speed)
                 | pl.col("speed").is_finite().not_())
    dt = pl.col("_dt")
    reason = (
        pl.when(pl.col(time).len().over(keys) < MIN_FRAMES).then(pl.lit("too_few_frames"))
        .when(bad_position.any().over(keys)).then(pl.lit("missing_values"))
        .when((dt == 0).any().over(keys)).then(pl.lit("duplicate_time"))
        .when((dt > hi_ms).any().over(keys)).then(pl.lit("time_gap"))
        .when((dt < lo_ms).any().over(keys)).then(pl.lit("irregular_spacing"))
        .when(bad_speed.any().over(keys)).then(pl.lit("speed_out_of_range"))
        .otherwise(null_string())
    )
    df = df.with_columns(_reason=reason)

    rejected = (df.filter(pl.col("_reason").is_not_null())
                .group_by(keys, maintain_order=True)
                .agg(n_frames=pl.len(), reason=pl.col("_reason").first()))
    accepted = df.filter(pl.col("_reason").is_null()).select([*original, *DERIVED])
    return CleanTracks(frames=accepted, rejected=rejected)


def _time_ms(df: pl.DataFrame, time: str) -> pl.Expr:
    dtype = df.schema[time]
    if isinstance(dtype, pl.Datetime):
        return pl.col(time).dt.timestamp("ms")
    if dtype.is_numeric():
        return (pl.col(time).cast(pl.Float64).fill_nan(None) * 1000.0).round(0).cast(pl.Int64)
    raise TypeError(f"{time}: expected a Datetime column or seconds, got {dtype}")


def _d_dt(v: pl.Expr, t: pl.Expr, keys: list[str]) -> pl.Expr:
    v_prev, v_next = v.shift(1).over(keys), v.shift(-1).over(keys)
    t_prev, t_next = t.shift(1).over(keys), t.shift(-1).over(keys)
    return pl.coalesce(
        (v_next - v_prev) / (t_next - t_prev),
        (v_next - v) / (t_next - t),
        (v - v_prev) / (t - t_prev),
    )


def _kinematics(df: pl.DataFrame, keys: list[str], time: str, x: str, y: str) -> pl.DataFrame:
    df = df.with_columns(_ms=_time_ms(df, time))
    df = df.with_columns(
        t=(pl.col("_ms") - pl.col("_ms").first().over(keys)) / 1000.0,
        _dt=pl.col("_ms").diff().over(keys),
    )
    df = df.with_columns(_vx=_d_dt(pl.col(x), pl.col("t"), keys), _vy=_d_dt(pl.col(y), pl.col("t"), keys))
    df = df.with_columns(speed=(pl.col("_vx") ** 2 + pl.col("_vy") ** 2).sqrt())
    df = df.with_columns(
        heading=pl.when(pl.col("speed") > 0).then(
            (pl.arctan2(pl.col("_vx"), pl.col("_vy")).degrees() + 360.0) % 360.0),
        _smooth=pl.mean_horizontal(
            pl.col("speed").shift(1).over(keys), pl.col("speed"), pl.col("speed").shift(-1).over(keys)),
    )
    return df.with_columns(accel=_d_dt(pl.col("_smooth"), pl.col("t"), keys))
