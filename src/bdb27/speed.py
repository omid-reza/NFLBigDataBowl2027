from __future__ import annotations

import functools
import operator
from collections.abc import Sequence

import polars as pl

from bdb27._frames import Frame, as_frame, null_string, require
from bdb27.signal import GAME_KEYS

SS05_WEIGHTS: tuple[float, ...] = (0.5, 1.0, 1.0, 1.0, 1.0, 0.5)
SS05_MIN_SAMPLES: int = len(SS05_WEIGHTS)
SS05_INTERVALS: float = sum(SS05_WEIGHTS)

FORTY_YARD_DASH = "FORTY_YARD_DASH"
BALL_SNAP = "ball_snap"
PASS_FORWARD = "pass_forward"
WINDOW_TO_PASS = "snap_to_pass_forward"
WINDOW_TO_END = "snap_to_end"
REASONS: tuple[str, ...] = ("no_snap", "multiple_snaps", "window_too_short")


def half_second_speed(frames: Frame, keys: Sequence[str], *, speed: str = "speed", t: str = "t") -> pl.DataFrame:
    keys = list(keys)
    df = as_frame(frames)
    require(df, [*keys, speed, t], "half_second_speed")
    df = df.sort([*keys, t], maintain_order=True)
    s = pl.col(speed).cast(pl.Float64).fill_nan(None)
    window = functools.reduce(operator.add, [w * s.shift(-j).over(keys) for j, w in enumerate(SS05_WEIGHTS)])
    return (df.with_columns(_window=window / SS05_INTERVALS)
            .group_by(keys, maintain_order=True)
            .agg(n_samples=s.is_not_null().sum(), ss05=pl.col("_window").max()))


def combine_reference(
    frames: Frame,
    *,
    player: str = "nfl_id",
    attempt: str = "event_id",
    drill: str = "drill_type",
    speed: str = "speed",
    t: str = "t",
) -> pl.DataFrame:
    df = as_frame(frames)
    require(df, [player, attempt, drill], "combine_reference")
    per_attempt = half_second_speed(df.filter(pl.col(drill) == FORTY_YARD_DASH), [player, attempt], speed=speed, t=t)
    return (per_attempt.filter(pl.col("ss05").is_not_null())
            .group_by(player)
            .agg(combine_ss05=pl.col("ss05").mean(), n_attempts=pl.len())
            .sort(player))


def _windows(df: pl.DataFrame, keys: list[str], t: str, event: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    is_snap = pl.col(event) == BALL_SNAP
    is_pass = pl.col(event) == PASS_FORWARD
    df = df.with_columns(_snap=pl.col(t).filter(is_snap).first().over(keys))
    df = df.with_columns(
        _pass=pl.col(t).filter(is_pass & (pl.col(t) > pl.col("_snap"))).first().over(keys),
        _last=pl.col(t).last().over(keys),
    )
    df = df.with_columns(_end=pl.coalesce("_pass", "_last"))
    df = df.with_columns(_in=(pl.col(t) >= pl.col("_snap")) & (pl.col(t) <= pl.col("_end")))
    per = df.group_by(keys, maintain_order=True).agg(
        n_snaps=is_snap.sum(),
        snap_t=pl.col("_snap").first(),
        end_t=pl.col("_end").first(),
        _has_pass=pl.col("_pass").first().is_not_null(),
        window_frames=pl.col("_in").sum(),
    )
    per = per.with_columns(
        window_type=pl.when(pl.col("snap_t").is_null()).then(null_string())
        .when(pl.col("_has_pass")).then(pl.lit(WINDOW_TO_PASS))
        .otherwise(pl.lit(WINDOW_TO_END)),
        window_s=pl.col("end_t") - pl.col("snap_t"),
        reason=pl.when(pl.col("n_snaps") == 0).then(pl.lit("no_snap"))
        .when(pl.col("n_snaps") > 1).then(pl.lit("multiple_snaps"))
        .otherwise(null_string()),
    ).drop("_has_pass")
    return df, per


def play_windows(frames: Frame, keys: Sequence[str] = GAME_KEYS, *, t: str = "t", event: str = "event") -> pl.DataFrame:
    keys = list(keys)
    df = as_frame(frames)
    require(df, [*keys, t, event], "play_windows")
    return _windows(df.sort([*keys, t], maintain_order=True), keys, t, event)[1]


def game_half_second_speed(
    frames: Frame,
    keys: Sequence[str] = GAME_KEYS,
    *,
    speed: str = "speed",
    t: str = "t",
    event: str = "event",
) -> pl.DataFrame:
    keys = list(keys)
    df = as_frame(frames)
    require(df, [*keys, speed, t, event], "game_half_second_speed")
    rows, per = _windows(df.sort([*keys, t], maintain_order=True), keys, t, event)
    ss = half_second_speed(rows.filter(pl.col("_in")), keys, speed=speed, t=t)
    out = per.join(ss.select(*keys, "ss05"), on=keys, how="left", maintain_order="left")
    out = out.with_columns(
        reason=pl.when(pl.col("reason").is_null() & pl.col("ss05").is_null()).then(pl.lit("window_too_short"))
        .otherwise(pl.col("reason")))
    out = out.with_columns(ss05=pl.when(pl.col("reason").is_null()).then(pl.col("ss05")))
    return out.select(*keys, "ss05", "window_type", "window_frames", "window_s", "snap_t", "end_t", "n_snaps",
                      "reason")


def speed_ratio(
    game: pl.DataFrame,
    reference: pl.DataFrame,
    *,
    player: str = "nfl_id",
    value: str = "ss05",
    reference_value: str = "combine_ss05",
) -> pl.DataFrame:
    require(game, [player, value], "speed_ratio")
    require(reference, [player, reference_value], "speed_ratio")
    out = game.join(reference.select(player, reference_value), on=player, how="left", maintain_order="left")
    return out.with_columns(speed_ratio=pl.col(value) / pl.col(reference_value))
