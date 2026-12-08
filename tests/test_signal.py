from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from synthetic import T0, constant_acceleration, frame_times, straight, track

from bdb27 import signal

KEYS = list(signal.GAME_KEYS)


def keyed(play_id: int, x, y, **kw) -> pl.DataFrame:
    return track(x, y, keys={"game_id": 1, "play_id": play_id, "nfl_id": 7}, **kw)


def test_constant_velocity_gives_constant_speed_zero_acceleration_and_heading():
    clean = signal.clean_tracks(keyed(1, *straight(20, 6.0, heading=90.0)), KEYS)
    assert clean.rejected.height == 0
    f = clean.frames
    assert f.height == 20
    np.testing.assert_allclose(f["speed"].to_numpy(), 6.0, rtol=1e-9)
    np.testing.assert_allclose(f["accel"].to_numpy(), 0.0, atol=1e-9)
    np.testing.assert_allclose(f["heading"].to_numpy(), 90.0, atol=1e-9)
    np.testing.assert_allclose(f["t"].to_numpy(), np.arange(20) * 0.1, atol=1e-12)


@pytest.mark.parametrize("heading", [0.0, 45.0, 90.0, 180.0, 270.0, 315.0])
def test_heading_is_clockwise_from_plus_y(heading):
    clean = signal.clean_tracks(keyed(1, *straight(10, 3.0, heading=heading)), KEYS)
    h = clean.frames["heading"].to_numpy()
    diff = np.abs((h - heading + 180.0) % 360.0 - 180.0)
    assert diff.max() < 1e-6
    assert ((h >= 0) & (h < 360)).all()


def test_heading_is_null_when_standing_still():
    clean = signal.clean_tracks(keyed(1, np.full(8, 5.0), np.full(8, 5.0)), KEYS)
    assert clean.frames["heading"].null_count() == 8
    np.testing.assert_allclose(clean.frames["speed"].to_numpy(), 0.0)


def test_constant_acceleration_is_recovered_in_the_interior():
    a = 2.5
    clean = signal.clean_tracks(keyed(1, *constant_acceleration(30, a, v0=1.0)), KEYS)
    f = clean.frames
    t = f["t"].to_numpy()
    np.testing.assert_allclose(f["speed"].to_numpy()[1:-1], (1.0 + a * t)[1:-1], rtol=1e-9)
    np.testing.assert_allclose(f["accel"].to_numpy()[3:-3], a, rtol=1e-9)
    assert abs(f["accel"][0] - a) > 1e-3


def test_acceleration_is_signed():
    x, y = constant_acceleration(30, -1.5, v0=9.0)
    clean = signal.clean_tracks(keyed(1, x, y), KEYS)
    np.testing.assert_allclose(clean.frames["accel"].to_numpy()[3:-3], -1.5, rtol=1e-9)


def test_frames_are_sorted_by_time_within_series():
    df = pl.concat([keyed(2, *straight(10, 4.0)), keyed(1, *straight(12, 5.0))])
    shuffled = df.sample(fraction=1.0, shuffle=True, seed=3)
    clean = signal.clean_tracks(shuffled, KEYS)
    f = clean.frames
    assert f["play_id"].to_list() == [1] * 12 + [2] * 10
    for play in (1, 2):
        assert f.filter(pl.col("play_id") == play)["time"].is_sorted()
    assert f.equals(signal.clean_tracks(df, KEYS).frames)
    sorted_ = signal.sort_frames(shuffled, KEYS)
    assert sorted_["time"].to_list() == f["time"].to_list()


def test_a_time_gap_rejects_the_series():
    x, y = straight(12, 5.0)
    times = frame_times(13)
    del times[6]
    gap = keyed(1, x, y, times=times)
    ok = keyed(2, *straight(12, 5.0))
    clean = signal.clean_tracks(pl.concat([gap, ok]), KEYS)
    assert clean.rejected.rows() == [(1, 1, 7, 12, "time_gap")]
    assert clean.frames["play_id"].unique().to_list() == [2]


def test_duplicate_and_irregular_times_are_rejected():
    x, y = straight(10, 5.0)
    dup = frame_times(10)
    dup[4] = dup[3]
    jitter = frame_times(10)
    jitter[5] = jitter[4] + dt.timedelta(milliseconds=50)
    jitter[6:] = [jitter[5] + dt.timedelta(milliseconds=100 * k) for k in range(1, 5)]
    small = frame_times(10)
    small[5] = small[5] + dt.timedelta(milliseconds=8)
    frames = pl.concat([keyed(1, x, y, times=dup), keyed(2, x, y, times=jitter), keyed(3, x, y, times=small)])
    clean = signal.clean_tracks(frames, KEYS)
    reasons = dict(zip(clean.rejected["play_id"], clean.rejected["reason"]))
    assert reasons == {1: "duplicate_time", 2: "irregular_spacing"}
    assert clean.frames["play_id"].unique().to_list() == [3]


def test_speed_limits_reject_the_series():
    fast = keyed(1, *straight(10, 13.5))
    edge = keyed(2, *straight(10, 12.9))
    clean = signal.clean_tracks(pl.concat([fast, edge]), KEYS)
    assert clean.rejected.select("play_id", "reason").rows() == [(1, "speed_out_of_range")]
    x, y = straight(10, 1.0)
    x[5:] += 3.0
    assert signal.clean_tracks(keyed(3, x, y), KEYS).rejected["reason"].to_list() == ["speed_out_of_range"]


def test_missing_values_and_short_series_are_rejected():
    x, y = straight(10, 3.0)
    x_nan = x.copy()
    x_nan[3] = np.nan
    y_none = pl.Series([*y[:4], None, *y[5:]], dtype=pl.Float64)
    frames = pl.concat([
        keyed(1, x_nan, y),
        keyed(2, x, y).with_columns(y=y_none),
        keyed(3, x[:2], y[:2]),
        keyed(4, x, y),
    ])
    clean = signal.clean_tracks(frames, KEYS)
    reasons = dict(zip(clean.rejected["play_id"], clean.rejected["reason"]))
    assert reasons == {1: "missing_values", 2: "missing_values", 3: "too_few_frames"}
    assert set(reasons.values()) <= set(signal.REASONS)
    assert clean.frames["play_id"].unique().to_list() == [4]


def test_every_series_is_either_accepted_or_rejected_once():
    parts = [keyed(i, *straight(10, 2.0 + i)) for i in range(1, 6)]
    x, y = straight(10, 20.0)
    parts.append(keyed(9, x, y))
    clean = signal.clean_tracks(pl.concat(parts), KEYS)
    accepted = set(clean.frames["play_id"].unique().to_list())
    rejected = set(clean.rejected["play_id"].to_list())
    assert accepted == {1, 2, 3, 4, 5} and rejected == {9}
    assert clean.rejected.height == len(rejected)
    assert clean.rejected["n_frames"].to_list() == [10]


def test_numeric_seconds_give_the_same_result_as_datetimes():
    x, y = constant_acceleration(15, 1.0, v0=2.0)
    as_datetime = signal.clean_tracks(keyed(1, x, y), KEYS).frames
    seconds = keyed(1, x, y).with_columns(time=(pl.col("time") - pl.lit(T0)).dt.total_milliseconds() / 1000)
    as_seconds = signal.clean_tracks(seconds, KEYS).frames
    for col in signal.DERIVED:
        np.testing.assert_allclose(as_seconds[col].to_numpy(), as_datetime[col].to_numpy(), rtol=1e-12)


def test_supplied_columns_are_kept_and_derived_names_are_protected():
    x, y = straight(10, 4.0)
    df = keyed(1, x, y, s=np.full(10, 99.0), dir=np.full(10, 1.0))
    clean = signal.clean_tracks(df, KEYS)
    assert clean.frames["s"].unique().to_list() == [99.0]
    assert clean.frames.columns == [*df.columns, *signal.DERIVED]
    with pytest.raises(ValueError):
        signal.clean_tracks(clean.frames, KEYS)
