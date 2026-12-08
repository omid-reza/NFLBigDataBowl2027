from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from synthetic import STEP_S, standing_start, straight, track

from bdb27 import getoff, signal

GAME = list(signal.GAME_KEYS)
COMBINE = list(signal.COMBINE_KEYS)
SNAP = {2: "ball_snap", 25: "pass_forward"}


def rush(x, y, events=SNAP, play_id: int = 1) -> pl.DataFrame:
    return track(x, y, keys={"game_id": 1, "play_id": play_id, "nfl_id": 7}, events=events)


def getoff_of(frames: pl.DataFrame, threshold: float = 1.0) -> pl.DataFrame:
    return getoff.game_getoff(signal.clean_tracks(frames, GAME).frames, threshold).sort("play_id")


def test_pass_rushes_are_blitzing_on_a_dropback():
    plays = pl.DataFrame({"play_id": [1, 2, 3, 4, 5, 6],
                          "blitzing": [True, True, False, None, True, True],
                          "pass_result": ["C", None, "I", "S", "R", "IN"]})
    assert getoff.pass_rush_plays(plays).collect()["play_id"].to_list() == [1, 5, 6]


def test_standing_start_has_known_reaction_and_acceleration_times():
    row = getoff_of(rush(*standing_start(40, 5, 4.0))).row(0, named=True)
    assert row["reason"] is None
    assert row["snap_t"] == pytest.approx(0.2)
    assert row["move_t"] == pytest.approx(0.5)
    assert row["reaction_s"] == pytest.approx(0.3)
    assert row["accel_part_s"] == pytest.approx(0.5)


def test_a_start_right_at_the_snap_is_not_moving_at_the_snap():
    row = getoff_of(rush(*standing_start(40, 2, 4.0))).row(0, named=True)
    assert row["reason"] is None
    assert row["reaction_s"] == pytest.approx(0.1)
    assert row["accel_part_s"] == pytest.approx(0.5)
    x = np.concatenate([10.0 + 0.2 * np.arange(3), np.full(37, 10.4)])
    assert getoff_of(rush(x, np.full(40, 20.0))).row(0, named=True)["reason"] == "moving_at_snap"


def test_first_movement_depends_only_on_the_fixed_threshold():
    row = getoff_of(rush(*standing_start(40, 5, 4.0)), threshold=3.0).row(0, named=True)
    assert row["reaction_s"] == pytest.approx(0.4)
    assert row["accel_part_s"] == pytest.approx(0.5)
    row = getoff_of(rush(*standing_start(40, 5, 3.0))).row(0, named=True)
    assert row["accel_part_s"] == pytest.approx(2.0 / 3.0)


def test_distance_is_the_path_travelled_not_the_displacement():
    n = 30
    t = np.arange(n) * STEP_S
    x = np.where(t <= 0.5, 10.0, np.where(t <= 0.8, 10.0 + 4.0 * (t - 0.5), 11.2))
    y = np.where(t <= 0.8, 20.0, 20.0 + 4.0 * (t - 0.8))
    row = getoff_of(rush(x, y)).row(0, named=True)
    assert row["reaction_s"] == pytest.approx(0.3)
    assert row["accel_part_s"] == pytest.approx(0.5)


def test_plays_without_a_full_getoff_get_a_reason():
    stand_x, stand_y = np.full(40, 10.0), np.full(40, 20.0)
    short_x = np.minimum(standing_start(40, 5, 4.0)[0], 11.0)
    frames = pl.concat([
        rush(*straight(40, 3.0), play_id=1),
        rush(stand_x, stand_y, play_id=2),
        rush(short_x, stand_y, play_id=3),
        rush(*standing_start(40, 5, 4.0), events={25: "pass_forward"}, play_id=4),
        rush(*standing_start(40, 5, 4.0), events={2: "ball_snap", 3: "ball_snap"}, play_id=5),
        rush(*standing_start(40, 5, 4.0), play_id=6),
        rush(*standing_start(40, 5, 4.0), events={0: "ball_snap"}, play_id=7),
    ])
    out = getoff_of(frames)
    assert out["reason"].to_list() == ["moving_at_snap", "no_movement", "short_of_distance", "no_snap",
                                       "multiple_snaps", None, "no_frame_before_snap"]
    assert set(r for r in out["reason"].to_list() if r) <= set(getoff.REASONS)
    assert out["reaction_s"].to_list() == [None, None, pytest.approx(0.3), None, None, pytest.approx(0.3), None]
    assert out["accel_part_s"].to_list() == [None, None, None, None, None, pytest.approx(0.5), None]


def test_combine_getoff_starts_from_the_first_frame_of_the_clip():
    def attempt(event_id, x, y, drill="FORTY_YARD_DASH", nfl_id=101):
        return track(x, y, keys={"nfl_id": nfl_id, "event_id": event_id}, drill_type=[drill] * len(x))

    frames = pl.concat([
        attempt("a1", *standing_start(40, 3, 5.0)),
        attempt("a2", *standing_start(40, 6, 4.0)),
        attempt("a3", *straight(40, 6.0)),
        attempt("a4", *standing_start(40, 3, 5.0), drill="THREE_CONE_DRILL"),
    ])
    clean = signal.clean_tracks(frames, COMBINE)
    per = getoff.combine_getoff(clean.frames, 1.0).sort("event_id")
    assert per["event_id"].to_list() == ["a1", "a2", "a3"]
    assert per["reason"].to_list() == [None, None, "moving_at_start"]
    assert per["accel_part_s"].to_list() == [pytest.approx(0.4), pytest.approx(0.5), None]
    ref = getoff.combine_getoff_reference(per)
    assert ref.rows() == [(101, pytest.approx(0.45), 2)]


def test_rest_frames_need_half_a_second_of_standing_still_on_both_sides():
    still = track(np.full(20, 10.0), np.full(20, 20.0), keys={"nfl_id": 1, "event_id": "still"})
    walking = track(*straight(20, 1.0), keys={"nfl_id": 1, "event_id": "walk"})
    starting = track(*standing_start(20, 11, 5.0), keys={"nfl_id": 1, "event_id": "start"})
    clean = signal.clean_tracks(pl.concat([still, walking, starting]), COMBINE)
    rest = getoff.rest_frames(clean.frames)
    frame = (pl.col("t") / STEP_S).round(0).cast(pl.Int64)
    got = {e: sorted(rest.filter(pl.col("event_id") == e).select(frame)["t"].to_list())
           for e in ("still", "walk", "start")}
    assert got == {"still": list(range(5, 15)), "walk": [], "start": [5, 6]}


def test_movement_threshold_is_a_quantile_of_rest_speeds():
    speeds = np.linspace(0.0, 1.0, 11)
    assert getoff.movement_threshold(speeds, 0.99) == pytest.approx(0.99)
    assert getoff.movement_threshold([*speeds, np.nan], 0.5) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        getoff.movement_threshold([], 0.99)


def test_threshold_comes_from_the_config_and_must_be_positive():
    assert getoff.movement_threshold_from_config({"movement_threshold_yds": 0.42}) == 0.42
    for bad in ({}, {"movement_threshold_yds": None}, {"movement_threshold_yds": 0}, {"movement_threshold_yds": -1}):
        with pytest.raises(ValueError):
            getoff.movement_threshold_from_config(bad)
    frames = signal.clean_tracks(rush(*standing_start(40, 5, 4.0)), GAME).frames
    with pytest.raises(ValueError):
        getoff.game_getoff(frames, 0.0)


def test_the_committed_config_holds_one_usable_threshold():
    config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "measurement.json").read_text())
    theta = getoff.movement_threshold_from_config(config)
    assert 0 < theta < 2.0
    assert not any(isinstance(v, list) for v in config.values())
