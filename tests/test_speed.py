from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from synthetic import STEP_S, straight, track

from bdb27 import signal, speed

GAME = list(signal.GAME_KEYS)
COMBINE = list(signal.COMBINE_KEYS)


def samples(values, *, play_id: int = 1) -> pl.DataFrame:
    n = len(values)
    return pl.DataFrame({"game_id": [1] * n, "play_id": [play_id] * n, "nfl_id": [7] * n,
                         "t": np.arange(n) * STEP_S, "speed": np.asarray(values, dtype=float)})


def piecewise(n: int, change_frame: int, v1: float, v2: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) * STEP_S
    tc = change_frame * STEP_S
    x = np.where(t <= tc, v1 * t, v1 * tc + v2 * (t - tc))
    return 10.0 + x, np.full(n, 20.0)


def game_track(x, y, events, play_id: int = 1) -> pl.DataFrame:
    return track(x, y, keys={"game_id": 1, "play_id": play_id, "nfl_id": 7}, events=events)


def test_constant_speed_track_has_ss05_equal_to_that_speed():
    clean = signal.clean_tracks(game_track(*straight(20, 7.3), {}), GAME)
    ss = speed.half_second_speed(clean.frames, GAME)
    assert ss["ss05"][0] == pytest.approx(7.3, rel=1e-9)
    assert ss["n_samples"][0] == 20


def test_ss05_is_the_trapezoidal_half_second_mean_at_its_best_point():
    assert speed.half_second_speed(samples([2, 4, 4, 4, 4, 8]), GAME)["ss05"][0] == pytest.approx(4.2)
    assert speed.half_second_speed(samples([1, 2, 3, 4, 5, 6, 7]), GAME)["ss05"][0] == pytest.approx(4.5)
    plateau = [0, 0, 0, 10, 10, 10, 10, 10, 10, 0, 0]
    assert speed.half_second_speed(samples(plateau), GAME)["ss05"][0] == pytest.approx(10.0)


def test_ss05_needs_six_valid_samples():
    out = speed.half_second_speed(pl.concat([samples([5] * 5, play_id=1), samples([5] * 6, play_id=2)]), GAME)
    assert out.sort("play_id")["ss05"].to_list() == [None, pytest.approx(5.0)]
    with_gap = samples([5, 5, 5, None, 5, 5, 5, 5, 5, 5])
    assert speed.half_second_speed(with_gap, GAME)["ss05"][0] == pytest.approx(5.0)
    broken = samples([5, 5, 5, 5, 5, None, 5, 5, 5, 5])
    assert speed.half_second_speed(broken, GAME)["ss05"][0] is None


def combine_attempt(event_id: str, nfl_id: int, v: float, n: int = 20, drill: str = "FORTY_YARD_DASH"):
    x, y = straight(n, v)
    return track(x, y, keys={"nfl_id": nfl_id, "event_id": event_id}, drill_type=[drill] * n)


def test_combine_reference_is_the_mean_over_valid_forty_yard_dashes():
    frames = pl.concat([
        combine_attempt("a1", 101, 8.0),
        combine_attempt("a2", 101, 9.0),
        combine_attempt("a3", 101, 12.0, n=5),
        combine_attempt("a4", 101, 11.0, drill="SHORT_SHUTTLE"),
        combine_attempt("b1", 102, 10.0, drill="THREE_CONE_DRILL"),
    ])
    clean = signal.clean_tracks(frames, COMBINE)
    ref = speed.combine_reference(clean.frames)
    assert ref["nfl_id"].to_list() == [101]
    assert ref["combine_ss05"][0] == pytest.approx(8.5)
    assert ref["n_attempts"][0] == 2


def test_game_window_runs_from_snap_to_pass_forward():
    x, y = piecewise(30, 15, 4.0, 10.0)
    clean = signal.clean_tracks(game_track(x, y, {3: "ball_snap", 12: "pass_forward"}), GAME)
    n = speed.game_half_second_speed(clean.frames)
    row = n.row(0, named=True)
    assert row["reason"] is None
    assert row["window_type"] == speed.WINDOW_TO_PASS
    assert row["window_frames"] == 10
    assert row["window_s"] == pytest.approx(0.9)
    assert row["ss05"] == pytest.approx(4.0)


def test_without_pass_forward_after_the_snap_the_window_runs_to_the_last_frame():
    x, y = piecewise(30, 15, 4.0, 10.0)
    events = {1: "pass_forward", 3: "ball_snap"}
    clean = signal.clean_tracks(game_track(x, y, events), GAME)
    row = speed.game_half_second_speed(clean.frames).row(0, named=True)
    assert row["window_type"] == speed.WINDOW_TO_END
    assert row["window_frames"] == 27
    assert row["window_s"] == pytest.approx(2.6)
    assert row["ss05"] == pytest.approx(10.0)


def test_tracks_without_exactly_one_snap_or_with_a_short_window_have_no_value():
    x, y = straight(30, 5.0)
    frames = pl.concat([
        game_track(x, y, {12: "pass_forward"}, play_id=1),
        game_track(x, y, {3: "ball_snap", 5: "ball_snap"}, play_id=2),
        game_track(x, y, {3: "ball_snap", 7: "pass_forward"}, play_id=3),
        game_track(x, y, {3: "ball_snap", 8: "pass_forward"}, play_id=4),
    ])
    n = speed.game_half_second_speed(signal.clean_tracks(frames, GAME).frames).sort("play_id")
    assert n["reason"].to_list() == ["no_snap", "multiple_snaps", "window_too_short", None]
    assert n["ss05"].to_list()[:3] == [None, None, None]
    assert n["ss05"][3] == pytest.approx(5.0)
    assert set(r for r in n["reason"].to_list() if r) <= set(speed.REASONS)
    windows = speed.play_windows(signal.clean_tracks(frames, GAME).frames).sort("play_id")
    assert windows["window_frames"].to_list() == [0, 27, 5, 6]


def test_speed_ratio_keeps_values_above_one():
    game = pl.DataFrame({"nfl_id": [101, 101, 103], "ss05": [9.0, 7.0, 6.0]})
    reference = pl.DataFrame({"nfl_id": [101], "combine_ss05": [8.0]})
    out = speed.speed_ratio(game, reference)
    assert out["speed_ratio"].to_list() == [pytest.approx(1.125), pytest.approx(0.875), None]
    assert out["nfl_id"].to_list() == [101, 101, 103]
