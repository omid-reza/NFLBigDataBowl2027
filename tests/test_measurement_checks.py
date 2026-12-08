from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from synthetic import T0, frame_times, standing_start, straight, write_cache

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "src" / "measurement_checks.py"
PLAYERS = {101: ("WR", 2023), 102: ("DL", 2023), 103: ("DB", 2024)}


def merge(parts: list[dict]) -> dict:
    return {k: [v for p in parts for v in p[k]] for k in parts[0]}


def attempt(event_id, nfl_id, drill, x, y, *, times=None, entity="PLAYER"):
    n = len(x)
    start = T0 + dt.timedelta(minutes=len(event_id) + nfl_id % 7)
    return {"draft_year": [PLAYERS[nfl_id][1]] * n, "event_id": [event_id] * n, "nfl_id": [nfl_id] * n,
            "entity_type": [entity] * n, "time": times or frame_times(n, start=start), "drill_type": [drill] * n,
            "drill_name": [drill] * n, "attempt": [1] * n, "x": np.asarray(x, float).tolist(),
            "y": np.asarray(y, float).tolist(),
            "s": [None] * n, "a": [None] * n, "dis": [None] * n, "dir": [None] * n}


def rest_then_jog(n_rest: int = 30, n: int = 40):
    i = np.arange(n)
    x = np.where(i < n_rest, 10.0 + 0.01 * np.sin(1.7 * i), 10.0 + 0.3 * (i - n_rest + 1))
    y = np.where(i < n_rest, 20.0 + 0.01 * np.cos(1.3 * i), 20.0)
    return x, y


def combine_tracking() -> dict:
    parts = []
    for p in PLAYERS:
        parts.append(attempt(f"{p}-40a", p, "FORTY_YARD_DASH", *standing_start(50, 3, 8.5)))
        parts.append(attempt(f"{p}-40b", p, "FORTY_YARD_DASH", *standing_start(50, 3, 9.0)))
        parts.append(attempt(f"{p}-rest", p, "SKILL_DRILLS_DL", *rest_then_jog()))
    parts.append(attempt("101-40c", 101, "FORTY_YARD_DASH", *straight(50, 8.0)))
    gap_times = frame_times(41)
    del gap_times[20]
    parts.append(attempt("102-gap", 102, "FORTY_YARD_DASH", *standing_start(40, 3, 8.0), times=gap_times))
    parts.append(attempt("101-rest", 101, "SKILL_DRILLS_DL", *straight(40, 12.0), entity="BALL"))
    return merge(parts)


GAMES = {2023090701: (2023, "REG"), 2023081001: (2023, "PRE"), 2024091501: (2024, "REG")}
PLAYS = [
    (2023090701, 1, 101, False, "C", "GO", False), (2023090701, 1, 102, True, "C", None, False),
    (2023090701, 2, 101, False, "I", "OUT", False), (2023090701, 2, 102, True, "I", None, False),
    (2023090701, 3, 102, None, None, None, False),
    (2023081001, 1, 101, False, "C", "GO", False),
    (2024091501, 4, 101, False, "S", None, False), (2024091501, 4, 102, True, "S", None, False),
    (2024091501, 4, 103, True, "S", None, False),
    (2024091501, 5, 102, True, "C", None, True),
]


def game_track(nfl_id: int, play_id: int, pass_result):
    n = 30
    if nfl_id == 101:
        x, y = standing_start(n, 6, 8.0)
    elif nfl_id == 102 and play_id == 3:
        x, y = straight(n, 2.0)
        x[10:] += 3.0
    elif nfl_id == 102:
        x, y = standing_start(n, 8, 5.0)
    else:
        x, y = straight(n, 3.0)
    events = [None] * n
    events[5] = "ball_snap"
    if pass_result in ("C", "I"):
        events[20] = "pass_forward"
    start = T0 + dt.timedelta(seconds=40 * play_id)
    return {"play_id": [play_id] * n, "nfl_id": [nfl_id] * n, "time": frame_times(n, start=start),
            "x": x.tolist(), "y": y.tolist(), "s": [None] * n, "dir": [None] * n, "event": events}


def build_cache(data_dir: Path) -> None:
    players = sorted(PLAYERS)
    tracking: dict[tuple[int, int], list[dict]] = {}
    for game_id, play_id, nfl_id, _, pass_result, _, _ in PLAYS:
        season = GAMES[game_id][0]
        tracking.setdefault((season, game_id), []).append(game_track(nfl_id, play_id, pass_result))
    write_cache(
        data_dir,
        tables={
            "players": {"nfl_id": players, "draft_year": [PLAYERS[p][1] for p in players],
                        "birth_date": [dt.date(2000, 5, 1)] * 3, "display_name": ["A", "B", "C"]},
            "combine_results": {"nfl_id": players, "draft_year": [PLAYERS[p][1] for p in players],
                                "combine_position": [PLAYERS[p][0] for p in players]},
            "combine_tracking": combine_tracking(),
            "games": {"game_id": list(GAMES), "season": [s for s, _ in GAMES.values()],
                      "season_type": [t for _, t in GAMES.values()], "week": [1, 0, 2]},
            "player_play": {"game_id": [p[0] for p in PLAYS], "play_id": [p[1] for p in PLAYS],
                            "nfl_id": [p[2] for p in PLAYS], "blitzing": [p[3] for p in PLAYS],
                            "pass_result": [p[4] for p in PLAYS], "route_ran": [p[5] for p in PLAYS],
                            "play_nullified_by_penalty": [p[6] for p in PLAYS]},
        },
        tracking={key: merge(parts) for key, parts in tracking.items()},
    )


def test_measurement_checks_on_a_synthetic_cache(tmp_path):
    build_cache(tmp_path)
    out = tmp_path / "checks.json"
    env = {**os.environ, "DATA_DIR": str(tmp_path), "OUTPUT_DIR": str(tmp_path / "outputs")}
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--data_dir", str(tmp_path), "--output_json", str(out), "--seasons", "2023,2024",
         "--min_rest_frames", "10", "--min_rest_attempts", "2"],
        capture_output=True, text=True, env=env, cwd=REPO)
    assert result.returncode == 0, result.stdout + result.stderr
    r = json.loads(out.read_text())

    c = r["combine"]
    assert c["attempts"] == 11
    assert c["attempts_accepted"] == 10
    assert c["rejected_by_reason"]["time_gap"] == 1
    assert c["rest_frames"]["attempts"] == 3 and c["rest_frames"]["frames"] == 60
    theta = c["movement_threshold_yds"]
    assert 0 < theta < 0.25
    assert c["forty_yard_dash"]["players_with_reference"] == 3
    assert c["forty_yard_dash"]["combine_ss05"]["min"] == pytest.approx(8.5)
    assert c["forty_yard_dash"]["combine_ss05"]["max"] == pytest.approx(8.75)
    first = c["forty_yard_dash"]["first_frame_speed"]
    assert first["n"] == 7 and first["share_at_or_above_threshold"] == pytest.approx(1 / 7)
    getoff = c["forty_yard_dash"]["getoff"]
    assert getoff["reasons"]["moving_at_start"] == 1
    assert getoff["reasons"]["ok"] == 6
    assert getoff["accel_part_s"]["min"] == pytest.approx(2 / 9.0)
    assert getoff["accel_part_s"]["max"] == pytest.approx(2 / 8.5)

    g23, g24 = r["game"]["2023"], r["game"]["2024"]
    assert (g23["player_plays"], g23["tracks"], g23["signal"]["ok"]) == (5, 5, 4)
    assert g23["signal"]["speed_out_of_range"] == 1
    assert (g24["player_plays"], g24["tracks"]) == (3, 3)
    assert g23["game_ss05"]["reasons"]["ok"] == 4
    assert g23["game_ss05"]["by_window_type"]["snap_to_pass_forward"]["ss05"]["max"] == pytest.approx(8.0)
    assert g24["game_ss05"]["by_window_type"]["snap_to_end"]["tracks"] == 3
    rush = g23["dl_pass_rush_getoff"]
    assert rush["pass_rush_player_plays"] == 2 and rush["reasons"]["ok"] == 2
    assert rush["reaction_s"]["mean"] == pytest.approx(0.3)
    assert rush["accel_part_s"]["mean"] == pytest.approx(0.4)
    assert g24["dl_pass_rush_getoff"]["pass_rush_player_plays"] == 1
    assert g23["speed_ratio"]["ratio"]["max"] == pytest.approx(8.0 / 8.5)

    d = r["definitions"]
    assert d["game_dates"]["unparsed"] == 0
    assert d["regular_season_player_plays"] == 8
    assert {(e["season"], e["experience_year"]): e["len"] for e in d["experience_year_by_season"]} == {
        (2023, 1): 5, (2024, 2): 2, (2024, 1): 1}
    assert d["age_at_game"]["missing"] == 0
    assert "measurement_checks: wrote" in result.stdout
