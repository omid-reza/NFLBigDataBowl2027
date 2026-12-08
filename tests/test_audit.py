from __future__ import annotations

import json
import os
import subprocess
import sys

from test_build_cache import GAMES, LINED_UP, NULLIFIED, REPO, run_build, write_fixtures

AUDIT = REPO / "src" / "audit.py"


def test_audit_runs_and_counts_the_synthetic_data(tmp_path):
    rows = write_fixtures(tmp_path / "original")
    assert run_build(tmp_path).returncode == 0
    out_json, out_md = tmp_path / "audit.json", tmp_path / "DATA_AUDIT.md"
    env = {**os.environ, "DATA_DIR": str(tmp_path), "OUTPUT_DIR": str(tmp_path / "outputs")}
    result = subprocess.run(
        [sys.executable, str(AUDIT), "--data_dir", str(tmp_path), "--output_json", str(out_json), "--output_md", str(out_md)],
        capture_output=True, text=True, env=env, cwd=REPO)
    assert result.returncode == 0, result.stdout + result.stderr
    a = json.loads(out_json.read_text())

    assert a["players"]["players"] == 3
    assert {(r["draft_year"], r["group"], r["players"]) for r in a["players"]["by_class_and_group"]} == {
        (2023, "WR", 1), (2024, "DL", 1), (2025, "DB", 1)}
    assert [r["signed_not_drafted"] for r in a["players"]["drafted_vs_signed_by_class"]] == [0, 0, 1]

    assert a["games"]["games"] == len(GAMES)
    types = {r["season_type"] for r in a["games"]["by_season_and_type"]}
    assert types == {"PRE", "REG", "POST"}

    pp = rows["player_play"]
    games = list(GAMES)
    regular = sum(GAMES[int(r["game_id"])][1] == "REG" and r["play_nullified_by_penalty"] == "N" for r in pp)
    assert a["seasons"]["player_play_rows_regular_not_nullified"] == regular
    assert a["files"]["player_play"]["lined_up_position_literal_NA"] == sum(
        LINED_UP[i % len(LINED_UP)] == "NA" for i in range(len(pp)))
    assert a["seasons"]["player_play_rows_nullified"] == sum(
        NULLIFIED[i % len(NULLIFIED)] == "Y" for i in range(len(pp)))

    assert a["combine"]["attempts"] == 5
    assert a["combine"]["checks"]["attempts_with_more_than_one_player"] == 0
    assert a["combine"]["checks"]["attempts_with_more_than_one_drill_name"] == 0
    per_player = {(r["group"], r["year"]): r["attempts_per_player_max"] for r in a["combine"]["drills"]}
    assert per_player == {("WR", 2023): 2, ("DL", 2024): 2, ("DB", 2025): 1}

    assert a["events"]["plays"] == 2 * len(games)
    assert a["events"]["plays_with_one_snap_and_one_pass_forward"] == 2 * len(games)

    for f in a["files"].values():
        assert f["csv_rows"] == f["parquet_rows"] == f["scanned_rows"]

    md = out_md.read_text()
    assert md.startswith("# Data audit")
    assert "## Differences from the plan" in md
