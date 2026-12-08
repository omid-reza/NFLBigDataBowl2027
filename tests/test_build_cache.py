from __future__ import annotations

import csv
import datetime as dt
import os
import random
import subprocess
import sys
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest

from bdb27 import cache, schema

REPO = Path(__file__).resolve().parents[1]
BUILD = REPO / "src" / "build_cache.py"

PLAYER_IDS = (101, 102, 103)
GAMES = {
    2023090701: (2023, "REG", 1),
    2023081201: (2023, "PRE", 1),
    2024090801: (2024, "REG", 1),
    2025091001: (2025, "REG", 2),
    2025091002: (2025, "POST", 19),
}
FRAMES = 10
LINED_UP = ["NA", "", "EDGE", "WR", "NA", "CB"]
ROUTES = ["NA", "GO", "", "HITCH", "NA", "OUT"]
PASS_RESULT = ["", "C", "I", "", "C", "S"]
NULLIFIED = ["N", "Y", "N", "N", "Y", "N"]
DESCRIPTION_WITH_NEWLINE = 'First line, with a comma\nsecond line with "quotes"'


def generic(col: schema.Column, i: int) -> str:
    t = col.type
    if pa.types.is_boolean(t):
        return "TRUE" if i % 2 else "FALSE"
    if pa.types.is_integer(t):
        return str(i + 1)
    if pa.types.is_floating(t):
        return f"{(i + 1) * 1.25:.3f}"
    if pa.types.is_timestamp(t):
        return f"2024-09-08T20:{i % 60:02d}:{(7 * i) % 60:02d}.{(100 * i) % 1000:03d}"
    if pa.types.is_date32(t):
        return "2001-02-03"
    return f"{col.name}_{i}"


def make_rows(spec: schema.TableSpec, n: int, **overrides) -> list[dict]:
    rows = []
    for i in range(n):
        row = {c.name: generic(c, i) for c in spec.columns}
        for name, value in overrides.items():
            assert name in row, f"{name} is not a column of {spec.name}"
            row[name] = value(i) if callable(value) else value[i % len(value)]
        rows.append(row)
    return rows


def write_csv(path: Path, spec: schema.TableSpec, rows: list[dict], header: list[str] | None = None) -> None:
    header = header or [c.name for c in spec.columns]
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow([row.get(h, "") for h in header])


def tracking_rows(season: int) -> list[dict]:
    spec = schema.TABLES[f"game_tracking_{season}"]
    rows = []
    for game_id in (g for g, (s, _, _) in GAMES.items() if s == season):
        for play_id in (55, 77):
            for nfl_id in PLAYER_IDS[:2]:
                for f in range(FRAMES):
                    i = len(rows)
                    row = {c.name: generic(c, i) for c in spec.columns}
                    row.update(
                        game_id=str(game_id), play_id=str(play_id), nfl_id=str(nfl_id),
                        time=f"{season}-09-10T18:{play_id % 60:02d}:{f // 10:02d}.{(f % 10) * 100:03d}",
                        event={2: "ball_snap", 6: "pass_forward"}.get(f, "NA"),
                    )
                    rows.append(row)
    random.Random(season).shuffle(rows)
    return rows


def write_fixtures(original: Path) -> dict[str, list[dict]]:
    original.mkdir(parents=True, exist_ok=True)
    T = schema.TABLES
    tables = {
        "players": make_rows(T["players"], 3, nfl_id=list(map(str, PLAYER_IDS)),
                             draft_year=["2023", "2024", "2025"], draft_round=["1", "4", "NA"],
                             draft_overall_pick=["12", "120", "NA"], birth_date=["2001-02-03", "2000-12-31", "2002-07-04"]),
        "combine_results": make_rows(T["combine_results"], 3, nfl_id=list(map(str, PLAYER_IDS)),
                                     draft_year=["2023", "2024", "2025"], combine_position=["WR", "DL", "DB"],
                                     forty=["4.41", "NA", "4.52"], bench_reps=["NA", "25", "NA"]),
        "combine_tracking": make_rows(T["combine_tracking"], 40, nfl_id=lambda i: str(PLAYER_IDS[(i // 8) % 3]),
                                      draft_year=lambda i: str(2023 + (i // 8) % 3),
                                      event_id=lambda i: f"attempt-{i // 8}", attempt=lambda i: str(i // 24 + 1),
                                      drill_type=["FORTY_YARD_DASH"], drill_name=["40_yard_dash"],
                                      entity_type=["PLAYER", "PLAYER", "BALL"]),
        "games": [
            {"game_id": str(g), "game_key": str(i + 1), "season": str(s), "season_type": st, "week": str(w),
             "home_team_abbr": "AAA", "visitor_team_abbr": "BBB"}
            for i, (g, (s, st, w)) in enumerate(GAMES.items())
        ],
        "player_career_successes": make_rows(T["player_career_successes"], 3, nfl_id=list(map(str, PLAYER_IDS))),
        "player_play": make_rows(
            T["player_play"], 12,
            game_id=lambda i: str(list(GAMES)[i % len(GAMES)]), nfl_id=lambda i: str(PLAYER_IDS[i % 3]),
            lined_up_position=LINED_UP, route_ran=ROUTES, pass_result=PASS_RESULT,
            play_nullified_by_penalty=NULLIFIED, target=["TRUE", "FALSE"], in_motion_at_ball_snap=["NA", "TRUE"],
            separation_at_pass_forward=["NA", "1.75", "2.5"], game_clock=["15:00", "0:07"],
            play_description=lambda i: DESCRIPTION_WITH_NEWLINE if i == 3 else f"play {i}, short",
        ),
    }
    for season in schema.TRACKING_SEASONS:
        tables[f"game_tracking_{season}"] = tracking_rows(season)
    for name, rows in tables.items():
        write_csv(original / schema.TABLES[name].csv, schema.TABLES[name], rows)
    return tables


def run_build(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "DATA_DIR": str(root), "OUTPUT_DIR": str(root / "outputs")}
    cmd = [sys.executable, str(BUILD), "--data_dir", str(root), "--workers", "2", "--block_size_kb", "4", *args]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO)


def csv_records(path: Path) -> int:
    with open(path, newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rows = write_fixtures(root / "original")
    result = run_build(root)
    assert result.returncode == 0, result.stdout + result.stderr
    return root, rows, result


def out_dir(root: Path) -> Path:
    return cache.parquet_dir(root)


def read(root: Path, name: str) -> pa.Table:
    return pq.read_table(out_dir(root) / f"{name}.parquet")


def test_every_table_is_built_with_matching_row_counts(built):
    root, rows, _ = built
    record = cache.load_build_record(root)
    assert set(record) == set(schema.TABLES)
    for name, spec in schema.TABLES.items():
        expected = csv_records(root / "original" / spec.csv)
        assert expected == len(rows[name])
        assert record[name]["csv_rows"] == record[name]["parquet_rows"] == expected
        if spec.season is None:
            assert pq.ParquetFile(out_dir(root) / f"{name}.parquet").metadata.num_rows == expected
        else:
            part = out_dir(root) / cache.TRACKING_DATASET / f"season={spec.season}"
            assert ds.dataset(part, format="parquet", partitioning="hive").count_rows() == expected


def test_column_types_are_the_declared_ones(built):
    root, _, _ = built
    for name, spec in schema.TABLES.items():
        if spec.season is None:
            assert read(root, name).schema.equals(spec.arrow_schema(), check_metadata=False), name
    tracking = cache.tracking_dataset(root).schema
    declared = schema.TABLES["game_tracking_2023"].arrow_schema()
    for field in declared:
        assert tracking.field(field.name).type == field.type, field.name
    assert tracking.field("season").type == pa.int16()


def test_literal_na_is_kept_in_lined_up_position(built):
    root, rows, _ = built
    values = read(root, "player_play").column("lined_up_position").to_pylist()
    written = [r["lined_up_position"] for r in rows["player_play"]]
    assert values == [None if v == "" else v for v in written]
    assert values.count("NA") == written.count("NA") > 0


def test_na_and_empty_fields_are_missing_elsewhere(built):
    root, rows, _ = built
    pp = read(root, "player_play")
    written = rows["player_play"]
    assert pp.column("route_ran").to_pylist() == [None if r["route_ran"] in ("", "NA") else r["route_ran"] for r in written]
    assert pp.column("pass_result").to_pylist() == [None if r["pass_result"] == "" else r["pass_result"] for r in written]
    assert pp.column("separation_at_pass_forward").null_count == sum(r["separation_at_pass_forward"] == "NA" for r in written)
    assert pp.column("in_motion_at_ball_snap").null_count == sum(r["in_motion_at_ball_snap"] == "NA" for r in written)
    players = read(root, "players")
    assert players.column("draft_round").to_pylist() == [1, 4, None]
    combine = read(root, "combine_results")
    assert combine.column("forty").to_pylist() == [4.41, None, 4.52]
    event = cache.tracking_dataset(root).to_table(columns=["event"]).column("event")
    assert set(pc.unique(event).to_pylist()) == {None, "ball_snap", "pass_forward"}


def test_timestamps_and_dates_are_parsed(built):
    root, rows, _ = built
    tracking = cache.tracking_dataset(root).to_table(
        columns=["time"], filter=(ds.field("game_id") == 2023090701) & (ds.field("play_id") == 55)
                                 & (ds.field("nfl_id") == 101))
    times = tracking.column("time").to_pylist()
    assert tracking.schema.field("time").type == pa.timestamp("ms")
    assert times[:3] == [dt.datetime(2023, 9, 10, 18, 55, 0, k * 100_000) for k in range(3)]
    combine_times = read(root, "combine_tracking").column("time")
    first = rows["combine_tracking"][0]["time"]
    assert combine_times[0].as_py() == dt.datetime.fromisoformat(first)
    assert read(root, "players").column("birth_date").to_pylist() == [
        dt.date(2001, 2, 3), dt.date(2000, 12, 31), dt.date(2002, 7, 4)]


def test_booleans_and_text_values(built):
    root, rows, _ = built
    pp = read(root, "player_play")
    written = rows["player_play"]
    assert pp.column("play_nullified_by_penalty").to_pylist() == [r["play_nullified_by_penalty"] == "Y" for r in written]
    assert pp.column("target").to_pylist() == [r["target"] == "TRUE" for r in written]
    assert pp.column("game_clock").to_pylist() == [r["game_clock"] for r in written]


def test_quoted_line_breaks_survive(built):
    root, rows, _ = built
    path = root / "original" / "player_play.csv"
    assert cache.count_csv_lines(path) > cache.count_csv_records(path) == len(rows["player_play"])
    assert read(root, "player_play").column("play_description").to_pylist()[3] == DESCRIPTION_WITH_NEWLINE


def test_tracking_is_partitioned_by_season_and_game_and_sorted(built):
    root, rows, _ = built
    base = out_dir(root) / cache.TRACKING_DATASET
    for game_id, (season, _, _) in GAMES.items():
        assert (base / f"season={season}" / f"game_id={game_id}" / "part-0.parquet").is_file()
    table = cache.tracking_dataset(root).to_table()
    assert table.num_rows == sum(len(rows[f"game_tracking_{s}"]) for s in schema.TRACKING_SEASONS)
    pairs = set(zip(table.column("season").to_pylist(), table.column("game_id").to_pylist()))
    assert pairs == {(s, g) for g, (s, _, _) in GAMES.items()}
    for path in base.glob("season=*/game_id=*/part-0.parquet"):
        t = pq.ParquetFile(path).read()
        assert "game_id" not in t.column_names and "season" not in t.column_names
        keys = list(zip(*(t.column(k).to_pylist() for k in ("play_id", "nfl_id", "time"))))
        assert keys == sorted(keys), path
        assert pq.ParquetFile(path).metadata.num_row_groups == 1
    lazy = cache.scan("game_tracking", root)
    counts = lazy.group_by("season").agg(pl.len().alias("n")).sort("season").collect()
    assert counts["season"].to_list() == list(schema.TRACKING_SEASONS)
    assert counts["n"].to_list() == [len(rows[f"game_tracking_{s}"]) for s in schema.TRACKING_SEASONS]


def test_rerun_skips_unchanged_tables_and_force_rebuilds_identically(tmp_path):
    write_fixtures(tmp_path / "original")
    first = run_build(tmp_path)
    assert first.returncode == 0, first.stderr
    before = {n: read(tmp_path, n) for n, s in schema.TABLES.items() if s.season is None}
    before_tracking = cache.tracking_dataset(tmp_path).to_table().sort_by([("game_id", "ascending")])

    again = run_build(tmp_path)
    assert again.returncode == 0, again.stderr
    assert again.stdout.count("unchanged, skipped") == len(schema.TABLES)

    forced = run_build(tmp_path, "--force")
    assert forced.returncode == 0, forced.stderr
    assert "unchanged, skipped" not in forced.stdout
    for name, table in before.items():
        assert read(tmp_path, name).equals(table), name
    after_tracking = cache.tracking_dataset(tmp_path).to_table().sort_by([("game_id", "ascending")])
    assert after_tracking.equals(before_tracking)
    assert not (out_dir(tmp_path) / cache.STAGING).exists()
    assert len(list((out_dir(tmp_path) / cache.TRACKING_DATASET).glob("season=*/game_id=*/*.parquet"))) == len(GAMES)


def test_a_bad_value_stops_the_build_and_keeps_the_previous_output(tmp_path):
    rows = write_fixtures(tmp_path / "original")
    assert run_build(tmp_path, "--tables", "games").returncode == 0
    good = read(tmp_path, "games")
    bad = [dict(r) for r in rows["games"]]
    bad[1]["week"] = "seven"
    write_csv(tmp_path / "original" / "games.csv", schema.TABLES["games"], bad)
    result = run_build(tmp_path, "--tables", "games")
    assert result.returncode != 0
    assert read(tmp_path, "games").equals(good)


def test_a_changed_header_stops_the_build(tmp_path):
    rows = write_fixtures(tmp_path / "original")
    spec = schema.TABLES["players"]
    write_csv(tmp_path / "original" / spec.csv, spec, rows["players"],
              header=[c.name for c in spec.columns] + ["surprise_column"])
    result = run_build(tmp_path, "--tables", "players")
    assert result.returncode != 0
    assert "header does not match" in result.stderr
