from __future__ import annotations

import datetime as dt

import polars as pl
import pytest
from synthetic import frame_times, write_cache

from bdb27 import cache, schema
from bdb27 import io as bio


def small_cache(tmp_path):
    write_cache(
        tmp_path,
        tables={
            "players": {"nfl_id": [101, 102], "draft_year": [2023, 2024],
                        "birth_date": [dt.date(2000, 9, 7), dt.date(2001, 1, 1)], "display_name": ["A", "B"]},
            "combine_results": {"nfl_id": [101, 102], "draft_year": [2023, 2024], "combine_position": ["WR", "DL"]},
            "combine_tracking": {"nfl_id": [101, 101, 102], "event_id": ["e1", "e1", "e2"],
                                 "entity_type": ["PLAYER", "BALL", "PLAYER"],
                                 "drill_type": ["FORTY_YARD_DASH", "FORTY_YARD_DASH", "SHORT_SHUTTLE"],
                                 "time": frame_times(3)},
            "games": {"game_id": [2023090701, 2023081001, 2024091501], "season": [2023, 2023, 2024],
                      "season_type": ["REG", "PRE", "REG"], "week": [1, 0, 2]},
            "player_career_successes": {"nfl_id": [101, 102]},
            "player_play": {"game_id": [2023090701, 2023090701, 2023081001, 2024091501],
                            "play_id": [1, 2, 3, 4], "nfl_id": [101, 101, 101, 102],
                            "play_nullified_by_penalty": [False, True, False, False]},
        },
        tracking={
            (2023, 2023090701): {"play_id": [1, 1, 2], "nfl_id": [101, 101, 101], "time": frame_times(3),
                                 "x": [1.0, 2.0, 3.0], "y": [0.0, 0.0, 0.0]},
            (2024, 2024091501): {"play_id": [4, 4], "nfl_id": [102, 102], "time": frame_times(2),
                                 "x": [5.0, 6.0], "y": [1.0, 1.0]},
        },
    )
    return tmp_path


def test_loaders_return_lazy_frames_with_the_declared_columns(tmp_path):
    data_dir = small_cache(tmp_path)
    loaders = {"players": bio.players, "combine_results": bio.combine_results,
               "combine_tracking": bio.combine_tracking, "games": bio.games,
               "player_career_successes": bio.player_career_successes, "player_play": bio.player_play}
    for name, loader in loaders.items():
        lf = loader(data_dir)
        assert isinstance(lf, pl.LazyFrame)
        df = lf.collect()
        assert df.columns == [c.name for c in schema.TABLES[name].columns]
        assert df.equals(bio.scan_table(name, data_dir).collect())
    assert bio.players(data_dir).collect().height == 2
    with pytest.raises(KeyError):
        bio.scan_table("not_a_table", data_dir)


def test_game_tracking_restores_partitions_and_filters_seasons(tmp_path):
    data_dir = small_cache(tmp_path)
    gt = bio.game_tracking(data_dir).collect()
    assert gt.height == 5
    assert {"season", "game_id"} <= set(gt.columns)
    assert sorted(gt.select("season", "game_id").unique().rows()) == [(2023, 2023090701), (2024, 2024091501)]
    only = bio.game_tracking(data_dir, seasons=[2024]).collect()
    assert only["season"].unique().to_list() == [2024]
    assert only.height == 2
    assert cache.TRACKING_DATASET in bio.TABLES


def test_regular_season_plays_keep_reg_games_not_nullified():
    games = pl.DataFrame({"game_id": [1, 2, 3], "season": [2023, 2023, 2024],
                          "season_type": ["REG", "PRE", "REG"], "week": [1, 0, 5]})
    plays = pl.DataFrame({"game_id": [1, 1, 2, 3, 3, 4], "play_id": [10, 11, 12, 13, 14, 15], "nfl_id": [7] * 6,
                          "play_nullified_by_penalty": [False, True, False, False, None, False]})
    out = bio.regular_season_plays(plays, games).collect().sort("play_id")
    assert out["play_id"].to_list() == [10, 13]
    assert out["season"].to_list() == [2023, 2024]
    assert set(out["season_type"]) == {"REG"}


def test_regular_season_view_on_the_cache(tmp_path):
    data_dir = small_cache(tmp_path)
    plays = bio.regular_season_plays(bio.player_play(data_dir), bio.games(data_dir)).collect().sort("play_id")
    assert plays["play_id"].to_list() == [1, 4]
    frames = bio.regular_season_frames(bio.game_tracking(data_dir), plays).collect()
    assert sorted(frames["play_id"].to_list()) == [1, 1, 4, 4]


def test_experience_year():
    df = pl.DataFrame({"season": [2023, 2024, 2025, 2025, 2024], "draft_year": [2023, 2023, 2023, 2025, 2024]})
    assert df.select(bio.experience_year())["experience_year"].to_list() == [1, 2, 3, 1, 1]


def test_game_date_comes_from_the_game_id():
    df = pl.DataFrame({"game_id": [2023090701, 2023080351, 2026020800, 2023133101, 12]})
    got = df.select(bio.game_date())["game_date"].to_list()
    assert got == [dt.date(2023, 9, 7), dt.date(2023, 8, 3), dt.date(2026, 2, 8), None, None]


def test_age_at_a_game():
    birth, game = dt.date(2000, 9, 7), dt.date(2023, 9, 7)
    df = pl.DataFrame({"birth_date": [birth], "game_date": [game]})
    age = df.select(bio.age_years())["age"][0]
    assert age == pytest.approx((game - birth).days / 365.25)
    assert age == pytest.approx(23.0, abs=0.01)


def test_add_player_context():
    plays = pl.DataFrame({"game_id": [2023090701, 2025091401, 2024091501], "nfl_id": [101, 101, 999],
                          "season": [2023, 2025, 2024]})
    players = pl.DataFrame({"nfl_id": [101], "draft_year": [2023], "birth_date": [dt.date(2000, 9, 7)]})
    out = bio.add_player_context(plays, players).collect().sort("game_id")
    assert out["experience_year"].to_list() == [1, None, 3]
    assert out["game_date"].to_list() == [dt.date(2023, 9, 7), dt.date(2024, 9, 15), dt.date(2025, 9, 14)]
    assert out["age"][0] == pytest.approx((dt.date(2023, 9, 7) - dt.date(2000, 9, 7)).days / 365.25)
    assert out["age"][1] is None


def test_dropback_and_combine_player_frames(tmp_path):
    df = pl.DataFrame({"pass_result": ["C", None, "R", "S", "IN", "I"]})
    assert df.select(bio.is_dropback())["pass_result"].to_list() == [True, False, True, True, True, True]
    data_dir = small_cache(tmp_path)
    frames = bio.combine_player_frames(bio.combine_tracking(data_dir)).collect()
    assert frames["entity_type"].unique().to_list() == ["PLAYER"]
    assert frames.height == 2
    forty = bio.combine_player_frames(bio.combine_tracking(data_dir), ["FORTY_YARD_DASH"]).collect()
    assert forty["event_id"].to_list() == ["e1"]
    groups = bio.position_groups(bio.combine_results(data_dir)).collect().sort("nfl_id")
    assert groups.rows() == [(101, "WR"), (102, "DL")]


def test_submodules_do_not_shadow_the_standard_library():
    import io
    import signal

    import bdb27.io
    import bdb27.signal

    assert io is not bdb27.io and signal is not bdb27.signal
    assert hasattr(io, "StringIO") and hasattr(signal, "SIGTERM")
    assert "bdb27" not in (getattr(io, "__file__", None) or "")
    assert "bdb27" not in (getattr(signal, "__file__", None) or "")
