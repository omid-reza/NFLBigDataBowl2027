from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import pyarrow as pa

NULL_TOKENS = ("", "NA")
TRUE_VALUES = ("TRUE", "True", "true", "Y")
FALSE_VALUES = ("FALSE", "False", "false", "N")

GAME_ID = pa.int64()
PLAY_ID = pa.int32()
NFL_ID = pa.int32()
YEAR = pa.int16()
INT = pa.int32()
FLOAT = pa.float64()
TEXT = pa.string()
FLAG = pa.bool_()
TIME = pa.timestamp("ms")
DATE = pa.date32()


@dataclass(frozen=True)
class Column:
    name: str
    type: pa.DataType
    parse: str | None = None
    keep_literal_na: bool = False

    @property
    def read_type(self) -> pa.DataType:
        if pa.types.is_timestamp(self.type) or pa.types.is_date(self.type):
            return pa.string()
        return self.type


@dataclass(frozen=True)
class TableSpec:
    name: str
    csv: str
    columns: tuple[Column, ...]
    quoted_newlines: bool = False
    season: int | None = None
    partition: tuple[str, ...] = ()
    sort_by: tuple[str, ...] = ()

    def arrow_schema(self) -> pa.Schema:
        return pa.schema([(c.name, c.type) for c in self.columns])

    def column(self, name: str) -> Column:
        return next(c for c in self.columns if c.name == name)

    def fingerprint(self) -> str:
        blob = {
            "csv": self.csv,
            "columns": [(c.name, str(c.type), c.parse, c.keep_literal_na) for c in self.columns],
            "quoted_newlines": self.quoted_newlines,
            "season": self.season,
            "partition": self.partition,
            "sort_by": self.sort_by,
            "null_tokens": NULL_TOKENS,
            "true": TRUE_VALUES,
            "false": FALSE_VALUES,
        }
        return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def _cols(*pairs) -> tuple[Column, ...]:
    return tuple(p if isinstance(p, Column) else Column(*p) for p in pairs)


PLAYERS = TableSpec("players", "players.csv", _cols(
    ("nfl_id", NFL_ID),
    ("display_name", TEXT),
    ("draft_year", YEAR),
    ("nfl_position", TEXT),
    Column("birth_date", DATE, parse="%Y-%m-%d"),
    ("college_name", TEXT),
    ("college_conference", TEXT),
    ("draft_round", INT),
    ("draft_pick_within_round", INT),
    ("draft_overall_pick", INT),
))

COMBINE_RESULTS = TableSpec("combine_results", "combine_results.csv", _cols(
    ("draft_year", YEAR),
    ("nfl_id", NFL_ID),
    ("combine_position", TEXT),
    ("combine_height", FLOAT),
    ("combine_weight", INT),
    ("hand_size", FLOAT),
    ("arm_length", FLOAT),
    ("wing_span", FLOAT),
    ("ten_yd_split", FLOAT),
    ("forty", FLOAT),
    ("vertical", FLOAT),
    ("broad_jump", INT),
    ("three_cone", FLOAT),
    ("short_shuttle", FLOAT),
    ("bench_reps", INT),
    ("ngs_athleticism_score", INT),
    ("ngs_college_production_score", INT),
    ("ngs_final_score", INT),
))

COMBINE_TRACKING = TableSpec("combine_tracking", "combine_tracking.csv", _cols(
    ("draft_year", YEAR),
    ("event_id", TEXT),
    ("nfl_id", NFL_ID),
    ("entity_type", TEXT),
    Column("time", TIME),
    ("drill_type", TEXT),
    ("drill_name", TEXT),
    ("attempt", INT),
    ("x", FLOAT),
    ("y", FLOAT),
    ("s", FLOAT),
    ("a", FLOAT),
    ("dis", FLOAT),
    ("dir", FLOAT),
))

GAMES = TableSpec("games", "games.csv", _cols(
    ("game_id", GAME_ID),
    ("game_key", INT),
    ("season", YEAR),
    ("season_type", TEXT),
    ("week", INT),
    ("home_team_abbr", TEXT),
    ("visitor_team_abbr", TEXT),
))

PLAYER_CAREER_SUCCESSES = TableSpec("player_career_successes", "player_career_successes.csv", _cols(
    ("nfl_id", NFL_ID),
    ("career_offensive_snaps", INT),
    ("career_defensive_snaps", INT),
    ("career_special_teams_snaps", INT),
    ("career_games_active", INT),
    ("career_games_started", INT),
    ("ap_all_pro_1st_team", INT),
    ("ap_all_pro_2nd_team", INT),
    ("pro_bowl_original_ballot", INT),
))

PLAYER_PLAY = TableSpec("player_play", "player_play.csv", _cols(
    ("game_id", GAME_ID),
    ("play_id", PLAY_ID),
    ("team_abbr", TEXT),
    ("nfl_id", NFL_ID),
    Column("lined_up_position", TEXT, keep_literal_na=True),
    ("play_description", TEXT),
    ("quarter", INT),
    ("down", INT),
    ("yards_to_go", INT),
    ("possession_team", TEXT),
    ("yardline_side", TEXT),
    ("yardline_number", INT),
    ("game_clock", TEXT),
    ("pre_snap_home_score", INT),
    ("pre_snap_visitor_score", INT),
    ("play_direction", TEXT),
    ("pre_snap_home_team_win_probability", FLOAT),
    ("pre_snap_visitor_team_win_probability", FLOAT),
    ("home_team_win_probability_added", FLOAT),
    ("visitor_team_win_probility_added", FLOAT),
    ("expected_points_added", FLOAT),
    ("expected_points", FLOAT),
    ("offense_formation", TEXT),
    ("receiver_alignment", TEXT),
    ("pass_result", TEXT),
    ("pass_length", INT),
    ("play_nullified_by_penalty", FLAG),
    ("penalty_yards", INT),
    ("pre_penalty_yards_gained", INT),
    ("yards_gained", INT),
    ("team_coverage_man_zone", TEXT),
    ("team_coverage_type", TEXT),
    ("in_motion_at_ball_snap", FLAG),
    ("target", FLAG),
    ("rec_yards", INT),
    ("rush_yards", INT),
    ("yards_after_catch", INT),
    ("fumble", INT),
    ("fumble_lost", INT),
    ("route_ran", TEXT),
    ("separation_at_pass_forward", FLOAT),
    ("cushion", FLOAT),
    ("expected_yards_after_catch", FLOAT),
    ("dropback_duration", FLOAT),
    ("extended_sack_allowed", FLOAT),
    ("pass_rushers_encountered", INT),
    ("peak_pressure_probability_allowed", FLOAT),
    ("pressure_allowed", FLAG),
    ("sack_allowed", FLOAT),
    ("time_to_pressure_allowed", FLOAT),
    ("quick_pressure", FLAG),
    ("unblocked_pressure", FLAG),
    ("blitzing", FLAG),
    ("player_get_off", FLOAT),
    ("sack", FLOAT),
    ("tackle", INT),
    ("assist", INT),
    ("caused_forced_fumble", INT),
    ("recovered_fumble", FLAG),
    ("tackle_for_loss", FLAG),
    ("time_to_pressure", FLOAT),
    ("time_to_qb_hurry", FLOAT),
    ("coverage_assignment", TEXT),
    ("coverage_assignment_at_snap", TEXT),
), quoted_newlines=True)

TRACKING_COLUMNS = _cols(
    ("game_id", GAME_ID),
    ("play_id", PLAY_ID),
    ("nfl_id", NFL_ID),
    Column("time", TIME),
    ("x", FLOAT),
    ("y", FLOAT),
    ("s", FLOAT),
    ("a", FLOAT),
    ("dis", FLOAT),
    ("o", FLOAT),
    ("dir", FLOAT),
    ("event", TEXT),
)
TRACKING_SEASONS = (2023, 2024, 2025)


def _tracking(season: int) -> TableSpec:
    return TableSpec(
        f"game_tracking_{season}", f"game_tracking_{season}.csv", TRACKING_COLUMNS,
        season=season, partition=("game_id",), sort_by=("play_id", "nfl_id", "time"),
    )


TABLES: dict[str, TableSpec] = {
    spec.name: spec
    for spec in (
        PLAYERS, COMBINE_RESULTS, COMBINE_TRACKING, GAMES, PLAYER_CAREER_SUCCESSES, PLAYER_PLAY,
        *(_tracking(s) for s in TRACKING_SEASONS),
    )
}
CSV_FILES = tuple(spec.csv for spec in TABLES.values())
