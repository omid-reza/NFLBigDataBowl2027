from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import polars as pl

from bdb27 import cache
from bdb27._frames import Frame, as_lazy

TABLES: tuple[str, ...] = (
    "players", "combine_results", "combine_tracking", "games", "player_career_successes", "player_play",
    cache.TRACKING_DATASET,
)
PLAY_KEYS: tuple[str, ...] = ("game_id", "play_id", "nfl_id")
REGULAR_SEASON = "REG"
PLAYER_ENTITY = "PLAYER"
DAYS_PER_YEAR = 365.25


def scan_table(name: str, data_dir: Path) -> pl.LazyFrame:
    if name not in TABLES:
        raise KeyError(f"unknown table {name!r}; known: {list(TABLES)}")
    return cache.scan(name, Path(data_dir))


def players(data_dir: Path) -> pl.LazyFrame:
    return scan_table("players", data_dir)


def combine_results(data_dir: Path) -> pl.LazyFrame:
    return scan_table("combine_results", data_dir)


def combine_tracking(data_dir: Path) -> pl.LazyFrame:
    return scan_table("combine_tracking", data_dir)


def games(data_dir: Path) -> pl.LazyFrame:
    return scan_table("games", data_dir)


def player_career_successes(data_dir: Path) -> pl.LazyFrame:
    return scan_table("player_career_successes", data_dir)


def player_play(data_dir: Path) -> pl.LazyFrame:
    return scan_table("player_play", data_dir)


def game_tracking(data_dir: Path, seasons: Iterable[int] | None = None) -> pl.LazyFrame:
    lf = scan_table(cache.TRACKING_DATASET, data_dir)
    if seasons is not None:
        lf = lf.filter(pl.col("season").is_in([int(s) for s in seasons]))
    return lf


def game_tracking_game(data_dir: Path, season: int, game_id: int) -> pl.LazyFrame | None:
    part = cache.parquet_dir(Path(data_dir)) / cache.TRACKING_DATASET / f"season={int(season)}" / (
        f"game_id={int(game_id)}")
    files = sorted(part.glob("*.parquet")) if part.is_dir() else []
    if not files:
        return None
    return pl.scan_parquet(files, hive_partitioning=False).with_columns(
        season=pl.lit(int(season), dtype=pl.Int16), game_id=pl.lit(int(game_id), dtype=pl.Int64))


def combine_player_frames(combine_tracking: Frame, drill_types: Iterable[str] | None = None) -> pl.LazyFrame:
    lf = as_lazy(combine_tracking).filter(pl.col("entity_type") == PLAYER_ENTITY)
    if drill_types is not None:
        lf = lf.filter(pl.col("drill_type").is_in(list(drill_types)))
    return lf


def position_groups(combine_results: Frame) -> pl.LazyFrame:
    return as_lazy(combine_results).select("nfl_id", pl.col("combine_position").alias("position_group"))


def regular_season_plays(player_play: Frame, games: Frame) -> pl.LazyFrame:
    g = as_lazy(games).select("game_id", "season", "season_type", "week")
    return (as_lazy(player_play).join(g, on="game_id", how="inner")
            .filter((pl.col("season_type") == REGULAR_SEASON) & pl.col("play_nullified_by_penalty").not_()))


def regular_season_frames(tracking: Frame, plays: Frame) -> pl.LazyFrame:
    keys = list(PLAY_KEYS)
    return as_lazy(tracking).join(as_lazy(plays).select(keys).unique(), on=keys, how="semi")


def is_dropback(pass_result: str = "pass_result") -> pl.Expr:
    return pl.col(pass_result).is_not_null()


def experience_year(season: str = "season", draft_year: str = "draft_year") -> pl.Expr:
    return (pl.col(season).cast(pl.Int16) - pl.col(draft_year).cast(pl.Int16) + 1).cast(pl.Int16).alias(
        "experience_year")


def game_date(game_id: str = "game_id") -> pl.Expr:
    return ((pl.col(game_id) // 100).cast(pl.String).str.to_date("%Y%m%d", strict=False)).alias("game_date")


def age_years(birth_date: str = "birth_date", on: str = "game_date") -> pl.Expr:
    return ((pl.col(on) - pl.col(birth_date)).dt.total_days() / DAYS_PER_YEAR).alias("age")


def add_player_context(plays: Frame, players: Frame) -> pl.LazyFrame:
    p = as_lazy(players).select("nfl_id", "draft_year", "birth_date")
    return (as_lazy(plays).join(p, on="nfl_id", how="left")
            .with_columns(experience_year(), game_date())
            .with_columns(age_years()))
