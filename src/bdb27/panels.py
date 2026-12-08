from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

import polars as pl

from bdb27 import getoff, screen, separation, traits
from bdb27 import io as bio
from bdb27._frames import Frame, as_frame, require

SPEED_COLUMN = "speed_ratio"
SPEED_STATISTIC = "p90"
PRESSURE = "pressure"
PRESSURE_FIELD = "time_to_pressure"
RECEIVER_GROUPS: tuple[str, ...] = traits.RECEIVER_GROUPS
VALUE = screen.VALUE
BY: tuple[str, ...] = screen.BY


def speed_rows(plays: Frame) -> pl.DataFrame:
    df = as_frame(plays)
    require(df, [*screen.ROW_COLUMNS, SPEED_COLUMN, "combine_ss05", "age"], "speed_rows")
    v = pl.col(SPEED_COLUMN).cast(pl.Float64)
    return (df.filter(v.is_not_null() & v.is_finite())
            .select(*screen.ROW_COLUMNS, v.alias(VALUE), pl.col("combine_ss05").cast(pl.Float64),
                    pl.col("age").cast(pl.Float64))
            .with_columns(pl.col("position_group").fill_null(screen.NO_GROUP))
            .sort("nfl_id", "season", "game_id", "play_id"))


def _per_player_season(rows: pl.DataFrame) -> pl.DataFrame:
    return rows.group_by(list(BY)).agg(pl.col("combine_ss05").first(), age=pl.col("age").mean())


def speed_values(rows: pl.DataFrame, *, draw_size: int, seed: int, n_draws: int) -> pl.DataFrame:
    values = screen.season_values(rows, statistic=SPEED_STATISTIC, draw_size=draw_size, seed=seed, n_draws=n_draws)
    return (values.rename({VALUE: "ratio"})
            .join(_per_player_season(rows), on=list(BY), how="left")
            .with_columns((pl.col("ratio") * pl.col("combine_ss05")).alias(VALUE))
            .sort(list(BY)))


def speed_halves(rows: pl.DataFrame, *, draw_size: int, seed: int, n_draws: int) -> pl.DataFrame:
    halves = screen.half_values(rows, statistic=SPEED_STATISTIC, draw_size=draw_size, seed=seed, n_draws=n_draws)
    c = rows.group_by(list(BY)).agg(pl.col("combine_ss05").first())
    return (halves.join(c, on=list(BY), how="left")
            .with_columns(pl.col("first") * pl.col("combine_ss05"), pl.col("second") * pl.col("combine_ss05"))
            .sort(list(BY)))


def load_speed_rows(data_dir: Path, seasons: Iterable[int]) -> pl.DataFrame:
    return speed_rows(traits.read_game_tables(data_dir, "speed", seasons))


def separation_rows(plays: Frame, reference_players: Iterable[int], *, by: Sequence[str] = ()) -> pl.DataFrame:
    routes = separation.route_rows(as_frame(plays)).collect()
    reference = sorted({int(p) for p in reference_players})
    if not routes.height or not reference:
        return pl.DataFrame(schema={**{c: routes.schema[c] for c in screen.ROW_COLUMNS}, VALUE: pl.Float64})
    adjusted = separation.route_adjusted_separation(routes, reference, by=by)
    return screen.eligible_rows(adjusted, separation.ADJUSTED)


def load_separation_plays(data_dir: Path, seasons: Iterable[int]) -> pl.DataFrame:
    return traits.read_game_tables(data_dir, "separation", seasons)


def pressure_rows(rushes: Frame) -> pl.DataFrame:
    df = as_frame(rushes)
    require(df, [*screen.ROW_COLUMNS, PRESSURE_FIELD], "pressure_rows")
    return (df.select(*screen.ROW_COLUMNS, pl.col(PRESSURE_FIELD).is_not_null().cast(pl.Float64).alias(VALUE))
            .with_columns(pl.col("position_group").fill_null(screen.NO_GROUP))
            .sort("nfl_id", "season", "game_id", "play_id"))


def load_pressure_rows(data_dir: Path, seasons: Iterable[int]) -> pl.DataFrame:
    out = []
    pp, games = bio.player_play(data_dir), bio.games(data_dir)
    players, combine = bio.players(data_dir), bio.combine_results(data_dir)
    for season in seasons:
        plays = traits.season_plays(pp, games, players, combine, int(season))
        rushes = getoff.pass_rush_plays(plays).filter(pl.col("position_group") == traits.DL_GROUP)
        out.append(rushes.select(*screen.ROW_COLUMNS, PRESSURE_FIELD).collect())
    return pressure_rows(pl.concat(out, how="vertical"))


def result_values(rows: pl.DataFrame, *, draw_size: int, seed: int, n_draws: int) -> pl.DataFrame:
    return screen.season_values(rows, statistic="mean", draw_size=draw_size, seed=seed, n_draws=n_draws)


def combine_features(combine_results: Frame, combine_table: Frame, features: Sequence[str]) -> pl.DataFrame:
    cr = as_frame(combine_results)
    ct = as_frame(combine_table).select("nfl_id", "combine_ss05")
    df = cr.join(ct, on="nfl_id", how="left").rename({"combine_position": "position_group"})
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise KeyError(f"unknown Combine features {missing}; available: {sorted(df.columns)}")
    return df.select("nfl_id", "position_group", "draft_year", *[pl.col(f).cast(pl.Float64) for f in features])


def load_combine_features(data_dir: Path, features: Sequence[str]) -> pl.DataFrame:
    return combine_features(bio.combine_results(data_dir), pl.read_parquet(traits.combine_path(data_dir)), features)


def season_roles(plays: Frame) -> pl.DataFrame:
    df = as_frame(plays)
    require(df, ["nfl_id", "season", "team_abbr", "lined_up_position"], "season_roles")

    def modal(column: str, name: str) -> pl.DataFrame:
        counts = df.group_by("nfl_id", "season", column).len()
        return (counts.sort(["nfl_id", "season", "len", column], descending=[False, False, True, False])
                .group_by("nfl_id", "season", maintain_order=True).first()
                .select("nfl_id", "season", pl.col(column).alias(name)))

    n = df.group_by("nfl_id", "season").agg(n_rows=pl.len().cast(pl.Int64))
    return (n.join(modal("team_abbr", "team"), on=["nfl_id", "season"])
            .join(modal("lined_up_position", "alignment"), on=["nfl_id", "season"]).sort("nfl_id", "season"))


def stable_players(roles: pl.DataFrame) -> pl.DataFrame:
    require(roles, ["nfl_id", "season", "team", "alignment"], "stable_players")
    return (roles.group_by("nfl_id")
            .agg(n_seasons=pl.len().cast(pl.Int64), n_teams=pl.col("team").n_unique().cast(pl.Int64),
                 n_alignments=pl.col("alignment").n_unique().cast(pl.Int64))
            .with_columns(stable=(pl.col("n_teams") == 1) & (pl.col("n_alignments") == 1))
            .sort("nfl_id"))


def later_seasons(roles: pl.DataFrame) -> pl.DataFrame:
    last = roles.group_by("nfl_id").agg(last_season=pl.col("season").max())
    return (roles.select("nfl_id", "season").join(last, on="nfl_id")
            .with_columns(has_later=pl.col("season") < pl.col("last_season"))
            .drop("last_season").sort("nfl_id", "season"))


def load_roles(data_dir: Path, seasons: Iterable[int]) -> pl.DataFrame:
    plays = (bio.regular_season_plays(bio.player_play(data_dir), bio.games(data_dir))
             .filter(pl.col("season").is_in([int(s) for s in seasons]))
             .select("nfl_id", "season", "team_abbr", "lined_up_position").collect())
    return season_roles(plays)


def restrict(frame: pl.DataFrame, players: Iterable[int] | pl.Series) -> pl.DataFrame:
    ids = players.to_list() if isinstance(players, pl.Series) else [int(p) for p in players]
    return frame.filter(pl.col("nfl_id").is_in(ids))
