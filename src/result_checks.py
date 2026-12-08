from __future__ import annotations

import time
from pathlib import Path

import click
import polars as pl

from bdb27 import cache, getoff, traits
from bdb27 import io as bio
from bdb27.report import run_info, write_json

REPO = Path(__file__).resolve().parents[1]
SEASONS = (2023, 2024, 2025)
PRESSURE_FIELDS = ("time_to_pressure", "time_to_qb_hurry", "sack", "quick_pressure", "unblocked_pressure")
FEATURES = ("combine_height", "combine_weight", "forty", "ten_yd_split", "three_cone", "short_shuttle")


def is_set(column: str) -> pl.Expr:
    c = pl.col(column)
    if column == "sack":
        return c.fill_null(0) > 0
    if column in ("quick_pressure", "unblocked_pressure"):
        return c.fill_null(False)
    return c.is_not_null()


def pressure_counts(rushes: pl.DataFrame) -> dict:
    flags = rushes.select(**{f: is_set(f) for f in PRESSURE_FIELDS}, season=pl.col("season"))
    out: dict = {}
    for (season,), part in sorted(flags.group_by("season")):
        n = part.height
        entry = {"pass_rushes": n, "players": None}
        entry.update({f"{f}_set": int(part[f].sum()) for f in PRESSURE_FIELDS})
        p, h, s = part["time_to_pressure"], part["time_to_qb_hurry"], part["sack"]
        entry.update(
            pressure_and_hurry=int((p & h).sum()), hurry_without_pressure=int((h & ~p).sum()),
            sack_without_pressure=int((s & ~p).sum()), pressure_or_sack=int((p | s).sum()),
            any_of_pressure_hurry_sack=int((p | h | s).sum()),
            unblocked_set_on=int(rushes.filter(pl.col("season") == season)["unblocked_pressure"].is_not_null().sum()),
            sack_set_on=int(rushes.filter(pl.col("season") == season)["sack"].is_not_null().sum()),
        )
        out[str(season)] = entry
    for season, k in rushes.group_by("season").agg(pl.col("nfl_id").n_unique()).iter_rows():
        out[str(season)]["players"] = int(k)
    return out


def modal(df: pl.DataFrame, column: str) -> pl.DataFrame:
    counts = df.group_by("nfl_id", "season", column).len()
    return (counts.sort(["nfl_id", "season", "len", column], descending=[False, False, True, False])
            .group_by("nfl_id", "season", maintain_order=True).first()
            .select("nfl_id", "season", pl.col(column).alias(f"modal_{column}")))


@click.command()
@click.option("--data_dir", type=click.Path(path_type=Path), default=None, help="data root (default $DATA_DIR)")
@click.option("--output_json", type=click.Path(path_type=Path),
              default=REPO / "outputs" / "result_checks" / "result_checks.json")
def main(data_dir: Path | None, output_json: Path) -> None:
    t0 = time.time()
    data_dir = data_dir or cache.default_data_dir()
    plays = bio.regular_season_plays(bio.player_play(data_dir), bio.games(data_dir))
    plays = plays.join(bio.position_groups(bio.combine_results(data_dir)), on="nfl_id", how="left").collect()

    rushes = getoff.pass_rush_plays(plays).filter(pl.col("position_group") == traits.DL_GROUP).collect()
    alignment = {str(g): {str(a): int(n) for a, n in part.group_by("lined_up_position").len()
                          .sort("len", descending=True).iter_rows()}
                 for (g,), part in sorted(plays.group_by("position_group"), key=lambda kv: str(kv[0]))}

    seasons = modal(plays, "team_abbr").join(modal(plays, "lined_up_position"), on=["nfl_id", "season"])
    per_player = seasons.group_by("nfl_id").agg(
        n_seasons=pl.len(), teams=pl.col("modal_team_abbr").n_unique(),
        alignments=pl.col("modal_lined_up_position").n_unique())
    per_player = per_player.join(plays.select("nfl_id", "position_group").unique("nfl_id"), on="nfl_id", how="left")
    multi = per_player.filter(pl.col("n_seasons") >= 2)
    team_alignment = {
        "players_with_two_or_more_seasons": multi.height,
        "team_changed": int((multi["teams"] > 1).sum()),
        "alignment_changed": int((multi["alignments"] > 1).sum()),
        "either_changed": int(((multi["teams"] > 1) | (multi["alignments"] > 1)).sum()),
        "by_group": {str(g): {"players": part.height, "team_changed": int((part["teams"] > 1).sum()),
                              "alignment_changed": int((part["alignments"] > 1).sum()),
                              "stable": int(((part["teams"] == 1) & (part["alignments"] == 1)).sum())}
                     for (g,), part in sorted(multi.group_by("position_group"), key=lambda kv: str(kv[0]))},
    }

    combine = bio.combine_results(data_dir).collect()
    reference = pl.read_parquet(traits.combine_path(data_dir)).select("nfl_id", "combine_ss05")
    combine = combine.join(reference, on="nfl_id", how="left")
    features = {}
    for (g,), part in sorted(combine.group_by("combine_position"), key=lambda kv: str(kv[0])):
        entry = {"players": part.height}
        entry.update({f: int(part[f].is_not_null().sum()) for f in (*FEATURES, "combine_ss05")})
        entry["all_of_height_weight_forty_ten_ss05"] = int(part.filter(
            pl.all_horizontal(pl.col(f).is_not_null() for f in
                              ("combine_height", "combine_weight", "forty", "ten_yd_split", "combine_ss05"))).height)
        features[str(g)] = entry

    result = {
        "run": run_info(),
        "pressure_fields_on_dl_pass_rushes": pressure_counts(rushes),
        "alignment_levels_by_group": alignment,
        "team_and_alignment": team_alignment,
        "combine_features_by_group": features,
        "seconds": round(time.time() - t0, 1),
    }
    write_json(output_json, result)
    for season, entry in result["pressure_fields_on_dl_pass_rushes"].items():
        print(f"pressure {season}: {entry}", flush=True)
    print(f"alignment levels: { {g: len(v) for g, v in alignment.items()} }", flush=True)
    print(f"team and alignment: {team_alignment}", flush=True)
    print(f"combine features: {features}", flush=True)
    print(f"wrote {output_json} in {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
