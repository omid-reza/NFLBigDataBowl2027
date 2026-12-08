from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

import click
import numpy as np
import polars as pl

from bdb27 import cache, getoff, signal, speed
from bdb27 import io as bio
from bdb27.report import json_default, reason_counts, summary

REPO = Path(__file__).resolve().parents[1]
AGREEMENT_MIN_SPEED = 1.0
SEASONS = (2023, 2024, 2025)


def agreement(frames: pl.DataFrame) -> dict:
    moving = frames.filter(pl.col("speed") >= AGREEMENT_MIN_SPEED)
    if moving.height == 0:
        return {"frames": 0}
    diff = (pl.col("heading") - pl.col("dir")).abs() % 360.0
    angle = pl.min_horizontal(diff, 360.0 - diff)
    res = moving.select(
        speed_abs_diff_median=(pl.col("speed") - pl.col("s")).abs().median(),
        speed_abs_diff_q95=(pl.col("speed") - pl.col("s")).abs().quantile(0.95),
        heading_diff_median_deg=angle.median(),
        heading_within_10_deg=(angle <= 10).mean(),
        heading_opposite_within_10_deg=(angle >= 170).mean(),
    ).to_dicts()[0]
    return {"frames": moving.height, "min_speed_yds": AGREEMENT_MIN_SPEED, **res}


def spacing_counts(frames: pl.DataFrame, keys: Sequence[str], top: int = 8) -> dict:
    dt = (frames.sort([*keys, "time"])
          .select(pl.col("time").dt.timestamp("ms").diff().over(list(keys)).alias("dt_ms"))
          .drop_nulls())
    counts = dt.group_by("dt_ms").len().sort("len", descending=True)
    return {"steps": dt.height, "most_common_ms": [[int(a), int(b)] for a, b in counts.head(top).iter_rows()],
            "share_100_ms": float((dt["dt_ms"] == 100).mean()) if dt.height else None}


def combine_section(data_dir: Path, min_rest_frames: int, min_rest_attempts: int
                    ) -> tuple[dict, pl.DataFrame, float | None]:
    keys = list(signal.COMBINE_KEYS)
    ct = (bio.combine_player_frames(bio.combine_tracking(data_dir))
          .select(*keys, "drill_type", "time", "x", "y", "s", "dir").collect())
    clean = signal.clean_tracks(ct, keys)
    drills = ct.select(*keys, "drill_type").unique()
    rejected = clean.rejected.join(drills, on=keys, how="left")
    accepted = clean.frames.select(keys).unique()
    by_drill = {}
    for (drill,), part in ct.select(*keys, "drill_type").unique().group_by("drill_type"):
        rej = rejected.filter(pl.col("drill_type") == drill)
        by_drill[drill] = {"attempts": part.height, "accepted": part.height - rej.height,
                           **{r: int((rej["reason"] == r).sum()) for r in signal.REASONS}}

    rest = getoff.rest_frames(clean.frames, keys)
    rest_attempts = rest.select(keys).unique().height
    theta = None
    if rest.height >= min_rest_frames and rest_attempts >= min_rest_attempts:
        theta = getoff.movement_threshold(rest["speed"], getoff.THRESHOLD_QUANTILE)

    reference = speed.combine_reference(clean.frames)
    forty = clean.frames.filter(pl.col("drill_type") == speed.FORTY_YARD_DASH)
    forty_ss05 = speed.half_second_speed(forty, keys)
    first = forty.sort([*keys, "t"]).group_by(keys).agg(pl.col("speed").first())["speed"]
    first_frame_speed = summary(first) | {
        "share_at_or_above_threshold": float((first >= theta).mean()) if theta is not None and first.len() else None,
        "share_at_or_above_2_yds": float((first >= 2.0).mean()) if first.len() else None,
        "share_at_or_above_5_yds": float((first >= 5.0).mean()) if first.len() else None,
    }
    out = {
        "attempts": drills.height,
        "attempts_accepted": accepted.height,
        "rejected_by_reason": reason_counts(clean.rejected, signal.REASONS)
        | {"total": drills.height, "ok": accepted.height},
        "by_drill_type": dict(sorted(by_drill.items())),
        "frame_spacing": spacing_counts(ct, keys),
        "speed_and_heading_vs_supplied": agreement(clean.frames),
        "rest_frames": {
            "rule": {"radius_yds": getoff.REST_RADIUS_YDS, "half_window_frames": getoff.REST_HALF_WINDOW_FRAMES,
                     "quantile": getoff.THRESHOLD_QUANTILE, "min_rest_frames": min_rest_frames,
                     "min_rest_attempts": min_rest_attempts},
            "frames": rest.height,
            "attempts": rest_attempts,
            "players": rest["nfl_id"].n_unique() if rest.height else 0,
            "frames_by_drill_type": {d: int(n) for d, n in
                                     rest.group_by("drill_type").len().sort("drill_type").iter_rows()},
            "speed": summary(rest["speed"]) | {"q99.9": float(np.quantile(rest["speed"].to_numpy(), 0.999))
                                               if rest.height else None},
        },
        "movement_threshold_yds": theta,
        "forty_yard_dash": {
            "attempts_accepted": forty.select(keys).unique().height,
            "attempts_with_ss05": int(forty_ss05["ss05"].is_not_null().sum()),
            "players_with_reference": reference.height,
            "attempts_per_player": {int(k): int(v) for k, v in
                                    reference.group_by("n_attempts").len().sort("n_attempts").iter_rows()},
            "combine_ss05": summary(reference["combine_ss05"]),
            "first_frame_speed": first_frame_speed,
        },
    }
    if theta is not None:
        cg = getoff.combine_getoff(clean.frames, theta)
        out["forty_yard_dash"]["getoff"] = {
            "reasons": reason_counts(cg, getoff.COMBINE_REASONS),
            "accel_part_s": summary(cg["accel_part_s"]),
            "players_with_reference": getoff.combine_getoff_reference(cg).height,
        }
    return out, reference, theta


def game_season(data_dir: Path, season: int, regular: pl.LazyFrame, reference: pl.DataFrame,
                theta: float | None, dl_ids: list[int]) -> dict:
    keys = list(signal.GAME_KEYS)
    plays = regular.filter(pl.col("season") == season)
    trk = bio.regular_season_frames(
        bio.game_tracking(data_dir, [season]).select(*keys, "time", "x", "y", "s", "dir", "event"), plays).collect()
    tracks = trk.select(keys).unique().height
    clean = signal.clean_tracks(trk, keys)
    del trk
    n_values = speed.game_half_second_speed(clean.frames, keys)
    ok = n_values.filter(pl.col("reason").is_null())
    windows = {}
    for (kind,), part in ok.group_by("window_type"):
        windows[kind] = {"tracks": part.height, "window_s": summary(part["window_s"]), "ss05": summary(part["ss05"])}
    ratio = speed.speed_ratio(ok, reference).filter(pl.col("speed_ratio").is_not_null())
    out = {
        "player_plays": plays.select(keys).unique().collect().height,
        "tracks": tracks,
        "signal": reason_counts(clean.rejected, signal.REASONS) | {"total": tracks, "ok": tracks - clean.rejected.height},
        "speed_and_heading_vs_supplied": agreement(clean.frames),
        "game_ss05": {"reasons": reason_counts(n_values, speed.REASONS), "by_window_type": dict(sorted(windows.items()))},
        "speed_ratio": {
            "tracks_with_reference": ratio.height,
            "players": ratio["nfl_id"].n_unique() if ratio.height else 0,
            "ratio": summary(ratio["speed_ratio"]),
            "share_above_1": float((ratio["speed_ratio"] > 1).mean()) if ratio.height else None,
        },
    }
    if theta is not None:
        rush = getoff.pass_rush_plays(plays).filter(pl.col("nfl_id").is_in(dl_ids)).select(keys).unique().collect()
        rush_frames = clean.frames.join(rush, on=keys, how="semi")
        go = getoff.game_getoff(rush_frames, theta, keys=keys)
        out["dl_pass_rush_getoff"] = {
            "pass_rush_player_plays": rush.height,
            "tracks_after_signal_checks": go.height,
            "reasons": reason_counts(go, getoff.REASONS),
            "reaction_s": summary(go["reaction_s"]),
            "accel_part_s": summary(go["accel_part_s"]),
        }
    return out


def definitions_section(data_dir: Path, regular: pl.LazyFrame, groups: pl.LazyFrame) -> dict:
    games = bio.games(data_dir).with_columns(bio.game_date()).collect()
    dates = (games.group_by("season", "season_type")
             .agg(games=pl.len(), first=pl.col("game_date").min(), last=pl.col("game_date").max(),
                  unparsed=pl.col("game_date").null_count())
             .sort("season", "season_type"))
    ctx = (bio.add_player_context(regular, bio.players(data_dir))
           .select("season", "experience_year", "age").collect())
    years = ctx.group_by("season", "experience_year").len().sort("season", "experience_year")
    rows = (regular.join(groups, on="nfl_id", how="left")
            .select(pl.col("blitzing"), bio.is_dropback().alias("dropback"), "position_group")
            .group_by("blitzing", "dropback", "position_group").len()
            .sort("blitzing", "dropback", "position_group", nulls_last=True).collect())
    return {
        "game_dates": {
            "games": games.height,
            "unparsed": int(games["game_date"].null_count()),
            "by_season_and_type": [{**r, "first": str(r["first"]), "last": str(r["last"])} for r in dates.to_dicts()],
        },
        "regular_season_player_plays": ctx.height,
        "experience_year_by_season": years.to_dicts(),
        "experience_year_missing": int(ctx["experience_year"].null_count()),
        "age_at_game": summary(ctx["age"]) | {"missing": int(ctx["age"].null_count())},
        "rows_by_blitzing_dropback_group": rows.to_dicts(),
    }


@click.command()
@click.option("--data_dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="data root holding processed/parquet (default: $DATA_DIR)")
@click.option("--output_json", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="default: $OUTPUT_DIR/measurement_checks/measurement_checks.json")
@click.option("--seasons", type=str, default=",".join(map(str, SEASONS)), help="comma-separated seasons")
@click.option("--min_rest_frames", type=int, default=1000, help="fewest rest frames to choose the threshold from")
@click.option("--min_rest_attempts", type=int, default=50, help="fewest Combine attempts with rest frames")
def main(data_dir: Path | None, output_json: Path | None, seasons: str, min_rest_frames: int,
         min_rest_attempts: int) -> None:
    t0 = time.time()
    data_dir = data_dir or cache.default_data_dir()
    output_dir = Path(os.environ.get("OUTPUT_DIR") or REPO / "outputs")
    output_json = output_json or output_dir / "measurement_checks" / "measurement_checks.json"
    season_list = [int(s) for s in seasons.split(",") if s.strip()]

    combine, reference, theta = combine_section(data_dir, min_rest_frames, min_rest_attempts)
    print(f"measurement_checks: combine attempts {combine['attempts']:,}, accepted {combine['attempts_accepted']:,}; "
          f"rest frames {combine['rest_frames']['frames']:,} in {combine['rest_frames']['attempts']:,} attempts; "
          f"threshold {theta if theta is None else round(theta, 4)} yd/s; "
          f"players with C {combine['forty_yard_dash']['players_with_reference']}", flush=True)

    regular = bio.regular_season_plays(bio.player_play(data_dir), bio.games(data_dir))
    groups = bio.position_groups(bio.combine_results(data_dir))
    dl_ids = groups.filter(pl.col("position_group") == "DL").select("nfl_id").collect()["nfl_id"].to_list()
    game = {}
    for season in season_list:
        game[str(season)] = game_season(data_dir, season, regular, reference, theta, dl_ids)
        g = game[str(season)]
        print(f"measurement_checks: season {season}: tracks {g['tracks']:,}, accepted {g['signal']['ok']:,}, "
              f"with N {g['game_ss05']['reasons']['ok']:,}", flush=True)

    result = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "data_dir": str(data_dir),
        "seasons": season_list,
        "combine": combine,
        "game": game,
        "definitions": definitions_section(data_dir, regular, groups),
        "seconds": round(time.time() - t0, 1),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=1, default=json_default))
    print(f"measurement_checks: wrote {output_json} in {result['seconds']} s")


if __name__ == "__main__":
    main()
