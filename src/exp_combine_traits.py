from __future__ import annotations

import json
import time
from pathlib import Path

import click
import polars as pl

from bdb27 import cache, getoff, signal, traits
from bdb27 import io as bio
from bdb27.report import exclusions, peak_memory_mb, run_info, schema_of, summary, write_json

SHARE_FLAG = 0.95


def _counts(series: pl.Series) -> dict:
    if series.len() == 0:
        return {}
    counts = series.value_counts()
    return {str(k): int(n) for k, n in sorted(counts.iter_rows(), key=lambda r: (r[0] is None, str(r[0])))}


def by_group(table: pl.DataFrame, column: str) -> dict:
    out = {}
    for (value,), part in sorted(table.group_by(column), key=lambda kv: str(kv[0][0])):
        has_c = part.filter(pl.col("combine_ss05").is_not_null())
        out[str(value)] = {"players": part.height, "with_reference": has_c.height,
                           "combine_ss05": summary(has_c["combine_ss05"])}
    return out


def threshold_check(tables: traits.CombineTables, theta: float) -> dict:
    rest, t, a = tables.rest, tables.players, tables.attempts
    recomputed = getoff.movement_threshold(rest["speed"]) if rest.height else None
    with_rest = t.filter(pl.col("rest_frames") > 0)
    accepted = a.filter(pl.col("signal_reason").is_null())
    return {
        "configured_yds": theta,
        "recomputed_yds": recomputed,
        "difference_yds": None if recomputed is None else recomputed - theta,
        "agrees_to_two_decimals": None if recomputed is None else round(recomputed, 2) == round(theta, 2),
        "rule": {"radius_yds": getoff.REST_RADIUS_YDS, "half_window_frames": getoff.REST_HALF_WINDOW_FRAMES,
                 "quantile": getoff.THRESHOLD_QUANTILE},
        "rest_frames": rest.height,
        "rest_attempts": rest.select(list(signal.COMBINE_KEYS)).unique().height,
        "rest_players": rest["nfl_id"].n_unique() if rest.height else 0,
        "rest_frames_by_drill_type": _counts(rest["drill_type"]),
        "share_of_rest_frames_below_threshold": float((rest["speed"] < theta).mean()) if rest.height else None,
        "per_player_share_below_threshold": summary(with_rest["rest_share_below_threshold"]),
        "per_player_rest_speed_p99": summary(with_rest["rest_speed_p99"]),
        f"players_with_share_below_{SHARE_FLAG:g}": int((with_rest["rest_share_below_threshold"] < SHARE_FLAG).sum()),
        "forty_first_frame_speed": summary(accepted["first_frame_speed"]),
        "forty_attempts_accepted": accepted.height,
        "forty_attempts_start_at_rest": int((accepted["first_frame_speed"] < theta).sum()),
        "combine_getoff": {
            "reasons": _counts(accepted["getoff_reason"]),
            "players_with_value": int((t["n_getoff_attempts"] > 0).sum()),
            "combine_accel_part_s": summary(t["combine_accel_part_s"]),
        },
    }


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--measurement_config", type=str, required=True,
              help="measurement constants with movement_threshold_yds (configs/measurement.json)")
@click.option("--master_seed", type=int, required=True, help="recorded only: this script draws no random numbers")
@click.option("--num_seeds", type=int, required=True, help="recorded only: this script draws no random numbers")
def main(exp_name: str, output_dir: str, output_filename: str, measurement_config: str, master_seed: int,
         num_seeds: int) -> None:
    t0 = time.time()
    data_dir = cache.default_data_dir()
    theta = getoff.movement_threshold_from_config(json.loads(Path(measurement_config).read_text()))
    frames = (bio.combine_player_frames(bio.combine_tracking(data_dir))
              .select(*signal.COMBINE_KEYS, "drill_type", "time", "x", "y").collect())
    players = (bio.combine_results(data_dir)
               .select("nfl_id", "draft_year", pl.col("combine_position").alias("position_group")).collect())
    print(f"{exp_name}: {frames.height:,} Combine PLAYER frames in "
          f"{frames.select(list(signal.COMBINE_KEYS)).unique().height:,} attempts; {players.height:,} players; "
          f"threshold {theta} yd/s", flush=True)

    tables = traits.combine_tables(frames, players, theta)
    t, a = tables.players, tables.attempts
    path = traits.write_table(t, traits.combine_path(data_dir))
    has_c = t.filter(pl.col("combine_ss05").is_not_null())
    several = has_c.filter(pl.col("n_valid_attempts") >= 2)
    print(f"{exp_name}: wrote {path} ({t.height:,} players, {has_c.height:,} with C)", flush=True)

    result = {
        "exp_name": exp_name,
        "parameters": {"measurement_config": measurement_config, "movement_threshold_yds": theta,
                       "master_seed": master_seed, "num_seeds": num_seeds,
                       "seeds_note": "unused: this script draws no random numbers"},
        "run": run_info(),
        "table": {"path": str(path), "rows": t.height, "columns": schema_of(t)},
        "players": {
            "total": t.height,
            "with_tracked_forty": int((t["forty_attempts"] > 0).sum()),
            "with_reference": has_c.height,
            "by_position_group": by_group(t, "position_group"),
            "by_draft_class": by_group(t, "draft_year"),
        },
        "exclusions": exclusions(t, traits.REASON, traits.COMBINE_REASONS),
        "attempts": {
            "tracked": a.height,
            "rejected_by_signal_checks": _counts(a.filter(pl.col("signal_reason").is_not_null())["signal_reason"]),
            "accepted": a.filter(pl.col("signal_reason").is_null()).height,
            "valid": int(a["ss05"].is_not_null().sum()),
            "valid_per_player": _counts(has_c["n_valid_attempts"]),
        },
        "combine_ss05": summary(has_c["combine_ss05"]),
        "attempt_range": {
            "players_with_two_or_more_valid": several.height,
            "ss05_range": summary(several["ss05_range"]),
        },
        "threshold_check": threshold_check(tables, theta),
        "peak_memory_mb": peak_memory_mb(),
        "seconds": round(time.time() - t0, 1),
    }
    out = write_json(Path(output_dir) / output_filename, result)
    check = result["threshold_check"]
    print(f"{exp_name}: threshold configured {theta}, recomputed {check['recomputed_yds']}; "
          f"wrote {out} in {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
