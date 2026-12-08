from __future__ import annotations

import json
import time
from pathlib import Path

import click
import polars as pl

from bdb27 import cache, getoff, traits
from bdb27 import io as bio
from bdb27.report import exclusions, peak_memory_mb, run_info, schema_of, summary, write_json

FRAME_COLUMNS: tuple[str, ...] = (*traits.KEYS, "time", "x", "y", "event")
CANDIDATES: dict[str, str] = {
    "speed": "regular-season, not-nullified player_play rows of every position group",
    "getoff": "regular-season, not-nullified player_play rows of the DL group with blitzing true on a dropback "
              "(pass_result set)",
    "separation": "regular-season, not-nullified player_play rows of the WR and TE groups with route_ran or "
                  "separation_at_pass_forward set",
}
TOP_ROUTES = 30


def per_game(data_dir: Path, season: int, trait: str, candidates: pl.DataFrame,
             reference: pl.DataFrame | None, theta: float) -> tuple[pl.DataFrame, dict]:
    keys = list(traits.KEYS)

    def rows(part: pl.DataFrame, frames: pl.DataFrame | None) -> pl.DataFrame:
        if trait == "speed":
            return traits.speed_rows(part, frames, reference)
        return traits.getoff_rows(part, frames, theta)

    parts, frames_read, largest, without = [], 0, 0, []
    games = candidates.partition_by("game_id", maintain_order=True) if candidates.height else []
    for i, part in enumerate(games, 1):
        game_id = int(part["game_id"][0])
        lf = bio.game_tracking_game(data_dir, season, game_id)
        frames = None
        if lf is None:
            without.append(game_id)
        else:
            frames = lf.select(list(FRAME_COLUMNS)).join(part.select(keys).lazy(), on=keys, how="semi").collect()
            frames_read += frames.height
            largest = max(largest, frames.height)
        parts.append(rows(part, frames))
        if i % 50 == 0 or i == len(games):
            print(f"  {i}/{len(games)} games, {frames_read:,} frames, peak memory {peak_memory_mb():,.0f} MB",
                  flush=True)
    table = pl.concat(parts, how="vertical_relaxed") if parts else rows(candidates, None)
    stats = {"games": len(games), "games_without_tracking": len(without), "frames_read": frames_read,
             "largest_game_frames": largest}
    return table.sort(list(traits.ROW_ORDER)), stats


def _players(df: pl.DataFrame) -> int:
    return df["nfl_id"].n_unique() if df.height else 0


def breakdown(table: pl.DataFrame, column: str) -> dict:
    out = {}
    for (value,), part in sorted(table.group_by(column), key=lambda kv: (kv[0][0] is None, str(kv[0][0]))):
        ok = part.filter(pl.col(traits.REASON).is_null())
        out[str(value)] = {"rows": part.height, "players": _players(part), "eligible_rows": ok.height,
                           "eligible_players": _players(ok)}
    return out


def correlation(df: pl.DataFrame, a: str, b: str) -> dict:
    both = df.filter(pl.col(a).is_not_null() & pl.col(b).is_not_null())
    if both.height < 3:
        return {"n": both.height, "pearson": None, "spearman": None}
    r = both.select(pearson=pl.corr(a, b, method="pearson"), spearman=pl.corr(a, b, method="spearman"))
    return {"n": both.height, **r.to_dicts()[0]}


def trait_details(table: pl.DataFrame, trait: str) -> dict:
    ok = table.filter(pl.col(traits.REASON).is_null())
    if trait == "speed":
        windows = {}
        for (kind,), part in sorted(ok.group_by("window_type"), key=lambda kv: str(kv[0][0])):
            windows[str(kind)] = {"rows": part.height, "window_s": summary(part["window_s"]),
                                  "game_ss05": summary(part["game_ss05"])}
        no_reference = table.filter(pl.col(traits.REASON) == traits.NO_COMBINE_REFERENCE)
        return {
            "game_ss05_all_measured": summary(table["game_ss05"]),
            "window_types": windows,
            "speed_ratio_above_1": int((ok["speed_ratio"] > 1).sum()),
            "players_without_reference": _players(no_reference),
            "rows_with_n_but_no_reference": no_reference.height,
        }
    if trait == "getoff":
        reaction = table.filter(pl.col("reaction_s").is_not_null())
        return {
            "reaction_s_at_minimum_0_1_s": int((reaction["reaction_s"] < 0.15).sum()),
            "player_get_off": {
                "rows_with_value": int(table["player_get_off"].is_not_null().sum()),
                "value": summary(table["player_get_off"]),
                "vs_reaction_s": correlation(table, "player_get_off", "reaction_s"),
                "vs_accel_part_s": correlation(table, "player_get_off", "accel_part_s"),
            },
        }
    counts = ok.group_by(traits.ROUTE).len().sort(["len", traits.ROUTE], descending=[True, False])
    return {
        "route_labels": counts.height,
        f"rows_by_route_top_{TOP_ROUTES}": {str(r): int(n) for r, n in counts.head(TOP_ROUTES).iter_rows()},
    }


def summarize(table: pl.DataFrame, trait: str, max_share: float) -> dict:
    reasons = exclusions(table, traits.REASON, traits.REASONS[trait], traits.REASON_NOTES)
    ranked = sorted(reasons["by_reason"].items(), key=lambda kv: -kv[1]["rows"])
    largest = ({"reason": ranked[0][0], **ranked[0][1]} if ranked and ranked[0][1]["rows"] else None)
    over = {r: e for r, e in reasons["by_reason"].items() if e["share"] is not None and e["share"] > max_share}
    measures = {}
    for m in traits.MEASURES[trait]:
        ok = table.filter(traits.eligible(m))
        measures[m.column] = {"eligible_rows": ok.height,
                              "eligible_share": ok.height / table.height if table.height else None,
                              "eligible_players": _players(ok), "value": summary(ok[m.column])}
    ok = table.filter(pl.col(traits.REASON).is_null())
    return {
        "candidates": CANDIDATES[trait],
        "rows": table.height,
        "players": _players(table),
        "games": table["game_id"].n_unique() if table.height else 0,
        "eligible_rows": ok.height,
        "eligible_players": _players(ok),
        "exclusions": reasons,
        "largest_exclusion": largest,
        "max_reason_share": max_share,
        "reasons_over_max_share": over,
        "measures": measures,
        "by_position_group": breakdown(table, "position_group"),
        "by_experience_year": breakdown(table, "experience_year"),
        "details": trait_details(table, trait),
    }


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--season", type=int, required=True, help="NFL season (grid axis)")
@click.option("--trait", type=click.Choice(traits.TRAITS), required=True, help="trait (grid axis)")
@click.option("--measurement_config", type=str, required=True,
              help="measurement constants with movement_threshold_yds (configs/measurement.json)")
@click.option("--max_reason_share", type=float, required=True,
              help="list every exclusion reason above this share of the candidate plays, with its explanation")
@click.option("--master_seed", type=int, required=True, help="recorded only: this script draws no random numbers")
@click.option("--num_seeds", type=int, required=True, help="recorded only: this script draws no random numbers")
def main(exp_name: str, output_dir: str, output_filename: str, season: int, trait: str, measurement_config: str,
         max_reason_share: float, master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    data_dir = cache.default_data_dir()
    theta = getoff.movement_threshold_from_config(json.loads(Path(measurement_config).read_text()))
    plays = traits.season_plays(bio.player_play(data_dir), bio.games(data_dir), bio.players(data_dir),
                                bio.combine_results(data_dir), season)
    candidates = traits.candidate_plays(plays, trait).collect()
    print(f"{exp_name}: season {season}, trait {trait}: {candidates.height:,} candidate player-plays, "
          f"{_players(candidates):,} players, {candidates['game_id'].n_unique() if candidates.height else 0} games",
          flush=True)

    tracking = None
    if trait == "separation":
        table = traits.separation_rows(candidates)
    else:
        reference = None
        if trait == "speed":
            reference = pl.read_parquet(traits.combine_path(data_dir), columns=["nfl_id", "combine_ss05"])
        table, tracking = per_game(data_dir, season, trait, candidates, reference, theta)
    if table.height != candidates.height:
        raise RuntimeError(f"{table.height} rows for {candidates.height} candidates")
    path = traits.write_table(table, traits.game_path(data_dir, trait, season))

    result = {
        "exp_name": exp_name,
        "parameters": {"season": season, "trait": trait, "measurement_config": measurement_config,
                       "movement_threshold_yds": theta, "max_reason_share": max_reason_share,
                       "master_seed": master_seed, "num_seeds": num_seeds,
                       "seeds_note": "unused: this script draws no random numbers"},
        "run": run_info(),
        "table": {"path": str(path), "rows": table.height, "columns": schema_of(table)},
        **summarize(table, trait, max_reason_share),
        "tracking": tracking,
        "peak_memory_mb": peak_memory_mb(),
        "seconds": round(time.time() - t0, 1),
    }
    out = write_json(Path(output_dir) / output_filename, result)
    largest = result["largest_exclusion"]
    print(f"{exp_name}: wrote {path}: {table.height:,} rows, {result['eligible_rows']:,} eligible; largest "
          f"exclusion {largest['reason'] if largest else None} "
          f"({largest['share'] if largest else 0:.1%}); over {max_reason_share:.0%}: "
          f"{sorted(result['reasons_over_max_share']) or 'none'}; {out} in {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
