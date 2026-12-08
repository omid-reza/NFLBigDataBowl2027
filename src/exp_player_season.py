from __future__ import annotations

import math
import time
from pathlib import Path

import click
import numpy as np
import polars as pl

from bdb27 import cache, traits
from bdb27.report import peak_memory_mb, run_info, schema_of, summary, write_json

BY = ["nfl_id", "season"]


def derived_seeds(master_seed: int, num_seeds: int) -> list[int]:
    if num_seeds <= 0:
        return []
    return [int(s) for s in np.random.default_rng(seed=master_seed).integers(low=0, high=2**32 - 1, size=num_seeds)]


def _group(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("position_group").fill_null("(none)"))


def qualifying(table: pl.DataFrame, measure: traits.Measure) -> dict:
    per_player = _group(traits.qualifying_seasons(table, measure.name))
    seasons = sorted({int(s) for s in table["season"].unique()}) if table.height else []
    levels = [str(k) for k in range(len(seasons) + 1)]

    def counts(df: pl.DataFrame) -> dict:
        found = {str(k): int(n) for k, n in df.group_by("n_qualifying_seasons").len().iter_rows()}
        return {k: found.get(k, 0) for k in levels}

    groups = {str(g): counts(part) for (g,), part in sorted(per_player.group_by("position_group"),
                                                              key=lambda kv: str(kv[0][0]))}
    two_plus = {g: sum(n for k, n in c.items() if int(k) >= 2) for g, c in groups.items()}
    everyone = counts(per_player)
    return {
        "players_by_qualifying_seasons": {**groups, "all": everyone},
        "players_with_two_or_more": {**two_plus, "all": sum(n for k, n in everyone.items() if int(k) >= 2)},
        "players_with_three": {**{g: c.get("3", 0) for g, c in groups.items()}, "all": everyone.get("3", 0)},
    }


def measure_summary(table: pl.DataFrame, measure: traits.Measure, n_draws: int) -> dict:
    name = measure.name
    q = table.filter(pl.col(f"{name}_qualified"))
    with_plays = table.filter(pl.col(f"{name}_n_plays") > 0)
    by_season = {str(s): int(n) for s, n in q.group_by("season").len().sort("season").iter_rows()}
    by_group_season: dict[str, dict[str, int]] = {}
    for g, s, n in _group(q).group_by("position_group", "season").len().sort("position_group", "season").iter_rows():
        by_group_season.setdefault(str(g), {})[str(s)] = int(n)
    by_year = {("null" if y is None else str(int(y))): summary(part[name])
               for (y,), part in sorted(q.group_by("experience_year"),
                                        key=lambda kv: (kv[0][0] is None, kv[0][0] or 0))}
    return {
        "column": measure.column,
        "statistic": measure.statistic,
        "player_seasons": table.height,
        "player_seasons_with_eligible_plays": with_plays.height,
        "qualified_player_seasons": q.height,
        "eligible_plays": int(table[f"{name}_n_plays"].sum()),
        "eligible_plays_in_qualified": int(q[f"{name}_n_plays"].sum()),
        "eligible_plays_per_player_season": summary(with_plays[f"{name}_n_plays"]),
        "qualified_by_season": by_season,
        "qualified_by_group_and_season": by_group_season,
        **qualifying(table, measure),
        "value": summary(q[name]),
        "value_by_experience_year": by_year,
        "spread_over_draws": summary(q[f"{name}_sd"]),
        "monte_carlo_se": summary(q[f"{name}_sd"] / math.sqrt(n_draws)) if n_draws > 1 else None,
    }


def seed_check(plays: pl.DataFrame, trait: str, table: pl.DataFrame, seeds: list[int], *, plays_per_draw: int,
               n_draws: int) -> dict:
    if not seeds:
        return {"extra_seeds": [], "note": "num_seeds is 0: no repeat"}
    reruns = [traits.player_season(plays, trait, plays_per_draw=plays_per_draw, seed=s, n_draws=n_draws)
              for s in seeds]
    out = {}
    for m in traits.MEASURES[trait]:
        values = table.filter(pl.col(f"{m.name}_qualified")).select(*BY, pl.col(m.name).alias("v0"))
        for i, rerun in enumerate(reruns, 1):
            values = values.join(rerun.select(*BY, pl.col(m.name).alias(f"v{i}")), on=BY, how="left")
        runs = values.select(pl.exclude(BY)).to_numpy() if values.height else np.empty((0, len(seeds) + 1))
        across = runs.std(axis=1, ddof=1) if runs.shape[0] else np.empty(0)
        between = float(np.std(runs[:, 0], ddof=1)) if runs.shape[0] > 1 else None
        out[m.name] = {
            "player_seasons": int(runs.shape[0]),
            "across_seed_sd": summary(across),
            "max_abs_difference_from_stored": float(np.abs(runs[:, 1:] - runs[:, :1]).max()) if runs.size else None,
            "between_player_season_sd": between,
            "median_across_seed_sd_over_between_sd": (float(np.median(across)) / between
                                                      if between and across.size else None),
        }
    return {"extra_seeds": seeds, "measures": out}


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--trait", type=click.Choice(traits.TRAITS), required=True, help="trait (grid axis)")
@click.option("--plays_per_draw", type=int, required=True, help="distinct plays in every draw (grid axis)")
@click.option("--seasons", type=str, required=True, help="comma-separated seasons of the game tables to read")
@click.option("--n_draws", type=int, required=True, help="number of repeated draws per player-season")
@click.option("--master_seed", type=int, required=True, help="seed of every player-season's draws")
@click.option("--num_seeds", type=int, required=True,
              help="further seeds derived from master_seed, for the seed check only (0 = none)")
def main(exp_name: str, output_dir: str, output_filename: str, trait: str, plays_per_draw: int, seasons: str,
         n_draws: int, master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    if plays_per_draw < 1 or n_draws < 1:
        raise click.BadParameter("plays_per_draw and n_draws must be positive")
    data_dir = cache.default_data_dir()
    season_list = [int(s) for s in seasons.split(",") if s.strip()]
    plays = traits.read_game_tables(data_dir, trait, season_list)
    print(f"{exp_name}: trait {trait}, {plays_per_draw} plays per draw, {n_draws} draws: {plays.height:,} rows "
          f"from seasons {season_list}", flush=True)
    table = traits.player_season(plays, trait, plays_per_draw=plays_per_draw, seed=master_seed, n_draws=n_draws)
    path = traits.write_table(table, traits.player_season_path(data_dir, trait, plays_per_draw))
    print(f"{exp_name}: wrote {path} ({table.height:,} player-seasons)", flush=True)

    seeds = derived_seeds(master_seed, num_seeds)
    result = {
        "exp_name": exp_name,
        "parameters": {"trait": trait, "plays_per_draw": plays_per_draw, "seasons": season_list,
                       "n_draws": n_draws, "master_seed": master_seed, "num_seeds": num_seeds},
        "run": run_info(),
        "input": {"rows": plays.height, "rows_by_season": {str(s): int(n) for s, n in
                                                            plays.group_by("season").len().sort("season").iter_rows()}},
        "table": {"path": str(path), "rows": table.height, "columns": schema_of(table)},
        "player_seasons": table.height,
        "players": table["nfl_id"].n_unique() if table.height else 0,
        "measures": {m.name: measure_summary(table, m, n_draws) for m in traits.MEASURES[trait]},
        "seed_check": seed_check(plays, trait, table, seeds, plays_per_draw=plays_per_draw, n_draws=n_draws),
        "peak_memory_mb": peak_memory_mb(),
        "seconds": round(time.time() - t0, 1),
    }
    out = write_json(Path(output_dir) / output_filename, result)
    for name, m in result["measures"].items():
        print(f"{exp_name}: {name}: {m['qualified_player_seasons']:,} qualified player-seasons; players with two or "
              f"more qualifying seasons {m['players_with_two_or_more']['all']}, with three "
              f"{m['players_with_three']['all']}", flush=True)
    print(f"{exp_name}: wrote {out} in {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
