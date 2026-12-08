from __future__ import annotations

import time
from pathlib import Path

import click

from bdb27 import analyses, cache, family
from bdb27.report import peak_memory_mb, run_info, write_json

EXPERIMENT = "growth"


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--trait", type=click.Choice(list(analyses.TRAITS)), required=True, help="trait (grid axis)")
@click.option("--plays_per_draw", type=int, required=True, help="equal-exposure draw size of a player-season")
@click.option("--seasons", type=str, required=True, help="comma-separated seasons of the game tables")
@click.option("--n_draws", type=int, required=True, help="equal-exposure draws per player-season")
@click.option("--n_boot", type=int, required=True, help="player-bootstrap resamples (each refits the model)")
@click.option("--ci", type=float, required=True, help="coverage of the percentile intervals")
@click.option("--family_config", type=str, required=True, help="the pre-specified family of tests")
@click.option("--master_seed", type=int, required=True, help="seed of the draws and of the bootstrap")
@click.option("--num_seeds", type=int, required=True, help="template contract: recorded, not used")
def main(exp_name: str, output_dir: str, output_filename: str, trait: str, plays_per_draw: int, seasons: str,
         n_draws: int, n_boot: int, ci: float, family_config: str, master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    params = {"trait": trait, "plays_per_draw": plays_per_draw, "seasons": seasons, "n_draws": n_draws,
              "n_boot": n_boot, "ci": ci, "family_config": family_config, "master_seed": master_seed,
              "num_seeds": num_seeds}
    fam = family.load(family_config)
    tests = family.tests_for(fam, EXPERIMENT, params)
    ex = analyses.Exposure(plays_per_draw=plays_per_draw, min_routes=0, min_rushes=0, n_draws=n_draws,
                           seed=master_seed)
    _, values = analyses.load_speed(cache.default_data_dir(), family.parse_csv(seasons, int), ex)
    frame = analyses.growth_frame(values)
    print(f"{exp_name}: {trait}: {frame.height} qualifying player-seasons of {frame['nfl_id'].n_unique()} players; "
          f"family tests {sorted(tests)}", flush=True)

    result = analyses.run_growth(frame, n_boot=n_boot, seed=master_seed, ci=ci, perms=family.perm_specs(fam, tests))
    g = result["growth"]
    family.attach(result, tests, {"players": g["n_players"], "player_seasons": g["n_player_seasons"]})
    shares = {k: round(v["estimate"], 4) for k, v in g["shares"].items()}
    print(f"{exp_name}: shares {shares}; bootstrap failures {g['bootstrap']['failed_resamples']}", flush=True)

    out = {"exp_name": exp_name, "parameters": params, **family.provenance(exp_name, family_config), "run": run_info(),
           "player_seasons_with_eligible_plays": values.height, **result, "peak_memory_mb": peak_memory_mb(),
           "seconds": round(time.time() - t0, 1)}
    path = write_json(Path(output_dir) / output_filename, out)
    print(f"{exp_name}: wrote {path} in {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
