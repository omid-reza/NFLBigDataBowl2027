from __future__ import annotations

import time
from pathlib import Path

import click

from bdb27 import analyses, cache, family, holdout, traits
from bdb27.report import peak_memory_mb, run_info, write_json

EXPERIMENT = "growing_into"


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--trait", type=click.Choice(list(analyses.TRAITS)), required=True, help="trait (grid axis)")
@click.option("--direction", type=click.Choice(list(holdout.DIRECTIONS)), required=True,
              help="fit class and held-out class (grid axis)")
@click.option("--plays_per_draw", type=int, required=True, help="equal-exposure draw size of a player-season")
@click.option("--seasons", type=str, required=True, help="comma-separated seasons of the game tables")
@click.option("--n_draws", type=int, required=True, help="equal-exposure draws per player-season or half")
@click.option("--n_boot", type=int, required=True, help="player-bootstrap resamples")
@click.option("--ci", type=float, required=True, help="coverage of the percentile intervals")
@click.option("--alpha_conformal", type=float, required=True, help="jackknife+ miscoverage level alpha")
@click.option("--family_config", type=str, required=True, help="the pre-specified family of tests")
@click.option("--master_seed", type=int, required=True, help="seed of the draws and of the bootstrap")
@click.option("--num_seeds", type=int, required=True, help="template contract: recorded, not used")
def main(exp_name: str, output_dir: str, output_filename: str, trait: str, direction: str, plays_per_draw: int,
         seasons: str, n_draws: int, n_boot: int, ci: float, alpha_conformal: float, family_config: str,
         master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    params = {"trait": trait, "direction": direction, "plays_per_draw": plays_per_draw, "seasons": seasons,
              "n_draws": n_draws, "n_boot": n_boot, "ci": ci, "alpha_conformal": alpha_conformal,
              "family_config": family_config, "master_seed": master_seed, "num_seeds": num_seeds}
    fam = family.load(family_config)
    tests = family.tests_for(fam, EXPERIMENT, params)
    ex = analyses.Exposure(plays_per_draw=plays_per_draw, min_routes=0, min_rushes=0, n_draws=n_draws,
                           seed=master_seed)
    data_dir = cache.default_data_dir()
    frame = analyses.load_h3(data_dir, family.parse_csv(seasons, int), ex)
    result, projections = analyses.run_growing_into(frame, direction, n_boot=n_boot, seed=master_seed, ci=ci,
                                                    alpha=alpha_conformal, perms=family.perm_specs(fam, tests))
    g = result["growing_into"]
    family.attach(result, tests, {"train_players": g["n_train"], "test_players": g["n_test"]})
    rel = g["held_out"]["relative_mse_change"]
    print(f"{exp_name}: {trait} {direction}: {g['n_train']} training and {g['n_test']} held-out players; relative "
          f"MSE change {rel['estimate']:+.4f} [{rel['ci_low']:+.4f}, {rel['ci_high']:+.4f}]", flush=True)

    table = traits.traits_dir(data_dir).parent / "hypotheses" / f"{Path(output_filename).stem}.parquet"
    traits.write_table(projections, table)
    out = {"exp_name": exp_name, "parameters": params, **family.provenance(exp_name, family_config), "run": run_info(),
           "projections_table": {"path": str(table), "rows": projections.height,
                                 "columns": list(projections.columns), "row_level": True},
           **result, "peak_memory_mb": peak_memory_mb(), "seconds": round(time.time() - t0, 1)}
    path = write_json(Path(output_dir) / output_filename, out)
    print(f"{exp_name}: wrote {path} in {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
