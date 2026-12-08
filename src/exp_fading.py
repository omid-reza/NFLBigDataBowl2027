from __future__ import annotations

import time
from pathlib import Path

import click

from bdb27 import analyses, cache, family
from bdb27.report import peak_memory_mb, run_info, write_json

EXPERIMENT = "fading"


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--outcome", type=click.Choice(list(analyses.OUTCOMES)), required=True, help="result (grid axis)")
@click.option("--features", type=str, required=True, help="comma-separated Combine features of the ridge model")
@click.option("--ridge_alpha", type=float, required=True, help="ridge penalty on standardised features (fixed)")
@click.option("--min_routes", type=int, required=True, help="separation: equal-exposure draw size (routes)")
@click.option("--min_rushes", type=int, required=True, help="pressure rate: equal-exposure draw size (pass rushes)")
@click.option("--seasons", type=str, required=True, help="comma-separated seasons of the tables")
@click.option("--n_draws", type=int, required=True, help="equal-exposure draws per player-season")
@click.option("--n_boot", type=int, required=True, help="player-bootstrap resamples")
@click.option("--ci", type=float, required=True, help="coverage of the percentile intervals")
@click.option("--family_config", type=str, required=True, help="the pre-specified family of tests")
@click.option("--master_seed", type=int, required=True, help="seed of the draws and of the bootstrap")
@click.option("--num_seeds", type=int, required=True, help="template contract: recorded, not used")
def main(exp_name: str, output_dir: str, output_filename: str, outcome: str, features: str, ridge_alpha: float,
         min_routes: int, min_rushes: int, seasons: str, n_draws: int, n_boot: int, ci: float, family_config: str,
         master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    params = {"outcome": outcome, "features": features, "ridge_alpha": ridge_alpha, "min_routes": min_routes,
              "min_rushes": min_rushes, "seasons": seasons, "n_draws": n_draws, "n_boot": n_boot, "ci": ci,
              "family_config": family_config, "master_seed": master_seed, "num_seeds": num_seeds}
    fam = family.load(family_config)
    tests = family.tests_for(fam, EXPERIMENT, params)
    names = family.parse_csv(features)
    ex = analyses.Exposure(plays_per_draw=0, min_routes=min_routes, min_rushes=min_rushes, n_draws=n_draws,
                           seed=master_seed)
    build, class_players, feats, info = analyses.load_fading(cache.default_data_dir(), family.parse_csv(seasons, int),
                                                             ex, outcome, names)
    inputs = analyses.fading_inputs(outcome, values_for_reference=build, class_players=class_players, features=feats,
                                    feature_names=names)
    result = analyses.run_fading(inputs, names, alpha=ridge_alpha, n_boot=n_boot, seed=master_seed, ci=ci,
                                 perms=family.perm_specs(fam, tests))
    f = result["fading"]
    family.attach(result, tests, {"test_players": f["n_test_players"],
                                  **{f"{k}_train": v["n_train"] for k, v in f["by_direction"].items()}})
    d = f["r2_drop"]
    print(f"{exp_name}: {outcome}: {f['n_test_players']} held-out players; R^2 drop year 1 - year 2 "
          f"{d['estimate']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]", flush=True)
    try:
        result["within_class_2023_years_1_to_3"] = analyses.run_fading_within_2023(
            outcome, build, class_players, feats, names, alpha=ridge_alpha, n_boot=n_boot, seed=master_seed, ci=ci)
    except ValueError as err:
        result["within_class_2023_years_1_to_3"] = {"skipped": str(err)}
    out = {"exp_name": exp_name, "parameters": params, **family.provenance(exp_name, family_config), "run": run_info(),
           "outcome_definition": info, "features": names, **result, "peak_memory_mb": peak_memory_mb(),
           "seconds": round(time.time() - t0, 1)}
    path = write_json(Path(output_dir) / output_filename, out)
    print(f"{exp_name}: wrote {path} in {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
