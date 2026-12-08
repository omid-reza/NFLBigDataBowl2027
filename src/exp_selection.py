from __future__ import annotations

import time
from pathlib import Path

import click
import polars as pl

from bdb27 import analyses, cache, family, holdout, panels, selection
from bdb27.report import peak_memory_mb, run_info, write_json

ANALYSES: tuple[str, ...] = ("stayers_vs_leavers", "growth", "growing_into", "payoff", "fading")


def year1(values: pl.DataFrame, later: pl.DataFrame) -> pl.DataFrame:
    q = values.filter(pl.col("qualified") & (pl.col("experience_year") == 1)
                      & pl.col("draft_year").is_in(list(analyses.CLASSES)))
    return (q.join(later, on=["nfl_id", "season"], how="left").with_columns(pl.col("has_later").fill_null(False))
            .select("nfl_id", "draft_year", "position_group", "value", "has_later"))


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--analysis", type=click.Choice(list(ANALYSES)), required=True, help="check (grid axis)")
@click.option("--plays_per_draw", type=int, required=True, help="speed: equal-exposure draw size")
@click.option("--min_routes", type=int, required=True, help="separation: equal-exposure draw size (routes)")
@click.option("--min_rushes", type=int, required=True, help="pressure rate: equal-exposure draw size (pass rushes)")
@click.option("--features", type=str, required=True, help="H5: comma-separated Combine features")
@click.option("--ridge_alpha", type=float, required=True, help="H5: ridge penalty")
@click.option("--alpha_conformal", type=float, required=True, help="H3: jackknife+ alpha")
@click.option("--seasons", type=str, required=True, help="comma-separated seasons")
@click.option("--n_draws", type=int, required=True, help="equal-exposure draws per player-season")
@click.option("--n_boot", type=int, required=True, help="player-bootstrap resamples (all but the growth model)")
@click.option("--n_boot_growth", type=int, required=True, help="player-bootstrap resamples of the growth model")
@click.option("--ci", type=float, required=True, help="coverage of the percentile intervals")
@click.option("--family_config", type=str, required=True, help="the family of tests whose estimates are repeated")
@click.option("--master_seed", type=int, required=True, help="seed of the draws and of the bootstrap")
@click.option("--num_seeds", type=int, required=True, help="template contract: recorded, not used")
def main(exp_name: str, output_dir: str, output_filename: str, analysis: str, plays_per_draw: int, min_routes: int,
         min_rushes: int, features: str, ridge_alpha: float, alpha_conformal: float, seasons: str, n_draws: int,
         n_boot: int, n_boot_growth: int, ci: float, family_config: str, master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    params = {"analysis": analysis, "plays_per_draw": plays_per_draw, "min_routes": min_routes,
              "min_rushes": min_rushes, "features": features, "ridge_alpha": ridge_alpha,
              "alpha_conformal": alpha_conformal, "seasons": seasons, "n_draws": n_draws, "n_boot": n_boot,
              "n_boot_growth": n_boot_growth, "ci": ci, "family_config": family_config, "master_seed": master_seed,
              "num_seeds": num_seeds}
    fam = family.load(family_config)
    data_dir = cache.default_data_dir()
    season_list = family.parse_csv(seasons, int)
    names = family.parse_csv(features)
    ex = analyses.Exposure(plays_per_draw=plays_per_draw, min_routes=min_routes, min_rushes=min_rushes,
                           n_draws=n_draws, seed=master_seed)
    roles = panels.load_roles(data_dir, season_list)
    stable = panels.stable_players(roles)
    multi = stable.filter(pl.col("n_seasons") >= 2)
    stable_info = {"players": stable.height, "players_with_two_or_more_seasons": multi.height,
                   "stable_with_two_or_more_seasons": int(multi["stable"].sum()),
                   "team_changed": int((multi["n_teams"] > 1).sum()),
                   "alignment_changed": int((multi["n_alignments"] > 1).sum()),
                   "definition": "the same most frequent team_abbr and lined_up_position in every regular season "
                                 "played; one-season players count as stable"}
    ids = analyses.stable_ids(roles)
    repeats: dict[str, dict] = {}
    headline: dict[str, dict] = {}

    if analysis == "stayers_vs_leavers":
        later = panels.later_seasons(roles)
        _, speed = analyses.load_speed(data_dir, season_list, ex)
        plays = panels.load_separation_plays(data_dir, season_list)
        measures = {
            "speed": speed,
            "separation": analyses.separation_values(plays, analyses.receivers(plays), ex),
            "pressure_rate": analyses.pressure_values(panels.load_pressure_rows(data_dir, season_list), ex),
        }
        for name, values in measures.items():
            res = selection.stayers_vs_leavers(year1(values, later), n_boot=n_boot, seed=master_seed, ci=ci)
            repeats[name] = res
            d = res["difference_stayers_minus_leavers"]
            headline[name] = {"quantity": "year-1 value, stayers minus leavers (position group held fixed)",
                              "sample": {"players": res["n_players"], "stayers": res["stayers"],
                                         "leavers": res["leavers"]},
                              "estimate": d["estimate"], "ci_low": d["ci_low"], "ci_high": d["ci_high"]}
    else:
        if analysis == "growth":
            _, speed = analyses.load_speed(data_dir, season_list, ex)
            repeats["speed"] = analyses.run_growth(analyses.growth_frame(speed, ids), n_boot=n_boot_growth,
                                                   seed=master_seed, ci=ci)
        elif analysis == "growing_into":
            frame = analyses.load_h3(data_dir, season_list, ex)
            for direction in holdout.DIRECTIONS:
                res, _ = analyses.run_growing_into(panels.restrict(frame, ids), direction, n_boot=n_boot,
                                                   seed=master_seed, ci=ci, alpha=alpha_conformal)
                repeats[f"speed__{direction}"] = res
        elif analysis == "payoff":
            for pairing in analyses.PAIRINGS:
                frame, _ = analyses.load_payoff(data_dir, season_list, ex, pairing)
                repeats[pairing] = analyses.run_payoff(panels.restrict(frame, ids), n_boot=n_boot, seed=master_seed,
                                                       ci=ci)
        elif analysis == "fading":
            for outcome in analyses.OUTCOMES:
                build, class_players, feats, _ = analyses.load_fading(data_dir, season_list, ex, outcome, names)
                inputs = analyses.fading_inputs(outcome, values_for_reference=build, class_players=class_players,
                                                features=feats, feature_names=names, players=ids)
                repeats[outcome] = analyses.run_fading(inputs, names, alpha=ridge_alpha, n_boot=n_boot,
                                                       seed=master_seed, ci=ci)
        for tid, spec in fam["tests"].items():
            if spec["experiment"] != analysis:
                continue
            key = "__".join(str(v) for v in spec["task"].values())
            if key not in repeats:
                continue
            block = family.get_path(repeats[key], spec["estimate"])
            headline[tid] = {"hypothesis": spec["hypothesis"], "quantity": spec["estimate_label"],
                             "path": spec["estimate"], "subset": "stable players", "sample": repeats[key]["input"],
                             "estimate": block["estimate"], "ci_low": block["ci_low"], "ci_high": block["ci_high"]}
    for key, res in repeats.items():
        res.pop("permutations", None)
    for name, h in headline.items():
        print(f"{exp_name}: {analysis}: {name}: {h['estimate']} [{h['ci_low']}, {h['ci_high']}]", flush=True)
    out = {"exp_name": exp_name, "parameters": params, **family.provenance(exp_name, family_config), "run": run_info(),
           "stable_players": stable_info, "repeats": repeats, "headline": headline,
           "peak_memory_mb": peak_memory_mb(), "seconds": round(time.time() - t0, 1)}
    path = write_json(Path(output_dir) / output_filename, out)
    print(f"{exp_name}: wrote {path} in {out['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
