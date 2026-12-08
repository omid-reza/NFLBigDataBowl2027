from __future__ import annotations

import time
from pathlib import Path

import click

from bdb27 import cache, screen, traits
from bdb27.report import peak_memory_mb, run_info, write_json


def parse_ints(text: str, what: str) -> list[int]:
    try:
        values = [int(v) for v in text.split(",") if v.strip()]
    except ValueError as err:
        raise click.BadParameter(f"{what} must be comma-separated integers, got {text!r}") from err
    if not values:
        raise click.BadParameter(f"{what} is empty")
    return values


def draw_sizes(trait: str, plays_per_draw: int, min_routes: list[int]) -> dict[int, list[str]]:
    sizes: dict[int, list[str]] = {plays_per_draw: ["plays_per_draw"]}
    if trait == "separation":
        for m in min_routes:
            sizes.setdefault(m, []).append("min_routes")
    return sizes


def headline(name: str, size: int, a: dict) -> str:
    def ci(block: dict) -> str:
        if block.get("estimate") is None:
            return "n/a"
        return f"{block['estimate']:.4f} [{block['ci_low']:.4f}, {block['ci_high']:.4f}]"

    counts = a["counts"]["two_or_more"]
    change = a["change"]
    return (f"{name} @ {size}: players with two or more qualifying seasons {counts.get('all', 0)} "
            f"(DL {counts.get('DL', 0)}); reliability {ci(a['reliability']['pooled'])} over "
            f"{a['reliability']['units']} player-seasons; year-to-year r {ci(a['year_to_year']['pooled'])} over "
            f"{a['year_to_year']['pairs']} pairs; read 1 {ci(change['read1']['pooled'])}; "
            f"read 2 {ci(change['read2']['pooled'])}; {change['agreement']}")


@click.command()
@click.option("--exp_name", type=str, required=True, help="experiment name (set by the executor)")
@click.option("--output_dir", type=str, required=True, help="directory for the JSON summary (set by the executor)")
@click.option("--output_filename", type=str, required=True, help="JSON summary file name (set by the executor)")
@click.option("--trait", type=click.Choice(list(screen.SCREEN_TRAITS)), required=True, help="trait (grid axis)")
@click.option("--plays_per_draw", type=int, required=True, help="equal-exposure draw size (grid axis)")
@click.option("--seasons", type=str, required=True, help="comma-separated seasons of the game tables to read")
@click.option("--min_routes", type=str, required=True,
              help="separation only: comma-separated route minimums per receiver-season, screened inside the task")
@click.option("--n_draws", type=int, required=True, help="repeated equal-exposure draws per player-season or half")
@click.option("--n_boot", type=int, required=True, help="player-bootstrap resamples for every interval")
@click.option("--ci", type=float, required=True, help="coverage of the percentile intervals, e.g. 0.95")
@click.option("--master_seed", type=int, required=True, help="seed of the draws and of the bootstrap")
@click.option("--num_seeds", type=int, required=True, help="template contract: recorded, not used")
def main(exp_name: str, output_dir: str, output_filename: str, trait: str, plays_per_draw: int, seasons: str,
         min_routes: str, n_draws: int, n_boot: int, ci: float, master_seed: int, num_seeds: int) -> None:
    t0 = time.time()
    if plays_per_draw < 2 or n_draws < 1 or n_boot < 2 or not 0 < ci < 1:
        raise click.BadParameter("need plays_per_draw >= 2, n_draws >= 1, n_boot >= 2 and 0 < ci < 1")
    spec = screen.SCREEN_TRAITS[trait]
    season_list = parse_ints(seasons, "seasons")
    routes = parse_ints(min_routes, "min_routes")
    if trait == "separation" and min(routes) < 2:
        raise click.BadParameter("every route minimum must be at least 2")

    data_dir = cache.default_data_dir()
    plays = traits.read_game_tables(data_dir, spec.table, season_list)
    reference = None
    if trait == "separation":
        plays, reference = screen.adjusted_separation(plays)
    rows = screen.eligible_rows(plays, spec.column)
    print(f"{exp_name}: {trait}: {plays.height:,} rows of {spec.table} for seasons {season_list}, "
          f"{rows.height:,} eligible ({rows['nfl_id'].n_unique()} players)", flush=True)

    analyses = {}
    for size, roles in draw_sizes(trait, plays_per_draw, routes).items():
        a = screen.screen_measure(rows, statistic=spec.statistic, draw_size=size, seed=master_seed,
                                  n_draws=n_draws, n_boot=n_boot, ci=ci, n_seasons=len(season_list))
        analyses[str(size)] = {"roles": roles, **a}
        print(f"{exp_name}: {headline(trait, size, a)}", flush=True)

    result = {
        "exp_name": exp_name,
        "parameters": {"trait": trait, "plays_per_draw": plays_per_draw, "seasons": season_list,
                       "min_routes": routes, "min_routes_used": trait == "separation", "n_draws": n_draws,
                       "n_boot": n_boot, "ci": ci, "master_seed": master_seed, "num_seeds": num_seeds},
        "run": run_info(),
        "trait": {"name": spec.name, "table": spec.table, "column": spec.column, "statistic": spec.statistic,
                  "unit": spec.unit, "higher": spec.higher, "label": spec.label, "gate": spec.gate},
        "input": {
            "rows": plays.height,
            "eligible_rows": rows.height,
            "players": int(rows["nfl_id"].n_unique()),
            "eligible_rows_by_season": {str(s): int(n) for s, n in
                                        rows.group_by("season").len().sort("season").iter_rows()},
            "eligible_rows_by_group": {str(g): int(n) for g, n in
                                       rows.group_by("position_group").len().sort("position_group").iter_rows()},
        },
        "reference": reference,
        "analyses": analyses,
        "peak_memory_mb": peak_memory_mb(),
        "seconds": round(time.time() - t0, 1),
    }
    out = write_json(Path(output_dir) / output_filename, result)
    print(f"{exp_name}: wrote {out} in {result['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
