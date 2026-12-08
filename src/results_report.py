from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import click

REPO = Path(__file__).resolve().parents[1]
DASH = "–"
TRAIT_NAMES = {"speed": "Top speed (T1)", "getoff_reaction": "Get-off, reaction part (T2b)",
               "getoff_acceleration": "Get-off, acceleration part (T2a)", "separation": "Separation (T3)"}
OUTCOMES = {"separation": "separation (receivers)", "pressure_rate": "pressure rate (defensive line)"}
DIRECTIONS = {"fit2023_test2024": "fit on the 2023 class, tested on 2024",
              "fit2024_test2023": "fit on the 2024 class, tested on 2023"}


def fmt(x: Any, digits: int = 3, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


class Table:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, row_id: str, quantity: str, value: Any, block: dict | None = None, digits: int = 3,
            sign: bool = False, resamples: int | None = None) -> None:
        if any(r["id"] == row_id for r in self.rows):
            raise ValueError(f"duplicate row id {row_id}")
        lo = hi = None
        interval = DASH
        if block is not None:
            lo, hi = block.get("ci_low"), block.get("ci_high")
            resamples = resamples if resamples is not None else block.get("n_boot_finite")
            if resamples is None:
                raise ValueError(f"{row_id}: an interval without its number of bootstrap resamples")
            interval = f"[{fmt(lo, digits, sign)}, {fmt(hi, digits, sign)}]"
        value_text = value if isinstance(value, str) else fmt(value, digits, sign)
        self.rows.append({"id": row_id, "quantity": quantity, "value": value, "value_text": value_text,
                          "ci_low": lo, "ci_high": hi, "interval": interval, "digits": digits,
                          "resamples": int(resamples) if block is not None else None})

    def add_ci(self, row_id: str, quantity: str, block: dict | None, digits: int = 3, sign: bool = False,
               resamples: int | None = None) -> None:
        if block is None:
            self.add(row_id, quantity, None, None, digits, sign)
        else:
            self.add(row_id, quantity, block.get("estimate"), block, digits, sign, resamples)

    def markdown(self) -> list[str]:
        lines = ["| ID | Quantity | Value | 95% interval | Resamples |", "| --- | --- | --- | --- | --- |"]
        for r in self.rows:
            res = DASH if r["resamples"] is None else f"{r['resamples']:,}"
            lines.append(f"| `{r['id']}` | {r['quantity']} | {r['value_text']} | {r['interval']} | {res} |")
        return lines


def load(path: Path) -> dict:
    if not path.exists():
        raise click.ClickException(f"missing {path}; run the stage that writes it first")
    return json.loads(path.read_text())


def one(outputs_dir: Path, experiment: str, pattern: str) -> dict:
    paths = sorted((outputs_dir / experiment).glob(pattern))
    if len(paths) != 1:
        raise click.ClickException(f"expected one {outputs_dir / experiment / pattern}, found {len(paths)}")
    return load(paths[0])


def data_section(outputs_dir: Path) -> Table:
    t = Table()
    combine = one(outputs_dir, "combine_traits", "combine_traits__*.json")
    t.add("data.players", "Players in the data (drafted or signed, 2023 to 2025 classes)", combine["players"]["total"])
    for cls, block in sorted(combine["players"]["by_draft_class"].items()):
        t.add(f"data.players.class{cls}", f"Players of the {cls} class", block["players"])
    t.add("data.players_with_combine_speed", "Players with a tracked 40-yard dash (Combine top speed C)",
          combine["players"]["with_reference"])
    t.add("data.forty_attempts", "Tracked 40-yard dash attempts", combine["attempts"]["valid"])
    t.add("data.combine_speed.median", "Combine top speed C, median over players (yd/s)",
          combine["combine_ss05"]["q50"], digits=2)
    total_rows = total_eligible = 0
    for season in (2023, 2024, 2025):
        s = one(outputs_dir, "game_traits", f"game_traits__season={season}__trait=speed.json")
        total_rows += s["rows"]
        total_eligible += s["eligible_rows"]
        t.add(f"data.speed.plays.{season}", f"Player-plays with game top speed and C, {season} season",
              s["eligible_rows"])
        t.add(f"data.speed.players.{season}", f"Players with such plays, {season} season", s["eligible_players"])
    t.add("data.speed.plays", "Player-plays with game top speed and C, three regular seasons", total_eligible)
    t.add("data.speed.candidate_plays", "Regular-season player-plays, not nullified by a penalty", total_rows)
    return t


def design_section(outputs_dir: Path) -> Table:
    t = Table()
    growth = one(outputs_dir, "growth", "growth__trait=speed.json")["parameters"]
    fading = one(outputs_dir, "fading", "fading__outcome=pressure_rate.json")["parameters"]
    t.add("design.plays_per_draw", "Plays per equal-exposure draw of a player-season (top speed)",
          growth["plays_per_draw"])
    t.add("design.draws", "Equal-exposure draws per player-season, averaged", growth["n_draws"])
    t.add("design.routes_per_draw", "Routes per draw of a receiver-season (separation)", fading["min_routes"])
    t.add("design.rushes_per_draw", "Pass rushes per draw of a defensive lineman's season (pressure rate)",
          fading["min_rushes"])
    return t


def screen_section(outputs_dir: Path) -> Table:
    t = Table()
    report = load(outputs_dir / "screen_report" / "screen_report.json")
    tasks = [load(p) for p in sorted((outputs_dir / "screen").glob("screen__*.json"))]

    def analysis(trait: str, size: int) -> dict | None:
        for task in tasks:
            if task["parameters"]["trait"] == trait and str(size) in task["analyses"]:
                return task["analyses"][str(size)]
        return None

    thresholds = report["thresholds"]
    t.add("screen.threshold.reliability", "Reliability a trait needs (Spearman-Brown, odd against even games)",
          thresholds["reliability"], digits=2)
    for trait, v in report["verdicts"].items():
        name = TRAIT_NAMES.get(trait, trait)
        t.add(f"screen.{trait}.verdict", f"{name}: verdict of the go or no-go screen", v["verdict"])
        for check in v["count_checks"]:
            unit = "routes" if trait == "separation" else "plays"
            t.add(f"screen.{trait}.two_seasons.{check['draw_size']}",
                  f"{name}: players with two or more qualifying seasons at {check['draw_size']} {unit} "
                  f"(needs {check['threshold']})", check["players"])
        size = v["draw_size"] or min(c["draw_size"] for c in v["count_checks"])
        a = analysis(trait, size)
        if a is None:
            continue
        rel = a.get("reliability") or {}
        t.add_ci(f"screen.{trait}.reliability", f"{name}: within-season reliability at {size}", rel.get("pooled"))
        if trait != "speed":
            continue
        t.add_ci("screen.speed.reliability_within_group",
                 f"{name}: within-season reliability within position group and season", rel.get("within_group"))
        yy = a["year_to_year"]
        t.add_ci("screen.speed.year_to_year", f"{name}: year-to-year correlation ({yy['pairs']} pairs of seasons)",
                 yy["pooled"])
        t.add_ci("screen.speed.year_to_year_minus_reliability",
                 f"{name}: year-to-year correlation minus the reliability of the same player-seasons",
                 yy["difference"], sign=True)
        change = a["change"]
        t.add_ci("screen.speed.read1", f"{name}: read 1, change per experience year within player "
                 "(share of Combine speed)", change["read1"]["pooled"], digits=4, sign=True)
        t.add_ci("screen.speed.read2", f"{name}: read 2, change per experience year between classes in one season "
                 "(share of Combine speed)", change["read2"]["pooled"], digits=4, sign=True)
        for year, block in sorted(a["value_by_experience_year"].items()):
            t.add(f"screen.speed.share_of_combine.year{year}",
                  f"{name}: game top speed as a share of Combine speed, mean in experience year {year} "
                  f"({block['player_seasons']} player-seasons)", block["mean"])
    return t


def tests_section(outputs_dir: Path) -> tuple[Table, dict]:
    t = Table()
    report = load(outputs_dir / "family" / "family_report.json")
    t.add("tests.n_perm", "Permutations per test (one-sided, max-T adjusted across the family)", report["n_perm"])
    t.add("tests.alpha", "Family-wise alpha", report["alpha"], digits=2)
    for r in report["tests"]:
        tid = r["test"]
        task = load(outputs_dir.parent / r["source"])
        head = task["headline"][tid]
        node: Any = task
        for key in head["path"].split("."):
            node = node[key]
        t.add_ci(f"{tid}.estimate", f"{r['hypothesis']} {r['name']}: {r['quantity']}", r["estimate"], sign=True,
                 resamples=node.get("n_boot_finite"))
        t.add(f"{tid}.sesoi", f"{r['hypothesis']} {r['name']}: smallest effect of interest, {r['direction']} "
              f"({tid})", float(r["sesoi"]), digits=2)
        t.add(f"{tid}.p_adjusted", f"{r['hypothesis']} {r['name']}: adjusted p ({tid})", r["p_adjusted"], digits=4)
        t.add(f"{tid}.verdict", f"{r['hypothesis']} {r['name']}: verdict ({tid})", r["verdict"])
    return t, report


def growth_section(outputs_dir: Path) -> Table:
    t = Table()
    g = one(outputs_dir, "growth", "growth__trait=speed.json")["growth"]
    t.add("growth.players", "Growth model: players", g["n_players"])
    t.add("growth.player_seasons", "Growth model: qualifying player-seasons (50 plays per draw)",
          g["n_player_seasons"])
    for year, n in sorted(g["player_seasons_by_experience_year"].items()):
        t.add(f"growth.player_seasons.year{year}", f"Growth model: player-seasons in experience year {year}", n)
    labels = {"combine": "the Combine", "player": "stable player differences beyond the Combine",
              "experience": "experience", "age": "age", "noise": "noise (season-to-season wobble)"}
    for key, label in labels.items():
        t.add_ci(f"growth.share.{key}", f"Share of the variation in game top speed from {label}", g["shares"][key])
    fe = g["fixed_effects"]
    t.add_ci("growth.combine_slope", "Game top speed per yd/s of Combine top speed (yd/s per yd/s)",
             fe["combine"], sign=True)
    t.add_ci("growth.experience_slope", "Change in game top speed per experience year, age held fixed (yd/s)",
             fe["experience"], sign=True)
    t.add_ci("growth.combine_x_experience", "Combine top speed x experience year (does the Combine predict change?)",
             fe["combine_x_experience"], sign=True)
    for year, block in sorted(g["combine_slope_by_experience_year"].items()):
        t.add_ci(f"growth.combine_slope.year{year}", f"Combine slope within experience year {year} "
                 f"({block['player_seasons']} player-seasons)", block, sign=True)
    return t


def h3_section(outputs_dir: Path) -> Table:
    t = Table()
    for direction, label in DIRECTIONS.items():
        g = one(outputs_dir, "growing_into", f"growing_into__trait=speed__direction={direction}.json")["growing_into"]
        p = f"h3.{direction}"
        t.add(f"{p}.train_players", f"H3, {label}: training players", g["n_train"])
        t.add(f"{p}.test_players", f"H3, {label}: held-out players", g["n_test"])
        t.add(f"{p}.odd_even_r", f"H3, {label}: year-1 odd against even games, correlation",
              g["first_stage"]["r_odd_even"])
        t.add_ci(f"{p}.combine_coefficient", f"H3, {label}: Combine coefficient in the year-2 projection "
                 "(two-stage least squares)", g["coefficients"]["combine_2sls"], sign=True)
        t.add_ci(f"{p}.relative_mse_change", f"H3, {label}: relative change in held-out squared error when the "
                 "Combine is added", g["held_out"]["relative_mse_change"], sign=True)
        t.add(f"{p}.rmse_year1_model", f"H3, {label}: held-out error of the year-1 model (RMSE, yd/s)",
              g["held_out"]["rmse_a"])
        for model, name in (("model_a", "year-1 model"), ("model_b", "year-1 and Combine model")):
            j = g["jackknife_plus"][model]
            t.add(f"{p}.coverage.{model}", f"H3, {label}: share of held-out year-2 values inside the 90% "
                  f"jackknife+ range, {name}", j["coverage"], digits=2)
            t.add(f"{p}.width.{model}", f"H3, {label}: mean width of that range (yd/s), {name}", j["width_mean"],
                  digits=2)
    return t


def h4_section(outputs_dir: Path) -> Table:
    t = Table()
    p = one(outputs_dir, "payoff", "payoff__pairing=speed_vs_separation.json")["payoff"]
    t.add("h4.players", "H4: receivers with two or more qualifying seasons", p["n_players"])
    t.add("h4.player_seasons", "H4: receiver-seasons", p["n_player_seasons"])
    t.add_ci("h4.within_correlation", "H4: within-player correlation of top speed and separation",
             p["within_correlation"], sign=True)
    t.add_ci("h4.slope", "H4: yards of separation per yd/s of game top speed, within player", p["slope"], sign=True)
    return t


def h5_section(outputs_dir: Path) -> Table:
    t = Table()
    for outcome, label in OUTCOMES.items():
        f = one(outputs_dir, "fading", f"fading__outcome={outcome}.json")
        fd = f["fading"]
        t.add(f"h5.{outcome}.test_players", f"H5, {label}: held-out players", fd["n_test_players"])
        for direction, dlabel in DIRECTIONS.items():
            d = fd["by_direction"][direction]
            for year in (1, 2):
                t.add_ci(f"h5.{outcome}.{direction}.r2_year{year}",
                         f"H5, {label}, {dlabel}: held-out R^2 in experience year {year}", d[f"r2_year{year}"],
                         sign=True)
        w = f["within_class_2023_years_1_to_3"]
        for year in (1, 2, 3):
            t.add_ci(f"h5.{outcome}.class2023.r2_year{year}", f"H5, {label}, 2023 class, leave one player out "
                     f"({w['n_players']} players): R^2 in year {year}", w[f"r2_year{year}"], sign=True)
    return t


def selection_section(outputs_dir: Path) -> Table:
    t = Table()
    stay = one(outputs_dir, "selection", "selection__analysis=stayers_vs_leavers.json")
    sp = stay["stable_players"]
    t.add("selection.players_two_seasons", "Players with two or more seasons", sp["players_with_two_or_more_seasons"])
    t.add("selection.stable", "Of these, same team and alignment in every season", sp["stable_with_two_or_more_seasons"])
    for measure, h in stay["headline"].items():
        s = h["sample"]
        t.add(f"selection.stayers.{measure}.stayers", f"Stayers with a year-1 {measure.replace('_', ' ')} value",
              s["stayers"])
        t.add(f"selection.stayers.{measure}.leavers", f"Leavers with a year-1 {measure.replace('_', ' ')} value",
              s["leavers"])
        t.add_ci(f"selection.stayers.{measure}.difference", f"Year-1 {measure.replace('_', ' ')}, stayers minus "
                 "leavers (position group held fixed)", h, sign=True,
                 resamples=stay["repeats"][measure]["difference_stayers_minus_leavers"]["n_boot_finite"])
    for analysis in ("growth", "growing_into", "payoff", "fading"):
        out = one(outputs_dir, "selection", f"selection__analysis={analysis}.json")
        n_boot = out["parameters"].get("n_boot_growth" if analysis == "growth" else "n_boot")
        for tid, h in sorted(out["headline"].items()):
            t.add_ci(f"selection.stable.{tid}", f"Stable players only: {h['quantity']} ({tid})", h, sign=True,
                     resamples=n_boot)
    return t


def render(sections: list[tuple[str, str, Table]], sources: list[str]) -> str:
    own = os.environ.get("SLURM_JOB_ID")
    lines = [
        "# Results",
        "",
        f"Generated by `src/results_report.py` on {time.strftime('%d %b %Y')}"
        f"{f' (job {own})' if own else ''} from the JSON summaries in the outputs directory. Do not edit by hand: "
        "rerun stage 08 (`scripts/slurm/08_report.sbatch`). Counts, estimates and intervals only.",
        "",
        "The writeup (`docs/WRITEUP_DRAFT.md`) takes its numbers from this file, and the notebook check "
        "(`scripts/slurm/10_notebook_check.sbatch`) compares the Kaggle notebook's run with it row by row. Values do "
        "not depend on the number of bootstrap resamples; intervals do, and the `Resamples` column says how many are "
        "behind each one. Intervals are 95% player-bootstrap percentile intervals.",
        "",
        "Units: top speed in yards per second (yd/s; 10 yd/s is about 20.5 mph); separation in yards; pressure rate "
        "as a share of pass rushes; shares of the variation as fractions of 1.",
    ]
    for title, note, table in sections:
        lines += ["", f"## {title}", ""]
        if note:
            lines += [note, ""]
        lines += table.markdown()
    lines += ["", "## Sources", "", *[f"- `{s}`" for s in sources], ""]
    return "\n".join(lines)


@click.command()
@click.option("--outputs_dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="experiment results (default: $OUTPUT_DIR, else outputs/)")
@click.option("--output_md", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="default: <outputs_dir>/report/RESULTS.md")
@click.option("--output_json", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="default: <outputs_dir>/report/results.json")
def main(outputs_dir: Path | None, output_md: Path | None, output_json: Path | None) -> None:
    outputs_dir = outputs_dir or Path(os.environ.get("OUTPUT_DIR") or REPO / "outputs")
    output_md = output_md or outputs_dir / "report" / "RESULTS.md"
    output_json = output_json or outputs_dir / "report" / "results.json"
    tests, family = tests_section(outputs_dir)
    sections = [
        ("Data", "The competition data: nine CSV files, three regular seasons (2023 to 2025) of game tracking "
         "for the players of the 2023, 2024 and 2025 draft classes, and the 2023 to 2025 Combines.", data_section(outputs_dir)),
        ("Design", "Measurement settings of the hypothesis tests (docs/PROJECT_SPEC.md section 5).",
         design_section(outputs_dir)),
        ("Go or no-go screen", "Which traits can be measured reliably enough to study change (checks 1 to 4 of the "
         "screen; definitions in docs/PROJECT_SPEC.md section 8).", screen_section(outputs_dir)),
        ("Hypothesis tests", f"The family of {len(family['tests'])} pre-registered tests (configs/family.json, "
         f"SHA-256 `{family['family_sha256'][:12]}`), with the verdict rule fixed before any test ran.", tests),
        ("H1 and H2: the growth model of game top speed", None, growth_section(outputs_dir)),
        ("H3: growing into the Combine number", None, h3_section(outputs_dir)),
        ("H4: payoff of top speed in separation", None, h4_section(outputs_dir)),
        ("H5: does the Combine's signal fade?", None, h5_section(outputs_dir)),
        ("Selection checks (outside the family)", "Stayers have a regular-season play in a later season; leavers "
         "have none. Stable players keep their most frequent team and alignment in every season.",
         selection_section(outputs_dir)),
    ]
    sources = ["combine_traits/", "game_traits/", "screen/", "screen_report/screen_report.json",
               "family/family_report.json", "growth/", "growing_into/", "payoff/", "fading/", "selection/"]
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render(sections, sources))
    rows = {r["id"]: {"section": title, **{k: v for k, v in r.items() if k != "id"}}
            for title, _, table in sections for r in table.rows}
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                       "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "rows": rows}, indent=1))
    n_ci = sum(1 for r in rows.values() if r["resamples"] is not None)
    print(f"results_report: {len(rows)} rows ({n_ci} with intervals) in {len(sections)} sections; wrote {output_md} "
          f"and {output_json}", flush=True)


if __name__ == "__main__":
    main()
