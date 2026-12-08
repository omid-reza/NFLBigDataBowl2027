from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Mapping
from pathlib import Path

import click

from bdb27 import screen
from bdb27.report import write_json

REPO = Path(__file__).resolve().parents[1]
DIGITS = {"share of Combine speed": 4, "s": 4, "yd": 3}
GATE_NAMES = {"all": "players (all position groups)", "DL": "defensive linemen (DL group)",
              "receivers": "receivers (WR and TE)"}
COMPARED = ("counts", "reliability", "year_to_year", "change")


def load(input_dir: Path) -> dict[str, list[dict]]:
    files = sorted(Path(input_dir).glob("*.json"))
    if not files:
        raise click.ClickException(f"no task summaries in {input_dir}; run the screen array first")
    tasks: dict[str, list[dict]] = {}
    for f in files:
        d = json.loads(f.read_text())
        trait = d.get("parameters", {}).get("trait")
        if trait not in screen.SCREEN_TRAITS or "analyses" not in d:
            raise click.ClickException(f"{f} is not a screen task summary")
        tasks.setdefault(trait, []).append({**d, "_file": f.name})
    missing = [t for t in screen.SCREEN_TRAITS if t not in tasks]
    if missing:
        raise click.ClickException(f"no task summary for {missing} in {input_dir}")
    return tasks


def by_draw_size(tasks: list[dict]) -> tuple[dict[int, dict], list[str]]:
    out: dict[int, dict] = {}
    conflicts = []
    for task in sorted(tasks, key=lambda t: t["parameters"]["plays_per_draw"], reverse=True):
        for size_text, a in task["analyses"].items():
            size = int(size_text)
            if size not in out:
                out[size] = {**a, "roles": list(a["roles"]), "_files": [task["_file"]]}
                continue
            kept = out[size]
            if any(json.dumps(kept[k], sort_keys=True) != json.dumps(a[k], sort_keys=True) for k in COMPARED):
                conflicts.append(f"{task['parameters']['trait']} at {size}: {kept['_files'][0]} and {task['_file']} "
                                 f"differ")
            kept["roles"] = sorted(set(kept["roles"]) | set(a["roles"]))
            kept["_files"].append(task["_file"])
    return dict(sorted(out.items(), reverse=True)), conflicts


def num(x, digits: int = 3, sign: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def est_ci(block: Mapping | None, digits: int = 3, sign: bool = False) -> str:
    if not block or block.get("estimate") is None:
        return "n/a"
    text = num(block["estimate"], digits, sign)
    if block.get("ci_low") is None or block.get("ci_high") is None:
        return text
    return f"{text} [{num(block['ci_low'], digits, sign)}, {num(block['ci_high'], digits, sign)}]"


def level(trait: str, size: int) -> str:
    return f"{size} routes" if trait == "separation" else f"{size} plays"


def yes(flag: bool | None) -> str:
    return "n/a" if flag is None else ("yes" if flag else "no")


def digits_of(trait: str) -> int:
    return DIGITS.get(screen.SCREEN_TRAITS[trait].unit, 3)


def row(*cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def table(header: list[str], rows: list[list]) -> list[str]:
    return [row(*header), row(*["---"] * len(header)), *(row(*r) for r in rows)]


def used(v: Mapping, size: int) -> str:
    return "**yes**" if v.get("draw_size") == size else ""


def shift_words(trait: str, block: Mapping) -> str:
    d = screen.direction(block)
    higher = screen.SCREEN_TRAITS[trait].higher
    return {1: f"up ({higher})", -1: f"down (the opposite of {higher})"}.get(d, "no clear direction")


def agreement_sentence(trait: str, a: Mapping) -> str:
    c = a["change"]
    k = digits_of(trait)
    r1, r2 = c["read1"], c["read2"]
    one = (f"read 1 (same players in a later season) {est_ci(r1['pooled'], k, True)} per year from "
           f"{r1['pairs']} pairs")
    two = (f"read 2 (draft classes inside one season) {est_ci(r2['pooled'], k, True)} per year from "
           f"{r2['contrasts']} contrasts")
    status = c["agreement"]
    if status == "agree: no shift":
        return f"The two reads agree: neither shows an average shift ({one}; {two})."
    if status == "agree: shift":
        return f"The two reads agree: both show an average shift {shift_words(trait, r1['pooled'])} ({one}; {two})."
    if status == "disagree: only read 1 shows a shift":
        return (f"**The two reads disagree.** Read 1 shows an average shift {shift_words(trait, r1['pooled'])} and "
                f"read 2 does not ({one}; {two}). A shift in read 1 alone can come from league-wide changes "
                f"between seasons.")
    if status == "disagree: only read 2 shows a shift":
        return (f"**The two reads disagree.** Read 2 shows an average shift {shift_words(trait, r2['pooled'])} and "
                f"read 1 does not ({one}; {two}). A shift in read 2 alone can come from differences between draft "
                f"classes, including which players stayed in the league.")
    if status == "disagree: opposite directions":
        return f"**The two reads disagree: they point in opposite directions** ({one}; {two})."
    return f"The reads could not both be computed ({one}; {two})."


def correlation_sentence(a: Mapping) -> str:
    y = a["year_to_year"]
    below = "clearly below" if y["clearly_below"] else "not clearly below"
    return (f"The year-to-year correlation is {est_ci(y['pooled'])} over {y['pairs']} pairs of consecutive "
            f"seasons, against a reliability of {est_ci(y['reliability_of_paired_seasons'])} for the same "
            f"player-seasons: a difference of {est_ci(y['difference'], 3, True)}, {below} the reliability.")


def within_group_notes(a: Mapping, threshold: float) -> list[str]:
    notes = []
    rel, y = a["reliability"], a["year_to_year"]
    pooled, within = rel["pooled"].get("estimate"), rel["within_group"].get("estimate")
    if pooled is not None and pooled >= threshold and (within is None or within < threshold):
        notes.append(f"Centred within position group and season, the reliability is only {est_ci(rel['within_group'])}, "
                     f"so the pooled value rests partly on differences between position groups.")
    if y["pairs"] and y["within_group_clearly_below"] != y["clearly_below"]:
        state = "is" if y["within_group_clearly_below"] else "is not"
        notes.append(f"Within position group and season, the year-to-year correlation {state} clearly below the "
                     f"reliability (difference {est_ci(y['within_group_difference'], 3, True)}).")
    return notes


def verdict_paragraph(trait: str, v: Mapping, analyses: Mapping[int, Mapping]) -> str:
    spec = screen.SCREEN_TRAITS[trait]
    gate = GATE_NAMES[spec.gate]
    need = v["count_checks"][0]["threshold"]
    tried = "; ".join(f"{c['players']} at {level(trait, c['draw_size'])}" for c in v["count_checks"])
    parts = [f"**{trait}: {v['verdict']}.**"]
    if v["failed"] == "players":
        last = v["count_checks"][-1]["draw_size"]
        a = analyses[last]
        parts.append(f"Too few {gate} have two or more qualifying seasons: {tried}, against a threshold of {need}.")
        parts.append(f"For reference only, at {level(trait, last)} the within-season reliability would be "
                     f"{est_ci(a['reliability']['pooled'])} over {a['reliability']['units']} player-seasons.")
        parts.append(agreement_sentence(trait, a))
        return " ".join(parts)
    size = v["draw_size"]
    a = analyses[size]
    first = v["count_checks"][0]
    how = (f"the fallback, because only {first['players']} qualify at {level(trait, first['draw_size'])}"
           if v["fallback"] else "the proposed size")
    n = v["count_checks"][-1]["players"]
    parts.append(f"At {level(trait, size)} per season ({how}), {n} {gate} have two or more qualifying seasons "
                 f"(threshold {need}).")
    rel = a["reliability"]
    if v["failed"] == "reliability":
        parts.append(f"But the within-season reliability is {est_ci(rel['pooled'])} over {rel['units']} "
                     f"player-seasons, below {v['reliability_threshold']}.")
        parts.append("For reference only: " + agreement_sentence(trait, a))
        return " ".join(parts)
    parts.append(f"The within-season reliability is {est_ci(rel['pooled'])} over {rel['units']} player-seasons, "
                 f"at or above {v['reliability_threshold']}.")
    parts += within_group_notes(a, v["reliability_threshold"])
    parts.append(agreement_sentence(trait, a))
    parts.append(correlation_sentence(a))
    e = v["evidence"]
    if v["verdict"] == screen.CHANGES:
        reasons = ((["read 1's average shift excludes zero"] if e["read1_shift"] else [])
                   + (["read 2's average shift excludes zero"] if e["read2_shift"] else [])
                   + (["the year-to-year correlation is clearly below the reliability"]
                      if e["correlation_below_reliability"] else []))
        text = f"Evidence of change: {' and '.join(reasons)}."
        if not (e["read1_shift"] or e["read2_shift"]):
            text += (" The average does not move; players move relative to each other between seasons by more than "
                     "the within-season noise explains.")
        parts.append(text)
    else:
        parts.append("No evidence of change: neither read shows an average shift, and the year-to-year correlation "
                     "is not clearly below the reliability.")
    return " ".join(parts)


def summary_table(verdicts: Mapping, analyses: Mapping) -> list[str]:
    rows = []
    for trait, v in verdicts.items():
        k = digits_of(trait)
        size = v["draw_size"]
        if size is None:
            rows.append([trait, "none passes", "; ".join(f"{c['players']} at {level(trait, c['draw_size'])}"
                                                         for c in v["count_checks"]),
                         "", "", "", "", "", f"**{v['verdict']}**"])
            continue
        a = analyses[trait][size]
        y = a["year_to_year"]
        rows.append([
            trait, level(trait, size) + (" (fallback)" if v["fallback"] else ""),
            f"{v['count_checks'][-1]['players']} (≥ {v['count_checks'][-1]['threshold']})",
            est_ci(a["reliability"]["pooled"]),
            f"{num(y['pooled'].get('estimate'))} vs {num(y['reliability_of_paired_seasons'].get('estimate'))}"
            f" ({'clearly below' if y['clearly_below'] else 'not clearly below'})",
            est_ci(a["change"]["read1"]["pooled"], k, True),
            est_ci(a["change"]["read2"]["pooled"], k, True),
            a["change"]["agreement"],
            f"**{v['verdict']}**",
        ])
    return table(["Trait", "Draw size used", "Players with two or more qualifying seasons", "Within-season reliability",
                  "Year-to-year r vs reliability", "Read 1: change per year", "Read 2: change per year", "Reads",
                  "Verdict"], rows)


def counts_table(verdicts: Mapping, analyses: Mapping) -> list[str]:
    rows = []
    for trait, v in verdicts.items():
        spec = screen.SCREEN_TRAITS[trait]
        need = screen.gate_threshold(spec.gate)
        gated = set(screen.gate_levels(spec.gate))
        for size, a in analyses[trait].items():
            two = a["counts"]["two_or_more"]
            gate_n = screen.gate_count(a, spec.gate)
            groups = ", ".join(f"{g} {n}" for g, n in two.items() if g != "all") or "none"
            rows.append([trait, level(trait, size), two.get("all", 0), groups, a["counts"]["three"].get("all", 0),
                         f"{GATE_NAMES[spec.gate].split(' (')[0]} ≥ {need}" if size in gated else "(not a gate level)",
                         yes(gate_n >= need) if size in gated else "", used(v, size)])
    return table(["Trait", "Draw size", "Players with ≥ 2 qualifying seasons", "By position group", "With 3",
                  "Threshold", "Passes", "Used for verdict"], rows)


def class_table(analyses: Mapping) -> list[str]:
    classes = sorted({c for per_trait in analyses.values() for a in per_trait.values()
                      for c in a["counts"]["two_or_more_by_class"].get("all", {}) if c != "all"})
    rows = []
    for trait, per_size in analyses.items():
        for size, a in per_size.items():
            two, three = a["counts"]["two_or_more_by_class"], a["counts"]["three_by_class"]
            groups = [g for g in two if g != "all"]
            for g in (groups if len(groups) == 1 else [*groups, "all"]):
                rows.append([trait, level(trait, size), g, *[two[g].get(c, 0) for c in classes], two[g]["all"],
                             three[g]["all"]])
    return table(["Trait", "Draw size", "Group", *[f"{c} class: ≥ 2" for c in classes], "All classes: ≥ 2",
                  "All classes: 3"], rows)


def reliability_table(verdicts: Mapping, analyses: Mapping) -> list[str]:
    rows = []
    for trait, per_size in analyses.items():
        threshold = verdicts[trait]["reliability_threshold"]
        for size, a in per_size.items():
            rel = a["reliability"]
            est = rel["pooled"].get("estimate")
            rows.append([trait, level(trait, size), rel["half_draw_size"], rel["units"], rel["players"],
                         rel["qualified_without_both_halves"], num(rel["pooled"].get("r")), est_ci(rel["pooled"]),
                         est_ci(rel["within_group"]), "n/a" if est is None else yes(est >= threshold),
                         used(verdicts[trait], size)])
    return table(["Trait", "Draw size", "Half draw size", "Player-seasons with both halves", "Players",
                  "Qualified, a half too small", "r (odd vs even games)", "Reliability, Spearman-Brown [95% CI]",
                  "Within group and season [95% CI]", "≥ 0.7", "Used for verdict"], rows)


def correlation_table(verdicts: Mapping, analyses: Mapping) -> list[str]:
    rows = []
    for trait, per_size in analyses.items():
        for size, a in per_size.items():
            y = a["year_to_year"]
            transitions = "; ".join(f"{t}: {num(b.get('estimate'))} ({b['pairs']})" for t, b in y["by_transition"].items())
            rows.append([trait, level(trait, size), y["pairs"], y["players"], est_ci(y["pooled"]),
                         est_ci(y["reliability_of_paired_seasons"]), est_ci(y["difference"], 3, True),
                         yes(y["clearly_below"]) if y["pairs"] else "n/a",
                         est_ci(y["within_group_difference"], 3, True), transitions or "none",
                         used(verdicts[trait], size)])
    return table(["Trait", "Draw size", "Pairs", "Players", "Year-to-year r [95% CI]",
                  "Reliability of the same player-seasons [95% CI]", "Difference [95% CI]", "Clearly below",
                  "Within group: difference [95% CI]", "By transition: r (pairs)", "Used for verdict"], rows)


def change_table(verdicts: Mapping, analyses: Mapping) -> list[str]:
    rows = []
    for trait, per_size in analyses.items():
        k = digits_of(trait)
        unit = screen.SCREEN_TRAITS[trait].unit
        for size, a in per_size.items():
            c = a["change"]
            rows.append([trait, unit, level(trait, size), f"{est_ci(c['read1']['pooled'], k, True)} ({c['read1']['pairs']})",
                         f"{est_ci(c['read2']['pooled'], k, True)} ({c['read2']['contrasts']}, "
                         f"{c['read2']['player_seasons']})",
                         est_ci(c["read1_minus_read2"], k, True), c["agreement"], used(verdicts[trait], size)])
    return table(["Trait", "Unit", "Draw size", "Read 1: same players [95% CI] (pairs)",
                  "Read 2: same season [95% CI] (contrasts, player-seasons)", "Read 1 − read 2 [95% CI]", "Reads",
                  "Used for verdict"], rows)


def change_detail_table(verdicts: Mapping, analyses: Mapping) -> list[str]:
    rows = []
    for trait, per_size in analyses.items():
        k = digits_of(trait)
        for size, a in per_size.items():
            r1, r2 = a["change"]["read1"]["by_transition"], a["change"]["read2"]["by_type"]
            by_season = a["change"]["read2"]["by_season"]

            def cell(block):
                return "n/a" if not block else est_ci(block, k, True)

            rows.append([trait, level(trait, size), cell(r1.get("1-2")), cell(r1.get("2-3")), cell(r2.get("1-2")),
                         cell(r2.get("2-3")), cell(by_season.get("2024")), cell(by_season.get("2025")),
                         used(verdicts[trait], size)])
    return table(["Trait", "Draw size", "Read 1: year 1 to 2", "Read 1: year 2 to 3", "Read 2: year 1 to 2",
                  "Read 2: year 2 to 3", "Read 2: 2024 season", "Read 2: 2025 season", "Used for verdict"], rows)


def render(tasks: Mapping[str, list[dict]], analyses: Mapping, verdicts: Mapping, conflicts: list[str]) -> str:
    t = screen.THRESHOLDS
    every = [d for per in tasks.values() for d in per]
    jobs = sorted({d["run"].get("slurm_array_job_id") or d["run"].get("slurm_job_id") or "none" for d in every})
    first = every[0]["parameters"]
    measurable = [tr for tr, v in verdicts.items() if v["verdict"] != screen.NOT_MEASURABLE]
    lines = [
        "# Go or no-go screen",
        "",
        f"Generated by `src/screen_report.py` on {time.strftime('%d %b %Y')} from {len(every)} task summaries in "
        f"`outputs/screen/` (Slurm job {', '.join(jobs)}). Do not edit by hand: rerun `scripts/slurm/06_screen.sh`. "
        "Counts and aggregates only. Definitions are in `src/bdb27/screen.py` and `docs/PROJECT_SPEC.md` (section 8; "
        "section 12, Q11 and Q22).",
        "",
        "The thresholds are the proposal's, marked **[proposed]** in the spec. They were fixed before the screen ran "
        "and were not tuned to the data.",
        "",
        "## Verdicts",
        "",
        *summary_table(verdicts, analyses),
        "",
        *[verdict_paragraph(tr, v, analyses[tr]) + "\n" for tr, v in verdicts.items()],
        ("**Traits that pass the screen:** " + ", ".join(f"{tr} ({verdicts[tr]['verdict']})" for tr in measurable) + "."
         if measurable else "**No trait passes the screen.**"),
        "",
        "## How the thresholds are applied",
        "",
        f"- **Players.** A player-season qualifies with at least as many eligible plays (routes, for separation) as "
        f"the equal-exposure draw size. The count is players with two or more qualifying seasons. Speed pools every "
        f"position group and needs {t.min_players} (check 2). The get-off parts are DL-only traits and need "
        f"{t.min_dl} defensive linemen (check 2). Separation needs {t.min_receivers} receivers with "
        f"{t.route_minimums[0]} or more routes in each of two seasons (check 1).",
        f"- **Fallbacks, from the spec's \"if it fails\" column.** Speed and get-off try {t.plays_per_draw[0]} plays "
        f"per draw, then {t.plays_per_draw[1]} (\"lower the play minimum\"). Separation tries {t.route_minimums[0]} "
        f"routes, then {t.route_minimums[1]} (\"lower the route minimum to 20\"). A route minimum of m is an "
        "equal-exposure draw of m routes. The first draw size that passes is used for the other checks.",
        f"- **Reliability (check 3).** The Spearman-Brown corrected correlation between odd- and even-numbered games, "
        f"pooled over player-seasons, at least {t.reliability}. Each half is measured at half the draw size. The "
        "value centred within position group and season is shown beside it but does not decide.",
        "- **Change (check 4).** Evidence of change is an average shift per experience year whose interval excludes "
        "zero, in either read, or a year-to-year correlation clearly below the within-season reliability. *Clearly "
        "below* means that the interval of the difference (year-to-year correlation minus the reliability of the same "
        "player-seasons) lies entirely below zero. A measurable trait without such evidence is *fixed by draft day*.",
        f"- **Intervals.** {int(first['ci'] * 100)}% percentile intervals from {first['n_boot']} player-bootstrap "
        "resamples: players drawn with replacement, each with all his player-seasons, the same resamples for every "
        f"statistic of a task. Equal exposure uses {first['n_draws']} draws per player-season and per half, seed "
        f"{first['master_seed']}.",
        "",
        "## Checks 1 and 2: players with two qualifying seasons",
        "",
        *counts_table(verdicts, analyses),
        "",
        "### By position group and draft class",
        "",
        "Players with two or more, and with three, qualifying seasons. Only the 2023 class can have three seasons, "
        "and the 2025 class has one.",
        "",
        *class_table(analyses),
        "",
        "## Check 3: within-season reliability",
        "",
        *reliability_table(verdicts, analyses),
        "",
        "## Year-to-year correlation",
        "",
        "Pairs are a player's qualifying seasons in consecutive experience years (1 to 2, 2 to 3). The reliability "
        "beside it is computed on the player-seasons in those pairs, so that both numbers describe the same players.",
        "",
        *correlation_table(verdicts, analyses),
        "",
        "## Check 4: average change per experience year",
        "",
        "Read 1 is the mean of value(k + 1) − value(k) over the same pairs. Read 2 compares adjacent experience years "
        "inside one season (2024: years 1 and 2; 2025: years 1, 2 and 3), within position group, and pools the "
        "differences with the weights n_k n_k+1 / (n_k + n_k+1).",
        "",
        *change_table(verdicts, analyses),
        "",
        "### By year pair and season",
        "",
        *change_detail_table(verdicts, analyses),
        "",
        "## Notes",
        "",
        "- No growth model is fitted here, and there is no multiple-testing correction across traits and criteria: "
        "the screen is a go or no-go read. The hypothesis tests come later, with the max-T correction of Step 10.",
        "- Read 1 also contains league-wide changes between seasons. Read 2 also contains differences between draft "
        "classes and who stayed in the league: year-3 players in 2025 are the 2023-class players still playing.",
        "- A season value averages its draws over all of a player-season's eligible plays, so a player with many "
        "more plays than the draw size has a more reliable value than one draw. The reliability is built the same "
        "way from the halves, and the year-to-year comparison uses it on the same player-seasons.",
        "- Separation: route references come from every receiver, pooling all seasons and leaving the player's own "
        "routes out. References split by season would remove part of the change being measured. There is no class "
        "holdout here; that belongs to H4 and H5.",
        f"- Means over fewer than {screen.MIN_CELL} units are left out of the task summaries, because they come close "
        "to one player's value; they still count in the pooled values.",
        f"- Task resources: at most {max(d['seconds'] for d in every):.0f} s and "
        f"{max(d['peak_memory_mb'] for d in every):.0f} MB per task.",
    ]
    if conflicts:
        lines += ["", "**Warning:** draw sizes screened by two tasks gave different numbers: " + "; ".join(conflicts)]
    return "\n".join(lines) + "\n"


@click.command()
@click.option("--input_dir", type=click.Path(path_type=Path, file_okay=False), default=REPO / "outputs" / "screen",
              show_default=True, help="directory of the screen's task summaries")
@click.option("--output", type=click.Path(path_type=Path, dir_okay=False), default=REPO / "docs" / "SCREEN_REPORT.md",
              show_default=True, help="Markdown report")
@click.option("--output_json", type=click.Path(path_type=Path, dir_okay=False),
              default=REPO / "outputs" / "screen_report" / "screen_report.json", show_default=True,
              help="verdicts as JSON")
def main(input_dir: Path, output: Path, output_json: Path) -> None:
    tasks = load(input_dir)
    analyses, conflicts = {}, []
    for trait in screen.SCREEN_TRAITS:
        analyses[trait], found = by_draw_size(tasks[trait])
        conflicts += found
    verdicts = {trait: screen.verdict(trait, analyses[trait]) for trait in screen.SCREEN_TRAITS}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render(tasks, analyses, verdicts, conflicts))
    write_json(output_json, {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "input_dir": str(input_dir),
                             "tasks": sorted(d["_file"] for per in tasks.values() for d in per),
                             "thresholds": dataclasses.asdict(screen.THRESHOLDS), "verdicts": verdicts,
                             "conflicts": conflicts})
    for trait, v in verdicts.items():
        print(f"{trait}: {v['verdict']} (draw size {v['draw_size']}, failed {v['failed']}, reads {v['agreement']})")
    print(f"wrote {output} and {output_json}")
    if conflicts:
        raise click.ClickException("draw sizes screened by two tasks disagree: " + "; ".join(conflicts))


if __name__ == "__main__":
    main()
