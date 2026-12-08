from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import click
import numpy as np

from bdb27 import family
from bdb27.report import write_json

REPO = Path(__file__).resolve().parents[1]


def fmt(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:+.{digits}f}" if abs(x) < 1000 else f"{x:,.0f}"


def num(x: Any, digits: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{digits}f}"


def ci(block: dict | None, digits: int = 3) -> str:
    if not block or block.get("estimate") is None:
        return "n/a"
    return f"{fmt(block['estimate'], digits)} [{fmt(block.get('ci_low'), digits)}, {fmt(block.get('ci_high'), digits)}]"


def pval(p: float | None) -> str:
    return "n/a" if p is None else (f"{p:.4f}" if p >= 0.0001 else f"{p:.1e}")


def load_outputs(outputs_dir: Path, experiment: str) -> list[tuple[Path, dict]]:
    return [(p, json.loads(p.read_text())) for p in sorted((outputs_dir / experiment).glob("*.json"))]


def find(outputs: list[tuple[Path, dict]], task: dict) -> list[tuple[Path, dict]]:
    return [(p, o) for p, o in outputs if all(str(o["parameters"].get(k)) == str(v) for k, v in task.items())]


def sample_text(sample: dict) -> str:
    return "; ".join(f"{k.replace('_', ' ')} {v:,}" if isinstance(v, int) else f"{k} {v}" for k, v in sample.items())


@click.command()
@click.option("--family_config", type=click.Path(path_type=Path), default=REPO / "configs" / "family.json")
@click.option("--outputs_dir", type=click.Path(path_type=Path), default=REPO / "outputs")
@click.option("--output_json", type=click.Path(path_type=Path), default=REPO / "outputs" / "family" / "family_report.json")
@click.option("--output_md", type=click.Path(path_type=Path), default=REPO / "docs" / "HYPOTHESIS_REPORT.md")
def main(family_config: Path, outputs_dir: Path, output_json: Path, output_md: Path) -> None:
    fam = family.load(family_config)
    digest = family.sha256(family_config)
    alpha, n_perm = float(fam["alpha"]), int(fam["n_perm"])
    ids = list(fam["tests"])
    cache: dict[str, list] = {}
    rows, observed, nulls, problems = [], [], [], []
    for tid in ids:
        spec = fam["tests"][tid]
        outs = cache.setdefault(spec["experiment"], load_outputs(outputs_dir, spec["experiment"]))
        hits = find(outs, spec["task"])
        if len(hits) != 1:
            problems.append(f"{tid}: {len(hits)} outputs of {spec['experiment']} match {spec['task']}")
            continue
        path, out = hits[0]
        if out["family_config"]["sha256"] != digest:
            problems.append(f"{tid}: {path.name} was computed with a different family file")
        entry = out["family_tests"].get(tid)
        if entry is None:
            problems.append(f"{tid}: {path.name} has no family test entry")
            continue
        if entry["n_perm"] != n_perm or len(entry["null"]) != n_perm:
            problems.append(f"{tid}: {entry['n_perm']} permutations, the family needs {n_perm}")
        observed.append(entry["observed"])
        nulls.append(np.asarray([np.nan if v is None else v for v in entry["null"]], dtype=float))
        rows.append((tid, spec, path, out, entry))
    if problems:
        raise click.ClickException("cannot apply the family-wise correction:\n  " + "\n  ".join(problems))

    p_raw, p_adj = family.adjust(np.asarray(observed), nulls, standardize=bool(fam.get("standardize", True)))
    results = []
    for (tid, spec, path, out, entry), pr, pa in zip(rows, p_raw, p_adj):
        estimate = family.get_path(out, spec["estimate"])
        conditions = {name: family.condition(c["kind"], family.get_path(out, c["path"]))
                      for name, c in spec.get("conditions", {}).items()}
        verdict, reasons = family.verdict(spec, estimate, float(pa), conditions, alpha)
        results.append({
            "test": tid, "hypothesis": spec["hypothesis"], "name": spec["name"], "trait": spec["trait"],
            "statement": spec["statement"], "source": str(path.relative_to(outputs_dir.parent))
            if path.is_relative_to(outputs_dir.parent) else str(path),
            "slurm_job": out["run"].get("slurm_array_job_id") or out["run"].get("slurm_job_id"),
            "sample": out["headline"][tid]["sample"], "quantity": spec["estimate_label"],
            "estimate": {k: estimate.get(k) for k in ("estimate", "ci_low", "ci_high", "se")},
            "also": {p: {k: family.get_path(out, p).get(k) for k in ("estimate", "ci_low", "ci_high")}
                     for p in spec.get("also_report", [])},
            "statistic": entry["statistic"], "observed_statistic": entry["observed"],
            "null_mean": entry["null_mean"], "null_sd": entry["null_sd"], "null_non_finite": entry["null_non_finite"],
            "p_raw": float(pr), "p_adjusted": float(pa), "direction": spec["direction"], "sesoi": spec["sesoi"],
            "conditions": conditions, "verdict": verdict, "reasons": reasons,
        })

    selection = {}
    for path, out in load_outputs(outputs_dir, "selection"):
        selection[out["parameters"]["analysis"]] = {
            "source": path.name, "headline": out["headline"], "stable_players": out["stable_players"],
            "slurm_job": out["run"].get("slurm_array_job_id") or out["run"].get("slurm_job_id")}

    report = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "family_config": str(family_config),
              "family_sha256": digest, "alpha": alpha, "n_perm": n_perm, "tests": results, "selection": selection}
    write_json(output_json, report)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown(fam, report, rows))
    for r in results:
        print(f"{r['test']}: {ci(r['estimate'])}; p {pval(r['p_raw'])}, adjusted {pval(r['p_adjusted'])}: "
              f"{r['verdict']}", flush=True)
    print(f"wrote {output_md} and {output_json}", flush=True)


def markdown(fam: dict, report: dict, rows: list) -> str:
    results = report["tests"]
    outs = {tid: out for tid, _, _, out, _ in rows}
    jobs = sorted({str(r["slurm_job"]) for r in results if r["slurm_job"]}
                  | {str(v["slurm_job"]) for v in report["selection"].values() if v.get("slurm_job")})
    own = os.environ.get("SLURM_JOB_ID")
    lines = [
        "# Hypothesis tests",
        "",
        f"Generated by `src/family_report.py` on {time.strftime('%d %b %Y')} from the task summaries in `outputs/` "
        f"(Slurm array jobs {', '.join(jobs) or 'none'}{f'; report job {own}' if own else ''}). Do not edit by hand: "
        "rerun `scripts/slurm/08_report.sbatch`. "
        "Counts, estimates and intervals only. Definitions: `configs/family.json`, `src/bdb27/` and "
        "`docs/PROJECT_SPEC.md` (Steps 5 to 10; section 12, Q23 to Q27).",
        "",
        f"The family of {len(results)} tests was fixed in `configs/family.json` (SHA-256 `{report['family_sha256'][:12]}`) "
        "before any test ran on the real data. "
        f"{fam['scope']}",
        "",
        "## Verdicts",
        "",
        "| Hypothesis | Trait | Sample size | Estimate | 95% interval | Adjusted p | Verdict |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        e = r["estimate"]
        test = r["test"].removeprefix(r["hypothesis"] + "_")
        lines.append(f"| {r['hypothesis']} {r['name']} ({test}) | {r['trait']} | {sample_text(r['sample'])} | "
                     f"{r['quantity']}: {fmt(e['estimate'])} | [{fmt(e['ci_low'])}, {fmt(e['ci_high'])}] | "
                     f"{pval(r['p_adjusted'])} | **{r['verdict']}** |")
    lines += [
        "",
        f"p-values are one-sided permutation p-values ({report['n_perm']:,} permutations per test), adjusted across "
        f"the family with the single-step max-T correction (Westfall and Young) at a family-wise alpha of "
        f"{report['alpha']}. Intervals are 95% player-bootstrap percentile intervals.",
        "",
        "**Verdict rule** (fixed in `configs/family.json`):",
        "",
        *[f"- *{k.replace('_', ' ')}*: {v}" for k, v in fam["verdict_rule"].items()],
        "",
        "## Tests in detail",
        "",
        "| Test | Statistic | Observed | Null mean (sd) | Raw p | Adjusted p | Smallest effect of interest | Also reported | Reasons |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        also = "; ".join(f"`{p}` {ci(b)}" for p, b in r["also"].items()) or ""
        lines.append(f"| {r['test']} | `{r['statistic']}` | {fmt(r['observed_statistic'])} | "
                     f"{fmt(r['null_mean'])} ({num(r['null_sd'])}) | {pval(r['p_raw'])} | {pval(r['p_adjusted'])} | "
                     f"{r['sesoi']} ({r['direction']}) | {also} | {'; '.join(r['reasons'])} |")
    lines += growth_section(outs) + h3_section(outs) + h4_section(outs) + h5_section(outs)
    lines += selection_section(report, results)
    lines += ["", "## Notes", "",
              f"- Outside the family: {fam['outside_the_family']['descriptive']}",
              f"- Dropped before any result: {fam['outside_the_family']['dropped']}",
              f"- {fam['_master_seed']}",
              "- Separation is the receivers' result in H4 and H5 although its within-season reliability is 0.59 "
              "(`docs/SCREEN_REPORT.md`), which limits how strongly any test on it can come out.",
              ""]
    return "\n".join(lines)


def growth_section(outs: dict) -> list[str]:
    g = next((o["growth"] for t, o in outs.items() if t.startswith("H1_")), None)
    if g is None:
        return []
    lines = ["", "## H1 and H2: the four shares (speed)", "",
             f"{g['n_player_seasons']:,} qualifying player-seasons of {g['n_players']:,} players "
             f"(by experience year: {', '.join(f'{k}: {v}' for k, v in g['player_seasons_by_experience_year'].items())}). "
             f"Game top speed in yd/s; {g['bootstrap']['n_boot']} player-bootstrap resamples "
             f"({g['bootstrap']['failed_resamples']} failed, {g['bootstrap']['resamples_with_warnings']} with "
             "optimiser warnings).", "",
             "| Component | Share [95% CI] | Variance, (yd/s)^2 [95% CI] |", "| --- | --- | --- |"]
    for k in ("combine", "player", "experience", "age", "noise"):
        lines.append(f"| {k} | {ci(g['shares'][k])} | {ci(g['variances'][k], 4)} |")
    lines += ["", "| Fixed effect | Estimate [95% CI] |", "| --- | --- |"]
    for k, b in g["fixed_effects"].items():
        lines.append(f"| {k} | {ci(b, 4)} |")
    lines += ["", "| Experience year | Player-seasons | Combine slope (yd/s per yd/s of C) [95% CI] |",
              "| --- | --- | --- |"]
    for k, b in g["combine_slope_by_experience_year"].items():
        lines.append(f"| {k} | {b['player_seasons']} | {ci(b)} |")
    return lines


def h3_section(outs: dict) -> list[str]:
    lines = []
    for tid, o in outs.items():
        if not tid.startswith("H3_"):
            continue
        g = o["growing_into"]
        h, u = g["held_out"], g["held_out_uncorrected_ols"]
        jk = g["jackknife_plus"]
        if not lines:
            lines = ["", "## H3: growing into the numbers (speed)", "",
                     "| Direction | Training / held-out players | Odd-even r (year 1) | C coefficient, 2SLS [95% CI] | "
                     "C coefficient, OLS [95% CI] | Held-out RMSE A / B | Relative MSE change, 2SLS [95% CI] | "
                     "Relative MSE change, OLS | Jackknife+ coverage A / B (nominal) | Mean width A / B |",
                     "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        lines.append(
            f"| {o['parameters']['direction']} | {g['n_train']} / {g['n_test']} | {num(g['first_stage']['r_odd_even'])} | "
            f"{ci(g['coefficients']['combine_2sls'])} | {ci(g['coefficients']['combine_ols'])} | "
            f"{num(h['rmse_a'])} / {num(h['rmse_b'])} | {ci(h['relative_mse_change'])} | "
            f"{fmt(u['relative_mse_change']['estimate'])} | {num(jk['model_a']['coverage'])} / "
            f"{num(jk['model_b']['coverage'])} ({jk['model_b']['nominal_coverage']:.2f}) | "
            f"{num(jk['model_a']['width_mean'])} / {num(jk['model_b']['width_mean'])} |")
    return lines


def h4_section(outs: dict) -> list[str]:
    o = next((o for t, o in outs.items() if t.startswith("H4_")), None)
    if o is None:
        return []
    p = o["payoff"]
    return ["", "## H4: payoff (speed against separation)", "",
            f"{p['n_players']} receivers with two or more seasons in which both measures qualify, "
            f"{p['n_player_seasons']} player-seasons (by season: "
            f"{', '.join(f'{k}: {v}' for k, v in p['player_seasons_by_season'].items())}). Player and season fixed "
            f"effects. Within-player correlation {ci(p['within_correlation'])}; slope {ci(p['slope'])} yd of "
            f"separation per yd/s of top speed; within-player standard deviations {num(p['within_sd']['trait'])} yd/s "
            f"and {num(p['within_sd']['result'])} yd.",
            "",
            "The permutation reverses each player's sequence of seasons, which flips the sign of his trend. For a "
            "player with three seasons it leaves the middle season in place, so the permutation p-value weighs only "
            "the trend part of the within-player relation, while the bootstrap interval of r uses all of it. Where "
            "the two disagree, the null mean of the statistic in the table above is away from zero."]


def h5_section(outs: dict) -> list[str]:
    lines = []
    for tid, o in outs.items():
        if not tid.startswith("H5_"):
            continue
        f = o["fading"]
        if not lines:
            lines = ["", "## H5: fading signal", "",
                     "| Outcome | Direction | Training / held-out players | R^2 year 1 [95% CI] | R^2 year 2 [95% CI] | "
                     "Drop [95% CI] |", "| --- | --- | --- | --- | --- | --- |"]
        for name, d in f["by_direction"].items():
            lines.append(f"| {o['parameters']['outcome']} | {name} | {d['n_train']} / {d['n_test']} | "
                         f"{ci(d['r2_year1'])} | {ci(d['r2_year2'])} | {ci(d['r2_drop'])} |")
        w = o.get("within_class_2023_years_1_to_3", {})
        if "skipped" in w:
            lines.append(f"| {o['parameters']['outcome']} | 2023 class, years 1 to 3, leave one out | skipped: "
                         f"{w['skipped']} | | | |")
        elif w:
            lines.append(f"| {o['parameters']['outcome']} | 2023 class, years 1 to 3, leave one out | {w['n_players']} | "
                         f"{ci(w['r2_year1'])} | {ci(w['r2_year2'])} (year 3: {ci(w['r2_year3'])}) | "
                         f"1-2: {ci(w['r2_drop_year1_minus_year2'])}; 2-3: {ci(w['r2_drop_year2_minus_year3'])} |")
    if lines:
        lines += ["", f"Features: {', '.join(next(o for t, o in outs.items() if t.startswith('H5_'))['features'])}; "
                      "players with results in both years and every feature; R^2 on the held-out class."]
    return lines


def selection_section(report: dict, results: list) -> list[str]:
    sel = report["selection"]
    if not sel:
        return ["", "## Selection checks", "", "No selection outputs were found."]
    lines = ["", "## Selection checks (outside the family)", ""]
    st = sel.get("stayers_vs_leavers")
    if st:
        lines += ["Year-1 values of the 2023 and 2024 classes, stayers (a regular-season play in a later season) minus "
                  "leavers, position group held fixed:", "",
                  "| Measure | Players (stayers / leavers) | Difference [95% CI] |", "| --- | --- | --- |"]
        for name, h in st["headline"].items():
            s = h["sample"]
            lines.append(f"| {name} | {s['players']} ({s['stayers']} / {s['leavers']}) | {ci(h)} |")
    stable = next((v["stable_players"] for v in sel.values()), None)
    if stable:
        lines += ["", f"Stable players: {stable['definition']}. Of {stable['players_with_two_or_more_seasons']} players "
                      f"with two or more seasons, {stable['stable_with_two_or_more_seasons']} are stable "
                      f"({stable['team_changed']} changed team, {stable['alignment_changed']} changed alignment).", "",
                  "| Test | All players | Stable players |", "| --- | --- | --- |"]
        main = {r["test"]: r for r in results}
        for analysis, v in sel.items():
            if analysis == "stayers_vs_leavers":
                continue
            for tid, h in v["headline"].items():
                lines.append(f"| {tid} | {ci(main[tid]['estimate']) if tid in main else 'n/a'} | {ci(h)} |")
    return lines


if __name__ == "__main__":
    main()
