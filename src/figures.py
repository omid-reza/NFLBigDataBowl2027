from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import click
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import BoxStyle, FancyBboxPatch, Patch

REPO = Path(__file__).resolve().parents[1]

SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600")
DARK_LABEL = {"#f2a600", AXIS}

SHARES = (("combine", "Combine"), ("player", "Stable player differences"), ("experience", "Experience"),
          ("age", "Age"), ("noise", "Noise"))
SHARE_COLOURS = dict(zip([k for k, _ in SHARES], [*SLOTS, AXIS]))
TRAIT_LABELS = {"speed": "Speed (T1)", "getoff": "Get-off (T2)", "separation": "Separation (T3)"}
OUTCOME_LABELS = {"separation": "Separation (receivers)", "pressure_rate": "Pressure rate (DL)"}
DIRECTIONS = (("fit2023_test2024", "Fit on 2023 class, tested on 2024 class"),
              ("fit2024_test2023", "Fit on 2024 class, tested on 2023 class"))
DESCRIPTIVE_LABEL = "2023 class, leave one player out (descriptive)"
R2_FLOOR = -1.0

DPI = 200
METADATA = {"png": {"Software": "src/figures.py"}, "pdf": {"Creator": "src/figures.py", "CreationDate": None}}
BLOCK_LABEL_MIN = 0.07


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(x: float) -> str:
    return f"{100 * x:.1f}%" if abs(x) < 0.095 else f"{100 * x:.0f}%"


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, length=0)


def rounded_block(ax, x: float, y: float, w: float, h: float, colour: str) -> None:
    bbox = ax.get_window_extent()
    x_per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / bbox.width
    y_per_px = (ax.get_ylim()[1] - ax.get_ylim()[0]) / bbox.height
    gap = 1.0 * x_per_px
    w = max(w - 2 * gap, 0.0)
    if w <= 0:
        return
    radius = min(4 * x_per_px, w / 2)
    ax.add_patch(FancyBboxPatch((x + gap, y), w, h, boxstyle=BoxStyle("Round", pad=0, rounding_size=radius),
                                mutation_aspect=y_per_px / x_per_px, facecolor=colour, edgecolor="none"))


def figure_f2(growth: list[dict], out: Path) -> dict:
    rows = sorted(growth, key=lambda d: list(TRAIT_LABELS).index(d["parameters"]["trait"])
                  if d["parameters"]["trait"] in TRAIT_LABELS else 99)
    n = len(rows)
    fig = plt.figure(figsize=(7.0, 1.2 + 0.55 * n + 0.9), dpi=DPI, facecolor=SURFACE)
    ax = fig.add_axes((0.17, 0.42, 0.79, 0.34 if n == 1 else 0.40))
    style(ax)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.5, n - 0.5)
    ax.invert_yaxis()
    ax.set_yticks(range(n), [TRAIT_LABELS.get(r["parameters"]["trait"], r["parameters"]["trait"]) for r in rows],
                  color=INK, fontsize=9)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"], fontsize=8)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    fig.canvas.draw()
    labelled: dict[str, bool] = {}
    for i, r in enumerate(rows):
        shares = r["growth"]["shares"]
        total = sum(max(float(shares[k]["estimate"]), 0.0) for k, _ in SHARES)
        x = 0.0
        for key, _ in SHARES:
            w = max(float(shares[key]["estimate"]), 0.0) / total
            rounded_block(ax, x, i - 0.3, w, 0.6, SHARE_COLOURS[key])
            inside = w >= BLOCK_LABEL_MIN
            labelled[key] = labelled.get(key, True) and inside
            if inside:
                ax.text(x + 0.012, i, pct(w), ha="left", va="center", fontsize=9, fontweight="semibold",
                        color=INK if SHARE_COLOURS[key] in DARK_LABEL else "#ffffff")
            x += w
    first = rows[0]["growth"]["shares"]
    handles, texts = [], []
    for key, name in SHARES:
        s = first[key]
        interval = f"95% interval {pct(s['ci_low'])} to {pct(s['ci_high'])}"
        label = f"{name}: {interval}" if labelled.get(key) or n > 1 else f"{name}: {pct(s['estimate'])}, {interval}"
        handles.append(Patch(facecolor=SHARE_COLOURS[key], edgecolor="none"))
        texts.append(label if n == 1 else name)
    fig.legend(handles, texts, loc="lower left", bbox_to_anchor=(0.17, 0.02), ncol=2, frameon=False, fontsize=7.5,
               labelcolor=INK_2, handlelength=1.0, handleheight=1.0, columnspacing=1.6)
    g = rows[0]["growth"]
    fig.text(0.02, 0.93, "Drafted or developed: where the variation in a trait sits", fontsize=11,
             fontweight="semibold", color=INK, va="top")
    subtitle = ("Shares of the variation in player-season values, from the growth model (H1, H2)\n"
                f"{g['n_players']} players, {g['n_player_seasons']} player-seasons; intervals from "
                f"{g['bootstrap']['n_boot']} player-bootstrap resamples")
    fig.text(0.02, 0.85, subtitle, fontsize=8, color=INK_2, va="top", linespacing=1.4)
    paths = save(fig, out / "F2_drafted_or_developed")
    return {"files": paths, "traits": [r["parameters"]["trait"] for r in rows],
            "shares": {r["parameters"]["trait"]: {k: r["growth"]["shares"][k]["estimate"] for k, _ in SHARES}
                       for r in rows}}


def _interval(ax, x: float, est: float | None, lo: float | None, hi: float | None, colour: str, floor: float) -> None:
    if est is None or not math.isfinite(est):
        return
    lo_c = max(lo, floor) if lo is not None and math.isfinite(lo) else None
    if lo_c is not None and hi is not None and math.isfinite(hi):
        ax.plot([x, x], [lo_c, hi], color=colour, linewidth=1.5, solid_capstyle="round", zorder=2)
        if lo < floor:
            ax.plot([x], [floor], marker="v", markersize=5, color=colour, zorder=3)
    ax.plot([x], [max(est, floor)], marker="o", markersize=7, color=colour, markeredgecolor=SURFACE,
            markeredgewidth=1.5, zorder=4)


def figure_f4(fading: list[dict], out: Path) -> dict:
    rows = sorted(fading, key=lambda d: list(OUTCOME_LABELS).index(d["parameters"]["outcome"])
                  if d["parameters"]["outcome"] in OUTCOME_LABELS else 99)
    fig, axes = plt.subplots(1, len(rows), figsize=(7.0, 3.8), dpi=DPI, sharey=True, facecolor=SURFACE,
                             squeeze=False)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.74, bottom=0.25, wspace=0.08)
    lows = []
    for r in rows:
        f = r["fading"]
        for key, _ in DIRECTIONS:
            for y in (1, 2):
                lows.append(f["by_direction"][key][f"r2_year{y}"]["ci_low"])
        desc = r.get("within_class_2023_years_1_to_3") or {}
        lows += [desc[f"r2_year{y}"]["ci_low"] for y in desc.get("years", []) if f"r2_year{y}" in desc]
    finite = [v for v in lows if v is not None and math.isfinite(v)]
    floor = max(R2_FLOOR, min(finite, default=0.0) - 0.05)
    series = [(key, label, SLOTS[i]) for i, (key, label) in enumerate(DIRECTIONS)]
    offsets = (-0.14, 0.0, 0.14)
    summary = {}
    for ax, r in zip(axes[0], rows):
        style(ax)
        f = r["fading"]
        outcome = r["parameters"]["outcome"]
        ax.axhline(0.0, color=AXIS, linewidth=1.0, zorder=1)
        ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
        summary[outcome] = {}
        for (key, _, colour), dx in zip(series, offsets):
            d = f["by_direction"][key]
            xs, ys = [], []
            for y in (1, 2):
                e = d[f"r2_year{y}"]
                _interval(ax, y + dx, e["estimate"], e["ci_low"], e["ci_high"], colour, floor)
                xs.append(y + dx)
                ys.append(max(e["estimate"], floor))
            ax.plot(xs, ys, color=colour, linewidth=2, zorder=3)
            summary[outcome][key] = {f"year{y}": d[f"r2_year{y}"]["estimate"] for y in (1, 2)}
        desc = r.get("within_class_2023_years_1_to_3") or {}
        years = [y for y in desc.get("years", []) if f"r2_year{y}" in desc]
        if years:
            colour, dx = SLOTS[2], offsets[2]
            xs, ys = [], []
            for y in years:
                e = desc[f"r2_year{y}"]
                _interval(ax, y + dx, e["estimate"], e["ci_low"], e["ci_high"], colour, floor)
                xs.append(y + dx)
                ys.append(max(e["estimate"], floor))
            ax.plot(xs, ys, color=colour, linewidth=2, linestyle=(0, (2, 2)), zorder=3)
            summary[outcome]["class_2023_leave_one_out"] = {f"year{y}": desc[f"r2_year{y}"]["estimate"] for y in years}
        n_test = f.get("n_test_players")
        ax.set_title(f"{OUTCOME_LABELS.get(outcome, outcome)}" + (f", {n_test} held-out players" if n_test else ""),
                     fontsize=9, color=INK, loc="left")
        ax.set_xticks([1, 2, 3], ["Year 1", "Year 2", "Year 3"], fontsize=8)
        ax.set_xlim(0.6, 3.4)
    axes[0][0].set_ylabel("Held-out R²", color=INK_2, fontsize=8)
    axes[0][0].set_ylim(bottom=floor)
    for ax in axes[0]:
        ax.tick_params(axis="y", labelsize=8)
    handles = [Line2D([], [], color=c, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE)
               for _, _, c in series]
    handles.append(Line2D([], [], color=SLOTS[2], linewidth=2, linestyle=(0, (2, 2)), marker="o", markersize=6,
                          markeredgecolor=SURFACE))
    fig.legend(handles, [label for _, label, _ in series] + [DESCRIPTIVE_LABEL], loc="lower left",
               bbox_to_anchor=(0.08, 0.0), ncol=2, frameon=False, fontsize=7.5, labelcolor=INK_2)
    fig.text(0.02, 0.97, "How well the Combine predicts results, by experience year", fontsize=11,
             fontweight="semibold", color=INK, va="top")
    fig.text(0.02, 0.89, "Ridge model on Combine measures, fitted on one draft class and scored on the other (H5), "
             "with 95% intervals.\n"
             f"Below 0, the model predicts worse than the class mean; the axis stops at {floor:.2f} "
             "(an arrow marks a longer interval).", fontsize=7.5, color=INK_2, va="top", linespacing=1.4)
    paths = save(fig, out / "F4_combine_accuracy")
    return {"files": paths, "outcomes": [r["parameters"]["outcome"] for r in rows], "r2": summary,
            "y_floor": floor}


def save(fig, stem: Path) -> list[str]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "pdf"):
        path = stem.with_suffix(f".{ext}")
        fig.savefig(path, dpi=DPI, facecolor=SURFACE, metadata=METADATA[ext])
        paths.append(str(path))
    plt.close(fig)
    return paths


def load(paths: list[Path]) -> list[dict]:
    return [json.loads(p.read_text()) for p in paths]


@click.command()
@click.option("--outputs_dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="experiment results (default: $OUTPUT_DIR, else outputs/)")
@click.option("--figures_dir", type=click.Path(path_type=Path, file_okay=False), default=REPO / "figures",
              show_default=True, help="where the figures go")
def main(outputs_dir: Path | None, figures_dir: Path) -> None:
    outputs_dir = outputs_dir or Path(os.environ.get("OUTPUT_DIR") or REPO / "outputs")
    inputs = {"growth": sorted((outputs_dir / "growth").glob("growth__*.json")),
              "fading": sorted((outputs_dir / "fading").glob("fading__*.json"))}
    missing = [name for name, paths in inputs.items() if not paths]
    if missing:
        raise click.ClickException(f"no task summaries in {', '.join(str(outputs_dir / m) for m in missing)}; "
                                   "run those experiments first")
    start = time.time()
    index = {
        "generated": time.strftime("%Y-%m-%d %H:%M %Z"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "inputs": {str(p): sha256(p) for paths in inputs.values() for p in paths},
        "F2": figure_f2(load(inputs["growth"]), figures_dir),
        "F4": figure_f4(load(inputs["fading"]), figures_dir),
        "not_drawn": {"F1": "needs the player-season tables (row-level)", "F3": "needs the per-player H3 projections",
                      "F5": "needs the per-player H3 projections and intervals"},
    }
    index["seconds"] = round(time.time() - start, 2)
    out = outputs_dir / "figures" / "figures.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, indent=1))
    for fig_id in ("F2", "F4"):
        print(f"figures: {fig_id}: {', '.join(index[fig_id]['files'])}")
    print(f"figures: index {out} ({index['seconds']} s)")


if __name__ == "__main__":
    main()
