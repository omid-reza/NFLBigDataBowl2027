from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import click

REPO = Path(__file__).resolve().parents[1]
Z_NOISE = 4.0
QUANTILE_SE = math.sqrt(0.025 * 0.975) / (math.exp(-1.959964 ** 2 / 2) / math.sqrt(2 * math.pi))
RESAMPLE_KEYS = ("n_boot", "n_boot_growth")
MAX_OUTPUT_BYTES = 2_000_000
SENTINEL = "NOTEBOOK COMPLETE"
NUMBER = re.compile(r"^[+\-−]?[\d,]*\.?\d+(e[+\-]?\d+)?$")
ROW = re.compile(r"^\|\s*`?([A-Za-z0-9_.\-]+)`?\s*\|(.*)\|\s*$")


def parse_results(text: str) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    in_table = False
    for line in text.splitlines():
        if line.startswith("| ID |"):
            in_table = True
            continue
        if not line.startswith("|"):
            in_table = False
            continue
        if not in_table or line.startswith("| ---"):
            continue
        m = ROW.match(line)
        if not m:
            continue
        cells = [c.strip() for c in m.group(2).split("|")]
        if len(cells) != 4:
            raise ValueError(f"row {m.group(1)}: expected 5 cells, got {len(cells) + 1}")
        quantity, value, interval, resamples = cells
        if m.group(1) in rows:
            raise ValueError(f"duplicate row id {m.group(1)}")
        lo = hi = None
        if interval not in ("–", "-"):
            im = re.match(r"^\[(.*),(.*)\]$", interval)
            if not im:
                raise ValueError(f"row {m.group(1)}: cannot read the interval {interval!r}")
            lo, hi = im.group(1).strip(), im.group(2).strip()
        rows[m.group(1)] = {"quantity": quantity, "value": value, "lo": lo, "hi": hi,
                            "resamples": None if resamples in ("–", "-") else int(resamples.replace(",", ""))}
    return rows


def number(text: str | None) -> tuple[float, int] | None:
    if text is None or not NUMBER.match(text.strip()):
        return None
    t = text.strip().replace(",", "").replace("−", "-")
    decimals = len(t.split(".")[1]) if "." in t and "e" not in t.lower() else 0
    return float(t), decimals


def compare_value(ref: str, new: str) -> tuple[bool, float | None]:
    a, b = number(ref), number(new)
    if a is None or b is None:
        return ref == new, None
    unit = 10.0 ** -max(a[1], b[1])
    diff = abs(a[0] - b[0])
    return diff <= 1.5 * unit, diff / unit


def endpoint_tolerance(ref_end: float, ref_lo: float, ref_hi: float, ref_value: float | None,
                       b_ref: int, b_new: int, unit: float) -> float:
    half = (ref_hi - ref_lo) / 2
    side = abs(ref_end - ref_value) if ref_value is not None else half
    sigma = max(side, half) / 1.959964
    return Z_NOISE * QUANTILE_SE * sigma * math.sqrt(1 / b_ref + 1 / b_new) + unit


def compare_results(reference: dict[str, dict], candidate: dict[str, dict]) -> dict:
    failures: list[str] = []
    missing = sorted(set(reference) - set(candidate))
    extra = sorted(set(candidate) - set(reference))
    if missing:
        failures.append(f"rows missing from the notebook's RESULTS.md: {', '.join(missing)}")
    if extra:
        failures.append(f"rows only in the notebook's RESULTS.md: {', '.join(extra)}")
    values = intervals = 0
    worst_interval = (0.0, None)
    for rid in sorted(set(reference) & set(candidate)):
        r, c = reference[rid], candidate[rid]
        ok, _ = compare_value(r["value"], c["value"])
        values += 1
        if not ok:
            failures.append(f"{rid}: value {c['value']} in the notebook, {r['value']} in the pipeline")
        if (r["lo"] is None) != (c["lo"] is None):
            failures.append(f"{rid}: an interval in one file only")
            continue
        if r["lo"] is None:
            continue
        rv = number(r["value"])
        for end in ("lo", "hi"):
            a, b = number(r[end]), number(c[end])
            if a is None or b is None:
                if r[end] != c[end]:
                    failures.append(f"{rid}: interval {end} {c[end]} in the notebook, {r[end]} in the pipeline")
                continue
            lo, hi = number(r["lo"]), number(r["hi"])
            if lo is None or hi is None or not r["resamples"] or not c["resamples"]:
                failures.append(f"{rid}: interval without both endpoints and resample counts")
                continue
            unit = 10.0 ** -max(a[1], b[1])
            tol = endpoint_tolerance(a[0], lo[0], hi[0], rv[0] if rv else None, r["resamples"], c["resamples"],
                                     unit)
            diff = abs(a[0] - b[0])
            intervals += 1
            ratio = diff / tol if tol > 0 else (0.0 if diff == 0 else math.inf)
            if ratio > worst_interval[0]:
                worst_interval = (ratio, rid)
            if diff > tol:
                failures.append(f"{rid}: interval {end} {c[end]} in the notebook, {r[end]} in the pipeline; "
                                f"difference {diff:.4g} exceeds bootstrap noise {tol:.4g} "
                                f"({r['resamples']} and {c['resamples']} resamples)")
    return {"rows_reference": len(reference), "rows_notebook": len(candidate), "values_compared": values,
            "interval_endpoints_compared": intervals,
            "largest_endpoint_difference_over_tolerance": round(worst_interval[0], 3),
            "largest_at": worst_interval[1], "failures": failures}


def output_texts(nb: dict) -> list[tuple[int, str, str]]:
    out = []
    for i, cell in enumerate(nb["cells"]):
        for o in cell.get("outputs", []):
            kind = o.get("output_type")
            if kind == "stream":
                out.append((i, "stream", "".join(o.get("text", ""))))
            elif kind in ("execute_result", "display_data"):
                for mime, data in o.get("data", {}).items():
                    if mime.startswith("text/") or mime == "application/json":
                        out.append((i, mime, "".join(data) if isinstance(data, list) else json.dumps(data)))
            elif kind == "error":
                out.append((i, "error", f"{o.get('ename')}: {o.get('evalue')}"))
    return out


def identifiers(data_dir: Path) -> tuple[set[str], set[str], set[str]]:
    import polars as pl

    root = data_dir / "processed" / "parquet"
    players = pl.read_parquet(root / "players.parquet", columns=["nfl_id", "display_name"])
    games = pl.read_parquet(root / "games.parquet", columns=["game_id"])
    names = {n for n in players["display_name"].drop_nulls().to_list() if len(n) >= 5 and " " in n.strip()}
    ids = {str(v) for v in players["nfl_id"].to_list() if v is not None and abs(v) >= 10_000}
    return names, ids, {str(v) for v in games["game_id"].to_list() if v is not None and abs(v) >= 10_000}


def check_outputs(nb: dict, data_dir: Path) -> dict:
    failures: list[str] = []
    texts = output_texts(nb)
    total = sum(len(t.encode()) for _, _, t in texts)
    errors = [i for i, kind, _ in texts if kind == "error"]
    if errors:
        failures.append(f"cells {errors} stored an error")
    html_tables = [i for i, kind, t in texts if kind == "text/html" and "<table" in t.lower()]
    if html_tables:
        failures.append(f"cells {html_tables} stored an HTML table (a rendered data frame?)")
    if total > MAX_OUTPUT_BYTES:
        failures.append(f"the stored outputs hold {total:,} bytes of text, more than {MAX_OUTPUT_BYTES:,}")
    names, nfl_ids, game_ids = identifiers(data_dir)
    hits = {"player names": set(), "nfl_ids": set(), "game_ids": set()}
    for i, _, text in texts:
        tokens = {run for run in re.findall(r"\d[\d.,]*\d|\d", text) if run.isdigit()}
        if tokens & nfl_ids:
            hits["nfl_ids"].add(i)
        if tokens & game_ids:
            hits["game_ids"].add(i)
        if any(n in text for n in names):
            hits["player names"].add(i)
    for what, cells in hits.items():
        if cells:
            failures.append(f"{what} of the data appear in the stored outputs of cells {sorted(cells)}")
    last_code = next((c for c in reversed(nb["cells"]) if c["cell_type"] == "code"), None)
    last_text = "".join("".join(o.get("text", "")) for o in (last_code or {}).get("outputs", []))
    if SENTINEL not in last_text:
        failures.append(f"the last code cell did not print {SENTINEL!r}")
    return {"outputs_with_text": len(texts), "output_bytes": total, "identifiers_checked":
            {"player_names": len(names), "nfl_ids": len(nfl_ids), "game_ids": len(game_ids)},
            "failures": failures}


def written_files(nb: dict) -> list[str]:
    out = []
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        if cell["cell_type"] == "code" and src.startswith("%%writefile "):
            out.append(src.splitlines()[0].split(maxsplit=1)[1].strip())
    return out


def check_code(nb: dict, work: Path, repo: Path) -> dict:
    failures: list[str] = []
    files = written_files(nb)
    configs_changed: dict[str, list[str]] = {}
    for rel in files:
        ours, theirs = repo / rel, work / rel
        if not ours.exists() or not theirs.exists():
            failures.append(f"{rel}: missing in the {'repository' if not ours.exists() else 'scratch folder'}")
            continue
        a, b = ours.read_text().rstrip("\n"), theirs.read_text().rstrip("\n")
        if a == b:
            continue
        if rel.startswith("configs/") and rel.endswith(".json"):
            ja, jb = json.loads(a), json.loads(b)
            keys = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
            if set(keys) <= set(RESAMPLE_KEYS):
                configs_changed[rel] = keys
                continue
            failures.append(f"{rel}: differs from the repository's in {keys}")
        else:
            failures.append(f"{rel}: differs from the repository's file")
    return {"files_inlined": len(files), "configs_with_resample_counts_set": configs_changed, "failures": failures}


@click.command()
@click.option("--executed", type=click.Path(path_type=Path, exists=True, dir_okay=False), required=True,
              help="the notebook as nbconvert executed it, with its outputs")
@click.option("--work", type=click.Path(path_type=Path, exists=True, file_okay=False), required=True,
              help="the notebook's scratch folder (BDB27_WORK)")
@click.option("--reference", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="the pipeline's RESULTS.md (default: $OUTPUT_DIR/report/RESULTS.md)")
@click.option("--data_dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="data root with processed/parquet, for the identifier scan (default: $DATA_DIR, else data/)")
@click.option("--output_json", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="summary (default: $OUTPUT_DIR/notebook/notebook_check.json)")
@click.option("--wall_seconds", type=float, default=None, help="nbconvert's wall time, measured by the caller")
@click.option("--job_peak_mb", type=float, default=None, help="the job's peak memory (cgroup), when known")
def main(executed: Path, work: Path, reference: Path | None, data_dir: Path | None, output_json: Path | None,
         wall_seconds: float | None, job_peak_mb: float | None) -> None:
    import os

    outputs = Path(os.environ.get("OUTPUT_DIR") or REPO / "outputs")
    reference = reference or outputs / "report" / "RESULTS.md"
    data_dir = data_dir or Path(os.environ.get("DATA_DIR") or REPO / "data")
    output_json = output_json or outputs / "notebook" / "notebook_check.json"
    if not reference.exists():
        raise click.ClickException(f"no {reference}; run stage 08 first")
    nb = json.loads(executed.read_text())
    candidate_md = work / "outputs" / "report" / "RESULTS.md"
    run_json = work / "outputs" / "notebook" / "notebook_run.json"
    headline = (compare_results(parse_results(reference.read_text()), parse_results(candidate_md.read_text()))
                if candidate_md.exists() else {"failures": [f"the notebook wrote no {candidate_md}"]})
    stored = check_outputs(nb, data_dir)
    code = check_code(nb, work, REPO)
    run = json.loads(run_json.read_text()) if run_json.exists() else None
    failures = headline["failures"] + stored["failures"] + code["failures"]
    if run is None:
        failures.append(f"the notebook wrote no {run_json}")
    summary: dict[str, Any] = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "passed": not failures, "reference": str(reference), "z_noise": Z_NOISE,
        "headline": headline, "stored_outputs": stored, "inlined_code": code,
        "run": {"nbconvert_wall_seconds": wall_seconds, "job_peak_memory_mb": job_peak_mb,
                **({"notebook": run} if run else {})},
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=1) + "\n")

    print(f"headline: {headline.get('values_compared', 0)} values and {headline.get('interval_endpoints_compared', 0)} "
          f"interval endpoints compared; largest endpoint difference {headline.get('largest_endpoint_difference_over_tolerance')} "
          f"of the bootstrap-noise tolerance ({headline.get('largest_at')})")
    print(f"stored outputs: {stored['outputs_with_text']} text outputs, {stored['output_bytes']:,} bytes; identifiers "
          f"checked: {stored['identifiers_checked']}")
    print(f"inlined code: {code['files_inlined']} files equal the repository's; configs with resample counts set: "
          f"{len(code['configs_with_resample_counts_set'])}")
    if run:
        mem = run["peak_memory_mb"]
        print(f"run: {run['seconds'] / 60:.1f} min in the notebook (nbconvert {wall_seconds or float('nan'):.0f} s), "
              f"N_BOOT {run['n_boot']}, {run['cores']} cores; peak memory: kernel {mem['kernel']:,.0f} MB, largest "
              f"child process {mem['largest_child_process']:,.0f} MB, job {job_peak_mb if job_peak_mb else 'unknown'} MB")
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    print(f"notebook_check: {'passed' if not failures else f'{len(failures)} failure(s)'}; wrote {output_json}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
