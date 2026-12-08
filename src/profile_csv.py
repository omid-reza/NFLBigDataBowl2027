from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

import click
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

PATTERNS = {
    "int": r"^[+-]?\d+$",
    "decimal": r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$",
    "bool_word": r"^(TRUE|FALSE|True|False|true|false)$",
    "date_iso": r"^\d{4}-\d{2}-\d{2}$",
    "date_us": r"^\d{1,2}/\d{1,2}/\d{4}$",
    "datetime_T": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$",
    "datetime_space": r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$",
    "datetime_us": r"^\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2}(:\d{2})?( ?[AaPp][Mm])?$",
    "has_fraction_seconds": r"\d{2}:\d{2}:\d{2}\.\d+",
    "has_tz_suffix": r"\d{2}(Z|[+-]\d{2}:?\d{2})$",
    "time_only": r"^\d{1,2}:\d{2}(:\d{2})?$",
    "leading_or_trailing_space": r"^\s|\s$",
}
OTHER_NULL_TOKENS = ["nan", "NaN", "NAN", "None", "none", "null", "NULL", "N/A", "n/a", "#N/A", "-", "."]
RUN_KEYS = [("game_id",), ("game_id", "play_id"), ("nfl_id",)]


def count_lines(path: Path) -> tuple[int, bool, bool]:
    n = 0
    last = b""
    with open(path, "rb") as f:
        head = f.read(3)
        bom = head == b"\xef\xbb\xbf"
        f.seek(0)
        while True:
            chunk = f.read(1 << 24)
            if not chunk:
                break
            n += chunk.count(b"\n")
            last = chunk[-1:]
    return n, last == b"\n", bom


def read_header(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def count_runs(table: pa.Table, keys: tuple[str, ...]) -> int | None:
    if table.num_rows == 0 or any(k not in table.column_names for k in keys):
        return None
    changed = None
    for k in keys:
        col = table.column(k).combine_chunks()
        diff = pc.fill_null(pc.not_equal(col.slice(1), col.slice(0, len(col) - 1)), True)
        changed = diff if changed is None else pc.or_(changed, diff)
    return 1 + int(pc.sum(changed).as_py() or 0)


def profile_column(col: pa.ChunkedArray, max_levels: int) -> dict:
    col = col.combine_chunks()
    n = len(col)
    empty = pc.equal(col, "")
    n_empty = int(pc.sum(empty).as_py() or 0) + col.null_count
    n_na = int(pc.sum(pc.equal(col, "NA")).as_py() or 0)
    other = {}
    for tok in OTHER_NULL_TOKENS:
        k = int(pc.sum(pc.equal(col, tok)).as_py() or 0)
        if k:
            other[tok] = k
    keep = pc.and_(pc.invert(empty), pc.not_equal(col, "NA"))
    values = pc.filter(col, keep)
    n_values = len(values)
    out = {
        "n_rows": n,
        "n_empty": n_empty,
        "n_literal_NA": n_na,
        "other_null_tokens": other,
        "n_values": n_values,
        "n_distinct_values": int(pc.count_distinct(values).as_py()) if n_values else 0,
        "match": {},
    }
    if n_values == 0:
        return out

    def n_match(rx: str) -> int:
        return int(pc.sum(pc.match_substring_regex(values, rx)).as_py() or 0)

    n_decimal = n_match(PATTERNS["decimal"])
    names = ["int"] if n_decimal == n_values else [k for k in PATTERNS if k != "decimal"]
    if n_decimal:
        out["match"]["decimal"] = n_decimal
    for name in names:
        k = n_match(PATTERNS[name])
        if k:
            out["match"][name] = k
    lengths = pc.utf8_length(values)
    out["str_len"] = {"min": int(pc.min(lengths).as_py()), "max": int(pc.max(lengths).as_py())}
    try:
        if n_decimal == n_values:
            nums = pc.cast(values, pa.float64())
            frac = pc.extract_regex(values, r"\.(?P<f>\d+)")
            frac_len = pc.utf8_length(pc.struct_field(frac, [0]))
            out["numeric"] = {
                "min": pc.min(nums).as_py(),
                "max": pc.max(nums).as_py(),
                "all_integral": bool(pc.all(pc.equal(pc.floor(nums), nums)).as_py()),
                "max_decimals": int(pc.max(frac_len).as_py() or 0),
            }
        if out["match"].get("has_fraction_seconds"):
            frac = pc.extract_regex(values, r":\d{2}\.(?P<f>\d+)")
            frac_len = pc.utf8_length(pc.struct_field(frac, [0]))
            out["fraction_second_digits"] = {
                "min": int(pc.min(frac_len).as_py() or 0),
                "max": int(pc.max(frac_len).as_py() or 0),
            }
        if any(out["match"].get(k) for k in ("date_iso", "date_us", "datetime_T", "datetime_space", "datetime_us")):
            out["text_range"] = {"min": pc.min(values).as_py(), "max": pc.max(values).as_py()}
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as exc:
        out["stats_error"] = f"{type(exc).__name__}: {exc}"
    if out["n_distinct_values"] <= max_levels:
        vc = pc.value_counts(values)
        levels = {str(v["values"]): int(v["counts"]) for v in vc.to_pylist()}
        out["levels"] = dict(sorted(levels.items(), key=lambda kv: (-kv[1], kv[0])))
    return out


def profile_file(path: Path, max_levels: int) -> dict:
    t0 = time.time()
    header = read_header(path)
    lines, ends_nl, bom = count_lines(path)
    data_lines = lines - 1 + (0 if ends_nl else 1)
    table = pacsv.read_csv(
        path,
        read_options=pacsv.ReadOptions(use_threads=True, block_size=1 << 26),
        convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in header},
            strings_can_be_null=False,
            quoted_strings_can_be_null=False,
        ),
    )
    out = {
        "file": path.name,
        "bytes": path.stat().st_size,
        "bom": bom,
        "ends_with_newline": ends_nl,
        "physical_data_lines": data_lines,
        "records": table.num_rows,
        "n_columns": len(header),
        "columns": header,
        "duplicate_columns": sorted({c for c in header if header.count(c) > 1}),
        "runs": {},
        "column_profiles": {},
    }
    for keys in RUN_KEYS:
        r = count_runs(table, keys)
        if r is not None:
            out["runs"]["+".join(keys)] = r
    for name in table.column_names:
        out["column_profiles"][name] = profile_column(table.column(name), max_levels)
    out["seconds"] = round(time.time() - t0, 1)
    del table
    return out


def summarize(p: dict) -> str:
    lines = [
        f"== {p['file']}: {p['records']:,} records, {p['physical_data_lines']:,} data lines, "
        f"{p['n_columns']} columns, {p['bytes']:,} bytes, bom={p['bom']}, runs={p['runs']}, {p['seconds']} s"
    ]
    for name, c in p["column_profiles"].items():
        kinds = ",".join(f"{k}={v}" for k, v in c["match"].items())
        extra = ""
        if "numeric" in c:
            extra = f" range=[{c['numeric']['min']}, {c['numeric']['max']}] integral={c['numeric']['all_integral']} dec<={c['numeric']['max_decimals']}"
        if "fraction_second_digits" in c:
            extra += f" frac_digits={c['fraction_second_digits']}"
        if "text_range" in c:
            extra += f" text_range=[{c['text_range']['min']} .. {c['text_range']['max']}]"
        lines.append(
            f"  {name:<34} values={c['n_values']:,} empty={c['n_empty']:,} NA={c['n_literal_NA']:,} "
            f"other_null={c['other_null_tokens'] or '-'} distinct={c['n_distinct_values']:,} [{kinds}]{extra}"
        )
        if "levels" in c:
            lines.append(f"      levels: {c['levels']}")
    return "\n".join(lines)


@click.command()
@click.option("--data_dir", type=click.Path(path_type=Path), default=None,
              help="directory with the CSV files (default: $DATA_DIR/original)")
@click.option("--output", type=click.Path(path_type=Path), default=None,
              help="JSON output (default: $OUTPUT_DIR/profile_csv/profile.json)")
@click.option("--max_levels", type=int, default=40, help="list levels for columns with at most this many distinct values")
def main(data_dir: Path | None, output: Path | None, max_levels: int) -> None:
    data_dir = data_dir or Path(os.environ.get("DATA_DIR", "data")) / "original"
    output = output or Path(os.environ.get("OUTPUT_DIR", "outputs")) / "profile_csv" / "profile.json"
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        sys.exit(f"no CSV files in {data_dir}")
    profiles = []
    for path in files:
        p = profile_file(path, max_levels)
        print(summarize(p), flush=True)
        profiles.append(p)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump({"data_dir": str(data_dir), "max_levels": max_levels, "files": profiles}, f, indent=1)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
