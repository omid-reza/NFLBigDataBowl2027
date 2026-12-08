from __future__ import annotations

import csv
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from bdb27.schema import FALSE_VALUES, NULL_TOKENS, TABLES, TRUE_VALUES, TableSpec

BUILD_VERSION = 1
BUILD_RECORD = "_build.json"
STAGING = ".staging"
TRACKING_DATASET = "game_tracking"
PARQUET_COMPRESSION = "zstd"
DEFAULT_BLOCK_SIZE = 64 << 20


class SchemaMismatch(ValueError):
    pass


class RowCountMismatch(RuntimeError):
    pass


def default_data_dir() -> Path:
    env = os.environ.get("DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "data"


def original_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or default_data_dir()) / "original"


def parquet_dir(data_dir: Path | None = None) -> Path:
    return (data_dir or default_data_dir()) / "processed" / "parquet"


def output_path(spec: TableSpec, out_dir: Path) -> Path:
    if spec.season is not None:
        return out_dir / TRACKING_DATASET / f"season={spec.season}"
    return out_dir / f"{spec.name}.parquet"


def read_header(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return next(csv.reader(f))


def count_csv_lines(path: Path) -> int:
    lines = 0
    last = b"\n"
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            lines += chunk.count(b"\n")
            last = chunk[-1:]
    if last != b"\n":
        lines += 1
    return max(lines - 1, 0)


def count_csv_records(path: Path) -> int:
    csv.field_size_limit(1 << 30)
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return max(sum(1 for row in csv.reader(f) if row) - 1, 0)


def count_csv_rows(path: Path, quoted_newlines: bool) -> int:
    return count_csv_records(path) if quoted_newlines else count_csv_lines(path)


def check_header(spec: TableSpec, header: list[str]) -> None:
    declared = [c.name for c in spec.columns]
    if header == declared:
        return
    missing = [c for c in declared if c not in header]
    extra = [c for c in header if c not in declared]
    dupes = sorted({c for c in header if header.count(c) > 1})
    if missing or extra or dupes:
        raise SchemaMismatch(
            f"{spec.csv}: header does not match bdb27.schema.{spec.name}: "
            f"missing {missing}, unexpected {extra}, duplicated {dupes}"
        )


def _null_tokens(arr: pa.Array, tokens: tuple[str, ...]) -> pa.Array:
    mask = pc.is_in(arr, value_set=pa.array(tokens, pa.string()))
    return pc.if_else(mask, pa.scalar(None, arr.type), arr)


def _parse_text(arr: pa.Array, col) -> pa.Array:
    if pa.types.is_timestamp(col.type):
        if col.parse is None:
            return pc.cast(arr, col.type)
        return pc.strptime(arr, format=col.parse, unit=col.type.unit, error_is_null=False)
    if pa.types.is_date32(col.type):
        fmt = col.parse or "%Y-%m-%d"
        return pc.cast(pc.strptime(arr, format=fmt, unit="s", error_is_null=False), pa.date32())
    raise TypeError(f"{col.name}: only timestamp and date columns are parsed from text")


def iter_batches(path: Path, spec: TableSpec, block_size: int = DEFAULT_BLOCK_SIZE) -> Iterator[pa.RecordBatch]:
    header = read_header(path)
    check_header(spec, header)
    convert = pacsv.ConvertOptions(
        column_types={c.name: c.read_type for c in spec.columns},
        include_columns=[c.name for c in spec.columns],
        null_values=list(NULL_TOKENS),
        strings_can_be_null=False,
        quoted_strings_can_be_null=False,
        true_values=list(TRUE_VALUES),
        false_values=list(FALSE_VALUES),
    )
    reader = pacsv.open_csv(
        path,
        read_options=pacsv.ReadOptions(block_size=block_size, use_threads=True),
        parse_options=pacsv.ParseOptions(newlines_in_values=spec.quoted_newlines),
        convert_options=convert,
    )
    schema = spec.arrow_schema()
    for batch in reader:
        arrays = []
        for col in spec.columns:
            arr = batch.column(col.name)
            if col.read_type == pa.string():
                arr = _null_tokens(arr, ("",) if col.keep_literal_na else NULL_TOKENS)
                if col.type != pa.string():
                    arr = _parse_text(arr, col)
            arrays.append(arr)
        yield pa.RecordBatch.from_arrays(arrays, schema=schema)


def _write_single(spec: TableSpec, src: Path, dst: Path, stage: Path, block_size: int, workers: int,
                  scratch: Path | None) -> dict:
    tmp = stage / dst.name
    streamed = 0
    with pq.ParquetWriter(tmp, spec.arrow_schema(), compression=PARQUET_COMPRESSION) as writer:
        for batch in iter_batches(src, spec, block_size):
            writer.write_batch(batch)
            streamed += batch.num_rows
    written = pq.ParquetFile(tmp).metadata.num_rows
    return {"tmp": tmp, "streamed_rows": streamed, "parquet_rows": written, "files": 1}


def _write_tracking(spec: TableSpec, src: Path, dst: Path, stage: Path, block_size: int, workers: int,
                    scratch: Path | None) -> dict:
    pass1 = (scratch or stage) / f"{spec.name}-pass1"
    shutil.rmtree(pass1, ignore_errors=True)
    try:
        return _write_tracking_passes(spec, src, dst, stage, block_size, workers, pass1)
    finally:
        shutil.rmtree(pass1, ignore_errors=True)


def _write_tracking_passes(spec: TableSpec, src: Path, dst: Path, stage: Path, block_size: int, workers: int,
                           pass1: Path) -> dict:
    final = stage / dst.name
    partition_cols = [c for c in spec.columns if c.name in spec.partition]
    streamed = 0

    def batches() -> Iterator[pa.RecordBatch]:
        nonlocal streamed
        for batch in iter_batches(src, spec, block_size):
            streamed += batch.num_rows
            yield batch

    ds.write_dataset(
        pa.RecordBatchReader.from_batches(spec.arrow_schema(), batches()),
        pass1,
        format="parquet",
        partitioning=ds.partitioning(pa.schema([(c.name, c.type) for c in partition_cols]), flavor="hive"),
        basename_template="part-{i}.parquet",
        file_options=ds.ParquetFileFormat().make_write_options(compression="snappy"),
        use_threads=False,
        existing_data_behavior="error",
    )

    sort_keys = [(k, "ascending") for k in spec.sort_by]

    def consolidate(part_dir: Path) -> int:
        table = pa.concat_tables([pq.ParquetFile(f).read() for f in sorted(part_dir.glob("*.parquet"))])
        if sort_keys:
            table = table.take(pc.sort_indices(table, sort_keys=sort_keys))
        out = final / part_dir.name / "part-0.parquet"
        out.parent.mkdir(parents=True)
        pq.write_table(table, out, compression=PARQUET_COMPRESSION)
        return table.num_rows

    part_dirs = sorted(p for p in pass1.iterdir() if p.is_dir())
    final.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as pool:
        written = sum(pool.map(consolidate, part_dirs))
    counted = ds.dataset(final, format="parquet", partitioning="hive").count_rows()
    if counted != written:
        raise RowCountMismatch(f"{spec.name}: wrote {written} rows, the dataset scan finds {counted}")
    return {"tmp": final, "streamed_rows": streamed, "parquet_rows": written, "files": len(part_dirs)}


def _replace(tmp: Path, dst: Path, stage: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    old = None
    if dst.exists():
        old = stage / f"old-{dst.name}"
        os.replace(dst, old)
    os.replace(tmp, dst)
    if old is not None:
        shutil.rmtree(old) if old.is_dir() else old.unlink()


def manifest_sha256(src_dir: Path) -> dict[str, str]:
    path = src_dir / "MANIFEST.sha256"
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                out[parts[1].lstrip("*")] = parts[0]
    return out


def _source_id(path: Path, sha: str | None) -> dict:
    st = path.stat()
    return {"source_bytes": st.st_size, "source_mtime_ns": st.st_mtime_ns, "source_sha256": sha}


def build_table(spec: TableSpec, src_dir: Path, out_dir: Path, *, record: dict, force: bool,
                block_size: int = DEFAULT_BLOCK_SIZE, workers: int = 1, sha: str | None = None,
                scratch: Path | None = None) -> dict:
    src = src_dir / spec.csv
    dst = output_path(spec, out_dir)
    ident = {**_source_id(src, sha), "spec": spec.fingerprint(), "build_version": BUILD_VERSION}
    prev = record.get(spec.name)
    if not force and prev and dst.exists() and all(prev.get(k) == v for k, v in ident.items()):
        return {**prev, "skipped": True}

    t0 = time.time()
    stage = out_dir / STAGING / spec.name
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    try:
        writer = _write_tracking if spec.season is not None else _write_single
        res = writer(spec, src, dst, stage, block_size, workers, scratch)
        csv_rows = count_csv_rows(src, spec.quoted_newlines)
        if not (csv_rows == res["streamed_rows"] == res["parquet_rows"]):
            raise RowCountMismatch(
                f"{spec.csv}: {csv_rows} CSV rows, {res['streamed_rows']} records parsed, "
                f"{res['parquet_rows']} Parquet rows"
            )
        _replace(res["tmp"], dst, stage)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {
        **ident,
        "source": spec.csv,
        "output": str(dst.relative_to(out_dir)),
        "csv_rows": csv_rows,
        "csv_rows_counted_as": "csv records" if spec.quoted_newlines else "lines",
        "csv_physical_lines": count_csv_lines(src) if spec.quoted_newlines else csv_rows,
        "parquet_rows": res["parquet_rows"],
        "parquet_files": res["files"],
        "columns": {c.name: str(c.type) for c in spec.columns},
        "seconds": round(time.time() - t0, 1),
        "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "skipped": False,
    }


def build(names: Iterable[str] | None = None, data_dir: Path | None = None, *, force: bool = False,
          block_size: int = DEFAULT_BLOCK_SIZE, workers: int = 1, scratch: Path | None = None,
          log=print) -> dict:
    data_dir = data_dir or default_data_dir()
    src_dir, out_dir = original_dir(data_dir), parquet_dir(data_dir)
    names = list(names) if names else list(TABLES)
    unknown = [n for n in names if n not in TABLES]
    if unknown:
        raise KeyError(f"unknown tables {unknown}; known: {list(TABLES)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out_dir / STAGING, ignore_errors=True)
    record_path = out_dir / BUILD_RECORD
    record = json.loads(record_path.read_text()).get("tables", {}) if record_path.exists() else {}
    shas = manifest_sha256(src_dir)
    for name in names:
        spec = TABLES[name]
        entry = build_table(spec, src_dir, out_dir, record=record, force=force,
                            block_size=block_size, workers=workers, sha=shas.get(spec.csv),
                            scratch=scratch)
        record[name] = {k: v for k, v in entry.items() if k != "skipped"}
        state = "unchanged, skipped" if entry["skipped"] else f"{entry['seconds']} s"
        log(f"{name:<26} {entry['csv_rows']:>12,} CSV rows  {entry['parquet_rows']:>12,} Parquet rows  "
            f"{entry['parquet_files']:>5} file(s)  ({state})")
        tmp = record_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"build_version": BUILD_VERSION, "tables": record}, indent=1))
        os.replace(tmp, record_path)
    shutil.rmtree(out_dir / STAGING, ignore_errors=True)
    return record


def tracking_partitioning() -> ds.Partitioning:
    spec = next(s for s in TABLES.values() if s.season is not None)
    types = {c.name: c.type for c in spec.columns}
    fields = [("season", pa.int16())] + [(k, types[k]) for k in spec.partition]
    return ds.partitioning(pa.schema(fields), flavor="hive")


def tracking_dataset(data_dir: Path | None = None) -> ds.Dataset:
    return ds.dataset(parquet_dir(data_dir) / TRACKING_DATASET, format="parquet",
                      partitioning=tracking_partitioning())


def scan(name: str, data_dir: Path | None = None):
    import polars as pl

    root = parquet_dir(data_dir)
    if name == TRACKING_DATASET:
        hive = {f.name: pl.from_arrow(pa.array([], f.type)).dtype for f in tracking_partitioning().schema}
        return pl.scan_parquet(root / TRACKING_DATASET / "**" / "*.parquet",
                               hive_partitioning=True, hive_schema=hive)
    return pl.scan_parquet(root / f"{TABLES[name].name}.parquet")


def load_build_record(data_dir: Path | None = None) -> dict:
    return json.loads((parquet_dir(data_dir) / BUILD_RECORD).read_text())["tables"]
