from __future__ import annotations

import os
import sys
from pathlib import Path

import click

from bdb27 import cache


@click.command()
@click.option("--data_dir", type=click.Path(path_type=Path, file_okay=False), default=None,
              help="data root holding original/ and processed/ (default: $DATA_DIR)")
@click.option("--tables", type=str, default="",
              help="comma-separated subset of tables to build (default: all)")
@click.option("--force", is_flag=True, default=False, help="rebuild tables even when unchanged")
@click.option("--block_size_kb", type=int, default=65536,
              help="CSV kilobytes per streamed batch; memory per batch scales with it")
@click.option("--workers", type=int, default=0,
              help="threads for the per-game pass (default: $SLURM_CPUS_PER_TASK, else 1)")
def main(data_dir: Path | None, tables: str, force: bool, block_size_kb: int, workers: int) -> None:
    names = [t.strip() for t in tables.split(",") if t.strip()] or None
    workers = workers or int(os.environ.get("SLURM_CPUS_PER_TASK") or 1)
    scratch = Path(os.environ["SLURM_TMPDIR"]) if os.environ.get("SLURM_TMPDIR") else None
    data_dir = data_dir or cache.default_data_dir()
    print(f"build_cache: {cache.original_dir(data_dir)} -> {cache.parquet_dir(data_dir)} "
          f"(workers={workers}, block={block_size_kb} KB, scratch={scratch or 'none'}, force={force})")
    record = cache.build(names, data_dir, force=force, block_size=block_size_kb << 10,
                         workers=workers, scratch=scratch)
    built = {n: e for n, e in record.items() if names is None or n in names}
    mismatched = [n for n, e in built.items() if e["csv_rows"] != e["parquet_rows"]]
    csv_total = sum(e["csv_rows"] for e in built.values())
    pq_total = sum(e["parquet_rows"] for e in built.values())
    print(f"build_cache: {len(built)} tables, {csv_total:,} CSV rows, {pq_total:,} Parquet rows; "
          f"row counts {'DIFFER for ' + ', '.join(mismatched) if mismatched else 'match for every table'}")
    if mismatched:
        sys.exit(1)


if __name__ == "__main__":
    main()
