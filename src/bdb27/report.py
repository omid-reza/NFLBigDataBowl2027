from __future__ import annotations

import json
import math
import os
import resource
import socket
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

QUANTILES: tuple[float, ...] = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def summary(values: pl.Series | np.ndarray | Sequence[float]) -> dict:
    arr = np.asarray(values.to_numpy() if isinstance(values, pl.Series) else values, dtype=float)
    arr = arr[np.isfinite(arr)]
    out: dict = {"n": int(arr.size)}
    if arr.size == 0:
        return {**out, "mean": None, "min": None, "max": None, **{f"q{100 * q:g}": None for q in QUANTILES}}
    out.update(mean=float(arr.mean()), min=float(arr.min()), max=float(arr.max()))
    out.update({f"q{100 * q:g}": float(np.quantile(arr, q)) for q in QUANTILES})
    return out


def reason_counts(table: pl.DataFrame, reasons: Sequence[str], column: str = "reason") -> dict:
    counts = {k: v for k, v in table.group_by(column).len().iter_rows()} if table.height else {}
    return {"total": table.height, "ok": int(counts.get(None, 0)), **{r: int(counts.get(r, 0)) for r in reasons}}


def exclusions(table: pl.DataFrame, column: str, reasons: Sequence[str],
               notes: Mapping[str, str] | None = None) -> dict:
    total = table.height
    counts = {k: int(v) for k, v in table.group_by(column).len().iter_rows()} if total else {}
    eligible = counts.pop(None, 0)
    ordered = [*reasons, *sorted(k for k in counts if k not in reasons)]

    def share(n: int) -> float | None:
        return n / total if total else None

    by_reason = {}
    for r in ordered:
        entry: dict[str, Any] = {"rows": counts.get(r, 0), "share": share(counts.get(r, 0))}
        if notes and r in notes:
            entry["note"] = notes[r]
        by_reason[r] = entry
    return {"rows": total, "eligible": eligible, "eligible_share": share(eligible), "by_reason": by_reason}


def schema_of(df: pl.DataFrame | pl.LazyFrame) -> dict[str, str]:
    schema = df.collect_schema() if isinstance(df, pl.LazyFrame) else df.schema
    return {name: str(dtype) for name, dtype in schema.items()}


def run_info() -> dict:
    threads = getattr(pl, "thread_pool_size", None)
    return {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "polars_version": pl.__version__,
        "polars_threads": threads() if callable(threads) else None,
    }


def peak_memory_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"not JSON serialisable: {type(obj).__name__}")


def write_json(path: Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_json_safe(obj), indent=1, allow_nan=False))
    os.replace(tmp, path)
    return path
