from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from bdb27 import cache, schema

T0 = dt.datetime(2024, 9, 8, 18, 0, 0)
STEP_S = 0.1
GAME_KEY = {"game_id": 2024090801, "play_id": 55, "nfl_id": 101}


def frame_times(n: int, *, start: dt.datetime = T0, step_ms: int = 100) -> list[dt.datetime]:
    return [start + dt.timedelta(milliseconds=step_ms * i) for i in range(n)]


def track(
    x: Sequence[float],
    y: Sequence[float],
    *,
    keys: Mapping[str, object] | None = None,
    times: Sequence[dt.datetime] | None = None,
    events: Mapping[int, str] | None = None,
    **columns: Sequence,
) -> pl.DataFrame:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = x.size
    times = list(times) if times is not None else frame_times(n)
    if len(times) != n or y.size != n:
        raise ValueError("x, y and times must have the same length")
    keys = dict(GAME_KEY if keys is None else keys)
    data: dict[str, object] = {k: [v] * n for k, v in keys.items()}
    data["time"] = pl.Series("time", times, dtype=pl.Datetime("ms"))
    data["x"], data["y"] = x, y
    data["event"] = pl.Series("event", [(events or {}).get(i) for i in range(n)], dtype=pl.String)
    data.update(columns)
    return pl.DataFrame(data)


def straight(n: int, speed: float, *, heading: float = 90.0, x0: float = 10.0, y0: float = 20.0
             ) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) * STEP_S
    h = np.radians(heading)
    return x0 + speed * t * np.sin(h), y0 + speed * t * np.cos(h)


def standing_start(n: int, move_frame: int, speed: float, *, x0: float = 10.0, y0: float = 20.0
                   ) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) * STEP_S
    return x0 + speed * np.clip(t - move_frame * STEP_S, 0.0, None), np.full(n, y0)


def constant_acceleration(n: int, accel: float, *, v0: float = 0.0, x0: float = 10.0, y0: float = 20.0
                          ) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n) * STEP_S
    return x0 + v0 * t + 0.5 * accel * t ** 2, np.full(n, y0)


def _table(columns: Sequence[schema.Column], values: Mapping[str, Sequence]) -> pa.Table:
    lengths = {len(v) for v in values.values()}
    if len(lengths) != 1:
        raise ValueError(f"columns differ in length: {lengths}")
    n = lengths.pop()
    unknown = set(values) - {c.name for c in columns}
    if unknown:
        raise KeyError(f"not in the schema: {sorted(unknown)}")
    def as_list(v: Sequence) -> list:
        return v.tolist() if isinstance(v, np.ndarray) else list(v)

    data = {c.name: as_list(values[c.name]) if c.name in values else [None] * n for c in columns}
    return pa.Table.from_pydict(data, schema=pa.schema([(c.name, c.type) for c in columns]))


def write_cache(
    data_dir: Path,
    tables: Mapping[str, Mapping[str, Sequence]],
    tracking: Mapping[tuple[int, int], Mapping[str, Sequence]] | None = None,
) -> Path:
    root = cache.parquet_dir(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    for name, values in tables.items():
        pq.write_table(_table(schema.TABLES[name].columns, values), root / f"{name}.parquet")
    for (season, game_id), values in (tracking or {}).items():
        columns = [c for c in schema.TABLES[f"game_tracking_{season}"].columns if c.name != "game_id"]
        out = root / cache.TRACKING_DATASET / f"season={season}" / f"game_id={game_id}" / "part-0.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_table(columns, values), out)
    return root
