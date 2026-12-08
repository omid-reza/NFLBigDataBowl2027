from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Sequence

import numpy as np
import polars as pl

from bdb27._frames import Frame, as_frame, require

DEFAULT_PLAYS: int = 100
DEFAULT_DRAWS: int = 200
NAMED_STATISTICS: tuple[str, ...] = ("mean", "median", "max", "min", "sd")

Statistic = str | Callable[[np.ndarray], float]


def statistic_function(statistic: Statistic) -> Callable[[np.ndarray], np.ndarray]:
    if callable(statistic):
        return lambda a: np.array([float(statistic(row)) for row in a])
    named: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "mean": lambda a: a.mean(axis=1),
        "median": lambda a: np.median(a, axis=1),
        "max": lambda a: a.max(axis=1),
        "min": lambda a: a.min(axis=1),
        "sd": lambda a: a.std(axis=1, ddof=1),
    }
    if statistic in named:
        return named[statistic]
    m = re.fullmatch(r"p(\d+(?:\.\d+)?)", statistic)
    if m and 0 < float(m.group(1)) <= 100:
        q = float(m.group(1))
        return lambda a: np.percentile(a, q, axis=1)
    raise ValueError(f"unknown statistic {statistic!r}: use {NAMED_STATISTICS}, 'pQ' (e.g. 'p90') or a callable")


def _key_entropy(value: object) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) >= 0:
        return int(value)
    return zlib.crc32(repr(value).encode())


def group_generator(seed: int, key: Sequence[object]) -> np.random.Generator:
    if int(seed) < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=tuple(_key_entropy(v) for v in key)))


def draw_statistic(
    values: np.ndarray,
    rng: np.random.Generator,
    *,
    n_plays: int,
    n_draws: int,
    statistic: Statistic,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size < n_plays:
        raise ValueError(f"need at least {n_plays} values, got {values.size}")
    order = rng.permuted(np.tile(np.arange(values.size), (n_draws, 1)), axis=1)[:, :n_plays]
    return statistic_function(statistic)(values[order])


def equal_exposure(
    plays: Frame,
    value: str,
    *,
    seed: int,
    by: Sequence[str] = ("nfl_id", "season"),
    n_plays: int = DEFAULT_PLAYS,
    n_draws: int = DEFAULT_DRAWS,
    statistic: Statistic = "max",
    order_by: Sequence[str] = (),
) -> pl.DataFrame:
    if n_plays < 1 or n_draws < 1:
        raise ValueError("n_plays and n_draws must be positive")
    statistic_function(statistic)
    by, order_by = list(by), list(order_by)
    df = as_frame(plays)
    require(df, [*by, value, *order_by], "equal_exposure")
    v = pl.col(value).cast(pl.Float64)
    df = df.filter(v.is_not_null() & v.is_finite())
    if order_by:
        df = df.sort([*by, *order_by], maintain_order=True)
    groups = df.group_by(by, maintain_order=True).agg(v.alias("_values")).sort(by)

    rows = []
    for record in groups.iter_rows(named=True):
        key = [record[c] for c in by]
        values = np.asarray(record["_values"], dtype=float)
        row = {**dict(zip(by, key)), "n_available": values.size, "qualified": values.size >= n_plays,
               "stat_mean": None, "stat_sd": None}
        if row["qualified"]:
            stats = draw_statistic(values, group_generator(seed, key), n_plays=n_plays, n_draws=n_draws,
                                   statistic=statistic)
            row["stat_mean"] = float(stats.mean())
            row["stat_sd"] = float(stats.std(ddof=1)) if n_draws > 1 else None
        rows.append(row)

    schema = {**{c: df.schema[c] for c in by}, "n_available": pl.Int64, "qualified": pl.Boolean,
              "stat_mean": pl.Float64, "stat_sd": pl.Float64}
    return pl.DataFrame(rows, schema=schema).with_columns(
        n_plays=pl.lit(n_plays, dtype=pl.Int64), n_draws=pl.lit(n_draws, dtype=pl.Int64))
