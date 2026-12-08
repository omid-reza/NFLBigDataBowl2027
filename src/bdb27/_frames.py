from __future__ import annotations

from collections.abc import Iterable

import polars as pl

Frame = pl.DataFrame | pl.LazyFrame


def as_frame(frames: Frame) -> pl.DataFrame:
    return frames.collect() if isinstance(frames, pl.LazyFrame) else frames


def as_lazy(frames: Frame) -> pl.LazyFrame:
    return frames.lazy() if isinstance(frames, pl.DataFrame) else frames


def require(df: pl.DataFrame, columns: Iterable[str], where: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{where}: missing columns {missing}; the frame has {df.columns}")


def null_string() -> pl.Expr:
    return pl.lit(None, dtype=pl.String)
