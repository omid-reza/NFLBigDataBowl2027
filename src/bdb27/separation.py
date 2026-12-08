from __future__ import annotations

from collections.abc import Iterable, Sequence

import polars as pl

from bdb27._frames import Frame, as_frame, as_lazy, require

ROUTE = "route_ran"
SEPARATION = "separation_at_pass_forward"
ADJUSTED = "route_adjusted_separation"
MIN_ROUTES: int = 30


def route_rows(plays: Frame, *, route: str = ROUTE, value: str = SEPARATION) -> pl.LazyFrame:
    return as_lazy(plays).filter(pl.col(route).is_not_null() & pl.col(value).is_not_null())


def route_adjusted_separation(
    routes: Frame,
    reference_players: Iterable[int],
    *,
    player: str = "nfl_id",
    route: str = ROUTE,
    value: str = SEPARATION,
    by: Sequence[str] = (),
) -> pl.DataFrame:
    df = as_frame(routes)
    require(df, [player, route, value, *by], "route_adjusted_separation")
    reference_ids = sorted({int(p) for p in reference_players})
    if not reference_ids:
        raise ValueError("route_adjusted_separation: the reference group is empty")
    keys = [*by, route]
    ref = df.filter(pl.col(player).is_in(reference_ids) & pl.col(value).is_not_null() & pl.col(route).is_not_null())
    totals = ref.group_by(keys).agg(_sum=pl.col(value).sum(), _n=pl.len().cast(pl.Int64))
    own = ref.group_by([*keys, player]).agg(_own_sum=pl.col(value).sum(), _own_n=pl.len().cast(pl.Int64))
    out = (df.join(totals, on=keys, how="left", maintain_order="left")
           .join(own, on=[*keys, player], how="left", maintain_order="left")
           .with_columns(pl.col("_sum", "_own_sum").fill_null(0.0), pl.col("_n", "_own_n").fill_null(0)))
    n_ref = pl.col("_n") - pl.col("_own_n")
    out = out.with_columns(
        reference_n=n_ref,
        reference_mean=pl.when(n_ref > 0).then((pl.col("_sum") - pl.col("_own_sum")) / n_ref),
    )
    return (out.with_columns(**{ADJUSTED: pl.col(value) - pl.col("reference_mean")})
            .drop("_sum", "_n", "_own_sum", "_own_n"))


def receiver_season_separation(
    adjusted: Frame,
    *,
    by: Sequence[str] = ("nfl_id", "season"),
    value: str = ADJUSTED,
    min_routes: int = MIN_ROUTES,
) -> pl.DataFrame:
    df = as_frame(adjusted)
    require(df, [*by, value], "receiver_season_separation")
    return (df.filter(pl.col(value).is_not_null())
            .group_by(list(by))
            .agg(pl.col(value).mean().alias(value), n_routes=pl.len())
            .with_columns(qualified=pl.col("n_routes") >= min_routes)
            .sort(list(by)))
