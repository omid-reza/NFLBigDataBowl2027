from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple, TypeVar

import numpy as np
import numpy.typing as npt
import polars as pl

from bdb27._frames import Frame, as_frame, require

T = TypeVar("T")
Predictor = Callable[[np.ndarray], np.ndarray]
Fitter = Callable[[np.ndarray, np.ndarray], Predictor]

RELIABILITY_THRESHOLD: float = 0.7
DEFAULT_BOOTSTRAPS: int = 2000
DEFAULT_PERMUTATIONS: int = 9999


class SplitHalf(NamedTuple):
    r: float
    r_sb: float
    n: int


def spearman_brown(r: float, factor: float = 2.0) -> float:
    r = float(r)
    denominator = 1.0 + (factor - 1.0) * r
    if not math.isfinite(r) or denominator == 0:
        return math.nan
    return factor * r / denominator


def odd_even_halves(plays: Frame, *, unit: Sequence[str] = ("nfl_id", "season"), game: str = "game_id") -> pl.DataFrame:
    df = as_frame(plays)
    require(df, [*unit, game], "odd_even_halves")
    rank = pl.col(game).rank("dense").over(list(unit))
    return df.with_columns(half=((rank - 1) % 2).cast(pl.Int8))


def split_half_reliability(first: npt.ArrayLike, second: npt.ArrayLike) -> SplitHalf:
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"the halves differ in shape: {a.shape} and {b.shape}")
    ok = np.isfinite(a) & np.isfinite(b)
    n = int(ok.sum())
    if n < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        r = math.nan
    else:
        r = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return SplitHalf(r=r, r_sb=spearman_brown(r), n=n)


class Bootstrap(NamedTuple):
    estimate: float
    se: float
    ci_low: float
    ci_high: float
    samples: np.ndarray


def bootstrap_draws(n_players: int, *, seed: int, n_boot: int = DEFAULT_BOOTSTRAPS) -> np.ndarray:
    if n_players < 0 or n_boot < 1:
        raise ValueError("need n_players >= 0 and n_boot >= 1")
    if n_players == 0:
        return np.empty((n_boot, 0), dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, n_players, size=n_players) for _ in range(n_boot)])


def bootstrap_counts(n_players: int, *, seed: int, n_boot: int = DEFAULT_BOOTSTRAPS) -> np.ndarray:
    draws = bootstrap_draws(n_players, seed=seed, n_boot=n_boot)
    offsets = draws + n_players * np.arange(n_boot)[:, None]
    return np.bincount(offsets.ravel(), minlength=n_boot * n_players).reshape(n_boot, n_players)


def percentile_interval(samples: npt.ArrayLike, ci: float = 0.95) -> tuple[float, float]:
    if not 0 < ci < 1:
        raise ValueError(f"ci must be in (0, 1), got {ci}")
    arr = np.asarray(samples, dtype=float)
    finite = arr[np.isfinite(arr)]
    if not finite.size:
        return math.nan, math.nan
    alpha = 1.0 - ci
    low, high = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return float(low), float(high)


def bootstrap_summary(estimate: float, samples: npt.ArrayLike, ci: float = 0.95) -> Bootstrap:
    arr = np.asarray(samples, dtype=float)
    finite = arr[np.isfinite(arr)]
    low, high = percentile_interval(arr, ci)
    se = float(np.std(finite, ddof=1)) if finite.size > 1 else math.nan
    return Bootstrap(estimate=float(estimate), se=se, ci_low=low, ci_high=high, samples=arr)


def weighted_pearson(x: npt.ArrayLike, y: npt.ArrayLike, weights: npt.ArrayLike) -> np.ndarray:
    w = np.atleast_2d(np.asarray(weights, dtype=float))
    xs = np.broadcast_to(np.asarray(x, dtype=float), w.shape)
    ys = np.broadcast_to(np.asarray(y, dtype=float), w.shape)
    total = w.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = (w * xs).sum(axis=1) / total
        my = (w * ys).sum(axis=1) / total
        dx, dy = xs - mx[:, None], ys - my[:, None]
        vx, vy = (w * dx * dx).sum(axis=1) / total, (w * dy * dy).sum(axis=1) / total
        r = (w * dx * dy).sum(axis=1) / total / np.sqrt(vx * vy)
    flat_x = ~(vx > np.maximum(1e-12 * mx * mx, 1e-30))
    flat_y = ~(vy > np.maximum(1e-12 * my * my, 1e-30))
    r[(total < 3) | flat_x | flat_y] = np.nan
    return np.clip(r, -1.0, 1.0)


def player_bootstrap(
    data: Frame,
    statistic: Callable[[pl.DataFrame], float],
    *,
    seed: int,
    player: str = "nfl_id",
    n_boot: int = DEFAULT_BOOTSTRAPS,
    ci: float = 0.95,
) -> Bootstrap:
    df = as_frame(data)
    original = f"{player}_original"
    require(df, [player], "player_bootstrap")
    if original in df.columns:
        raise ValueError(f"player_bootstrap: the data already has a column {original!r}")
    if n_boot < 2 or not 0 < ci < 1:
        raise ValueError("need n_boot >= 2 and 0 < ci < 1")
    base = df.with_columns(pl.col(player).alias(original),
                           (pl.col(player).rank("dense") - 1).cast(pl.Int64).alias(player))
    groups = base.with_row_index("_row").group_by(player).agg(pl.col("_row")).sort(player)
    rows = [np.asarray(r, dtype=np.int64) for r in groups.get_column("_row").to_list()]
    sizes = np.array([r.size for r in rows])
    n_players = len(rows)
    samples = np.empty(n_boot)
    for b, draw in enumerate(bootstrap_draws(n_players, seed=seed, n_boot=n_boot)):
        index = np.concatenate([rows[d] for d in draw])
        units = np.repeat(np.arange(n_players), sizes[draw])
        sample = base.select(pl.all().gather(index)).with_columns(pl.Series(player, units))
        samples[b] = float(statistic(sample))
    return bootstrap_summary(float(statistic(base)), samples, ci)


class PermutationTest(NamedTuple):
    observed: np.ndarray
    p_raw: np.ndarray
    p_adjusted: np.ndarray
    null: np.ndarray


def maxt_pvalues(
    observed: npt.ArrayLike,
    null: npt.ArrayLike,
    *,
    alternative: str = "two-sided",
    standardize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    obs = np.atleast_1d(np.asarray(observed, dtype=float))
    nul = np.asarray(null, dtype=float)
    if nul.ndim == 1:
        nul = nul[:, None]
    if nul.ndim != 2 or nul.shape[1] != obs.size:
        raise ValueError(f"null must have one column per statistic: {nul.shape} for {obs.size} statistics")
    if standardize:
        center = nul.mean(axis=0)
        scale = nul.std(axis=0, ddof=1) if nul.shape[0] > 1 else np.ones(obs.size)
        scale = np.where(scale > 0, scale, 1.0)
        obs, nul = (obs - center) / scale, (nul - center) / scale
    if alternative == "two-sided":
        obs, nul = np.abs(obs), np.abs(nul)
    elif alternative == "less":
        obs, nul = -obs, -nul
    elif alternative != "greater":
        raise ValueError(f"alternative must be 'two-sided', 'greater' or 'less', got {alternative!r}")
    n_perm = nul.shape[0]
    p_raw = (1 + (nul >= obs).sum(axis=0)) / (n_perm + 1)
    p_adjusted = (1 + (nul.max(axis=1)[:, None] >= obs).sum(axis=0)) / (n_perm + 1)
    return p_raw, p_adjusted


def permutation_test(
    data: T,
    statistic: Callable[[T], npt.ArrayLike],
    permute: Callable[[T, np.random.Generator], T],
    *,
    seed: int,
    n_perm: int = DEFAULT_PERMUTATIONS,
    alternative: str = "two-sided",
    standardize: bool = True,
) -> PermutationTest:
    if n_perm < 1:
        raise ValueError("n_perm must be positive")
    observed = np.atleast_1d(np.asarray(statistic(data), dtype=float))
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, observed.size))
    for b in range(n_perm):
        null[b] = np.atleast_1d(np.asarray(statistic(permute(data, rng)), dtype=float))
    p_raw, p_adjusted = maxt_pvalues(observed, null, alternative=alternative, standardize=standardize)
    return PermutationTest(observed=observed, p_raw=p_raw, p_adjusted=p_adjusted, null=null)


class PredictionInterval(NamedTuple):
    prediction: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def _design(X: npt.ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return X[:, None] if X.ndim == 1 else X


def linear_fit(X: npt.ArrayLike, y: npt.ArrayLike) -> Predictor:
    A = _design(X)
    coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(A.shape[0]), A]), np.asarray(y, dtype=float), rcond=None)

    def predict(X_new: npt.ArrayLike) -> np.ndarray:
        B = _design(X_new)
        return np.column_stack([np.ones(B.shape[0]), B]) @ coef

    return predict


def jackknife_plus(
    X: npt.ArrayLike,
    y: npt.ArrayLike,
    X_new: npt.ArrayLike,
    *,
    alpha: float = 0.1,
    fit: Fitter = linear_fit,
) -> PredictionInterval:
    X_tr, X_te = _design(X), _design(X_new)
    y_tr = np.asarray(y, dtype=float)
    n = y_tr.size
    if n < 2 or X_tr.shape[0] != n:
        raise ValueError(f"need at least two training rows and one y per row: X {X_tr.shape}, y {y_tr.shape}")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    loo = np.empty((n, X_te.shape[0]))
    residuals = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        predict = fit(X_tr[keep], y_tr[keep])
        residuals[i] = abs(y_tr[i] - predict(X_tr[i:i + 1])[0])
        loo[i] = predict(X_te)
    k_low = math.floor(alpha * (n + 1) + 1e-9)
    k_high = math.ceil((1 - alpha) * (n + 1) - 1e-9)
    lower = np.sort(loo - residuals[:, None], axis=0)[k_low - 1] if k_low >= 1 else np.full(X_te.shape[0], -np.inf)
    upper = np.sort(loo + residuals[:, None], axis=0)[k_high - 1] if k_high <= n else np.full(X_te.shape[0], np.inf)
    return PredictionInterval(prediction=fit(X_tr, y_tr)(X_te), lower=lower, upper=upper)
