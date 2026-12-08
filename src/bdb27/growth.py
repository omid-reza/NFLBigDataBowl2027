from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import polars as pl
import statsmodels.api as sm

from bdb27 import stats
from bdb27._frames import require

COMPONENTS: tuple[str, ...] = ("combine", "player", "experience", "age", "noise")
FOUR: tuple[str, ...] = ("combine", "player", "experience", "noise")
PANEL_COLUMNS: tuple[str, ...] = ("nfl_id", "season", "experience_year", "position_group", "value", "combine", "age")


@dataclass(frozen=True)
class Panel:
    y: np.ndarray
    combine: np.ndarray
    experience: np.ndarray
    age: np.ndarray
    group: np.ndarray
    player: np.ndarray

    @property
    def n(self) -> int:
        return int(self.y.size)

    def take(self, index: np.ndarray) -> Panel:
        return Panel(*(a[index] for a in (self.y, self.combine, self.experience, self.age, self.group, self.player)))


def panel(values: pl.DataFrame) -> Panel:
    require(values, PANEL_COLUMNS, "growth.panel")
    df = values.sort("nfl_id", "season")
    bad = df.filter(pl.any_horizontal(pl.col("value", "combine", "age", "experience_year").is_null())).height
    if bad:
        raise ValueError(f"growth.panel: {bad} player-seasons lack a value, C, age or experience year")
    return Panel(df["value"].to_numpy().astype(float), df["combine"].to_numpy().astype(float),
                 df["experience_year"].to_numpy().astype(float), df["age"].to_numpy().astype(float),
                 df["position_group"].to_numpy().astype(str), df["nfl_id"].to_numpy().astype(np.int64))


def unit_codes(player: np.ndarray) -> np.ndarray:
    return np.unique(player, return_inverse=True)[1].astype(np.int64)


class Design(NamedTuple):
    X: np.ndarray
    names: list[str]
    Z: np.ndarray
    combine: np.ndarray
    experience: np.ndarray
    age: np.ndarray


def group_dummies(group: np.ndarray) -> tuple[np.ndarray, list[str]]:
    levels = sorted(set(group.tolist()))
    cols = [(group == g).astype(float) for g in levels[1:]]
    return (np.column_stack(cols) if cols else np.empty((group.size, 0))), [f"group[{g}]" for g in levels[1:]]


def design(p: Panel, *, combine: bool = True, experience: bool = True, age: bool = True,
           interaction: bool = False, slope: bool = True) -> Design:
    ones = np.ones(p.n)
    c, e, a = p.combine - p.combine.mean(), p.experience - p.experience.mean(), p.age - p.age.mean()
    dummies, dummy_names = group_dummies(p.group)
    cols, names = [ones, dummies], ["intercept", *dummy_names]
    for use, col, name in ((combine, c, "combine"), (experience, e, "experience"), (age, a, "age"),
                           (interaction, c * e, "combine_x_experience")):
        if use:
            cols.append(col[:, None])
            names.append(name)
    X = np.column_stack(cols)
    Z = np.column_stack([ones, e]) if slope else ones[:, None]
    return Design(X, names, Z, c, e, a)


class Fit(NamedTuple):
    names: list[str]
    fe: np.ndarray
    cov_re: np.ndarray
    scale: float
    converged: bool
    warnings: list[str]

    def coef(self, name: str) -> float:
        return float(self.fe[self.names.index(name)])


def fit_mixed(y: np.ndarray, d: Design, units: np.ndarray) -> Fit:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = sm.MixedLM(y, d.X, groups=units, exog_re=d.Z).fit(reml=True)
    messages = sorted({f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught})
    return Fit(list(d.names), np.asarray(res.fe_params, dtype=float), np.atleast_2d(np.asarray(res.cov_re, dtype=float)),
               float(res.scale), bool(getattr(res, "converged", True)), messages)


def within_group(x: np.ndarray, group: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for g in np.unique(group):
        m = group == g
        out[m] = x[m] - x[m].mean()
    return out


def components(fit: Fit, p: Panel, d: Design) -> dict[str, float]:
    var_e = float(np.var(d.experience))
    beta_e, beta_c, beta_a = fit.coef("experience"), fit.coef("combine"), fit.coef("age")
    t11 = float(fit.cov_re[1, 1]) if fit.cov_re.shape[0] > 1 else 0.0
    v = {
        "combine": beta_c ** 2 * float(np.mean(within_group(d.combine, p.group) ** 2)),
        "player": float(fit.cov_re[0, 0]),
        "experience": (beta_e ** 2 + t11) * var_e,
        "age": beta_a ** 2 * float(np.var(d.age)),
        "noise": fit.scale,
    }
    total = sum(v.values())
    out = {f"var_{k}": x for k, x in v.items()}
    out.update({f"share_{k}": (x / total if total > 0 else math.nan) for k, x in v.items()})
    out.update(var_experience_fixed=beta_e ** 2 * var_e, var_experience_random=t11 * var_e, var_total=total)
    return out


def combine_slopes_by_year(p: Panel, years: Sequence[int]) -> dict[int, float]:
    out = {}
    for k in years:
        m = p.experience == k
        if m.sum() < 5:
            out[int(k)] = math.nan
            continue
        dummies, _ = group_dummies(p.group[m])
        X = np.column_stack([np.ones(int(m.sum())), dummies, p.combine[m]])
        coef, *_ = np.linalg.lstsq(X, p.y[m], rcond=None)
        out[int(k)] = float(coef[-1]) if np.linalg.matrix_rank(X) == X.shape[1] else math.nan
    return out


def estimates(p: Panel, units: np.ndarray, years: Sequence[int]) -> tuple[dict[str, float], Fit, Fit]:
    d = design(p)
    main = fit_mixed(p.y, d, units)
    inter = fit_mixed(p.y, design(p, interaction=True), units)
    out = components(main, p, d)
    out.update({f"beta_{n}": main.coef(n) for n in ("combine", "experience", "age")})
    out.update(tau00=float(main.cov_re[0, 0]), tau11=float(main.cov_re[1, 1]), tau01=float(main.cov_re[0, 1]),
               sigma2=main.scale, beta_combine_x_experience=inter.coef("combine_x_experience"))
    out.update({f"combine_slope_year{k}": v for k, v in combine_slopes_by_year(p, years).items()})
    return out, main, inter


def analyse(values: pl.DataFrame, *, n_boot: int, seed: int, ci: float = 0.95) -> dict:
    p = panel(values)
    units = unit_codes(p.player)
    years = sorted({int(k) for k in p.experience})
    point, main, inter = estimates(p, units, years)

    rows_of = [np.flatnonzero(units == u) for u in range(int(units.max()) + 1)]
    sizes = np.array([r.size for r in rows_of])
    samples: dict[str, list[float]] = {k: [] for k in point}
    failures, warned = 0, 0
    for draw in stats.bootstrap_draws(len(rows_of), seed=seed, n_boot=n_boot):
        index = np.concatenate([rows_of[i] for i in draw])
        boot_units = np.repeat(np.arange(draw.size), sizes[draw])
        try:
            est, m, i = estimates(p.take(index), boot_units, years)
            warned += bool(m.warnings or i.warnings)
        except (np.linalg.LinAlgError, ValueError):
            est, failures = {k: math.nan for k in point}, failures + 1
        for k in point:
            samples[k].append(est.get(k, math.nan))

    def block(key: str) -> dict:
        b = stats.bootstrap_summary(point[key], np.asarray(samples[key]), ci)
        return {"estimate": b.estimate, "ci_low": b.ci_low, "ci_high": b.ci_high, "se": b.se,
                "n_boot_finite": int(np.isfinite(b.samples).sum())}

    by_year = {str(k): {"player_seasons": int((p.experience == k).sum()), **block(f"combine_slope_year{k}")}
               for k in years}
    return {
        "n_player_seasons": p.n,
        "n_players": int(units.max()) + 1,
        "player_seasons_by_experience_year": {str(k): int((p.experience == k).sum()) for k in years},
        "player_seasons_by_group": {str(g): int((p.group == g).sum()) for g in sorted(set(p.group.tolist()))},
        "players_by_seasons": {str(k): int((sizes == k).sum()) for k in sorted(set(sizes.tolist()))},
        "shares": {k: block(f"share_{k}") for k in COMPONENTS},
        "four_shares_sum": float(sum(point[f"share_{k}"] for k in FOUR)),
        "variances": {k: block(f"var_{k}") for k in (*COMPONENTS, "experience_fixed", "experience_random", "total")},
        "fixed_effects": {"combine": block("beta_combine"), "experience": block("beta_experience"),
                          "age": block("beta_age"), "combine_x_experience": block("beta_combine_x_experience")},
        "random_effects": {"tau00": block("tau00"), "tau11": block("tau11"), "tau01": block("tau01"),
                           "sigma2": block("sigma2")},
        "combine_slope_by_experience_year": by_year,
        "fit": {"main": {"names": main.names, "fe": main.fe.tolist(), "converged": main.converged,
                         "warnings": main.warnings},
                "interaction": {"names": inter.names, "fe": inter.fe.tolist(), "converged": inter.converged,
                                "warnings": inter.warnings}},
        "bootstrap": {"n_boot": n_boot, "seed": seed, "ci": ci, "failed_resamples": failures,
                      "resamples_with_warnings": warned},
        "centring": {"experience_mean": float(p.experience.mean()), "age_mean": float(p.age.mean()),
                     "combine_mean": float(p.combine.mean())},
    }


def whitener(units: np.ndarray, Z: np.ndarray, cov_re: np.ndarray, scale: float) -> np.ndarray:
    n = units.size
    W = np.zeros((n, n))
    G = np.atleast_2d(cov_re)
    for u in np.unique(units):
        idx = np.flatnonzero(units == u)
        Zi = Z[idx]
        V = Zi @ G @ Zi.T + scale * np.eye(idx.size)
        W[np.ix_(idx, idx)] = np.linalg.inv(np.linalg.cholesky(V))
    return W


def _residual_basis(W: np.ndarray, X_other: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(W @ X_other)
    return Q


def gls_z_varying_column(W: np.ndarray, X_other: np.ndarray, y: np.ndarray, columns: np.ndarray) -> np.ndarray:
    Q = _residual_basis(W, X_other)
    yw = W @ y
    r = yw - Q @ (Q.T @ yw)
    Cw = W @ columns
    MC = Cw - Q @ (Q.T @ Cw)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (MC.T @ r) / np.sqrt((MC ** 2).sum(axis=0))


def gls_z_varying_outcome(W: np.ndarray, X_other: np.ndarray, x: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    Q = _residual_basis(W, X_other)
    xw = W @ x
    mx = xw - Q @ (Q.T @ xw)
    return (mx @ (W @ outcomes)) / float(np.sqrt(mx @ mx))


def _chunks(n_perm: int, size: int = 1000):
    start = 0
    while start < n_perm:
        yield start, min(n_perm, start + size)
        start += size


def within_block_permutations(codes: np.ndarray, rng: np.random.Generator, n_perm: int) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.int64)
    home = np.argsort(codes, kind="stable")
    out = np.empty((codes.size, n_perm), dtype=np.int64)
    keys = codes[:, None] + rng.random((codes.size, n_perm))
    shuffled = np.argsort(keys, axis=0, kind="stable")
    out[home, :] = shuffled
    return out


def reversal_indices(units: np.ndarray, rng: np.random.Generator, n_perm: int) -> np.ndarray:
    units = np.asarray(units, dtype=np.int64)
    n = units.size
    if n and np.any(np.diff(units) < 0):
        raise ValueError("reversal_indices: rows must be sorted by unit")
    start = np.searchsorted(units, units, side="left")
    stop = np.searchsorted(units, units, side="right") - 1
    reverse = start + stop - np.arange(n)
    flip = rng.random((int(units.max()) + 1 if n else 0, n_perm)) < 0.5
    return np.where(flip[units, :], reverse[:, None], np.arange(n)[:, None])


def combine_permutation(values: pl.DataFrame, *, n_perm: int, seed: int) -> dict:
    p = panel(values)
    units = unit_codes(p.player)
    null_design = design(p, combine=False)
    null_fit = fit_mixed(p.y, null_design, units)
    W = whitener(units, null_design.Z, null_fit.cov_re, null_fit.scale)
    X_other = null_design.X
    c = p.combine - p.combine.mean()
    observed = float(gls_z_varying_column(W, X_other, p.y, c[:, None])[0])

    n_units = int(units.max()) + 1
    first = np.array([np.flatnonzero(units == u)[0] for u in range(n_units)])
    player_c = c[first]
    strata = np.unique(p.group[first], return_inverse=True)[1]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for lo, hi in _chunks(n_perm):
        moved = player_c[within_block_permutations(strata, rng, hi - lo)]
        null[lo:hi] = gls_z_varying_column(W, X_other, p.y, moved[units, :])
    return {"statistic": "combine_gls_z", "observed": observed, "null": null, "n_perm": n_perm, "seed": seed,
            "scheme": "C permuted among players within position group; V from the model without C",
            "null_model": {"names": null_fit.names, "cov_re": null_fit.cov_re.tolist(), "scale": null_fit.scale,
                           "warnings": null_fit.warnings}}


def experience_permutation(values: pl.DataFrame, *, n_perm: int, seed: int) -> dict:
    p = panel(values)
    units = unit_codes(p.player)
    null_design = design(p, experience=False, age=False, slope=False)
    null_fit = fit_mixed(p.y, null_design, units)
    W = whitener(units, null_design.Z, null_fit.cov_re, null_fit.scale)
    full = design(p, slope=False)
    j = full.names.index("experience")
    X_other = np.delete(full.X, j, axis=1)
    x = full.X[:, j]
    observed = float(gls_z_varying_outcome(W, X_other, x, p.y[:, None])[0])

    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for lo, hi in _chunks(n_perm):
        null[lo:hi] = gls_z_varying_outcome(W, X_other, x, p.y[reversal_indices(units, rng, hi - lo)])
    return {"statistic": "experience_gls_z", "observed": observed, "null": null, "n_perm": n_perm, "seed": seed,
            "scheme": "each player's sequence of season values reversed with probability 1/2 (a sign flip of his "
                      "trend); V from a random-intercept model of y on position group and C",
            "players_permuted": int((np.bincount(units) > 1).sum()),
            "null_model": {"names": null_fit.names, "cov_re": null_fit.cov_re.tolist(), "scale": null_fit.scale,
                           "warnings": null_fit.warnings}}
