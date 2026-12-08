from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
import polars as pl

from bdb27 import stats
from bdb27._frames import require

DIRECTIONS: dict[str, tuple[int, int]] = {"fit2023_test2024": (2023, 2024), "fit2024_test2023": (2024, 2023)}


def interval(estimate: float, samples: np.ndarray, ci: float, **extra) -> dict:
    b = stats.bootstrap_summary(estimate, np.asarray(samples, dtype=float), ci)
    return {"estimate": b.estimate, "ci_low": b.ci_low, "ci_high": b.ci_high, "se": b.se,
            "n_boot_finite": int(np.isfinite(b.samples).sum()), **extra}


def group_dummies(group: np.ndarray) -> np.ndarray:
    levels = sorted(set(np.asarray(group).tolist()))
    cols = [(group == g).astype(float) for g in levels[1:]]
    return np.column_stack(cols) if cols else np.empty((len(group), 0))


def tsls(y: np.ndarray, exog: np.ndarray, endog: np.ndarray, instrument: np.ndarray) -> np.ndarray:
    exog = np.atleast_2d(exog.T).T if exog.ndim == 1 else exog
    first = np.column_stack([exog, instrument])
    fitted = first @ np.linalg.lstsq(first, endog, rcond=None)[0]
    return np.linalg.lstsq(np.column_stack([exog, fitted]), y, rcond=None)[0]


def ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


class Holdout(NamedTuple):
    x1: np.ndarray
    z1: np.ndarray
    y1: np.ndarray
    y2: np.ndarray
    combine: np.ndarray
    group: np.ndarray
    player: np.ndarray

    @property
    def n(self) -> int:
        return int(self.y2.size)

    def take(self, index: np.ndarray) -> Holdout:
        return Holdout(*(a[index] for a in self))


def holdout_arrays(df: pl.DataFrame) -> Holdout:
    require(df, ["nfl_id", "x1", "z1", "y1", "y2", "combine", "position_group"], "holdout_arrays")
    df = df.sort("nfl_id")
    return Holdout(*(df[c].to_numpy().astype(float) for c in ("x1", "z1", "y1", "y2", "combine")),
                   df["position_group"].to_numpy().astype(str), df["nfl_id"].to_numpy().astype(np.int64))


def _exog(h: Holdout, with_combine: bool, combine: np.ndarray | None = None) -> np.ndarray:
    ones = np.ones(h.n)
    return np.column_stack([ones, h.combine if combine is None else combine]) if with_combine else ones[:, None]


def fit_h3(h: Holdout, with_combine: bool, *, corrected: bool = True, combine: np.ndarray | None = None) -> np.ndarray:
    exog = _exog(h, with_combine, combine)
    if corrected:
        return tsls(h.y2, exog, h.x1, h.z1)
    return ols(h.y2, np.column_stack([exog, h.x1]))


def predict_h3(coef: np.ndarray, h: Holdout, with_combine: bool, combine: np.ndarray | None = None) -> np.ndarray:
    return np.column_stack([_exog(h, with_combine, combine), h.x1]) @ coef


def tsls_fitter(with_combine: bool) -> Callable[[np.ndarray, np.ndarray], Callable[[np.ndarray], np.ndarray]]:
    def fit(X: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        k = 1 if with_combine else 0
        exog = np.column_stack([np.ones(X.shape[0]), X[:, :k]])
        coef = tsls(y, exog, X[:, k], X[:, k + 1])

        def predict(Xn: np.ndarray) -> np.ndarray:
            return np.column_stack([np.ones(Xn.shape[0]), Xn[:, :k], Xn[:, k]]) @ coef

        return predict

    return fit


def jackknife_columns(h: Holdout, with_combine: bool) -> np.ndarray:
    cols = [h.combine] if with_combine else []
    return np.column_stack([*cols, h.x1, h.z1])


def relative_mse(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    mse_a = float(np.mean((y - pred_a) ** 2))
    return float(np.mean((y - pred_b) ** 2)) / mse_a - 1.0 if mse_a > 0 else math.nan


def combine_residual_parts(h: Holdout) -> tuple[np.ndarray, np.ndarray]:
    exog = np.column_stack([np.ones(h.n), group_dummies(h.group)])
    coef = tsls(h.combine, exog, h.x1, h.z1)
    fitted = np.column_stack([exog, h.z1]) @ coef
    return fitted, h.combine - fitted


def growing_into(train: pl.DataFrame, test: pl.DataFrame, *, n_boot: int, seed: int, ci: float,
                 alpha: float, n_perm: int = 0, perm_seed: int | None = None) -> tuple[dict, pl.DataFrame]:
    tr, te = holdout_arrays(train), holdout_arrays(test)
    if tr.n < 5 or te.n < 5:
        raise ValueError(f"growing_into: need at least 5 players in each class, have {tr.n} and {te.n}")
    coef_a, coef_b = fit_h3(tr, False), fit_h3(tr, True)
    pred_a, pred_b = predict_h3(coef_a, te, False), predict_h3(coef_b, te, True)
    ols_a, ols_b = fit_h3(tr, False, corrected=False), fit_h3(tr, True, corrected=False)
    ols_pred_a, ols_pred_b = predict_h3(ols_a, te, False), predict_h3(ols_b, te, True)

    def held_out(pa: np.ndarray, pb: np.ndarray, draws: np.ndarray) -> dict:
        err_a, err_b = (te.y2 - pa) ** 2, (te.y2 - pb) ** 2
        rel = [float(err_b[d].mean() / err_a[d].mean() - 1.0) for d in draws]
        diff = [float(err_b[d].mean() - err_a[d].mean()) for d in draws]
        return {"mse_a": float(err_a.mean()), "mse_b": float(err_b.mean()),
                "rmse_a": float(np.sqrt(err_a.mean())), "rmse_b": float(np.sqrt(err_b.mean())),
                "relative_mse_change": interval(relative_mse(te.y2, pa, pb), np.array(rel), ci),
                "mse_difference": interval(float(err_b.mean() - err_a.mean()), np.array(diff), ci)}

    test_draws = stats.bootstrap_draws(te.n, seed=seed, n_boot=n_boot)
    corrected = held_out(pred_a, pred_b, test_draws)
    uncorrected = held_out(ols_pred_a, ols_pred_b, test_draws)

    train_draws = stats.bootstrap_draws(tr.n, seed=seed + 1, n_boot=n_boot)
    boot_c, boot_c_ols, boot_b = [], [], []
    for d in train_draws:
        t = tr.take(d)
        try:
            boot_c.append(float(fit_h3(t, True)[1]))
            boot_b.append(float(fit_h3(t, True)[2]))
            boot_c_ols.append(float(fit_h3(t, True, corrected=False)[1]))
        except np.linalg.LinAlgError:
            boot_c.append(math.nan), boot_b.append(math.nan), boot_c_ols.append(math.nan)

    first_stage_r = float(np.corrcoef(tr.x1, tr.z1)[0, 1])
    jk = {}
    projections = {"nfl_id": te.player, "y2": te.y2, "pred_a": pred_a, "pred_b": pred_b}
    for name, with_c in (("a", False), ("b", True)):
        res = stats.jackknife_plus(jackknife_columns(tr, with_c), tr.y2, jackknife_columns(te, with_c),
                                   alpha=alpha, fit=tsls_fitter(with_c))
        inside = (te.y2 >= res.lower) & (te.y2 <= res.upper)
        width = res.upper - res.lower
        jk[f"model_{name}"] = {"alpha": alpha, "nominal_coverage": 1 - alpha, "guaranteed_coverage": 1 - 2 * alpha,
                               "coverage": float(inside.mean()), "width_mean": float(np.mean(width)),
                               "width_median": float(np.median(width)), "n": te.n}
        projections[f"lower_{name}"], projections[f"upper_{name}"] = res.lower, res.upper

    out = {
        "n_train": tr.n, "n_test": te.n,
        "train_by_group": {g: int((tr.group == g).sum()) for g in sorted(set(tr.group.tolist()))},
        "test_by_group": {g: int((te.group == g).sum()) for g in sorted(set(te.group.tolist()))},
        "first_stage": {"r_odd_even": first_stage_r, "reliability_sb": stats.spearman_brown(first_stage_r)},
        "coefficients": {
            "model_a_2sls": {"intercept": float(coef_a[0]), "year1": float(coef_a[1])},
            "model_b_2sls": {"intercept": float(coef_b[0]), "combine": float(coef_b[1]), "year1": float(coef_b[2])},
            "model_b_ols": {"intercept": float(ols_b[0]), "combine": float(ols_b[1]), "year1": float(ols_b[2])},
            "combine_2sls": interval(float(coef_b[1]), np.array(boot_c), ci),
            "year1_2sls": interval(float(coef_b[2]), np.array(boot_b), ci),
            "combine_ols": interval(float(ols_b[1]), np.array(boot_c_ols), ci),
        },
        "held_out": corrected,
        "held_out_uncorrected_ols": uncorrected,
        "jackknife_plus": jk,
        "bootstrap": {"n_boot": n_boot, "seed_test_players": seed, "seed_train_players": seed + 1, "ci": ci},
    }
    if n_perm:
        out["permutation"] = growing_into_permutation(tr, te, n_perm=n_perm, seed=perm_seed)
    return out, pl.DataFrame(projections)


def growing_into_permutation(tr: Holdout, te: Holdout, *, n_perm: int, seed: int) -> dict:
    coef_a = fit_h3(tr, False)
    pred_a = predict_h3(coef_a, te, False)
    observed = -relative_mse(te.y2, pred_a, predict_h3(fit_h3(tr, True), te, True))
    parts = [combine_residual_parts(h) for h in (tr, te)]
    strata = [np.unique(h.group, return_inverse=True)[1] for h in (tr, te)]
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for b in range(n_perm):
        moved = []
        for (fitted, resid), codes in zip(parts, strata):
            r = resid.copy()
            for g in np.unique(codes):
                idx = np.flatnonzero(codes == g)
                r[idx] = resid[rng.permutation(idx)]
            moved.append(fitted + r)
        coef_b = fit_h3(tr, True, combine=moved[0])
        null[b] = -relative_mse(te.y2, pred_a, predict_h3(coef_b, te, True, combine=moved[1]))
    return {"statistic": "neg_relative_mse_change", "observed": float(observed), "null": null, "n_perm": n_perm,
            "seed": seed, "scheme": "residual of C after true year 1 (errors-in-variables slope, fitted part from "
                                    "the even-game half) and position group, permuted within class and group"}


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> Callable[[np.ndarray], np.ndarray]:
    mean, sd = X.mean(axis=0), X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Xs = (X - mean) / sd
    coef = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (y - y.mean()))
    intercept = float(y.mean())

    def predict(Xn: np.ndarray) -> np.ndarray:
        return intercept + ((Xn - mean) / sd) @ coef

    return predict


def r_squared(y: np.ndarray, pred: np.ndarray) -> float:
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - pred) ** 2).sum()) / sst if sst > 0 else math.nan


class Fading(NamedTuple):
    X: np.ndarray
    Y: np.ndarray
    player: np.ndarray

    @property
    def n(self) -> int:
        return int(self.Y.shape[0])


def fading_arrays(df: pl.DataFrame, features: Sequence[str], years: Sequence[int]) -> Fading:
    cols = [f"y{k}" for k in years]
    require(df, ["nfl_id", *features, *cols], "fading_arrays")
    df = df.sort("nfl_id")
    return Fading(df.select(list(features)).to_numpy().astype(float), df.select(cols).to_numpy().astype(float),
                  df["nfl_id"].to_numpy().astype(np.int64))


def fading_predictions(train: Fading, test: Fading, alpha: float, Y_train: np.ndarray | None = None) -> np.ndarray:
    Yt = train.Y if Y_train is None else Y_train
    return np.column_stack([ridge_fit(train.X, Yt[:, k], alpha)(test.X) for k in range(Yt.shape[1])])


def fading_statistic(directions: Mapping[str, tuple[Fading, Fading]], predictions: Mapping[str, np.ndarray],
                     Y_test: Mapping[str, np.ndarray] | None = None) -> float:
    total, weight = 0.0, 0
    for name, (_, te) in directions.items():
        Y = te.Y if Y_test is None else Y_test[name]
        P = predictions[name]
        total += te.n * (r_squared(Y[:, 0], P[:, 0]) - r_squared(Y[:, 1], P[:, 1]))
        weight += te.n
    return total / weight if weight else math.nan


def fading(directions: Mapping[str, tuple[Fading, Fading]], *, alpha: float, n_boot: int, seed: int, ci: float,
           n_perm: int = 0, perm_seed: int | None = None) -> dict:
    for name, (tr, te) in directions.items():
        if tr.n < 5 or te.n < 5:
            raise ValueError(f"fading: {name} needs at least 5 players per class, has {tr.n} and {te.n}")
    preds = {name: fading_predictions(tr, te, alpha) for name, (tr, te) in directions.items()}
    observed = fading_statistic(directions, preds)

    per_direction, draws = {}, {}
    for j, (name, (tr, te)) in enumerate(directions.items()):
        draws[name] = stats.bootstrap_draws(te.n, seed=seed + j, n_boot=n_boot)
        r2 = [r_squared(te.Y[:, k], preds[name][:, k]) for k in range(2)]
        boot = np.array([[r_squared(te.Y[d, k], preds[name][d, k]) for k in range(2)] for d in draws[name]])
        per_direction[name] = {"n_train": tr.n, "n_test": te.n,
                               "r2_year1": interval(r2[0], boot[:, 0], ci), "r2_year2": interval(r2[1], boot[:, 1], ci),
                               "r2_drop": interval(r2[0] - r2[1], boot[:, 0] - boot[:, 1], ci)}
    n_boot_eff = min(len(d) for d in draws.values())
    pooled = []
    for b in range(n_boot_eff):
        total, weight = 0.0, 0
        for name, (_, te) in directions.items():
            d = draws[name][b]
            total += te.n * (r_squared(te.Y[d, 0], preds[name][d, 0]) - r_squared(te.Y[d, 1], preds[name][d, 1]))
            weight += te.n
        pooled.append(total / weight)
    out = {"n_test_players": int(sum(te.n for _, te in directions.values())),
           "r2_drop": interval(observed, np.array(pooled), ci),
           "by_direction": per_direction,
           "bootstrap": {"n_boot": n_boot, "seeds": {n: seed + j for j, n in enumerate(directions)}, "ci": ci}}
    if n_perm:
        out["permutation"] = fading_permutation(directions, alpha=alpha, n_perm=n_perm, seed=perm_seed)
    return out


def fading_permutation(directions: Mapping[str, tuple[Fading, Fading]], *, alpha: float, n_perm: int,
                       seed: int) -> dict:
    preds = {name: fading_predictions(tr, te, alpha) for name, (tr, te) in directions.items()}
    observed = fading_statistic(directions, preds)
    players = np.unique(np.concatenate([np.concatenate([tr.player, te.player]) for tr, te in directions.values()]))
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)

    def swapped(f: Fading, flip: np.ndarray) -> np.ndarray:
        s = flip[np.searchsorted(players, f.player)]
        Y = f.Y.copy()
        Y[s] = Y[s][:, ::-1]
        return Y

    for b in range(n_perm):
        flip = rng.random(players.size) < 0.5
        p, y_test = {}, {}
        for name, (tr, te) in directions.items():
            p[name] = fading_predictions(tr, te, alpha, Y_train=swapped(tr, flip))
            y_test[name] = swapped(te, flip)
        null[b] = fading_statistic(directions, p, y_test)
    return {"statistic": "r2_drop_year1_minus_year2", "observed": float(observed), "null": null, "n_perm": n_perm,
            "seed": seed, "scheme": "each player's year-1 and year-2 results swapped with probability 1/2 (one coin per "
                                    "player in both directions); every model refitted"}


def leave_one_out_r2(df_for_fold: Callable[[int | None], pl.DataFrame], features: Sequence[str],
                     years: Sequence[int], *, alpha: float, n_boot: int, seed: int, ci: float) -> dict:
    base = fading_arrays(df_for_fold(None), features, years)
    if base.n < 5:
        raise ValueError(f"leave_one_out_r2: need at least 5 players, have {base.n}")
    preds = np.empty_like(base.Y)
    observed = np.empty_like(base.Y)
    for i, pid in enumerate(base.player):
        fold = fading_arrays(df_for_fold(int(pid)), features, years)
        keep = fold.player != pid
        me = np.flatnonzero(fold.player == pid)
        if me.size != 1:
            raise ValueError(f"leave_one_out_r2: player {pid} is missing from his own fold")
        for k in range(len(years)):
            preds[i, k] = ridge_fit(fold.X[keep], fold.Y[keep, k], alpha)(fold.X[me])[0]
        observed[i] = fold.Y[me[0]]
    draws = stats.bootstrap_draws(base.n, seed=seed, n_boot=n_boot)
    r2 = np.array([r_squared(observed[:, k], preds[:, k]) for k in range(len(years))])
    boot = np.array([[r_squared(observed[d, k], preds[d, k]) for k in range(len(years))] for d in draws])
    out = {"n_players": base.n, "years": list(years)}
    out.update({f"r2_year{y}": interval(float(r2[k]), boot[:, k], ci) for k, y in enumerate(years)})
    for a in range(len(years)):
        for b in range(a + 1, len(years)):
            out[f"r2_drop_year{years[a]}_minus_year{years[b]}"] = interval(float(r2[a] - r2[b]), boot[:, a] - boot[:, b], ci)
    return out
