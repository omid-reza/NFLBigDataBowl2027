from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from bdb27 import growth, holdout, panels, payoff, traits

TRAITS: tuple[str, ...] = ("speed",)
PAIRINGS: dict[str, tuple[str, str]] = {"speed_vs_separation": ("speed", "separation")}
OUTCOMES: tuple[str, ...] = ("separation", "pressure_rate")
CLASSES: tuple[int, ...] = (2023, 2024)


@dataclass(frozen=True)
class Exposure:
    plays_per_draw: int
    min_routes: int
    min_rushes: int
    n_draws: int
    seed: int


PermSpecs = Mapping[str, Mapping]


def _subset(frame: pl.DataFrame, players: Iterable[int] | None) -> pl.DataFrame:
    return frame if players is None else panels.restrict(frame, players)


def counts(frame: pl.DataFrame) -> dict:
    out = {"rows": frame.height, "players": int(frame["nfl_id"].n_unique()) if frame.height else 0}
    for col, key in (("position_group", "players_by_group"), ("draft_year", "players_by_class")):
        if col in frame.columns and frame.height:
            out[key] = {str(k): int(n) for k, n in frame.group_by(col).agg(pl.col("nfl_id").n_unique())
                        .sort(col).iter_rows()}
    return out


def load_speed(data_dir: Path, seasons: Sequence[int], ex: Exposure) -> tuple[pl.DataFrame, pl.DataFrame]:
    rows = panels.load_speed_rows(data_dir, seasons)
    return rows, panels.speed_values(rows, draw_size=ex.plays_per_draw, seed=ex.seed, n_draws=ex.n_draws)


def separation_values(plays: pl.DataFrame, reference_players: Iterable[int], ex: Exposure) -> pl.DataFrame:
    rows = panels.separation_rows(plays, reference_players)
    return panels.result_values(rows, draw_size=ex.min_routes, seed=ex.seed, n_draws=ex.n_draws)


def receivers(plays: pl.DataFrame) -> list[int]:
    routes = plays.filter(pl.col("route_ran").is_not_null() & pl.col("separation_at_pass_forward").is_not_null())
    return sorted(int(p) for p in routes["nfl_id"].unique())


def pressure_values(rows: pl.DataFrame, ex: Exposure) -> pl.DataFrame:
    return panels.result_values(rows, draw_size=ex.min_rushes, seed=ex.seed, n_draws=ex.n_draws)


def growth_frame(values: pl.DataFrame, players: Iterable[int] | None = None) -> pl.DataFrame:
    q = values.filter(pl.col("qualified") & pl.col("value").is_not_null()).rename({"combine_ss05": "combine"})
    return _subset(q, players)


def run_growth(frame: pl.DataFrame, *, n_boot: int, seed: int, ci: float, perms: PermSpecs | None = None) -> dict:
    out = {"input": counts(frame), "growth": growth.analyse(frame, n_boot=n_boot, seed=seed, ci=ci), "permutations": {}}
    for test_id, spec in (perms or {}).items():
        fn = {"combine_gls_z": growth.combine_permutation,
              "experience_gls_z": growth.experience_permutation}[spec["statistic"]]
        out["permutations"][test_id] = fn(frame, n_perm=int(spec["n_perm"]), seed=int(spec["seed"]))
    return out


def h3_frame(values: pl.DataFrame, halves: pl.DataFrame, players: Iterable[int] | None = None) -> pl.DataFrame:
    q = values.filter(pl.col("qualified"))
    y1 = q.filter(pl.col("experience_year") == 1).select("nfl_id", "season", "draft_year", "position_group",
                                                         pl.col("combine_ss05").alias("combine"),
                                                         pl.col("value").alias("y1"))
    y2 = q.filter(pl.col("experience_year") == 2).select("nfl_id", pl.col("value").alias("y2"))
    h = halves.filter(pl.col("first").is_not_null() & pl.col("second").is_not_null()).select(
        "nfl_id", "season", pl.col("first").alias("x1"), pl.col("second").alias("z1"))
    out = (y1.join(h, on=["nfl_id", "season"]).join(y2, on="nfl_id").drop("season").sort("nfl_id"))
    return _subset(out, players)


def load_h3(data_dir: Path, seasons: Sequence[int], ex: Exposure) -> pl.DataFrame:
    rows, values = load_speed(data_dir, seasons, ex)
    halves = panels.speed_halves(rows.filter(pl.col("experience_year") == 1), draw_size=ex.plays_per_draw,
                                 seed=ex.seed, n_draws=ex.n_draws)
    return h3_frame(values, halves)


def run_growing_into(frame: pl.DataFrame, direction: str, *, n_boot: int, seed: int, ci: float, alpha: float,
                     perms: PermSpecs | None = None) -> tuple[dict, pl.DataFrame]:
    fit_class, test_class = holdout.DIRECTIONS[direction]
    train = frame.filter(pl.col("draft_year") == fit_class)
    test = frame.filter(pl.col("draft_year") == test_class)
    perms = dict(perms or {})
    if len(perms) > 1:
        raise ValueError("growing_into hosts at most one family test per task")
    n_perm, perm_seed, test_id = 0, None, None
    for test_id, spec in perms.items():
        n_perm, perm_seed = int(spec["n_perm"]), int(spec["seed"])
    res, projections = holdout.growing_into(train, test, n_boot=n_boot, seed=seed, ci=ci, alpha=alpha,
                                            n_perm=n_perm, perm_seed=perm_seed)
    permutation = res.pop("permutation", None)
    out = {"input": {"train": counts(train), "test": counts(test), "fit_class": fit_class, "test_class": test_class},
           "growing_into": res, "permutations": {test_id: permutation} if permutation else {}}
    return out, projections


def payoff_frame(speed: pl.DataFrame, separation: pl.DataFrame, players: Iterable[int] | None = None) -> pl.DataFrame:
    s = speed.filter(pl.col("qualified") & pl.col("position_group").is_in(list(panels.RECEIVER_GROUPS))).select(
        "nfl_id", "season", "position_group", "draft_year", pl.col("value").alias("trait"))
    r = separation.filter(pl.col("qualified")).select("nfl_id", "season", pl.col("value").alias("result"))
    return _subset(s.join(r, on=["nfl_id", "season"]).sort("nfl_id", "season"), players)


def load_payoff(data_dir: Path, seasons: Sequence[int], ex: Exposure, pairing: str) -> tuple[pl.DataFrame, dict]:
    trait, result = PAIRINGS[pairing]
    if (trait, result) != ("speed", "separation"):
        raise ValueError(f"unknown pairing {pairing!r}")
    _, speed = load_speed(data_dir, seasons, ex)
    plays = panels.load_separation_plays(data_dir, seasons)
    reference = receivers(plays)
    info = {"reference_group": "every receiver (WR, TE) with a route, all seasons pooled, own routes left out",
            "reference_players": len(reference)}
    return payoff_frame(speed, separation_values(plays, reference, ex)), info


def run_payoff(frame: pl.DataFrame, *, n_boot: int, seed: int, ci: float, perms: PermSpecs | None = None) -> dict:
    perms = dict(perms or {})
    n_perm, perm_seed, test_id = 0, None, None
    for test_id, spec in perms.items():
        n_perm, perm_seed = int(spec["n_perm"]), int(spec["seed"])
    res = payoff.payoff(frame, n_boot=n_boot, seed=seed, ci=ci, n_perm=n_perm, perm_seed=perm_seed)
    permutation = res.pop("permutation", None)
    return {"input": counts(frame), "payoff": res, "permutations": {test_id: permutation} if permutation else {}}


def fading_table(values: pl.DataFrame, features: pl.DataFrame, feature_names: Sequence[str],
                 years: Sequence[int]) -> pl.DataFrame:
    q = values.filter(pl.col("qualified"))
    wide = None
    for k in years:
        part = q.filter(pl.col("experience_year") == k).select("nfl_id", pl.col("value").alias(f"y{k}"))
        wide = part if wide is None else wide.join(part, on="nfl_id")
    f = features.select("nfl_id", "draft_year", "position_group", *feature_names).drop_nulls(list(feature_names))
    return wide.join(f, on="nfl_id").sort("nfl_id")


def fading_inputs(outcome: str, *, values_for_reference: Callable[[Iterable[int] | None], pl.DataFrame],
                  class_players: Mapping[int, list[int]], features: pl.DataFrame, feature_names: Sequence[str],
                  players: Iterable[int] | None = None) -> dict[str, tuple[pl.DataFrame, pl.DataFrame]]:
    out = {}
    for name, (fit_class, test_class) in holdout.DIRECTIONS.items():
        reference = class_players[fit_class] if outcome == "separation" else None
        table = fading_table(values_for_reference(reference), features, feature_names, (1, 2))
        table = _subset(table, players)
        out[name] = (table.filter(pl.col("draft_year") == fit_class), table.filter(pl.col("draft_year") == test_class))
    return out


def run_fading(inputs: Mapping[str, tuple[pl.DataFrame, pl.DataFrame]], feature_names: Sequence[str], *, alpha: float,
               n_boot: int, seed: int, ci: float, perms: PermSpecs | None = None) -> dict:
    directions = {name: (holdout.fading_arrays(tr, feature_names, (1, 2)), holdout.fading_arrays(te, feature_names, (1, 2)))
                  for name, (tr, te) in inputs.items()}
    perms = dict(perms or {})
    n_perm, perm_seed, test_id = 0, None, None
    for test_id, spec in perms.items():
        n_perm, perm_seed = int(spec["n_perm"]), int(spec["seed"])
    res = holdout.fading(directions, alpha=alpha, n_boot=n_boot, seed=seed, ci=ci, n_perm=n_perm, perm_seed=perm_seed)
    permutation = res.pop("permutation", None)
    info = {name: {"train": counts(tr), "test": counts(te)} for name, (tr, te) in inputs.items()}
    return {"input": info, "fading": res, "permutations": {test_id: permutation} if permutation else {}}


def load_fading(data_dir: Path, seasons: Sequence[int], ex: Exposure, outcome: str, feature_names: Sequence[str]
                ) -> tuple[Callable[[Iterable[int] | None], pl.DataFrame], dict[int, list[int]], pl.DataFrame, dict]:
    features = panels.load_combine_features(data_dir, feature_names)
    if outcome == "separation":
        plays = panels.load_separation_plays(data_dir, seasons)
        everyone = receivers(plays)
        class_of = dict(plays.select("nfl_id", "draft_year").unique().iter_rows())
        class_players = {c: [p for p in everyone if class_of.get(p) == c] for c in (2023, 2024, 2025)}

        def build(reference: Iterable[int] | None) -> pl.DataFrame:
            return separation_values(plays, everyone if reference is None else reference, ex)

        info = {"reference_group": "receivers of the training class, all seasons pooled, own routes left out",
                "receivers_by_class": {str(c): len(v) for c, v in class_players.items()}, "draw_size": ex.min_routes}
    elif outcome == "pressure_rate":
        values = pressure_values(panels.load_pressure_rows(data_dir, seasons), ex)
        class_players = {c: [] for c in (2023, 2024, 2025)}

        def build(reference: Iterable[int] | None) -> pl.DataFrame:
            return values

        info = {"definition": "share of DL-group pass rushes with time_to_pressure set", "draw_size": ex.min_rushes}
    else:
        raise ValueError(f"unknown outcome {outcome!r}")
    return build, class_players, features, info


def run_fading_within_2023(outcome: str, build: Callable[[Iterable[int] | None], pl.DataFrame],
                           class_players: Mapping[int, list[int]], features: pl.DataFrame,
                           feature_names: Sequence[str], *, alpha: float, n_boot: int, seed: int, ci: float) -> dict:
    members = class_players[2023]

    def table(held_out: int | None) -> pl.DataFrame:
        if outcome == "separation":
            reference = members if held_out is None else [p for p in members if p != held_out]
            values = build(reference)
        else:
            values = build(None)
        t = fading_table(values, features, feature_names, (1, 2, 3))
        return t.filter(pl.col("draft_year") == 2023)

    return holdout.leave_one_out_r2(table, feature_names, (1, 2, 3), alpha=alpha, n_boot=n_boot, seed=seed, ci=ci)


def stable_ids(roles: pl.DataFrame) -> list[int]:
    s = panels.stable_players(roles)
    return sorted(int(p) for p in s.filter(pl.col("stable"))["nfl_id"])


def traits_dir(data_dir: Path) -> Path:
    return traits.traits_dir(data_dir)
