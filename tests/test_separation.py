from __future__ import annotations

import polars as pl
import pytest

from bdb27 import separation

ROUTES = pl.DataFrame({
    "nfl_id":    [1,     1,     2,     3,     3,     4,      2,      9],
    "season":    [2023,  2024,  2023,  2023,  2024,  2023,   2024,   2023],
    "route_ran": ["GO",  "GO",  "GO",  "GO",  "OUT", "OUT",  "OUT",  "GO"],
    "separation_at_pass_forward": [100.0, 100.0, 1.0, 3.0, 2.0, 4.0, 6.0, 10.0],
})


def test_references_never_include_the_player_himself():
    out = separation.route_adjusted_separation(ROUTES, reference_players=[1, 2, 3])
    by_row = out.with_row_index().select("index", "nfl_id", "route_ran", "reference_mean", "reference_n")
    ref = {r["index"]: (r["reference_mean"], r["reference_n"]) for r in by_row.to_dicts()}
    assert ref[0] == (pytest.approx(2.0), 2)
    assert ref[2] == (pytest.approx(203 / 3), 3)
    assert ref[3] == (pytest.approx(67.0), 3)
    assert ref[7] == (pytest.approx(204 / 4), 4)
    assert ref[4] == (pytest.approx(6.0), 1)
    assert ref[5] == (pytest.approx(4.0), 2)
    assert ref[6] == (pytest.approx(2.0), 1)
    assert out["route_adjusted_separation"][0] == pytest.approx(100.0 - 2.0)
    assert out.columns[:4] == ROUTES.columns
    for row in out.to_dicts():
        others = ROUTES.filter((pl.col("route_ran") == row["route_ran"]) & pl.col("nfl_id").is_in([1, 2, 3])
                               & (pl.col("nfl_id") != row["nfl_id"]))
        assert row["reference_n"] == others.height
        assert row["reference_mean"] == pytest.approx(others["separation_at_pass_forward"].mean())


def test_a_route_with_no_other_reference_player_has_no_reference():
    out = separation.route_adjusted_separation(ROUTES, reference_players=[3])
    out_rows = out.filter(pl.col("nfl_id") == 3)
    assert out_rows["reference_mean"].to_list() == [None, None]
    assert out_rows["route_adjusted_separation"].to_list() == [None, None]
    with pytest.raises(ValueError):
        separation.route_adjusted_separation(ROUTES, reference_players=[])


def test_references_can_be_split_by_season():
    out = separation.route_adjusted_separation(ROUTES, reference_players=[1, 2, 3], by=["season"])
    row = out.filter((pl.col("nfl_id") == 2) & (pl.col("season") == 2023)).row(0, named=True)
    assert row["reference_mean"] == pytest.approx((100.0 + 3.0) / 2)


def test_route_rows_and_receiver_seasons():
    plays = pl.DataFrame({"route_ran": ["GO", None, "OUT", "GO"], "separation_at_pass_forward": [1.0, 2.0, None, 3.0]})
    assert separation.route_rows(plays).collect().height == 2
    adjusted = pl.DataFrame({"nfl_id": [1, 1, 1, 2], "season": [2023, 2023, 2024, 2023],
                             "route_adjusted_separation": [0.5, 1.5, -1.0, None]})
    out = separation.receiver_season_separation(adjusted, min_routes=2)
    assert out.rows() == [(1, 2023, pytest.approx(1.0), 2, True), (1, 2024, pytest.approx(-1.0), 1, False)]
