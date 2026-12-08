from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import polars as pl
import pytest

import notebook_check as nc
import results_report as rr
import writeup_check as wc

REPO = Path(__file__).resolve().parents[1]


def load_builder():
    spec = importlib.util.spec_from_file_location("build_kaggle_notebook", REPO / "scripts" / "build_kaggle_notebook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def notebook():
    builder = load_builder()
    return builder, json.loads(builder.serialise(builder.build()))


def source(cell: dict) -> str:
    return "".join(cell["source"])


def test_first_cell_states_purpose_credits_and_versions(notebook):
    builder, nb = notebook
    first = nb["cells"][0]
    assert first["cell_type"] == "markdown"
    text = source(first)
    assert "What this notebook reproduces" in text
    assert "Team Paan" in text and builder.PAAN_URL in text
    for name, version in builder.expected_versions().items():
        assert re.search(rf"\| {re.escape(name)} \| {re.escape(version)} \|", text), name
    assert "CC BY-NC 4.0" in text


def test_n_boot_opens_the_first_code_cell_with_a_fast_default(notebook):
    _, nb = notebook
    code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    assert source(code).splitlines()[0].startswith("N_BOOT = 200")


def test_inlined_files_are_the_repositorys_and_imports_come_first(notebook):
    builder, nb = notebook
    written = []
    for cell in nb["cells"]:
        text = source(cell)
        if cell["cell_type"] != "code" or not text.startswith("%%writefile "):
            continue
        rel, body = text.split("\n", 1)[0].split(maxsplit=1)[1], text.split("\n", 1)[1]
        assert body.rstrip("\n") == (REPO / rel).read_text().rstrip("\n"), rel
        if rel.endswith(".py"):
            for name in builder.package_imports(REPO / rel):
                assert f"src/bdb27/{name}.py" in written, f"{rel} imports bdb27.{name} before it is written"
        written.append(rel)
    assert len(written) == len(set(written))
    assert "src/executor.py" in written and "configs/family.json" in written
    for config in ("growth", "growing_into", "payoff", "fading", "selection", "screen", "game_traits"):
        assert f"configs/{config}.json" in written


def test_every_stage_runs_and_the_last_cell_reports(notebook):
    _, nb = notebook
    code = "\n".join(source(c) for c in nb["cells"] if c["cell_type"] == "code")
    for name in ("combine_traits", "game_traits", "screen", "growth", "growing_into", "payoff", "fading",
                 "selection"):
        assert f'"{name}"' in code
    for script in ("build_cache", "screen_report", "family_report", "figures", "results_report"):
        assert f'run_script("src/{script}.py"' in code
    assert "NOTEBOOK COMPLETE" in source(nb["cells"][-1])
    assert all(c.get("outputs", []) == [] for c in nb["cells"] if c["cell_type"] == "code")


def test_the_build_is_deterministic_and_check_mode_sees_staleness(tmp_path, monkeypatch, notebook):
    builder, _ = notebook
    out = tmp_path / "nb.ipynb"
    for args in (["--output", str(out)], ["--output", str(out), "--check"]):
        monkeypatch.setattr("sys.argv", ["build", *args])
        assert builder.main() == 0
    out.write_text(out.read_text().replace("N_BOOT = 200", "N_BOOT = 100"))
    monkeypatch.setattr("sys.argv", ["build", "--output", str(out), "--check"])
    assert builder.main() == 1


def results_md(value: float = 0.188, lo: float = 0.123, hi: float = 0.253, verdict: str = "supported",
               resamples: int = 500, extra: bool = False) -> str:
    t = rr.Table()
    t.add("data.players", "Players", 510)
    t.add_ci("H1_speed.estimate", "Combine share", {"estimate": value, "ci_low": lo, "ci_high": hi,
                                                     "n_boot_finite": resamples}, sign=True)
    t.add("H1_speed.verdict", "Verdict", verdict)
    t.add("H1_speed.p_adjusted", "Adjusted p", 0.0001, digits=4)
    if extra:
        t.add("extra.row", "Extra", 1)
    return "\n".join(["# Results", "", "## Section", "", *t.markdown(), ""])


def test_identical_results_pass():
    rows = nc.parse_results(results_md())
    assert set(rows) == {"data.players", "H1_speed.estimate", "H1_speed.verdict", "H1_speed.p_adjusted"}
    assert rows["H1_speed.estimate"]["lo"] == "+0.123" and rows["H1_speed.estimate"]["resamples"] == 500
    assert nc.compare_results(rows, rows)["failures"] == []


def test_a_value_change_fails_even_by_two_printed_units():
    out = nc.compare_results(nc.parse_results(results_md()), nc.parse_results(results_md(value=0.190)))
    assert any("H1_speed.estimate: value" in f for f in out["failures"])
    out = nc.compare_results(nc.parse_results(results_md()), nc.parse_results(results_md(value=0.189)))
    assert out["failures"] == []


def test_verdict_change_and_missing_rows_fail():
    ref = nc.parse_results(results_md())
    assert nc.compare_results(ref, nc.parse_results(results_md(verdict="inconclusive")))["failures"]
    out = nc.compare_results(ref, nc.parse_results(results_md(extra=True)))
    assert any("only in the notebook" in f for f in out["failures"])


def test_interval_endpoints_may_move_by_bootstrap_noise_only():
    ref = nc.parse_results(results_md())
    near = nc.parse_results(results_md(lo=0.150, resamples=50))
    far = nc.parse_results(results_md(lo=0.200, resamples=50))
    assert nc.compare_results(ref, near)["failures"] == []
    assert any("bootstrap noise" in f for f in nc.compare_results(ref, far)["failures"])
    big = nc.parse_results(results_md(lo=0.150, resamples=20000))
    assert any("bootstrap noise" in f for f in
               nc.compare_results(nc.parse_results(results_md(resamples=20000)), big)["failures"])


def test_quantile_error_constant():
    assert nc.QUANTILE_SE == pytest.approx(2.671, abs=0.002)


@pytest.fixture()
def roster(tmp_path):
    root = tmp_path / "processed" / "parquet"
    root.mkdir(parents=True)
    pl.DataFrame({"nfl_id": [54321, 54322], "display_name": ["Made Up Player", "Another Madeup"]},
                 schema={"nfl_id": pl.Int32, "display_name": pl.Utf8}).write_parquet(root / "players.parquet")
    pl.DataFrame({"game_id": [2023090700]}, schema={"game_id": pl.Int64}).write_parquet(root / "games.parquet")
    return tmp_path


def fake_notebook(*texts: str, html: str | None = None, error: bool = False) -> dict:
    outputs = [{"output_type": "stream", "name": "stdout", "text": [t]} for t in texts]
    if html:
        outputs.append({"output_type": "display_data", "data": {"text/html": [html]}, "metadata": {}})
    if error:
        outputs.append({"output_type": "error", "ename": "RuntimeError", "evalue": "boom", "traceback": []})
    return {"cells": [{"cell_type": "code", "source": ["print()"], "outputs": outputs},
                      {"cell_type": "code", "source": ["print('NOTEBOOK COMPLETE')"],
                       "outputs": [{"output_type": "stream", "name": "stdout", "text": ["NOTEBOOK COMPLETE\n"]}]}]}


def test_aggregates_pass_the_scan(roster):
    nb = fake_notebook("speed: 37,644 rows, 30,859 eligible; players 54,321\n", "share 0.188 [0.123, 0.253]\n")
    out = nc.check_outputs(nb, roster)
    assert out["failures"] == [], out["failures"]
    assert out["identifiers_checked"] == {"player_names": 2, "nfl_ids": 2, "game_ids": 1}


@pytest.mark.parametrize("text, what", [("row: Made Up Player 4.2\n", "player names"),
                                        ("nfl_id 54322 speed 9.1\n", "nfl_ids"),
                                        ("game 2023090700\n", "game_ids")])
def test_rows_in_outputs_fail_the_scan(roster, text, what):
    assert any(what in f for f in nc.check_outputs(fake_notebook(text), roster)["failures"])


def test_html_tables_errors_and_a_missing_sentinel_fail(roster):
    assert any("HTML table" in f for f in nc.check_outputs(fake_notebook(html="<table><tr></tr></table>"),
                                                           roster)["failures"])
    assert any("error" in f for f in nc.check_outputs(fake_notebook(error=True), roster)["failures"])
    nb = fake_notebook("ok\n")
    nb["cells"] = nb["cells"][:1]
    assert any("NOTEBOOK COMPLETE" in f for f in nc.check_outputs(nb, roster)["failures"])


def test_inlined_code_must_equal_the_repository(tmp_path):
    repo, work = tmp_path / "repo", tmp_path / "work"
    for root in (repo, work):
        (root / "src").mkdir(parents=True)
        (root / "configs").mkdir()
    (repo / "src" / "a.py").write_text("x = 1\n")
    (work / "src" / "a.py").write_text("x = 1")
    (repo / "configs" / "c.json").write_text(json.dumps({"n_boot": 2000, "trait": ["speed"]}))
    (work / "configs" / "c.json").write_text(json.dumps({"n_boot": 200, "trait": ["speed"]}))
    nb = {"cells": [{"cell_type": "code", "source": ["%%writefile src/a.py\n", "x = 1"]},
                    {"cell_type": "code", "source": ["%%writefile configs/c.json\n", "{}"]}]}
    out = nc.check_code(nb, work, repo)
    assert out["failures"] == [] and out["configs_with_resample_counts_set"] == {"configs/c.json": ["n_boot"]}
    (work / "configs" / "c.json").write_text(json.dumps({"n_boot": 200, "trait": ["getoff"]}))
    (work / "src" / "a.py").write_text("x = 2\n")
    assert len(nc.check_code(nb, work, repo)["failures"]) == 2


RESULTS = results_md() + "\nUnits: top speed in yd/s; 95% interval.\n"


def writeup(body: str, words: int, figures: int, tables: int) -> str:
    return f"{body}\n{wc.FOOTER}\n\nWords: {words:,}. Figures: {figures}. Tables: {tables}.\n"


def test_writeup_counts_and_traceable_numbers():
    body = ("# Title\n\nThe Combine explains 19% of the variation (0.188, 95% interval 0.123 to 0.253) "
            "among 510 players in 2023 and year 2.\n\n![F2 caption](figures/F2.png)\n\n"
            "| A | B |\n|---|---|\n| 510 | supported |\n")
    assert wc.count_visuals(body) == (1, 1)
    words = wc.count_words(body)
    assert words == len("Title The Combine explains 19% of the variation (0.188, 95% interval 0.123 to 0.253) "
                        "among 510 players in 2023 and year 2. A B 510 supported".split())
    assert wc.untraceable(body, RESULTS) == []
    assert wc.untraceable(body + "\nAnd 0.777 more.\n", RESULTS) == ["0.777"]
    assert wc.untraceable(body + "\nData: CC BY-NC 4.0; code: Apache 2.0.\n", RESULTS) == []
    assert wc.stated(writeup(body, words, 1, 1).split(wc.FOOTER)[1]) == {"words": words, "figures": 1, "tables": 1}


def test_writeup_check_fails_over_the_limits(tmp_path):
    from click.testing import CliRunner

    results = tmp_path / "RESULTS.md"
    results.write_text(RESULTS)
    long_body = "# T\n\n" + "word " * 2001 + "\n"
    draft = tmp_path / "draft.md"
    draft.write_text(writeup(long_body, wc.count_words(long_body), 0, 0))
    r = CliRunner().invoke(wc.main, ["--writeup", str(draft), "--results", str(results)])
    assert r.exit_code == 1 and "more than 2,000" in r.output
    many = "# T\n\n" + "".join(f"![f{i}](f{i}.png)\n\n" for i in range(6)) + "".join(
        "| a |\n|---|\n| b |\n\n" for _ in range(4))
    draft.write_text(writeup(many, wc.count_words(many), 6, 4))
    r = CliRunner().invoke(wc.main, ["--writeup", str(draft), "--results", str(results)])
    assert r.exit_code == 1 and "not fewer than 10" in r.output
    short = "# T\n\nThe 510 players.\n"
    draft.write_text(writeup(short, wc.count_words(short), 0, 0))
    assert CliRunner().invoke(wc.main, ["--writeup", str(draft), "--results", str(results)]).exit_code == 0
    draft.write_text(writeup(short, 99, 0, 0))
    r = CliRunner().invoke(wc.main, ["--writeup", str(draft), "--results", str(results)])
    assert r.exit_code == 1 and "footer states 99 words" in r.output
