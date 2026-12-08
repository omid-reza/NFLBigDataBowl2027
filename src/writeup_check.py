from __future__ import annotations

import re
import sys
from pathlib import Path

import click

REPO = Path(__file__).resolve().parents[1]
MAX_WORDS = 2000
MAX_VISUALS = 10
FOOTER = "<!-- counts -->"
SMALL_INTEGERS = set(range(0, 11))
IGNORED_PHRASES = ("CC BY-NC 4.0", "CC BY 4.0", "Apache 2.0", "Apache License 2.0")
NUM = re.compile(r"(?<![A-Za-z0-9_.])[+\-−]?\d[\d,]*(?:\.\d+)?%?")


def split(text: str) -> tuple[str, str]:
    if FOOTER not in text:
        raise click.ClickException(f"the writeup has no footer line {FOOTER!r}")
    body, footer = text.split(FOOTER, 1)
    return body, footer


def strip_markdown(body: str) -> str:
    text = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^\s*\|?\s*:?-{3,}.*$", " ", text, flags=re.M)
    text = re.sub(r"[`*_#>|]", " ", text)
    return text


def count_words(body: str) -> int:
    return len([w for w in strip_markdown(body).split() if re.search(r"[A-Za-z0-9]", w)])


def count_visuals(body: str) -> tuple[int, int]:
    text = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    figures = len(re.findall(r"!\[[^\]]*\]\([^)]*\)", text))
    tables = len(re.findall(r"^\s*\|?\s*:?-{3,}:?\s*\|", text, flags=re.M))
    return figures, tables


def stated(footer: str) -> dict[str, int]:
    out = {}
    for key, pattern in (("words", r"Words:\s*([\d,]+)"), ("figures", r"Figures:\s*(\d+)"),
                         ("tables", r"Tables:\s*(\d+)")):
        m = re.search(pattern, footer)
        if m:
            out[key] = int(m.group(1).replace(",", ""))
    return out


def parse_number(token: str) -> tuple[float, int, bool]:
    t = token.replace("−", "-").replace(",", "")
    pct = t.endswith("%")
    t = t.rstrip("%")
    decimals = len(t.split(".")[1]) if "." in t else 0
    return float(t), decimals, pct


def results_numbers(results: str) -> list[float]:
    return [parse_number(tok)[0] for tok in NUM.findall(results.replace("−", "-"))]


def untraceable(body: str, results: str) -> list[str]:
    values = [abs(v) for v in results_numbers(results)]
    printed = {tok.replace("−", "-").lstrip("+-") for tok in NUM.findall(results.replace("−", "-"))}
    text = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    text = re.sub(r"!?\[[^\]]*\]\([^)]*\)", lambda m: m.group(0).split("](")[0], text)
    text = re.sub(r"https?://\S+", " ", text)
    for phrase in IGNORED_PHRASES:
        text = text.replace(phrase, " ")
    bad = []
    for tok in NUM.findall(text):
        value, decimals, pct = parse_number(tok)
        value = abs(value)
        if tok.lstrip("+-−") in printed:
            continue
        if not pct and decimals == 0 and (value in SMALL_INTEGERS or 2017 <= value <= 2027):
            continue
        scale = 100.0 if pct else 1.0
        if any(round(v * scale, decimals) == value for v in values):
            continue
        if pct and any(round(v, decimals) == value for v in values):
            continue
        bad.append(tok)
    return bad


@click.command()
@click.option("--writeup", type=click.Path(path_type=Path, dir_okay=False), default=REPO / "docs" / "WRITEUP_DRAFT.md")
@click.option("--results", type=click.Path(path_type=Path, dir_okay=False), default=None,
              help="default: $OUTPUT_DIR/report/RESULTS.md")
def main(writeup: Path, results: Path | None) -> None:
    import os

    results = results or Path(os.environ.get("OUTPUT_DIR") or REPO / "outputs") / "report" / "RESULTS.md"
    for path in (writeup, results):
        if not path.exists():
            raise click.ClickException(f"no {path}")
    body, footer = split(writeup.read_text())
    words = count_words(body)
    figures, tables = count_visuals(body)
    claimed = stated(footer)
    failures = []
    if words > MAX_WORDS:
        failures.append(f"{words:,} words, more than {MAX_WORDS:,}")
    if figures + tables >= MAX_VISUALS:
        failures.append(f"{figures} figures and {tables} tables: {figures + tables}, not fewer than {MAX_VISUALS}")
    for key, counted in (("words", words), ("figures", figures), ("tables", tables)):
        if claimed.get(key) != counted:
            failures.append(f"the footer states {claimed.get(key)} {key}; counted {counted}")
    bad = untraceable(body, results.read_text())
    if bad:
        failures.append(f"numbers not in RESULTS.md: {', '.join(sorted(set(bad)))}")
    print(f"writeup_check: {words:,} words (limit {MAX_WORDS:,}); {figures} figures and {tables} tables "
          f"({figures + tables}, fewer than {MAX_VISUALS} allowed); every number traced to RESULTS.md: {not bad}")
    for f in failures:
        print(f"FAIL: {f}", file=sys.stderr)
    if failures:
        sys.exit(1)
    print("writeup_check: passed")


if __name__ == "__main__":
    main()
