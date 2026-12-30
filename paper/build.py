"""Build the paper:

    uv run python paper/build.py [--figures] [--proof] [--html-only]

The HTML parts (paper/head.html, paper/parts/*.html, paper/refs.html) hold [[KEY]] placeholders. This script fills
them from the repository and from raw files under results/, never by hand: the settings from checked_reasons.config
and the constants of the method's modules; the tables of the method and the appendix from the frozen task specs and
prompt files, the verdict list, the keep checks, the conditions, the night's queue (scripts/run_night.py, read as
literals and never run) and the instruction templates; the listings of the prompts from tasks/prompts/ and the
frozen modules; the results tables and the numbers in the results text from results/figdata/, which
scripts/make_figdata.py writes (its row shapes are listed in paper/figures.py); the kept corrections and Listing 1
from the sealed run records (through scripts/report_reasons.py); the figures from paper/fig/, drawn by
paper/figures.py (--figures runs it first, under the system Python that has matplotlib).

* Figures ([[FIG_X]], [[FIGN_X]]), tables ([[TABLE_X]], [[TN_X]], in Roman numerals) and listings ([[LISTING_X]],
  [[LN_X]]) are numbered in the order they are first mentioned, by either key. Each figure is placed at the width
  it was drawn at, so it prints at that size.
* A table asked for at full width spans both columns when it is short enough to fit a page; a taller one is placed
  outside the two columns, where it may break across pages. Every table writes a header row that repeats after a
  break.
* References are cited as [[REF:key]] or [[REF:key1,key2]] and numbered by first citation; a reference that is
  never cited, or a cited key with no entry in refs.html, stops the build.
* A value that is not there yet stops the build, unless DRAFT=1 (then it stays visible as [[KEY]] and is listed);
  so does anything left in double brackets after filling, such as a misspelled citation.
* Em and en dashes stop the build.
* CR_LEAKCHECK is a command run on the repository before the build and on the built HTML after it; a nonzero exit
  stops the build, and so does a build without it, unless DRAFT=1.
* The kept corrections and Listing 1 come from sealed CR runs only; the corrections table adds the dev accounting
  and held-out attribution of results/figdata/corrections.json once that file is there.
* results/figdata/values.json may hold only numeric results keys ([[R_...]], display strings); the prose keys
  (R_*_TEXT and the like) are written in the parts, so a values file that holds one stops the build. A deviation
  that results/figdata/values_meta.json records is printed and stated in the Limitations section.
* A results cell whose job did not run reads "not run", and the table's note names the job and what happened to it.
* The start and the end of every paragraph, heading, listing, reference and first table cell must be found in the
  PDF's text (pdftotext); weasyprint can lose pages of text at a page break beside a full-width table, and that
  stops the build.
* --proof renders every PDF page to paper/proof/ at print size (pdftoppm), to read each figure as printed.
"""
from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import html
import importlib.util
import json
import math
import os
import re
import shlex
import subprocess
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, critic, evidence, induce, instruct, reflect, retrieve, second  # noqa: E402
from checked_reasons import verdicts, verify  # noqa: E402
from checked_reasons.task import RULE_LINE, load_task  # noqa: E402
from checked_reasons.types import KEEP_CHECK_IDS, KEEP_CHECKS, VALUE_TYPES, derived_archetype  # noqa: E402
from checked_reasons.types import instruction_key  # noqa: E402

PARTS_DIR = HERE / "parts"
FIG_DIR = HERE / "fig"
OUT_HTML = HERE / "checked-reasons.html"
OUT_PDF = HERE / "checked-reasons.pdf"
PROOF_DIR = HERE / "proof"
SYSTEM_PY = "/opt/homebrew/bin/python3.11"
TITLE = "Checked Reasons"
TASK_ORDER = ("squad2", "e2e", "banking77", "cord")
VARIANTS = ("natural", "planted")
MAIN_CONDITIONS = ("BASE", "PLACEBO", "CR", "REFLECT")
# Table placement. Weasyprint 70 loses rows, or fails, at a page break inside a table that spans both columns, so a
# table asked for at full width spans them only when its estimated height fits WIDE_FIT of a page; a taller one is
# placed outside the two columns (between BREAKOUT_OPEN and BREAKOUT_CLOSE), where it may break across pages. A
# table in a column is kept whole up to WIDE_MAX_ROWS rows and COLUMN_FIT of a page, and may break when longer.
WIDE_MAX_ROWS = 16
TALL_ROW_CHARS = 600         # a table row with a longer cell may break across pages (about 10 lines)
KEEP_GROUP_ROWS = 12         # rows a cell spans are kept on one page when they number at most this many
PAGE_H_PT = 757.0            # A4 height minus the @page margins (297 - 14 - 16 mm), in points
PAGE_W_PT = 521.6            # A4 width minus the side margins (210 - 13 - 13 mm)
COL_W_PT = (PAGE_W_PT - 16.5) / 2   # one column: the 22 px gap is 16.5 pt
CHAR_PT = 3.4                # mean width of a character of 8 pt Times (about 3.0 measured on a proof page)
LINE_PT = 10.8               # one line of 8 pt at line-height 1.35
CELL_PAD_CH = 2.5            # a cell's padding and borders, in characters
ROW_PAD_PT = 3.5             # a row's padding and borders (rows of one line measured 14 pt on a proof page)
WRAP_WASTE = 1.15            # words wrap, so a line holds fewer characters than its width
WIDE_FIT = 0.6
COLUMN_FIT = 0.85
BREAKOUT_OPEN, BREAKOUT_CLOSE = "<!--cr-full-width-->", "<!--cr-/full-width-->"
DASHES = ("\u2012", "\u2013", "\u2014", "\u2015", "\u2e3a", "\u2e3b")
KEY = re.compile(r"\[\[([A-Za-z0-9_.]+)\]\]")
LEFTOVER = re.compile(r"\[\[([^\[\]]*)\]\]")
REF = re.compile(r"\[\[REF:([a-z0-9_,\s]+)\]\]")
# The night ran with --d-tier2 (notes/decisions.md, D17): block D, the six ablations of the main tier, opened tier
# 2 after the dev opening. Checked against the night's queue (results/night/*/queue.json) whenever one is there.
NIGHT_D_TIER2 = True

# Public dataset facts for Table 1 (each dataset's own release).
LICENSES = {"squad2": "CC BY-SA 4.0", "e2e": "CC BY-SA 4.0", "banking77": "CC BY 4.0", "cord": "CC BY 4.0"}
# The guards before a rule is staged, and the single setting each ablation turns off (Table 3).
GUARDS = (("quote check", "a fault whose quote is not found in the shown input acts", "QUOTE_CHECK"),
          ("revolt guard", "one verdict covering too large a share of a field's critiques acts", "REVOLT_GUARD"),
          ("re-verification", "changed outputs are kept without a new critique", "REVERIFY"),
          ("second read", "no agreement classes and no vetoes", "SECOND_ANSWER"))
CHECK_SETTING = {"recurrence": "MIN_SUPPORT", "disc_test": "DISC_TEST", "kind": "ACT_ON_SUPPORT",
                 "floor": "COVERAGE_FLOOR"}
# A check no condition removes but one makes stricter: (setting, what that condition does instead).
CHECK_STRICTER = {"breaks": ("BREAK_ALLOWANCE", "allows no break")}
# The design ids the tests name (F05, G11, M6, N2, E1; any case, so test_presence_word_bounded_f22 names F22). An id
# stands alone: a letter or digit next to it ("e2e", "1e9") makes it no id, and F needs two digits, so the freeze
# layers F1 to F3 are none. notes/test-ids.md says what each id stands for.
DESIGN_ID = re.compile(r"(?<![A-Za-z0-9])(F[0-9]{2}|[GMNE][0-9]{1,2})(?![A-Za-z0-9])", re.I)
DESIGN_RANGE = re.compile(r"(?<![A-Za-z0-9])([FGMNE])([0-9]{1,2}) to \1([0-9]{1,2})(?![A-Za-z0-9])", re.I)
TEST_IDS = ROOT / "notes" / "test-ids.md"


def fix_ids(text: str) -> set[str]:
    """The design ids a text names, in upper case, with "F05 to F07" read as F05, F06, F07."""
    ids = {m.upper() for m in DESIGN_ID.findall(text)}
    for prefix, lo, hi in DESIGN_RANGE.findall(text):
        prefix = prefix.upper()
        if prefix == "F" and (len(lo) != 2 or len(hi) != 2):
            continue                # "F1 to F3" names the three freezes; a design id is F and two digits
        width = 2 if prefix == "F" else 1
        ids |= {f"{prefix}{i:0{width}d}" for i in range(int(lo), int(hi) + 1)}
    return ids


class BuildError(Exception):
    """The build cannot go on (a missing reference, a dash, a leak check that failed)."""


# --------------------------------------------------------------------------- small helpers

def esc(s: Any) -> str:
    return html.escape(str(s), quote=False)


def roman(n: int) -> str:
    out = ""
    for v, r in ((50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out, n = out + r, n - v
    return out


def pct(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


FIGDATA_FORMAT = "checked-reasons/figdata/1"


def figdata_doc(name: str) -> dict[str, Any] | None:
    """results/figdata/<name>.json as scripts/make_figdata.py writes it (its header, "rows" and any other part, such
    as the funnel's "totals"), or None when the file is not there yet. A file of another format stops the build."""
    path = Path(config.RESULTS_DIR) / "figdata" / f"{name}.json"
    if not path.is_file():
        return None
    data = read_json(path)
    if isinstance(data, list):
        return {"rows": data}
    if not isinstance(data, dict) or data.get("format", FIGDATA_FORMAT) != FIGDATA_FORMAT:
        raise BuildError(f"results/figdata/{name}.json is not a {FIGDATA_FORMAT} file")
    return data


def figdata(name: str) -> list[dict[str, Any]] | None:
    """The rows of results/figdata/<name>.json, or None when the file is not there yet."""
    doc = figdata_doc(name)
    return None if doc is None else [dict(r) for r in doc.get("rows") or []]


class Raw(str):
    """Table cell text that is already HTML."""


class Cell:
    """A table cell with options: the rows it spans and a class (prose, code, wrap). Its content is text, or Raw."""

    __slots__ = ("content", "rowspan", "cls")

    def __init__(self, content: Any, *, rowspan: int = 1, cls: str = "") -> None:
        self.content, self.rowspan, self.cls = content, max(1, int(rowspan)), cls


def breakable(text: Any) -> Raw:
    """An identifier (a test name, a verdict key) with a break chance after each _ . : /, so a narrow column breaks
    it there and never inside a word."""
    return Raw(re.sub(r"([_.:/]+)", r"\1<wbr>", esc(text)))


def hash_html(h: str) -> str:
    """A sha256 in a code span, with a break chance every 16 characters."""
    return "<code>" + "<wbr>".join(esc(h[i:i + 16]) for i in range(0, len(h), 16)) + "</code>"


def _grid(rows: Sequence[Sequence[Any]]) -> list[list[tuple[int, Cell]]]:
    """Each row's cells with the column each starts in, cells spanning rows from above skipped."""
    out: list[list[tuple[int, Cell]]] = []
    taken: dict[int, int] = {}                      # column -> rows below this one it is still taken for
    for r in rows:
        placed: list[tuple[int, Cell]] = []
        col = 0
        for c in r:
            while taken.get(col, 0) > 0:
                col += 1
            placed.append((col, c if isinstance(c, Cell) else Cell(c)))
            col += 1
        out.append(placed)
        taken = {k: v - 1 for k, v in taken.items() if v > 1}
        taken.update({p: c.rowspan - 1 for p, c in placed if c.rowspan > 1})
    return out


def _cell_lines(content: Any) -> list[str]:
    """The text lines of a cell (HTML line breaks kept, tags dropped), with U+200B where a <wbr> was."""
    s = str(content) if isinstance(content, Raw) else esc(content)
    s = re.sub(r"<br\s*/?>", "\n", s)
    s = s.replace("<wbr>", "\u200b")
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return s.split("\n")


def estimate_height(head: Sequence[str], grid: Sequence[Sequence[tuple[int, Cell]]], width_pt: float) -> float:
    """A rough height in points of a table set at `width_pt`: column widths shared as an automatic table layout
    shares them (each column between its longest word and its longest line), then each row as tall as its tallest
    cell. Used only to choose where a table goes, never to draw it."""
    n = len(head)
    longest = [len(h) for h in head]
    word = [max((len(w) for w in re.split(r"[\s\u200b]+", h) if w), default=1) for h in head]
    for row in grid:
        for col, cell in row:
            if col >= n:
                continue
            for line in _cell_lines(cell.content):
                longest[col] = max(longest[col], len(line))
                word[col] = max([word[col]] + [len(w) for w in re.split(r"[\s\u200b]+", line) if w])
    avail = width_pt / CHAR_PT - CELL_PAD_CH * n
    lo, hi = [w + 0.0 for w in word], [max(m, w) + 0.0 for m, w in zip(longest, word)]
    if sum(hi) <= avail:
        widths = [h * avail / max(sum(hi), 1.0) for h in hi]
    elif sum(lo) >= avail:
        widths = [w * avail / max(sum(lo), 1.0) for w in lo]
    else:
        share = (avail - sum(lo)) / (sum(hi) - sum(lo))
        widths = [a + (b - a) * share for a, b in zip(lo, hi)]

    def lines(content: Any, col: int) -> int:
        w = max(widths[col] if col < n else avail, 1.0)
        return sum(1 if len(line) <= w else math.ceil(len(line) * WRAP_WASTE / w) for line in _cell_lines(content))

    head_lines = max(lines(h, i) for i, h in enumerate(head))
    per_row = [max([1] + [lines(c.content, col) for col, c in row if c.rowspan == 1]) for row in grid]
    for r, row in enumerate(grid):
        for col, c in row:
            if c.rowspan > 1:
                span = list(range(r, min(r + c.rowspan, len(grid))))
                need = lines(c.content, col) - sum(per_row[i] for i in span)
                if need > 0:
                    per_row[span[-1]] += need
    caption = 2 * LINE_PT + 6
    return caption + head_lines * LINE_PT + ROW_PAD_PT + sum(k * LINE_PT + ROW_PAD_PT for k in per_row)


def row_groups(grid: Sequence[Sequence[tuple[int, Cell]]]) -> list[tuple[int, int]]:
    """The runs of rows that cells spanning rows tie together, as (first, last) row indexes in order; overlapping
    spans make one run."""
    spans = sorted((r, min(r + c.rowspan, len(grid)) - 1) for r, row in enumerate(grid) for _, c in row
                   if c.rowspan > 1)
    out: list[tuple[int, int]] = []
    for a, b in spans:
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def tbodies(rows: Sequence[str], grid: Sequence[Sequence[tuple[int, Cell]]], tall: Sequence[bool]) -> str:
    """The table body: one <tbody>, except that the rows a cell spans go in a <tbody class="keep"> of their own,
    which style.css keeps on one page, so a page break never leaves a spanned cell's later rows with empty cells
    under the next page's header. A run longer than KEEP_GROUP_ROWS rows, or with a tall row, may break."""
    parts: list[tuple[str, list[str]]] = []

    def add(cls: str, chunk: Sequence[str]) -> None:
        if not chunk:
            return
        if parts and not cls and not parts[-1][0]:
            parts[-1][1].extend(chunk)
        else:
            parts.append((cls, list(chunk)))

    start = 0
    for a, b in row_groups(grid):
        add("", rows[start:a])
        keep = b - a + 1 <= KEEP_GROUP_ROWS and not any(tall[a:b + 1])
        add("keep" if keep else "", rows[a:b + 1])
        start = b + 1
    add("", rows[start:])
    if not parts:
        return "<tbody></tbody>"
    return "".join(("<tbody class=\"keep\">" if cls else "<tbody>") + "".join(chunk) + "</tbody>"
                   for cls, chunk in parts)


def placement(head: Sequence[str], grid: Sequence[Sequence[tuple[int, Cell]]], wide: bool) -> str:
    """Where a table goes: "wide" (spans both columns, kept whole), "full" (outside the columns, may break across
    pages), "" (in its column, kept whole) or "long" (in its column, may break)."""
    if wide:
        return "wide" if estimate_height(head, grid, PAGE_W_PT) <= WIDE_FIT * PAGE_H_PT else "full"
    if len(grid) > WIDE_MAX_ROWS or estimate_height(head, grid, COL_W_PT) > COLUMN_FIT * PAGE_H_PT:
        return "long"
    return ""


def table(key: str, caption: str, head: Sequence[str], rows: Iterable[Sequence[Any]], *, wide: bool = False,
          num_cols: Sequence[int] = (), note: str = "", prose_cols: Sequence[int] = (),
          code_cols: Sequence[int] = (), prose_all: bool = False) -> str:
    """An IEEE-style table; its number is filled later from [[TN_<key>]]. Its header row is a <thead>, so it
    repeats after a page break. A cell may be a Cell (rows spanned, a class); columns are counted as drawn, so a
    cell spanned from the row above takes its column. num_cols are right-aligned, prose_cols may hyphenate (with
    prose_all, every column but the first, the cells left plain), and the text of code_cols (identifiers) breaks
    only after _ . : /."""
    grid = _grid(list(rows))
    where = placement(head, grid, wide)
    cls = "table-wrap" + (f" {where}" if where else "")
    th = "".join(f"<th>{esc(h)}</th>" for h in head)
    body, tall_rows = [], []
    for row in grid:
        cells = []
        for col, c in row:
            classes = [k for k in (c.cls,) if k]
            if col in num_cols:
                classes.append("num")
            if col in prose_cols:
                classes.append("prose")
            content = c.content
            if col in code_cols and not isinstance(content, Raw):
                content = breakable(content)
                classes.append("code")
            attrs = (f' rowspan="{c.rowspan}"' if c.rowspan > 1 else "") + (
                f' class="{" ".join(classes)}"' if classes else "")
            cells.append(f"<td{attrs}>{content if isinstance(content, Raw) else esc(content)}</td>")
        # a row is kept whole across a page break (style.css), unless one of its cells is long enough to fill
        # much of a page (a 77-label instruction): such a row may break, or it would leave a page blank
        tall = max((len(re.sub(r"<[^>]+>", "", str(c.content))) for _, c in row), default=0) > TALL_ROW_CHARS
        body.append(("<tr class=\"tall\">" if tall else "<tr>") + "".join(cells) + "</tr>")
        tall_rows.append(tall)
    tail = f'<p class="note">{note}</p>' if note else ""
    out = (f'<div class="{cls}"><p class="table-caption">Table [[TN_{key}]]. {caption}</p>'
           f'<table class="ieee-table{" prose" if prose_all else ""}"><thead><tr>{th}</tr></thead>'
           f'{tbodies(body, grid, tall_rows)}</table>'
           f'{tail}</div>')
    return f"{BREAKOUT_OPEN}{out}{BREAKOUT_CLOSE}" if where == "full" else out


def _num(v: float, digits: int, commas: bool = False) -> str:
    """v with `digits` decimals (ASCII minus sign); a value that rounds to zero has no sign."""
    s = f"{v:,.{digits}f}" if commas else f"{v:.{digits}f}"
    return s[1:] if s.startswith("-") and float(s.replace(",", "")) == 0 else s


def interval(x: float | None, lo: float | None, hi: float | None, scale: float = 100, digits: int = 1) -> str:
    """A value on the 0 to 1 scale in points (scale 100) with its interval: "12.3 [10.1, 14.5]"."""
    if x is None:
        return "n/a"
    s = _num(scale * x, digits)
    if lo is not None and hi is not None:
        s += f" [{_num(scale * lo, digits)}, {_num(scale * hi, digits)}]"
    return s


# --------------------------------------------------------------------------- cells of the results tables

NOT_RUN = "not run"
# results/figdata rows that a planned comparison could not fill carry "reason": "<job id>: <status>, <reason>"
REASON_JOB = re.compile(r"^([A-Za-z0-9_.+-]+): (.+)$")


def p_text(p: float | None) -> str:
    """A p value in a table: three significant digits, "<0.001" below 0.001."""
    if p is None:
        return "n/a"
    return "<0.001" if float(p) < 0.001 else f"{float(p):.3g}"


def count(v: Any) -> str:
    return "n/a" if v is None else f"{int(v):,}"


def k_of_n(k: Any, n: Any) -> str:
    return "n/a" if k is None or n is None else f"{int(k):,} of {int(n):,}"


def count_num(v: float) -> str:
    """A count or a bootstrap bound of a count: whole numbers as integers, others with one decimal."""
    v = float(v)
    return f"{int(v):,}" if v.is_integer() else _num(v, 1, commas=True)


def count_interval(x: float | None, lo: float | None, hi: float | None) -> str:
    if x is None:
        return "n/a"
    return count_num(x) + (f" [{count_num(lo)}, {count_num(hi)}]" if lo is not None and hi is not None else "")


def share_interval(k: Any, n: Any, lo: float | None, hi: float | None) -> str:
    """k of n as a percent with its interval (lo, hi on the 0 to 1 scale)."""
    if not n or k is None:
        return "n/a"
    return interval(int(k) / int(n), lo, hi)


def share_pct(x: float | None) -> str:
    return "n/a" if x is None else _num(100 * float(x), 1)


class NotRun:
    """The reasons behind the "not run" cells of one table, for its note. A reason that names a job ("<job id>:
    <status>, <reason>", as scripts/make_figdata.py writes it) is grouped with the other jobs that share its
    status and reason."""

    def __init__(self) -> None:
        self.by: dict[str, list[str]] = {}

    def add(self, reason: Any) -> str:
        text = " ".join(str(reason or "no reason recorded").split()).rstrip(".")
        m = REASON_JOB.match(text)
        job, why = (m.group(1), m.group(2)) if m else ("", text)
        jobs = self.by.setdefault(why, [])
        if job and job not in jobs:
            jobs.append(job)
        return NOT_RUN

    def note(self) -> str:
        """HTML: "Not run: job, job (status, reason); other reason." or ""."""
        if not self.by:
            return ""
        parts = [(", ".join(breakable(j) for j in jobs) + f" ({esc(why)})") if jobs else esc(why)
                 for why, jobs in self.by.items()]
        return "Not run: " + "; ".join(parts) + "."


def join_notes(*notes: str) -> str:
    return " ".join(n for n in notes if n)


PARTIAL = "partial: a fold or task it pools did not run"


def partial(r: Mapping[str, Any] | None) -> bool:
    """True for a row that scripts/make_figdata.py marks "complete": false: a pooled row that misses a fold, or a
    row for all tasks that misses a task. Its numbers stand on part of the plan, so no table or figure shows them
    as the pooled number."""
    return r is not None and r.get("complete") is False


def row_missing(r: Mapping[str, Any] | None, nr: NotRun, *, need: str = "n") -> bool:
    """True when a figdata row cannot fill its cells: absent, with nothing behind it (`need` is 0 or null), or
    partial (see partial()). A row's reason goes to the note either way, so a row for all tasks that stands on
    the open tasks still names a task the room gate closed."""
    if r is None:
        return True
    if r.get("reason") is not None:
        nr.add(r["reason"])
    if not r.get(need):
        if r.get("reason") is None:
            nr.add("nothing behind it (0 of 0)")
        return True
    if partial(r):
        if r.get("reason") is None:
            nr.add(PARTIAL)
        return True
    return False


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_script_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- values from the repository

def settings_values() -> dict[str, str]:
    """[[CFG_<NAME>]] for every setting the text names, with percent forms where the text uses them."""
    vals: dict[str, str] = {}
    for name in ("MIN_SUPPORT", "DISC_TARGETS", "DISC_CONTROLS", "ROUNDS", "QUOTE_MAX_WORDS",
                 "WHOLE_INPUT_MAX_CHARS", "WINDOW_BEFORE", "WINDOW_AFTER", "PEERS", "CONFIRM_MIN_WORDS",
                 "RETRIEVE_K", "CHUNK_CHARS", "SEED", "TASK_MODEL", "CRITIC_MODEL", "CONFIRM_MODEL",
                 "INDUCER_MODEL", "SECOND_MODEL", "CONTRADICTION_MODEL", "REFLECT_MODEL", "STRONG_CRITIC_MODEL",
                 "TEMPERATURE", "BREAK_ALLOWANCE", "LENGTH_RETRY_FACTOR"):
        vals[f"CFG_{name}"] = str(getattr(config, name))
    for name in ("HIT_RATE", "COVERAGE_FLOOR", "MAX_COLUMN_REVOLT", "PRESENCE_SHARE", "SAME_JACCARD"):
        vals[f"CFG_{name}"] = str(getattr(config, name))
        vals[f"CFG_{name}_PCT"] = pct(getattr(config, name))
    vals["CFG_RESTORATION_MIN_DAMAGE_PTS"] = f"{100 * config.RESTORATION_MIN_DAMAGE:.0f}"
    for name in ("BOOTSTRAP_RESAMPLES", "ROOM_SAMPLE", "SMOKE_ITEMS", "REFLECT_ROUNDS", "REFLECT_MINIBATCHES",
                 "REFLECT_MINIBATCH_SIZE", "OLLAMA_VERSION"):
        vals[f"CFG_{name}"] = f"{getattr(config, name):,}" if isinstance(getattr(config, name), int) else str(
            getattr(config, name))
    vals["CFG_HARM_MAX_SHARE_PCT"] = pct(config.HARM_MAX_SHARE)
    by_gate: dict[tuple[str, float], list[str]] = {}
    for t in TASK_ORDER:
        unit, share = config.ROOM_GATE[t]
        by_gate.setdefault((unit, share), []).append(t)
    gates = [f"{pct(share, 1).replace('.0%', '%')} of {unit} ({', '.join(ts)})"
             for (unit, share), ts in by_gate.items()]
    vals["ROOM_GATE_TEXT"] = ", ".join(gates[:-1]) + (" or " if len(gates) > 1 else "") + gates[-1]
    vals["CFG_MAX_FALSE_FIRE_PCT"] = pct(config.MAX_FALSE_FIRE)
    for name in config.names():                     # every other setting, by the same rules (never overwriting)
        for k, v in _setting_keys(name, getattr(config, name)).items():
            vals.setdefault(k, v)
    env = config.EXPERIMENT_GATEWAY_ENV             # the context size the experiment gateway asks for
    vals["CFG_NUM_CTX"] = str(env["GATEWISE_DEFAULT_NUM_CTX"])
    for model, ctx in json.loads(env.get("GATEWISE_NUM_CTX") or "{}").items():
        vals[f"CFG_NUM_CTX_{_key_part(model)}"] = str(ctx)
    return vals


SKIPPED_SETTINGS = ("RUN_ID", "GATEWAY_URL", "EXPERIMENT_GATEWAY_URL", "EXPERIMENT_GATEWAY_ENV", "CALL_LOG")


def _key_part(text: Any) -> str:
    """A model tag or a task id as part of a key: qwen2.5:1.5b is QWEN2_5_1_5B."""
    return re.sub(r"[^A-Z0-9]+", "_", str(text).upper()).strip("_")


def _setting_text(v: Any) -> str:
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, int):
        return f"{v:,}" if abs(v) >= 10000 else str(v)
    if v is None:
        return "none"
    if isinstance(v, (tuple, list)):
        return ", ".join(_setting_text(x) for x in v)
    return str(v)


def pct_exact(x: float) -> str:
    """A share as a percent with no rounding a reader could miss: 0.035 is 3.5%, 0.34 is 34%."""
    return f"{100 * x:.2f}".rstrip("0").rstrip(".") + "%"


def _setting_keys(name: str, v: Any) -> dict[str, str]:
    """[[CFG_<NAME>]] of one setting (switches read on or off), a _PCT form for a share, and one key per entry
    of a mapping ([[CFG_TASK_MAX_TOKENS_SQUAD2]], [[CFG_ROOM_GATE_CORD_PCT]]). Paths, the run id and the gateway
    addresses have none."""
    if name in SKIPPED_SETTINGS or isinstance(v, Path) or callable(v):
        return {}
    out: dict[str, str] = {}
    if isinstance(v, Mapping):
        for k, x in v.items():
            if isinstance(x, (tuple, list)) and len(x) == 2 and isinstance(x[1], float):    # ROOM_GATE
                out[f"CFG_{name}_{_key_part(k)}_UNIT"] = str(x[0])
                out[f"CFG_{name}_{_key_part(k)}_PCT"] = pct_exact(x[1])
            else:
                out[f"CFG_{name}_{_key_part(k)}"] = _setting_text(x)
        return out
    out[f"CFG_{name}"] = _setting_text(v)
    if isinstance(v, float) and 0 <= v <= 1 and "TEMPERATURE" not in name:
        out[f"CFG_{name}_PCT"] = pct_exact(v)
    return out


# Constants of the method's modules that the text may name (each module's own value, read at build time).
MODULE_CONSTANTS = (("STEM_CHARS", evidence, "STEM_CHARS"), ("NOTE_MAX_CHARS", critic, "NOTE_MAX_CHARS"),
                    ("WITNESS_MAX_CHOICES", critic, "WITNESS_MAX_CHOICES"),
                    ("WIDEN_MAX_CHARS", critic, "WIDEN_MAX_CHARS"),
                    ("RETRIEVE_MIN_TOKEN_CHARS", retrieve, "MIN_TOKEN_CHARS"),
                    ("EDGE_SNAP_CHARS", retrieve, "EDGE_SNAP_CHARS"),
                    ("REFLECT_VALUE_CHARS", reflect, "VALUE_CHARS"), ("REFLECT_EDGE_CHARS", reflect, "EDGE_CHARS"))


def module_values() -> dict[str, str]:
    """[[CFG_<NAME>]] of the module constants in MODULE_CONSTANTS. A name config.py also has stops the build."""
    out = {}
    for key, mod, attr in MODULE_CONSTANTS:
        if hasattr(config, key):
            raise BuildError(f"CFG_{key} would name both a setting and {mod.__name__}.{attr}")
        out[f"CFG_{key}"] = _setting_text(getattr(mod, attr))
    return out


def script_constants(name: str, wanted: Sequence[str]) -> dict[str, Any]:
    """Module-level literals of scripts/<name>.py, read from its source with ast (the script is never run)."""
    path = ROOT / "scripts" / f"{name}.py"
    if not path.is_file():
        return {}
    out: dict[str, Any] = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in wanted:
                try:
                    out[node.targets[0].id] = ast.literal_eval(node.value)
                except ValueError:
                    continue
    return out


NIGHT_NAMES = ("TASKS", "VARIANTS", "MAIN_FOLDS", "TIER2_FOLD", "ABLATIONS", "ABL_TASKS_MAIN",
               "HELDOUT_SUBSAMPLE", "SUBSAMPLE_DEFAULT", "R0_CRITIC_CALLS", "R0_SECOND_CALLS", "STOP_AT")


def night_constants() -> dict[str, Any]:
    return script_constants("run_night", NIGHT_NAMES)


def join_and(items: Sequence[str], word: str = "and") -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {word} " + items[-1]


def night_values() -> dict[str, str]:
    """The night queue's constants: [[N_HELDOUT_SUBSAMPLE_<TASK>]] (the held-out subsample of the ablations and
    the later conditions), [[HELDOUT_SUBSAMPLE_TEXT]], [[N_SUBSAMPLE_DEFAULT]], [[N_ABLATIONS]],
    [[ABLATIONS_TEXT]], [[ABL_TASKS_MAIN_TEXT]] (the tasks of block D), [[N_R0_CRITIC_CALLS]],
    [[N_R0_SECOND_CALLS]], [[N_R0_TASK_CALLS]], [[NIGHT_STOP_AT]], and [[SUBSAMPLE_CONDITIONS_TEXT]] (the
    conditions whose held-out runs score the subsample)."""
    rn = night_constants()
    out: dict[str, str] = {}
    sub = rn.get("HELDOUT_SUBSAMPLE") or {}
    for t in TASK_ORDER:
        if t in sub:
            out[f"N_HELDOUT_SUBSAMPLE_{_key_part(t)}"] = str(sub[t])
    if all(t in sub for t in TASK_ORDER):
        out["HELDOUT_SUBSAMPLE_TEXT"] = join_and([f"{sub[TASK_ORDER[0]]} items of {TASK_ORDER[0]}"]
                                                 + [f"{sub[t]} of {t}" for t in TASK_ORDER[1:]])
    for name, key in (("SUBSAMPLE_DEFAULT", "N_SUBSAMPLE_DEFAULT"), ("R0_CRITIC_CALLS", "N_R0_CRITIC_CALLS"),
                      ("R0_SECOND_CALLS", "N_R0_SECOND_CALLS"), ("STOP_AT", "NIGHT_STOP_AT")):
        if name in rn:
            out[key] = str(rn[name])
    if "ABLATIONS" in rn:
        out["N_ABLATIONS"] = str(len(rn["ABLATIONS"]))
        out["ABLATIONS_TEXT"] = join_and(list(rn["ABLATIONS"]))
    if "ABL_TASKS_MAIN" in rn:
        out["ABL_TASKS_MAIN_TEXT"] = join_and(list(rn["ABL_TASKS_MAIN"]))
    r0 = script_constants("run_task_passes", ("R0_CALLS",))
    if "R0_CALLS" in r0:
        out["N_R0_TASK_CALLS"] = str(r0["R0_CALLS"])
    runs = night_runs()
    if runs is not None:
        names = [c for c in condition_ids() if any(r.cid == c and r.sub for r in runs)]
        out["SUBSAMPLE_CONDITIONS_TEXT"] = join_and(names)
    return out


def split_values() -> dict[str, str]:
    """From data/splits.json, its fold structure and long_inputs only: [[N_SPLIT_<TASK>_<SPLIT>]] (items per
    split), [[N_LONG_DEV]] (inputs longer than WHOLE_INPUT_MAX_CHARS in the dev folds of every task),
    [[N_LONG_SMOKE_ROOM]], [[N_LONG_HELDOUT]], [[N_LONG_HELDOUT_<TASK>]] and [[LONG_HELDOUT_TASKS_TEXT]]. The
    split file's threshold must be the setting."""
    path = Path(config.DATA_DIR) / "splits.json"
    if not path.is_file():
        return {}
    tasks = read_json(path).get("tasks", {})
    out: dict[str, str] = {}
    dev = smoke_room = held = 0
    held_tasks = []
    for t in TASK_ORDER:
        entry = tasks.get(t) or {}
        for split, n in (entry.get("sizes") or {}).items():
            out[f"N_SPLIT_{_key_part(t)}_{_key_part(split)}"] = str(n)
        li = entry.get("long_inputs")
        if not isinstance(li, Mapping):
            continue
        if li.get("threshold_chars") != config.WHOLE_INPUT_MAX_CHARS:
            raise BuildError(f"data/splits.json counts long inputs of {t} over {li.get('threshold_chars')} "
                             f"characters, not WHOLE_INPUT_MAX_CHARS ({config.WHOLE_INPUT_MAX_CHARS})")
        dev += sum(int(li.get(k, 0)) for k in ("fold1", "fold2", "fold3"))
        smoke_room += sum(int(li.get(k, 0)) for k in ("smoke", "room"))
        h = int(li.get("heldout", 0))
        held += h
        out[f"N_LONG_HELDOUT_{_key_part(t)}"] = str(h)
        if h:
            held_tasks.append(t)
    out.update({"N_LONG_DEV": str(dev), "N_LONG_SMOKE_ROOM": str(smoke_room), "N_LONG_HELDOUT": str(held),
                "LONG_HELDOUT_TASKS_TEXT": join_and(held_tasks) or "none"})
    return out


def spec_values() -> dict[str, str]:
    """From the task specs: [[N_FIELDS_<TASK>]], [[N_CHOICES_<TASK>_<FIELD>]] (allowed values of a closed field),
    [[N_MAX_WORDS_<TASK>_<FIELD>]], [[N_PLACEBO_WORDS_<TASK>]] and [[PLACEBO_WORDS_TEXT]] (the placebo lengths in
    words, counted as the spec test counts them)."""
    out: dict[str, str] = {}
    lengths = []
    for t, s in task_specs().items():
        out[f"N_FIELDS_{_key_part(t)}"] = str(len(s["fields"]))
        for f in s["fields"]:
            if f.get("choices"):
                out[f"N_CHOICES_{_key_part(t)}_{_key_part(f['name'])}"] = str(len(f["choices"]))
            if f.get("max_words"):
                out[f"N_MAX_WORDS_{_key_part(t)}_{_key_part(f['name'])}"] = str(f["max_words"])
        n = len(str(s["placebo"]).split())
        out[f"N_PLACEBO_WORDS_{_key_part(t)}"] = str(n)
        lengths.append(n)
    out["PLACEBO_WORDS_TEXT"] = join_and([str(n) for n in sorted(set(lengths))], "or")
    return out


def env_values() -> dict[str, str]:
    """The runtime pinned in F1 (results/frozen/F1.json, read only): [[ENV_OLLAMA_VERSION]],
    [[ENV_FLASH_ATTENTION]], [[ENV_KV_CACHE_TYPE]], [[ENV_NUM_CTX]] and [[ENV_NUM_CTX_STRONG]] (the context sizes
    the gateway asked for), and per model role (TASK, CRITIC, STRONG: the tier-3 critic) [[ENV_<ROLE>_MODEL]],
    [[ENV_<ROLE>_QUANT]], [[ENV_<ROLE>_PARAMS]], [[ENV_<ROLE>_FORMAT]], [[ENV_<ROLE>_SIZE_GB]] and
    [[ENV_<ROLE>_DIGEST]] (the first 12 characters). Then the machine the paper is built on, which ran the
    experiment: [[ENV_CHIP]], [[ENV_MEMORY_GB]], [[ENV_CPU_CORES]]."""
    out: dict[str, str] = {}
    path = Path(config.FROZEN_DIR) / "F1.json"
    if path.is_file():
        f1 = read_json(path)
        env = f1.get("environment") or {}
        ollama = env.get("ollama") or {}
        if ollama.get("version"):
            out["ENV_OLLAMA_VERSION"] = str(ollama["version"])
        service = (env.get("ollama_service") or {}).get("env") or {}
        if "OLLAMA_FLASH_ATTENTION" in service:
            out["ENV_FLASH_ATTENTION"] = "on" if str(service["OLLAMA_FLASH_ATTENTION"]) == "1" else "off"
        if "OLLAMA_KV_CACHE_TYPE" in service:
            out["ENV_KV_CACHE_TYPE"] = str(service["OLLAMA_KV_CACHE_TYPE"])
        gw = (f1.get("settings") or {}).get("gateway_env") or {}
        if gw.get("GATEWISE_DEFAULT_NUM_CTX"):
            out["ENV_NUM_CTX"] = str(gw["GATEWISE_DEFAULT_NUM_CTX"])
        strong = json.loads(gw.get("GATEWISE_NUM_CTX") or "{}").get(config.STRONG_CRITIC_MODEL)
        if strong:
            out["ENV_NUM_CTX_STRONG"] = str(strong)
        models = ollama.get("models") or {}
        for role, tag in (("TASK", config.TASK_MODEL), ("CRITIC", config.CRITIC_MODEL),
                          ("STRONG", config.STRONG_CRITIC_MODEL)):
            m = models.get(tag)
            if not m:
                continue
            d = m.get("details") or {}
            out[f"ENV_{role}_MODEL"] = tag
            out[f"ENV_{role}_QUANT"] = str(d.get("quantization_level", ""))
            out[f"ENV_{role}_PARAMS"] = str(d.get("parameter_size", ""))
            out[f"ENV_{role}_FORMAT"] = str(d.get("format", ""))
            if m.get("size"):
                out[f"ENV_{role}_SIZE_GB"] = f"{int(m['size']) / 1e9:.1f}"
            out[f"ENV_{role}_DIGEST"] = str(m.get("digest", ""))[:12]
    out.update(machine_values())
    return out


def machine_values() -> dict[str, str]:
    """The build machine's chip, memory and cores (macOS sysctl); nothing elsewhere."""
    if sys.platform != "darwin":
        return {}
    out = {}
    for key, name in (("ENV_CHIP", "machdep.cpu.brand_string"), ("ENV_MEMORY_GB", "hw.memsize"),
                      ("ENV_CPU_CORES", "hw.ncpu")):
        try:
            r = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        v = r.stdout.strip()
        if r.returncode == 0 and v:
            out[key] = f"{int(v) / 2 ** 30:.0f}" if key == "ENV_MEMORY_GB" else v
    return out


def condition_ids() -> list[str]:
    return [c["id"] for c in read_json(config.TASKS_DIR / "conditions.json")["conditions"]]


def count_values() -> dict[str, str]:
    """[[N_CONDITIONS]] counts the conditions with a runner (TT-repair, which has none, is left out);
    [[N_CONDITIONS_LISTED]] every condition of tasks/conditions.json; [[N_TIER1]] the conditions the night ran in
    tier 1."""
    rows = verdicts.table()
    conds = read_json(config.TASKS_DIR / "conditions.json")["conditions"]
    runs = night_runs()
    return {
        "N_VERDICTS": str(len(rows)),
        "N_CODE_VERDICTS": str(sum(1 for r in rows if r["settled_by"] == "code")),
        "N_TEMPLATES": str(len(instruct.TEMPLATES)),
        "N_CHECKS": str(len(KEEP_CHECKS)),
        "N_CONDITIONS": str(sum(1 for c in conds if c["loop"] != "test_time")),
        "N_CONDITIONS_LISTED": str(len(conds)),
        **({"N_TIER1": str(len({r.cid for r in runs if r.tier == 1 and r.cid in {c["id"] for c in conds}}))}
           if runs is not None else {}),
        "TEMPLATES_SHA8": instruct.template_sha256()[:8],
        "N_TASKS": str(len(TASK_ORDER)),
    }


def task_specs() -> dict[str, dict[str, Any]]:
    return {t: read_json(config.TASKS_DIR / f"{t}.json") for t in TASK_ORDER}


def split_sizes() -> dict[str, dict[str, int]]:
    path = Path(config.DATA_DIR) / "splits.json"
    if not path.is_file():
        return {}
    return {t: dict(v.get("sizes", {})) for t, v in read_json(path).get("tasks", {}).items()}


def field_groups(spec: Mapping[str, Any]) -> list[tuple[list[str], str, str, str]]:
    """The fields of a spec grouped by (value type, grounding, archetype), in spec order. The archetype is the
    field's declared one, else the default of its type and grounding (types.archetype_of)."""
    groups: dict[tuple[str, str, str], list[str]] = {}
    for f in spec["fields"]:
        arch = f.get("archetype") or derived_archetype(f["value_type"], f["grounding"])
        groups.setdefault((f["value_type"], f["grounding"], arch), []).append(f["name"])
    return [(names, vt, g, arch) for (vt, g, arch), names in groups.items()]


SPLIT_KEYS = ("smoke", "room", "fold1", "fold2", "fold3", "heldout")


def table_tasks() -> str | None:
    """Table 1, or None (a missing value) while data/splits.json lacks a size of some task. One row per group of
    fields with the same value type, grounding and archetype; the task's own cells span its groups."""
    specs, sizes = task_specs(), split_sizes()
    rows: list[list[Any]] = []
    for t in TASK_ORDER:
        s, z = specs[t], sizes.get(t, {})
        if any(not isinstance(z.get(k), int) for k in SPLIT_KEYS):
            return None
        size = (f"smoke {z['smoke']}, room {z['room']}, dev {z['fold1']} + {z['fold2']} + {z['fold3']}, "
                f"held-out {z['heldout']}")
        groups = field_groups(s)
        n = len(groups)
        for i, (names, vt, g, arch) in enumerate(groups):
            row: list[Any] = []
            if i == 0:
                row += [Cell(t, rowspan=n), Cell(s["task_type"], rowspan=n), Cell(", ".join(s["parts"]), rowspan=n)]
            row += [Cell(", ".join(names), cls="wrap"), f"{vt}, {g}", Cell(arch, cls="nowrap")]
            if i == 0:
                row += [Cell(size, rowspan=n), Cell(s["score"], rowspan=n),
                        Cell(LICENSES[t], rowspan=n, cls="nowrap")]     # CC BY-SA 4.0 on one line
            rows.append(row)
    return table("TASKS", "The four tasks: input parts; output fields with their value type, grounding and "
                 "archetype; items per split; score and license",
                 ("Task", "Type", "Input", "Fields", "Value type, grounding", "Archetype", "Items", "Score",
                  "License"), rows, wide=True, prose_cols=(1, 7), code_cols=(5,))


def shape_words(token: str) -> str:
    """A shape token of verdicts.APPLIES_TO in words: "span:quoted" is "quoted span", "list:label" is "list of
    labels", "list:span:quoted" is "list of quoted spans"."""
    parts = token.split(":")
    if parts[0] == "list" and len(parts) > 1:
        return f"list of {' '.join(parts[2:] + [parts[1]])}s"
    return " ".join(parts[1:] + parts[:1])


def _shape_order(token: str) -> tuple[int, int]:
    head = token.split(":")[0]
    return (VALUE_TYPES.index(head) if head in VALUE_TYPES else len(VALUE_TYPES), token.count(":"))


def applies_words(key: str) -> str:
    """Where a verdict applies, in words, as verdicts.applies() decides it: the outputs (filled or empty) and the
    value types; wrong_field needs a task of two or more fields; an empty output of a field that may not be empty
    gets not_in_vocabulary on a closed field and bad_format on any other."""
    v = verdicts.get(key)
    tokens = sorted(v.applies_to, key=_shape_order)
    shapes = ("any type" if set(tokens) == set(VALUE_TYPES)
              else join_and([shape_words(t) for t in tokens], "or"))
    if key == "ok":
        return f"any output, filled or empty, of {shapes}"
    if v.empty_only:
        return f"an empty output of {shapes}"
    text = f"a filled output of {shapes}"
    if key == "wrong_field":
        text += ", when the task has two or more fields"
    if key == "not_in_vocabulary":
        text += "; an empty output of a closed field that may not be empty"
    if key == "bad_format":
        text += "; an empty output of a field without allowed values that may not be empty"
    return text


def table_verdicts() -> str:
    rows = [(r["key"], r["kind"] or "none", r["settled_by"].replace("_", " "), applies_words(r["key"]),
             Cell(r["instruction"], cls="nowrap")) for r in verdicts.table()]   # require_support stays whole
    return table("VERDICTS", "The closed verdict list: the kind of each verdict, what settles it, the outputs it "
                 "applies to and the instruction kind a rule from it writes. A quoted value is one the task copies "
                 "from the input; a closed field has allowed values. Code settles implausible_value on a number "
                 "field with a declared range, the critic otherwise.",
                 ("Verdict", "Kind", "Settled by", "Applies to", "Instruction"), rows, wide=True,
                 prose_cols=(3,), code_cols=(0, 4))


def _ablation_of(setting: str) -> str:
    conds = read_json(config.TASKS_DIR / "conditions.json")["conditions"]
    hits = [c["id"] for c in conds if isinstance(c.get("overrides"), dict) and list(c["overrides"]) == [setting]]
    return ", ".join(hits) or "none"


def table_checks() -> str:
    rr = _load_script("report_reasons")
    def removed_in(name: str) -> str:
        if name in CHECK_SETTING:
            return _ablation_of(CHECK_SETTING[name])
        if name in CHECK_STRICTER:
            setting, what = CHECK_STRICTER[name]
            return f"none ({_ablation_of(setting)} {what})"
        return "none"

    rows = [(f"{kid} {name.replace('_', ' ')}", rr.CHECK_TEXT[name], removed_in(name))
            for kid, name in KEEP_CHECK_IDS.items()]
    rows += [(name, f"without it, {what}", _ablation_of(setting)) for name, what, setting in GUARDS]
    return table("CHECKS", "The keep checks K1 to K9, in the order they are applied, and the guards before them: "
                 "when each refuses, and the condition that removes it", ("Check", "Refuses when", "Removed in"),
                 rows, prose_all=True)


# --------------------------------------------------------------------------- the night's queue (Table 4)

class NightJob:
    """One run of the night's plan: a dev run ("dev"), its held-out run ("heldout"), a fixed prompt on the
    held-out set ("fixed"), or the fixed v0 run a task-model condition is paired with ("base")."""

    __slots__ = ("id", "tier", "block", "kind", "cid", "task", "variant", "fold", "sub")

    def __init__(self, id: str, tier: int, block: str, kind: str, cid: str, task: str, variant: str, fold: str,
                 sub: bool) -> None:
        self.id, self.tier, self.block, self.kind, self.cid = id, tier, block, kind, cid
        self.task, self.variant, self.fold, self.sub = task, variant, fold, sub


# The queue's jobs that are no condition's run: the shared passes and the seals.
NIGHT_SHARED = ("A0", "A1", "dev_seal", "dev_opening", "heldout_seal")


def night_plan(rn: Mapping[str, Any], conds: Sequence[Mapping[str, Any]], *, d_tier2: bool) -> list[NightJob]:
    """The runs of scripts/run_night.py's plan(), in its order, from the script's own constants. Written out
    here, never imported or run; night_runs() checks it against the queue the night wrote."""
    loop = {c["id"]: c["loop"] for c in conds}
    tasks, folds, f3 = list(rn["TASKS"]), list(rn["MAIN_FOLDS"]), rn["TIER2_FOLD"]
    variants, abl, abl_main = list(rn["VARIANTS"]), list(rn["ABLATIONS"]), list(rn["ABL_TASKS_MAIN"])
    jobs: list[NightJob] = []

    def pair(task: str, fold: str, variant: str, cid: str, tier: int, block: str, sub: bool = False) -> None:
        rid = f"{task}.{fold}.{variant}.{cid}"
        jobs.append(NightJob(rid, tier, block, "dev", cid, task, variant, fold, sub))
        if loop[cid] != "test_time":
            jobs.append(NightJob(rid + ".heldout", tier, block, "heldout", cid, task, variant, fold, sub))

    def fixed(task: str, variant: str, cid: str, tier: int, block: str, kind: str = "fixed", run_cid: str = "",
              sub: bool = False) -> None:
        jobs.append(NightJob(f"{task}.heldout.{variant}.{run_cid or cid}", tier, block, kind, cid, task, variant,
                             "", sub))

    def ablations(block: str, tier: int, task_list: Iterable[str], variant: str) -> None:
        for task in task_list:
            for cid in abl:
                pair(task, "fold1", variant, cid, tier, block, sub=True)

    for task in tasks:
        fixed(task, "natural", "BASE", 1, "A0")
        fixed(task, "planted", "BASE", 1, "A0")
        fixed(task, "natural", "PLACEBO", 1, "A0")
    for cid, block in (("CR", "B"), ("REFLECT", "C")):
        for fold in folds:
            for task in tasks:
                for variant in variants:
                    pair(task, fold, variant, cid, 1, block)
    main_abl = [t for t in abl_main if t in tasks]
    if not d_tier2:
        ablations("D", 1, main_abl, "planted")
    else:
        ablations("D", 2, main_abl, "planted")
    for task in tasks:
        pair(task, "fold1", "planted", "ORACLE", 2, "T2")
    for cid in ("CR", "REFLECT"):
        for task in tasks:
            for variant in variants:
                pair(task, f3, variant, cid, 2, "T2")
    ablations("T2", 2, [t for t in tasks if t not in abl_main], "planted")
    ablations("T2", 2, tasks, "natural")
    for task in tasks:
        pair(task, "fold1", "natural", "ORACLE", 2, "T2")
    for cid in ("CR-none", "REFLECT-raw", "CR-zerobreak"):
        for task in tasks:
            pair(task, "fold1", "planted", cid, 2, "T2")
    for task in tasks:
        fixed(task, "planted", "PLACEBO", 2, "T2")
    for cid in ("CR-noveto", "CR-nofloor"):
        for task in tasks:
            pair(task, "fold1", "planted", cid, 2, "T2", sub=True)
    for task in tasks:
        pair(task, "fold1", "planted", "CR-goldflags", 2, "T2")
    overrides = {c["id"]: c.get("overrides") or {} for c in conds}
    for cid in ("J1.5", "SELF8", "J32"):
        for task in tasks:
            if "TASK_MODEL" in overrides[cid]:
                fixed(task, "planted", cid, 3, "T3", kind="base", run_cid=f"BASE-{cid}", sub=True)
            pair(task, "fold1", "planted", cid, 3, "T3", sub=True)
    for task in tasks:
        pair(task, "fold1", "planted", "TT-repair", 3, "T3")
    return jobs


def night_queue() -> dict[str, Any] | None:
    """The latest night's queue (results/night/<night>/queue.json), read for its job ids and tiers only."""
    found = sorted((Path(config.RESULTS_DIR) / "night").glob("*/queue.json"))
    return read_json(found[-1]) if found else None


def night_runs() -> list[NightJob] | None:
    """The night's plan, or None without scripts/run_night.py's constants. When the night's queue is there, its
    job ids must be the plan's and the tier of every job it reached the plan's tier."""
    rn = night_constants()
    if any(k not in rn for k in NIGHT_NAMES):
        return None
    conds = read_json(config.TASKS_DIR / "conditions.json")["conditions"]
    jobs = night_plan(rn, conds, d_tier2=NIGHT_D_TIER2)
    q = night_queue()
    if q is not None:
        shared = set(NIGHT_SHARED) | {f"A0.{rn['TIER2_FOLD']}", f"A1.{rn['TIER2_FOLD']}"}
        planned = {j.id: j for j in jobs}
        order = set(q.get("order") or [])
        extra, lost = sorted(order - set(planned) - shared), sorted(set(planned) - order)
        if extra or lost:
            raise BuildError(f"the night's queue and the plan differ: in the queue only {extra[:5]}, in the plan "
                             f"only {lost[:5]}")
        wrong = [i for i, j in (q.get("jobs") or {}).items()
                 if i in planned and j.get("tier") is not None and int(j["tier"]) != planned[i].tier]
        if wrong:
            raise BuildError(f"the night's queue ran {wrong[:5]} in another tier than the plan says")
    return jobs


def _words_tasks(tasks: Sequence[str]) -> str:
    return "every task" if set(tasks) == set(TASK_ORDER) else join_and([t for t in TASK_ORDER if t in tasks])


def _words_folds(folds: Sequence[str]) -> str:
    nums = sorted(f.removeprefix("fold") for f in folds)
    return ("fold " if len(nums) == 1 else "folds ") + join_and(nums)


def _words_variants(variants: Sequence[str]) -> str:
    return "both variants" if set(variants) == set(VARIANTS) else join_and([v for v in VARIANTS if v in variants])


def _segments(jobs: Sequence[NightJob]) -> list[str]:
    """Runs of one condition and tier in words, in plan order: one segment per variant, fold and task product, the
    held-out subsample named once when every segment scores it."""
    groups: dict[tuple[str, str, bool], list[NightJob]] = {}
    for j in jobs:
        groups.setdefault((j.block, j.kind, j.sub), []).append(j)
    segs: list[tuple[str, bool, str]] = []          # (text, subsample, block)
    paired = ""
    for (block, kind, sub), js in groups.items():
        if kind == "base":
            paired = f"paired with BASE-{js[0].cid}: the v0 prompt on the same task model and held-out items"
            continue
        cells = {(j.variant, j.fold, j.task) for j in js}
        vs = list(dict.fromkeys(j.variant for j in js))
        fs = sorted({j.fold for j in js})
        ts = sorted({j.task for j in js}, key=TASK_ORDER.index)
        split = [(vs, js)] if len(cells) == len(vs) * len(fs) * len(ts) else [
            ([v], [j for j in js if j.variant == v]) for v in vs]
        for v, part in split:
            where = "held-out set" if kind == "fixed" else _words_folds(sorted({j.fold for j in part}))
            segs.append((f"{_words_variants(v)}, {where}, {_words_tasks([j.task for j in part])}", sub, block))
    every_sub = bool(segs) and all(sub for _, sub, _ in segs)
    out: list[str] = []
    for i, (text, sub, block) in enumerate(segs):
        if sub and not every_sub:
            text += " (held-out subsample)"
        if block == "D":
            text = f"first in tier {jobs[0].tier}: {text}"
        elif i and segs[i - 1][2] == "D":
            text = f"then {text}"
        out.append(text)
    if every_sub:
        out.append("held-out subsample")
    if paired:
        out.append(paired)
    return out


def runs_on(jobs: Sequence[NightJob]) -> tuple[str, str]:
    """(tiers, runs) of one condition's planned runs, in words."""
    runs = [j for j in jobs if j.kind != "heldout"]
    tiers = sorted({j.tier for j in runs})
    if not tiers:
        return "", ""
    by_tier = [(t, _segments([j for j in runs if j.tier == t])) for t in tiers]
    if len(by_tier) == 1:
        return str(tiers[0]), "; ".join(by_tier[0][1])
    return ", ".join(str(t) for t in tiers), "; ".join(f"tier {t}: " + "; ".join(s) for t, s in by_tier)


SWITCH_WORDS = {("QUOTE_CHECK", False): "no quote check: a fault acts with any quote or none",
                ("DISC_TEST", False): "no sample test (K3): straight to the whole fold",
                ("REVERIFY", False): "no re-verification of changed outputs",
                ("REVOLT_GUARD", False): "no revolt guard",
                ("ACT_ON_SUPPORT", True): "no type and support split: a support rule may also empty outputs (K6)",
                ("SECOND_ANSWER", False): "no second read, so no agreement classes and no vetoes",
                ("BREAK_ALLOWANCE", "zero"): "no break allowed (K3, K5), instead of the placebo's rate"}
MODEL_ROLES = {"TASK_MODEL": "task", "CRITIC_MODEL": "critic", "CONFIRM_MODEL": "confirmation"}


def override_words(overrides: Mapping[str, Any]) -> str:
    """A condition's overrides of config.py in words; models named by their tags."""
    parts: list[str] = []
    models: dict[str, list[str]] = {}
    for name, v in overrides.items():
        if (name, v) in SWITCH_WORDS:
            parts.append(SWITCH_WORDS[(name, v)])
        elif name in MODEL_ROLES:
            models.setdefault(str(v), []).append(MODEL_ROLES[name])
        elif name == "MIN_SUPPORT":
            parts.append(f"recurrence: {v} checked output{' makes' if v == 1 else 's make'} a rule, not "
                         f"{config.MIN_SUPPORT} (K1)")
        elif name == "COVERAGE_FLOOR":
            parts.append(f"coverage floor {pct_exact(v)}, not {pct_exact(config.COVERAGE_FLOOR)}: a field may lose "
                         "any share of its filled outputs (K7)" if v >= 1 else
                         f"coverage floor {pct_exact(v)}, not {pct_exact(config.COVERAGE_FLOOR)} (K7)")
        else:
            parts.append(f"{name} {_setting_text(v)}, not {_setting_text(getattr(config, name, None))}")
    for tag, roles in models.items():
        same = " (the critic's own model)" if roles == ["task"] and tag == config.CRITIC_MODEL else ""
        parts.append(f"{join_and(roles)} model {tag}{same}")
    return "; ".join(parts)


def changes_words(c: Mapping[str, Any], conds: Sequence[Mapping[str, Any]]) -> str:
    """What a condition changes, in words, from tasks/conditions.json: CR runs config.py's defaults."""
    ov = c.get("overrides") or {}
    singles = {x["id"]: x["overrides"] for x in conds if x.get("loop") == "cr" and len(x.get("overrides") or {}) == 1}
    inside = [cid for cid, o in singles.items() if all(k in ov and ov[k] == v for k, v in o.items())]
    if len(ov) > 1 and inside and {k for cid in inside for k in singles[cid]} == set(ov):
        return f"the changes of {join_and(inside)} together"
    settings = c.get("settings") or {}
    if c["loop"] == "none":
        return ("none: the starting prompt v0" if c.get("version") == "v0" else
                "v0 plus the spec's placebo sentence as one rule") + ", run once on the held-out set"
    if c["loop"] == "test_time":
        return "a test-time gate and repair of every held-out output"
    if c["loop"] == "reflect":
        if settings.get("selection", True):
            return ("free-text feedback and a whole-prompt rewrite, kept when it raises the critic's ok rate on "
                    "an evaluation minibatch")
        return "REFLECT without selection: one minibatch, every rewrite kept"
    if c["loop"] == "oracle":
        return "REFLECT with failures and selection from dev gold labels"
    if c.get("flag_filter") == "dev_gold":
        return "round-1 flags kept only where dev gold marks the output wrong"
    if not ov:
        return "none: the defaults of config.py"
    return override_words(ov)


def coverage_jobs() -> dict[str, Mapping[str, Any]] | None:
    """The night's jobs as results/figdata/coverage.json records them (status, reason, usable), by job id, or
    None when the file is not there yet."""
    doc = figdata_doc("coverage")
    if doc is None:
        return None
    return {str(r.get("id")): r for r in doc.get("rows") or [] if isinstance(r, Mapping)}


def job_outcome(r: Mapping[str, Any] | None) -> tuple[str, str] | None:
    """(status, reason) of a planned job that did not run to a usable end, or None for one that did. A job that
    coverage.json does not list is absent."""
    if r is None:
        return "absent", "not in results/figdata/coverage.json"
    status = str(r.get("status") or "absent")
    if status == "done" and r.get("usable") is not False:
        return None
    if status == "done":
        return "done but not usable", " ".join(str(r.get("problem") or r.get("reason") or "no reason recorded").split())
    return status, " ".join(str(r.get("reason") or "no reason recorded").split()).rstrip(".")


JOB_KIND_WORDS = {"dev": "dev", "heldout": "held-out", "fixed": "held-out"}


def jobs_words(js: Sequence[NightJob], whole: Sequence[NightJob]) -> str:
    """Some runs of one condition in words: "the held-out run of e2e; the dev and held-out runs of banking77 and
    cord". Tasks with the same kinds of run share a phrase, and so do folds with the same tasks; the variant and
    fold are named only when the condition's runs span more than one."""
    many = len({(j.variant, j.fold) for j in whole}) > 1
    kinds: dict[tuple[str, str, str], list[str]] = {}
    for j in js:
        word = f"BASE-{j.cid}" if j.kind == "base" else JOB_KIND_WORDS.get(j.kind, j.kind)
        ks = kinds.setdefault((j.variant if many else "", j.fold if many else "", j.task), [])
        if word not in ks:
            ks.append(word)
    by_fold: dict[tuple[str, str, tuple[str, ...]], list[str]] = {}
    for (v, f, t), ks in kinds.items():
        by_fold.setdefault((v, f, tuple(ks)), []).append(t)
    groups: dict[tuple[str, tuple[str, ...], tuple[str, ...]], list[str]] = {}
    for (v, f, ks), ts in by_fold.items():
        groups.setdefault((v, ks, tuple(ts)), []).append(f)
    parts = []
    for (v, ks, ts), fs in groups.items():
        folds = [f for f in fs if f]
        where = ", ".join(x for x in (v, _words_folds(folds) if folds else "held-out set" if v else "") if x)
        runs = "runs" if len(ks) > 1 or len(ts) > 1 or len(fs) > 1 else "run"
        parts.append(f"the {join_and(list(ks))} {runs} of {_words_tasks(ts)}" + (f" ({where})" if where else ""))
    return "; ".join(parts)


def ran_on(jobs: Sequence[NightJob], cov: Mapping[str, Mapping[str, Any]]) -> tuple[str, str]:
    """(tiers, runs) of one condition by what ran, from coverage.json: the runs that ran to a usable end in words,
    then each status and reason with the planned runs it stopped. A condition none of whose runs ran reads "not
    run" in the tier column."""
    out: dict[tuple[str, str], list[NightJob]] = {}
    ran: list[NightJob] = []
    for j in jobs:
        o = job_outcome(cov.get(j.id))
        if o is None:
            ran.append(j)
        else:
            out.setdefault(o, []).append(j)
    if not out:
        return runs_on(jobs)
    if not ran and len(out) == 1:
        (status, why), = out
        return "not run", f"{status[0].upper()}{status[1:]} ({why}): {runs_on(jobs)[1]}"
    tiers, text = runs_on(ran) if ran else ("not run", "")
    if ran and not text:                              # only held-out runs ran: runs_on describes dev runs
        tiers, text = ", ".join(sorted({str(j.tier) for j in ran})), jobs_words(ran, jobs)
    pieces = [f"Ran: {text}." if text else "None ran."]
    pieces += [f"{status[0].upper()}{status[1:]} ({why}): {jobs_words(js, jobs)}." for (status, why), js in out.items()]
    return tiers, " ".join(pieces)


def table_conditions() -> str | None:
    """Table 4: every condition of tasks/conditions.json, the tier it ran in, what it ran on, what it changes and
    its question. What it ran on comes from results/figdata/coverage.json, which marks each planned run that was
    stopped, skipped or failed with its reason; a DRAFT build without that file shows the night's plan and says
    so in the caption, and any other build without it leaves the table missing. Consecutive conditions with the
    same runs share those cells."""
    conds = read_json(config.TASKS_DIR / "conditions.json")["conditions"]
    runs = night_runs()
    cov = coverage_jobs()
    if cov is None and not draft():
        return None
    rn = night_constants()
    rows_in = []
    for c in conds:
        mine = [j for j in runs if j.cid == c["id"]] if runs is not None else []
        if cov is not None and mine:
            tier, where = ran_on(mine, cov)
        elif c["loop"] == "test_time":
            tier, where = "not run", "no runner in this repository"
        elif runs is None:
            tier, where = str(c["tier"]), ""
        else:
            tier, where = runs_on(mine)
        rows_in.append((c["id"], tier, where, changes_words(c, conds), c["question"]))
    rows: list[list[Any]] = []
    i = 0
    while i < len(rows_in):
        k = i + 1
        while k < len(rows_in) and rows_in[k][1:3] == rows_in[i][1:3]:
            k += 1
        for m in range(i, k):
            cid, tier, where, changes, question = rows_in[m]
            row: list[Any] = [cid]
            if m == i:
                row += [Cell(tier, rowspan=k - i), Cell(where, rowspan=k - i)]
            rows.append(row + [changes, question])
        i = k
    sub = rn.get("HELDOUT_SUBSAMPLE") or {}
    shown = [t for t in TASK_ORDER if t in sub]
    sub_text = join_and([f"{sub[shown[0]]} items of {shown[0]}"] + [f"{sub[t]} of {t}" for t in shown[1:]]
                        ) if shown else ""
    abl = rn.get("ABLATIONS") or ()
    stop = rn.get("STOP_AT", "")
    caption = ("The conditions: the tier each ran in, its runs, what it changes from the defaults of config.py, "
               "and the question it answers. Tier 1 ran first, tier 2 after the dev opening and tier 3 last; the "
               f"queue started no job after {stop}. tasks/conditions.json lists the {len(abl)} ablations "
               f"({join_and(list(abl))}) in tier 1, and the night ran them at the head of tier 2. A held-out "
               f"subsample is a seeded sample of {sub_text}.")
    if cov is not None:
        caption += (" Runs on gives the runs that ran to a usable end, as results/figdata/coverage.json records "
                    "them, and names each planned run that did not, with its status and reason.")
    else:
        caption += (" Where the room gate closed a task's natural arm, its natural-variant dev runs were skipped. "
                    "TT-repair has no runner and did not run. This draft shows the night's plan in Runs on: "
                    "results/figdata/coverage.json, which records what ran, is not there yet.")
    return table("CONDITIONS", caption, ("Condition", "Tier", "Runs on", "Changes", "Question"), rows, wide=True,
                 prose_cols=(2, 3, 4))


def appendix_templates() -> str:
    rows = [(k, v) for k, v in instruct.TEMPLATES.items()]
    # a hash, a placeholder or a path in a caption is set in <code>: the caption's small capitals would make it
    # read as capital letters (style.css)
    return table("TEMPLATES", f"The instruction templates (<code>{{L}}</code> is the field's label; sha256 of the "
                 f"set <code>{instruct.template_sha256()[:16]}</code>)", ("Template", "Text"), rows, wide=True,
                 prose_cols=(1,), code_cols=(0,))


def appendix_questions() -> str:
    rows = [(r["key"], r["question"]) for r in verdicts.table()]
    return table("QUESTIONS", f"The verdict question lines shown to the critic (sha256 "
                 f"<code>{verdicts.question_sha256()[:16]}</code>)", ("Verdict", "Question"), rows, prose_cols=(1,),
                 code_cols=(0,))


def appendix_settings() -> str:
    names = ("MIN_SUPPORT", "HIT_RATE", "MAX_FALSE_FIRE", "BREAK_ALLOWANCE", "MAX_COLUMN_REVOLT", "COVERAGE_FLOOR",
             "ACT_ON_SUPPORT", "CONFIRM_MIN_WORDS", "DISC_TARGETS", "DISC_CONTROLS", "ROUNDS", "QUOTE_MAX_WORDS",
             "WHOLE_INPUT_MAX_CHARS", "WINDOW_BEFORE", "WINDOW_AFTER", "PRESENCE_SHARE", "SAME_JACCARD", "PEERS",
             "RESTORATION_MIN_DAMAGE", "TEMPERATURE", "SEED")
    rows = [(n, str(getattr(config, n))) for n in names]
    return table("SETTINGS", "Settings of the method (<code>checked_reasons/config.py</code>)", ("Setting", "Value"),
                 rows, code_cols=(0,))


# --------------------------------------------------------------------------- design choices and their tests

def fix_tests(tests_dir: Path | None = None) -> dict[str, list[tuple[str, str]]]:
    """Design id -> [(test file, test name)], from the ids a test names in its own name or docstring, or that the
    section comment above it names (a line "# ---- ... (F09, F10)")."""
    tests_dir = tests_dir or ROOT / "tests"
    out: dict[str, set[tuple[str, str]]] = {}
    for path in sorted(Path(tests_dir).glob("test_*.py")):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        sections = [(i + 1, fix_ids(line)) for i, line in enumerate(lines) if line.startswith("# ----")]
        for node in ast.parse(text).body:
            if not (isinstance(node, ast.FunctionDef) and node.name.startswith("test_")):
                continue
            above = [ids for lineno, ids in sections if lineno < node.lineno]
            ids = (above[-1] if above else set()) | fix_ids(node.name) | fix_ids(ast.get_docstring(node) or "")
            for i in ids:
                out.setdefault(i, set()).add((path.name, node.name))
    return {k: sorted(v) for k, v in sorted(out.items(), key=lambda kv: ("FGMNE".index(kv[0][0]), int(kv[0][1:])))}


def test_id_lines(path: Path = TEST_IDS) -> dict[str, str]:
    """The line notes/test-ids.md gives each id ("- F05: ...")."""
    if not path.is_file():
        return {}
    return {m.group(1).upper(): m.group(2).strip()
            for m in re.finditer(r"(?m)^- ([A-Za-z][0-9]+): (.+)$", path.read_text(encoding="utf-8"))}


def table_fixes() -> str:
    """Every id a test names, the number of tests that name it and the first two. notes/test-ids.md must give
    each id its line."""
    found = fix_tests()
    lines = test_id_lines()
    undefined = sorted(set(found) - set(lines))
    if undefined:
        raise BuildError(f"notes/test-ids.md has no line for {undefined}")
    rows = []
    for fid, tests in found.items():
        names = ", ".join(f"{f.removesuffix('.py')}::{t}" for f, t in tests[:2])
        more = f" and {len(tests) - 2} more" if len(tests) > 2 else ""
        rows.append((fid, str(len(tests)), Raw(breakable(names) + esc(more))))
    return table("FIXES", "Design choices and the tests that show them: each id a test file names, the number of "
                 "tests that name it and the first two of them. The file notes/test-ids.md in the repository says "
                 "in one line what each id stands for.", ("Id", "Tests", "Tests that show it"), rows,
                 num_cols=(1,), wide=True)


# --------------------------------------------------------------------------- results tables (once the data is there)

def table_main() -> str | None:
    """The main held-out results table: from scores.json the pooled scores of the whole task (field and subset
    null), from paired.json the pooled CR minus BASE counts with their p (Holm, family PT per task, P on the rows
    for all tasks) and CR minus REFLECT with its interval and p (Holm, family ST, S on the rows for all tasks)."""
    scores, paired = figdata("scores"), figdata("paired")
    if scores is None or paired is None:
        return None
    sc = {(r.get("task"), r.get("variant"), r.get("condition")): r for r in scores
          if str(r.get("fold")) == "pooled" and r.get("field") is None and r.get("subset") is None}
    pr = {(r.get("task"), r.get("variant"), r.get("a"), r.get("b")): r for r in paired
          if str(r.get("fold")) == "pooled"}
    nr = NotRun()

    def score_cell(t: str, v: str, c: str) -> str:
        r = sc.get((t, v, c))
        if r is None:
            return nr.add(f"no row in scores.json for {c} on {t} {v}")
        if row_missing(r, nr) or r.get("score") is None:
            return NOT_RUN
        return interval(r["score"], r.get("lo"), r.get("hi"))

    def pair_cells(t: str, v: str, b: str, diff: bool) -> list[str]:
        r = pr.get((t, v, "CR", b))
        if r is None:
            nr.add(f"no row in paired.json for CR minus {b} on {t} {v}")
            return [NOT_RUN, NOT_RUN]
        if row_missing(r, nr):
            return [NOT_RUN, NOT_RUN]
        first = (interval(r.get("mean_diff"), r.get("lo"), r.get("hi")) if diff
                 else f"+{int(r['helped']):,} / -{int(r['hurt']):,} of {int(r['n']):,}")
        return [first, p_text(r.get("p_holm"))]

    rows: list[list[Any]] = []
    for t in TASK_ORDER:
        for v in VARIANTS:
            rows.append([t, v, *(score_cell(t, v, c) for c in MAIN_CONDITIONS),
                         *pair_cells(t, v, "BASE", False), *pair_cells(t, v, "REFLECT", True)])
    for v in VARIANTS:
        rows.append(["all tasks", v, *([""] * len(MAIN_CONDITIONS)), *pair_cells("ALL", v, "BASE", False),
                     *pair_cells("ALL", v, "REFLECT", True)])
    caption = ("Held-out results per task and variant. Scores are percent with 95% item-bootstrap intervals; CR "
               "and REFLECT are pooled over folds 1 and 2, and BASE and PLACEBO, fixed prompts, ran once. Helped / "
               "hurt counts the held-out items on which CR, averaged over the folds, scored above and below BASE. "
               "CR minus REFLECT is the mean paired difference in points with its interval. Each p is the exact "
               "sign test of its comparison, adjusted by Holm over the four tasks of a variant. The rows for all "
               "tasks weight the tasks equally and sum the counts; their p is adjusted over the two variants.")
    return table("MAIN", caption, ("Task", "Variant", *MAIN_CONDITIONS, "CR vs BASE: helped / hurt", "p (Holm)",
                                   "CR minus REFLECT", "p (Holm)"), rows, wide=True,
                 num_cols=tuple(range(2, 2 + len(MAIN_CONDITIONS) + 4)), note=nr.note())


def _yes_no(v: Any) -> str:
    return {True: "yes", False: "no"}.get(v, "n/a")


def _causes_text(causes: Sequence[str]) -> str:
    return join_and([str(c) for c in causes])


def table_planted() -> str | None:
    """The planted-cause table: one row per planted cause, from planted.json's pooled rows (folds 1 and 2).
    Restoration leads: the value of the cause's field (causes on one field share it) under CR and REFLECT, a share
    of the planted damage that can exceed 1 or fall below 0. Beside it is that damage in points, BASE natural minus
    BASE planted on the field (planted.json's "damage", a 0 to 1 difference, times 100), which BASE on the natural
    prompt restores fully: the ceiling, a restoration of 1 by construction. Found, proposed, kept and named are k of n trials (one per
    fold); REFLECT's named shows the stricter scoped reading in parentheses; the naming columns are descriptive
    (CR names a cause through its own verdicts, REFLECT must name it in words). The note names the shared fields,
    gives CR-nosplit's and ORACLE's restoration for a cause CR may not act on, and the whole-task planted damage
    (paired.json, BASE natural minus BASE planted, the column's sign). A pooled row with a fold missing reads
    "not run"."""
    rows_in = figdata("planted")
    if rows_in is None:
        return None
    at: dict[tuple[str, str, str], dict[str, Any]] = {}
    firsts: dict[str, dict[str, Any]] = {}
    for r in rows_in:
        cause = str(r.get("cause", ""))
        if cause == "ALL":
            continue
        at.setdefault((cause, str(r.get("condition")), str(r.get("fold"))), r)
        firsts.setdefault(cause, r)
    order = sorted(firsts, key=lambda c: TASK_ORDER.index(firsts[c].get("task"))
                   if firsts[c].get("task") in TASK_ORDER else len(TASK_ORDER))
    nr = NotRun()

    def stage(r: Mapping[str, Any] | None, key: str) -> str:
        if r is None or r.get(key) is None:
            return "n/a"
        if not r.get("trials"):
            return nr.add(r.get("reason") or f"no trial judged for {r.get('cause')} under {r.get('condition')}")
        return k_of_n(r[key], r["trials"])

    def apart_restoration(cause: str, group: Any, cond: str) -> str:
        """The restoration of a cause's field under `cond` (pooled, else fold 1), from the cause's own row or
        another row of its field."""
        r = at.get((cause, cond, "pooled")) or at.get((cause, cond, "1"))
        if r is None:
            r = next((x for (_c, k, f), x in at.items() if k == cond and f in ("pooled", "1")
                      and x.get("group") == group), None)
        return restoration_cell(r) if r is not None else nr.add(f"no row in planted.json for {cond} on {cause}")

    def small_damage(r: Mapping[str, Any]) -> bool:
        d = r.get("damage")
        return d is not None and float(d) < config.RESTORATION_MIN_DAMAGE - 1e-9

    def restoration_cell(r: Mapping[str, Any] | None) -> str:
        """A row's restoration. A row with a reason stands on part of its runs (make_figdata writes a reason on a
        planted row only when a run it needs is missing or its restoration cannot be computed), so it reads
        "not run" even when the folds that ran give a value."""
        if r is None:
            return "n/a"
        if small_damage(r):
            return "no damage"
        if r.get("reason") is not None or partial(r):
            return nr.add(r.get("reason") or PARTIAL)
        if r.get("restoration") is not None:
            return interval(r["restoration"], r.get("lo"), r.get("hi"), scale=1, digits=2)
        return "undefined"

    def damage_cell(cause: str, group: Any) -> str:
        """The planted damage on the cause's field, BASE natural minus BASE planted, in points (positive when the
        planted prompt scores lower): what BASE on the natural prompt restores fully, and what restoration is a
        share of. Taken from the pooled CR row, else REFLECT's, else another row of the field, the order of
        make_figdata's R_REST_<group>_DAMAGE key."""
        rs = [at.get((cause, c, "pooled")) for c in ("CR", "REFLECT")]
        rs += [x for (_c, k, f), x in at.items() if f == "pooled" and x.get("group") == group]
        d = next((x["damage"] for x in rs if x is not None and x.get("damage") is not None), None)
        return "n/a" if d is None else interval(d, None, None)

    def stopped(r: Mapping[str, Any] | None) -> str:
        sb = (r or {}).get("stopped_by")
        if not isinstance(sb, Mapping) or not sb:
            return "n/a"
        return "; ".join(f"{f}: {'named' if v is None else str(v).replace('_', ' ')}"
                         for f, v in sorted(sb.items(), key=lambda kv: str(kv[0])))

    rows = []
    shared: dict[str, tuple[list[str], str, str]] = {}
    apart: list[str] = []
    empty_cells: set[str] = set()
    for cause in order:
        first = firsts[cause]
        cr, rf = at.get((cause, "CR", "pooled")), at.get((cause, "REFLECT", "pooled"))
        if cr is None and rf is None:
            nr.add(f"no pooled row in planted.json for {cause}")
        named_rf = stage(rf, "named_k")
        if rf is not None and rf.get("named_scoped_k") is not None and named_rf not in ("n/a", NOT_RUN):
            named_rf += f" ({int(rf['named_scoped_k'])})"
        rest = (restoration_cell(cr), restoration_cell(rf))
        rows.append((cause, first.get("field", ""), first.get("kind", ""), _yes_no(first.get("cr_may_act")),
                     *rest, damage_cell(cause, first.get("group")), stage(cr, "found_k"), stage(cr, "proposed_k"),
                     stage(cr, "kept_k"), stage(cr, "named_k"), named_rf, stopped(cr)))
        empty_cells.update(c for c in rest if c in ("no damage", "undefined"))
        group = list(first.get("causes_in_group") or [cause])
        if len(group) > 1:
            shared.setdefault(str(first.get("group")), (group, str(first.get("task", "")), str(first.get("field"))))
        if first.get("cr_may_act") is False:
            g = first.get("group")
            other = {c: apart_restoration(cause, g, c) for c in ("CR-nosplit", "ORACLE")}
            empty_cells.update(c for c in other.values() if c in ("no damage", "undefined"))
            apart.append(f"{cause}, which CR may not act on: restoration of its field (fold 1) "
                         + " and ".join(f"{x} under {c}" for c, x in other.items()) + ".")
    notes = []
    if shared:
        notes.append("Causes planted in one field share its restoration: " + "; ".join(
            f"{_causes_text(g)} ({t} {f})" for g, t, f in shared.values()) + ".")
    notes += apart
    whole = whole_task_damage(nr)
    if whole:
        notes.append("On the whole task score, the planted damage (BASE on the natural prompt minus BASE on the "
                     "planted prompt, in points, the sign of the damage column) is " + whole + ".")
    if "no damage" in empty_cells:
        notes.append("No damage: the planted damage on the field is under [[CFG_RESTORATION_MIN_DAMAGE_PTS]] "
                     "points, so there is nothing to restore.")
    if "undefined" in empty_cells:
        notes.append("Undefined: the planted damage is large enough, but the restoration could not be computed.")
    caption = ("Planted causes. Damage on the planted prompt is BASE natural minus BASE planted on the cause's "
               "field, in points, held-out and pooled over folds 1 and 2. BASE on the natural prompt restores all "
               "of it, so it is the ceiling, a restoration of 1 by construction. Restoration is a share of that "
               "damage, not points: a method's score on the field minus BASE planted's, divided by the damage, "
               "with its 95% item-bootstrap interval. A restoration of 1 is full and 0 is none, and it can exceed "
               "1 or fall below 0. Found, proposed, kept "
               "and named count the trials, one per fold of folds 1 and 2, in which CR did so, by the automatic "
               "reading of each run. For REFLECT, named counts the trials whose rewritten prompt names the cause, "
               "with the stricter scoped reading in parentheses. The naming columns are descriptive, not a test, "
               "and favor CR. CR names a cause when a kept rule carries one of the cause's expected verdicts, "
               "written from CR's own verdict list; REFLECT must name it in words. Stopped by is the check that "
               "stopped CR in each fold, or named where CR named the cause.")
    return table("PLANTED", caption, ("Cause", "Field", "Kind", "CR may act", "Restoration, CR, share of damage",
                                      "Restoration, REFLECT, share of damage", "Damage on the planted prompt, points",
                                      "Found", "Proposed",
                                      "Kept", "Named, CR (descriptive)", "Named, REFLECT (descriptive)",
                                      "Stopped by"), rows, wide=True, num_cols=(4, 5, 6, 7, 8, 9, 10, 11),
                 note=join_notes(esc(" ".join(notes)), nr.note()))


def whole_task_damage(nr: NotRun) -> str:
    """The planted damage on the whole task score per task, from paired.json's BASE_PLA_NAT rows (a BASE, b BASE
    on the natural prompt, variant planted, fold-free), with the sign turned to BASE natural minus BASE planted as
    in the table's damage column: "squad2 5.1 [4.2, 6.0], e2e ...", or "" without paired.json. A task whose row is missing or partial reads "not run" and is named in the note."""
    paired = figdata("paired")
    if paired is None:
        return ""
    by = {r.get("task"): r for r in paired if r.get("a") == "BASE" and r.get("b") == "BASE"
          and r.get("variant") == "planted" and r.get("b_variant") == "natural" and str(r.get("fold")) == "pooled"}
    if not by:
        return ""
    cells = []
    for t in TASK_ORDER:
        r = by.get(t)
        if r is None:
            cells.append(f"{t} {nr.add(f'no row in paired.json for BASE planted minus BASE natural on {t}')}")
        elif row_missing(r, nr) or r.get("mean_diff") is None:
            cells.append(f"{t} {NOT_RUN}")
        else:
            lo, hi = r.get("lo"), r.get("hi")
            turned = interval(-float(r["mean_diff"]), None if hi is None else -float(hi),
                              None if lo is None else -float(lo))
            cells.append(f"{t} {turned}")
    return join_and(cells)


def cr_runs(runs_dir: Path | None = None) -> list[Any]:
    """The sealed CR runs, in folder order: the paper reports only what a seal fixed. A run still going, one that
    failed, and the folders interrupted attempts left behind are not reported."""
    rr = _load_script("report_reasons")
    out = []
    for rd in rr.all_runs(runs_dir):
        try:
            run = rr.load_run(rd)
        except rr.ReportError:
            continue
        if run.meta("condition") == "CR" and run.sealed:
            out.append(run)
    return out


def kept_corrections(runs_dir: Path | None = None) -> list[dict[str, Any]]:
    """Every kept correction of every sealed CR run: run, field, verdict, instruction, members, effect and the
    breaks the run's allowance let it make."""
    out = []
    for run in cr_runs(runs_dir):
        rules = run.kept_rules
        for v in run.versions:
            if v.get("id") == "v0" or not v.get("rule_id"):
                continue
            rule = rules.get(v["rule_id"], {})
            out.append({"run": run.run_id, "version": v["id"], "field": v.get("field", ""),
                        "verdict": rule.get("verdict", ""),
                        "instruction": " ".join(str(v.get("instruction", "")).split()),
                        "members": len(v.get("members") or []), "effect": dict(v.get("effect") or {}),
                        "allowed": run.allowed_breaks(v.get("effect")),
                        "parent": v.get("parent", ""), "rules_by_field": v.get("rules_by_field") or {}})
    return out


def cut_instruction(text: str) -> str:
    """An instruction whose list of allowed values (after a colon, joined by "; ") holds more than LISTING_MAX_VALUES
    values, cut to its first three and a marker in italics, as the listings cut a long list; a row that lists all
    77 labels of banking77 would fill most of a page and break across it. Any other instruction is returned as
    it is."""
    first = text.find("; ")
    start = text.rfind(": ", 0, first) if first >= 0 else -1
    if start < 0:
        return text
    head, rest = text[:start + 2], text[start + 2:]
    values = rest.split("; ")
    if len(values) <= LISTING_MAX_VALUES:
        return text
    m = re.match(r"([^.]*)(\..*)?$", values[-1])
    tail = (m.group(2) or "") if m else ""
    more = len(values) - 3
    return Raw(f"{esc(head)}{esc('; '.join(values[:3]))}; <i>[{more} more allowed values, cut for length]</i>"
               f"{esc(tail)}")


def table_corrections() -> str | None:
    """The kept corrections table: every kept correction of the sealed CR runs; once
    results/figdata/corrections.json is there, each is joined by (run, version) to its dev accounting (won, lost,
    neutral) and its held-out field change. A run of the tier-2 fold is marked."""
    kept = kept_corrections()
    if not kept:
        return None
    joined = figdata("corrections")
    by = {(str(r.get("run")), str(r.get("version"))): r for r in joined or []}
    tier2_fold = night_constants().get("TIER2_FOLD")
    rows = []
    marked = cut = False
    for k in kept:
        e = k["effect"]
        breaks = int(e.get("broke", 0)) + int(e.get("vetoed", 0)) + int(e.get("side_broke", 0))
        allowed = "n/a" if k["allowed"] is None else str(k["allowed"])
        run = k["run"]
        if tier2_fold and run.split(".")[1:2] == [str(tier2_fold)]:
            run, marked = f"{run} (tier 2)", True
        instruction = cut_instruction(k["instruction"])
        cut = cut or isinstance(instruction, Raw)
        row = [run, k["field"], k["verdict"], instruction, str(k["members"]),
               f"{e.get('fixed', 0)} of {e.get('flag', 0)}", f"{breaks} of {e.get('protected', 0)}", allowed]
        if joined is not None:
            c = by.get((k["run"], str(k["version"])))
            dev = "n/a" if c is None or c.get("won") is None else (
                f"{int(c['won'])} / {int(c['lost'])} / {int(c['neutral'])}")
            a = (c or {}).get("attribution")
            if isinstance(a, Mapping) and a.get("n"):
                held = interval(a.get("mean_diff"), a.get("lo"), a.get("hi"))
                if a.get("shared_with"):
                    held += f", with {join_and([str(x) for x in a['shared_with']])}"
            else:
                held = "n/a"
            row += [dev, held]
        rows.append(row)
    head = ["Run", "Field", "Verdict", "Instruction", "Members", "Fixed", "Breaks", "Allowed"]
    caption = ("Every kept correction: field, verdict, instruction, checked members, FLAG outputs fixed on the "
               "fold, breaks and vetoes among the protected outputs, and the breaks the placebo allowance permitted")
    caption += "."
    if cut:
        caption += (f" An instruction that lists more than {LISTING_MAX_VALUES} allowed values shows its first three, "
                    "and a marker in italics gives how many more it lists, as in the listings of the prompts.")
    if joined is not None:
        head += ["Dev won / lost / neutral", "Held-out field change"]
        caption += (" Dev won, lost and neutral count the dev outputs its kept staging changed from wrong to right, "
                    "from right to wrong, or otherwise, against dev gold. The held-out field change is CR minus "
                    "BASE on its field in points, with its 95% interval, for e2e and cord; the kept rules of one "
                    "field share it.")
    caption += " Runs marked tier 2 are of the tier-2 fold." if marked else ""
    return table("CORRECTIONS", caption, head, rows, wide=True)


def table_cost() -> str | None:
    """The cost table, from cost.json: per model and scope the answered calls, the failed calls by status, the
    tokens and the summed time of the answered calls."""
    rows_in = figdata("cost")
    if rows_in is None:
        return None
    rank = {"night": 0, "other": 1}
    rows = []
    for r in sorted(rows_in, key=lambda r: rank.get(str(r.get("scope")), len(rank))):
        failed = r.get("failed") or {}
        total = r.get("failed_total")
        if total is None:
            total = sum(int(v) for v in failed.values())
        fail = f"{int(total):,}"
        parts = [f"{s}: {int(k):,}" for s, k in sorted(failed.items(), key=lambda kv: str(kv[0])) if k]
        if total and parts:
            fail += f" ({', '.join(parts)})"
        hours = "n/a" if r.get("wall_s") is None else _num(float(r["wall_s"]) / 3600, 1)
        rows.append((r.get("model", ""), str(r.get("scope", "")),
                     count(r.get("calls")), fail, count(r.get("prompt_tokens")), count(r.get("completion_tokens")),
                     hours))
    caption = ("Calls that reached the gateway, by model: answered calls, failed calls with the count of each "
               "status, prompt and completion tokens, and the summed time of the answered calls in hours. The "
               "night rows count the lines of the night's jobs; the other rows count the other lines of the call "
               "log up to the held-out seal, such as the smoke and room passes. An answer from the client's cache "
               "never reaches the gateway, and the cache does not log its hits, so cached answers are not counted.")
    return table("COST", caption, ("Model", "Scope", "Calls", "Failed", "Prompt tokens", "Completion tokens",
                                   "Call time, hours"), rows, num_cols=(2, 3, 4, 5, 6), code_cols=(0,))


def figure_status(name: str, fig_dir: Path = FIG_DIR) -> str:
    """A figure's status in paper/fig/manifest.json ("drawn", "no_chart", ...), or "" when it is not built."""
    path = fig_dir / "manifest.json"
    if not path.is_file():
        return ""
    return str((read_json(path).get(name) or {}).get("status", ""))


def _order_key(r: Mapping[str, Any], conds: Sequence[str]) -> tuple:
    t, v, c = str(r.get("task", "")), r.get("variant"), r.get("condition")
    return ((-1 if "+" in t else TASK_ORDER.index(t) if t in TASK_ORDER else len(TASK_ORDER)),
            VARIANTS.index(v) if v in VARIANTS else len(VARIANTS),
            conds.index(c) if c in conds else len(conds), str(c))


def table_ablations() -> str | None:
    """The ablation table (appendix), from ablations.json: every (task, variant, ablation) row with "figure"
    false, and the pooled rows of the ablation figure (fig6) as well when that figure is not drawn. Dev net change
    (CR-x minus CR, with its interval), won and lost of each run, kept rules, and the held-out check (CR minus
    CR-x on the subsample, with its p, Holm over the ablations of a task and variant)."""
    rows_in = figdata("ablations")
    if rows_in is None:
        return None
    pooled_too = figure_status("fig6") != "drawn"
    conds = condition_ids()
    use = sorted((r for r in rows_in if r.get("figure") is not True or pooled_too), key=lambda r: _order_key(r, conds))
    nr = NotRun()
    rows = []
    pooled_shown = False
    for r in use:
        task = " + ".join(str(r.get("task", "")).split("+"))
        pooled_shown |= r.get("figure") is True
        if r.get("reason") is not None:
            nr.add(r["reason"])
        if r.get("delta_net") is None:
            dev = [NOT_RUN] * 4
            if r.get("reason") is None:
                nr.add(f"no dev net change for {r.get('condition')} on {task} {r.get('variant')}")
        else:
            dev = [count_interval(r["delta_net"], r.get("lo"), r.get("hi")),
                   f"{count(r.get('won_x'))} / {count(r.get('lost_x'))}",
                   f"{count(r.get('won_cr'))} / {count(r.get('lost_cr'))}",
                   f"{count(r.get('kept_x'))} / {count(r.get('kept_cr'))}"]
        h = r.get("heldout") if isinstance(r.get("heldout"), Mapping) else {}
        if h.get("n") and not partial(h):
            held = [interval(h.get("mean_diff"), h.get("lo"), h.get("hi")), count(h.get("n")),
                    p_text(h.get("p_holm"))]
        else:
            held = [NOT_RUN, NOT_RUN, NOT_RUN]
        rows.append([task, r.get("variant", ""), r.get("condition", ""), *dev, *held])
    caption = ("Every ablation that ran, against CR on the same task, variant and fold 1. Won and lost count the "
               "dev outputs a run's kept stagings changed from wrong to right and from right to wrong against dev "
               "gold, and kept counts its kept rules. Dev net change is won minus lost of CR-x less won minus lost "
               "of CR over the fold-1 dev items, with its 95% item-bootstrap interval. The held-out difference is "
               "CR minus CR-x in points on the held-out items both runs scored, with its interval. Its p is the "
               "exact sign test, adjusted by Holm over the [[N_ABLATIONS]] ablations of a task and variant; n/a "
               "marks a condition outside those families.")
    if pooled_shown:
        caption += " The rows for e2e + banking77 pool the items of both tasks."
    return table("ABLATIONS", caption, ("Task", "Variant", "Condition", "Dev net change", "Won / lost, CR-x",
                                        "Won / lost, CR", "Kept, CR-x / CR", "Held-out difference", "Items",
                                        "p (Holm)"), rows, wide=True, num_cols=(3, 4, 5, 6, 7, 8, 9),
                 note=nr.note())


R0_ROLES = {"task": "task model, raw reply", "task_raw": "task model, raw reply",
            "task_parsed": "task model, parsed fields", "taskparsed": "task model, parsed fields",
            "critic": "critic", "second": "second read", "second_read": "second read"}
R0_EXTRA = {"first_uncached": "originals not in the cache",
            "flips_any_field": "flips when a changed quote or claim also counts", "call_failed": "failed repeats",
            "errors": "failed calls"}


def table_r0() -> str | None:
    """The R0 table (appendix), from r0.json: per role the repeats, the flips among them with a Wilson 95%
    interval, and what is counted apart."""
    rows_in = figdata("r0")
    if rows_in is None:
        return None
    nr = NotRun()
    rows = []
    for r in rows_in:
        role = str(r.get("role", ""))
        words = R0_ROLES.get(role.lower(), role.replace("_", " "))
        extra = dict(r.get("extra") or {})
        if r.get("errors") is not None:
            extra = {"errors": r["errors"], **{k: v for k, v in extra.items() if k != "errors"}}
        also = "; ".join(f"{R0_EXTRA.get(k, k.replace('_', ' '))} {count(v)}" for k, v in extra.items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)) or "none"
        if r.get("reason") is not None:
            nr.add(r["reason"])
        if not r.get("n"):
            if r.get("reason") is None:
                nr.add(f"no repeat for the {words}")
            rows.append((words, NOT_RUN, NOT_RUN, also))
            continue
        rows.append((words, k_of_n(r.get("k"), r["n"]), share_interval(r.get("k"), r["n"], r.get("lo"), r.get("hi")),
                     also))
    caption = ("Repeated requests (R0): requests sent again without the cache, the flips among them, the share "
               "flipped in percent with its Wilson 95% interval, and the other counts. A flip is a different raw "
               "reply on the task model's raw row and a field whose two values differ on its parsed row. For the "
               "critic it is a different status or verdict, and for the second read a different reading of a "
               "field.")
    return table("R0", caption, ("Requests", "Flips", "Share flipped", "Other counts"), rows, num_cols=(1, 2),
                 note=nr.note())


def table_flag_precision() -> str | None:
    """The flag precision table (appendix), from flag_precision.json: per verdict, then per kind, for all faults
    and for checked faults, the flagged outputs that are wrong, precision and chance (Wilson 95%), lift with its
    bootstrap interval, and recall (flagged wrong of the population's wrong)."""
    rows_in = figdata("flag_precision")
    if rows_in is None:
        return None
    keys = list(verdicts.VERDICT_KEYS)
    kinds = ("type", "support", "recovery")
    by: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in rows_in:
        by.setdefault((str(r.get("group")), str(r.get("name"))), {})[str(r.get("set"))] = r

    def rank(key: tuple[str, str]) -> tuple:
        group, name = key
        if group == "verdict":
            return (0, keys.index(name) if name in keys else len(keys), name)
        return (1, kinds.index(name) if name in kinds else len(kinds), name)

    rows: list[list[Any]] = []
    undefined = 0
    for key in sorted(by, key=rank):
        group, name = key
        sets = [s for s in ("all", "checked") if s in by[key]]
        for i, s in enumerate(sets):
            r = by[key][s]
            row: list[Any] = []
            if i == 0:
                label = breakable(name) if group == "verdict" else f"every {name} verdict"
                kind = r.get("kind") or (name if group == "kind" else "")
                row += [Cell(label, rowspan=len(sets)), Cell(kind, rowspan=len(sets))]
            fn, fk = r.get("flagged"), r.get("flagged_wrong")
            pn, pk = r.get("population"), r.get("population_wrong")
            lift = "n/a" if r.get("lift") is None else (
                _num(float(r["lift"]), 2) + (f" [{_num(float(r['lift_lo']), 2)}, {_num(float(r['lift_hi']), 2)}]"
                                             if r.get("lift_lo") is not None and r.get("lift_hi") is not None
                                             else ""))
            undefined += int(r.get("undefined") or 0)
            recall = "n/a" if not pk or fk is None else share_pct(int(fk) / int(pk))
            row += [s, k_of_n(fk, fn), share_interval(fk, fn, r.get("p_lo"), r.get("p_hi")), k_of_n(pk, pn),
                    share_interval(pk, pn, r.get("c_lo"), r.get("c_hi")), lift, recall]
            rows.append(row)
    caption = ("Flag precision of the round-1 critique against dev gold, CR dev runs of folds 1 and 2 pooled, per "
               "verdict and per kind, for all faults and for the checked faults only. Flagged wrong counts the "
               "flagged outputs that are wrong, and precision is their share. Population wrong counts the wrong "
               "outputs among those the verdict could have been given to, and chance is their share. Lift is "
               "precision over chance, and recall the "
               "share of the population's wrong outputs that were flagged. Shares are in percent; precision and "
               "chance carry Wilson 95% intervals, and lift a bootstrap interval over items.")
    note = (esc(f"Lift resamples left out because a count in them was zero, summed over the rows: {undefined:,}.")
            if undefined else "")
    return table("FLAG_PRECISION", caption, ("Verdict or kind", "Kind", "Faults", "Flagged wrong", "Precision",
                                             "Population wrong", "Chance", "Lift", "Recall"), rows, wide=True,
                 num_cols=(3, 4, 5, 6, 7, 8), note=note)


def _figures_module():
    """paper/figures.py, loaded for its funnel order and labels (it imports no matplotlib at load)."""
    spec = importlib.util.spec_from_file_location("cr_build_figures", HERE / "figures.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def table_funnel() -> str | None:
    """The funnel table, from funnel.json: every bucket in the audit's order with its flags, flags with gold,
    flags truly wrong (k of n, Wilson 95%) and chance; a 0-of-0 bucket is named, and the "stopped_any" row sums
    every bucket but kept."""
    doc = figdata_doc("funnel")
    if doc is None:
        return None
    fg = _figures_module()
    order = {b: i for i, b in enumerate(fg.FUNNEL_ORDER)}
    rows = []
    for r in sorted(doc.get("rows") or [], key=lambda r: (1 if r.get("bucket") == "stopped_any" else 0,
                                                         order.get(r.get("bucket"), len(order)),
                                                         str(r.get("bucket")))):
        b = str(r.get("bucket"))
        label = ("any check (every bucket but kept)" if b == "stopped_any"
                 else fg.FUNNEL_LABEL.get(b, b.replace("_", " ")))
        k, n = r.get("k"), r.get("n")
        share = share_interval(k, n, r.get("lo"), r.get("hi")) if n else (r.get("reason") or "0 of 0")
        rows.append((label, count(r.get("flags")), k_of_n(k, n), share, share_pct(r.get("chance"))))
    totals = doc.get("totals") or {}
    note = ""
    if totals:
        note = esc(f"Round-1 flags in all: {count(totals.get('flags'))}. Left out of the shares and the chance: "
                   f"{count(totals.get('left_out_no_gold'))} outputs without gold and "
                   f"{count(totals.get('left_out_errors'))} outputs of failed task calls.")
    caption = ("Round-1 flags of the CR dev runs of folds 1 and 2, by the first check that stopped each flag, and "
               "the flags behind kept corrections. Truly wrong counts the flags wrong against dev gold, of those "
               "with gold; the share wrong is in percent with its Wilson 95% interval. Chance is the wrong share "
               "of the outputs the bucket's flags fell on, in percent.")
    return table("FUNNEL", caption, ("Stopped by", "Flags", "Truly wrong", "Share wrong", "Chance"), rows,
                 num_cols=(1, 2, 3, 4), note=note)


CR_ONLY = "CR+CR-only"        # calls_helped's CR row with the part of the shared first pass only CR reads
CR_ONLY_LABEL = re.compile(r"CR\s*\+\s*CR[-_ ]?only", re.I)


def calls_condition(c: Any) -> str:
    """A calls_helped row's condition as the table names it: any spelling of CR plus the CR-only shared calls
    ("CR+CR-only", "CR+CRonly", "CR_CRONLY") reads CR_ONLY; every other condition is kept as it is."""
    c = str(c or "")
    return CR_ONLY if CR_ONLY_LABEL.fullmatch(c) or c.upper() == "CR_CRONLY" else c


def table_calls_helped() -> str | None:
    """Calls per helped item, from calls_helped.json: per task, variant and condition the calls of its dev runs
    of folds 1 and 2, the held-out items helped against BASE summed over the folds, and their ratio. A CR+CR-only
    row (CR's own calls plus the calls of the shared first pass that only CR reads, the placebo pass
    and the second read) follows CR's row of its task and variant when make_figdata writes one; a row that could
    not split the shared pass by stage reads "not run" with its reason. The caption names it only when such a row
    is there."""
    rows_in = figdata("calls_helped")
    if rows_in is None:
        return None
    conds = ("CR", CR_ONLY, "REFLECT", "CR+shared")
    tasks = (*TASK_ORDER, "ALL")
    variants = (*VARIANTS, "both")

    def key(r: Mapping[str, Any]) -> tuple:
        t, v, c = r.get("task"), r.get("variant"), calls_condition(r.get("condition"))
        return (tasks.index(t) if t in tasks else len(tasks), variants.index(v) if v in variants else len(variants),
                conds.index(c) if c in conds else len(conds))

    nr = NotRun()
    rows = []
    has_cr_only = False
    for r in sorted(rows_in, key=key):
        cond = calls_condition(r.get("condition"))
        has_cr_only = has_cr_only or cond == CR_ONLY
        if r.get("reason") is not None:
            nr.add(r["reason"])
        if r.get("calls_per_helped") is not None:
            ratio = _num(float(r["calls_per_helped"]), 1, commas=True)
        elif r.get("reason") is not None:
            ratio = NOT_RUN
        else:
            ratio = "no helped item"
        rows.append(("all tasks" if r.get("task") == "ALL" else r.get("task", ""),
                     "both" if r.get("variant") == "both" else r.get("variant", ""), cond,
                     count(r.get("calls")), count(r.get("task_calls")), count(r.get("critic_calls")),
                     count(r.get("helped")), ratio))
    caption = ("Calls per helped item. Calls are those of a condition's dev runs of folds 1 and 2, counted from "
               "the call log as REFLECT's budget counts them. A cached answer counts no call: cache hits never "
               "reach the call log, so the shared first pass that a run reads from the cache is not in its own "
               "calls. Helped counts the held-out items it helped against BASE in each fold, summed over the two "
               "folds.")
    if has_cr_only:
        caption += (f" {CR_ONLY} adds to CR's own calls the part of the shared first pass that only CR reads: the "
                    "placebo pass and the second read, on the same folds. The part both methods read, v0's task "
                    "outputs and their critiques, stays out.")
    caption += (" CR+shared adds the whole shared first passes on folds 1 and 2 (without R0 and the held-out "
                "passes); their calls name no task, so that row covers all tasks and both variants.")
    return table("CALLS_HELPED", caption, ("Task", "Variant", "Condition", "Calls", "Task calls", "Critic calls",
                                           "Helped", "Calls per helped item"), rows, num_cols=(3, 4, 5, 6, 7),
                 wide=True, note=nr.note())


def rule_lines(version: Mapping[str, Any], field: str) -> list[str]:
    """The rule lines of one field's block in a saved version, as the prompt shows them."""
    texts = version.get("instructions") or {}

    def text_of(rid: str) -> str:
        own = texts.get(instruction_key(rid, field))
        return " ".join(str(texts.get(rid, "") if own is None else own).split())

    return [RULE_LINE.format(rule_id=rid, text=text_of(rid))
            for rid in (version.get("rules_by_field") or {}).get(field, [])]


def listing_decision() -> str | None:
    """Listing 1: one decision record of the first kept correction and the change it made to the prompt."""
    rr = _load_script("report_reasons")
    for run in cr_runs():
        versions = {v["id"]: v for v in run.versions}
        for v in run.versions:
            if v.get("id") == "v0" or not v.get("rule_id"):
                continue
            ds = [d for d in run.decisions if d.staged_version == v["id"] and d.transition == "fixed"]
            if not ds:
                continue
            row = rr.decision_row(run, ds[0])
            keep = {k: row[k] for k in ("item_id", "field", "rule_id", "old_value", "new_value", "target_verdict",
                                        "target_quote", "transition", "new_verdict", "kept", "decided_by",
                                        "call_ids") if row.get(k)}
            field = v.get("field", "")
            parent = versions.get(v.get("parent", ""), {})
            diff = list(difflib.unified_diff(rule_lines(parent, field), rule_lines(v, field), lineterm="",
                                             fromfile=f"{v.get('parent')} {field}", tofile=f"{v['id']} {field}",
                                             n=0))
            text = json.dumps(keep, indent=1, ensure_ascii=False) + "\n\n" + "\n".join(diff or ["(no change)"])
            return (f'<pre class="listing">{esc(text)}</pre><p class="fig-caption">Listing 1. One decision record '
                    f'of run {esc(run.run_id)} (shortened) and the change {esc(v["id"])} made to the rules of '
                    f'{esc(field)}.</p>')
    return None


# --------------------------------------------------------------------------- listings of the prompts (appendix)

LISTING_MAX_VALUES = 20      # a list of more allowed values than this is cut to a marker line in a listing
CUT_OPEN, CUT_CLOSE = "\x01", "\x02"     # around a cut marker in listing text (set in italics)
ALLOWED_BLOCK = re.compile(r"^ALLOWED VALUES \(one per line\):$")
ALLOWED_INLINE = re.compile(r"^(ALLOWED VALUES: )(.*)$")
BLOCK_END = re.compile(r"^(\{rules:|[A-Z][A-Z ]*:|$)")


def cut_values(text: str) -> str:
    """A prompt text with each list of more than LISTING_MAX_VALUES allowed values cut: a one-per-line list to its
    header and one marker line, an inline list to its first three values and a marker."""
    out: list[str] = []
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        i += 1
        if ALLOWED_BLOCK.match(line):
            k = i
            while k < len(lines) and not BLOCK_END.match(lines[k]):
                k += 1
            if k - i > LISTING_MAX_VALUES:
                out.append(f"{CUT_OPEN}[{k - i} allowed values, one per line, cut for length]{CUT_CLOSE}")
                i = k
            continue
        m = ALLOWED_INLINE.match(line)
        if m:
            values = m.group(2).split(", ")
            if len(values) > LISTING_MAX_VALUES:
                out[-1] = (f"{m.group(1)}{', '.join(values[:3])}, {CUT_OPEN}[{len(values) - 3} more allowed "
                           f"values, cut for length]{CUT_CLOSE}")
    return "\n".join(out)


def listing_pre(lines: Iterable[str]) -> str:
    """A listing block: one line element per text line, so a long line wraps with a hanging indent and a cut marker
    is set in italics."""
    spans = []
    for line in lines:
        body = esc(line).replace(CUT_OPEN, '<span class="cut">').replace(CUT_CLOSE, "</span>")
        spans.append(f'<span class="ln">{body if line.strip() else " "}</span>')
    return f'<pre class="listing prompt">{"".join(spans)}</pre>'


def listing_head(text: str) -> str:
    return f'<p class="listing-head">{text}</p>'


def frozen_sha256(path: Path) -> dict[str, str]:
    """file name -> sha256, as tasks/FROZEN.sha256 records them."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})\s+(\S+)$", line.strip())
        if m:
            out[m.group(2)] = m.group(1)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def listing_task_prompts() -> str | None:
    """Every base prompt in tasks/prompts/ in full and its planted copy as a unified difference from it, lists of
    more than LISTING_MAX_VALUES allowed values cut to a marker, each file with the sha256 tasks/FROZEN.sha256
    records (checked against the file)."""
    prompts = Path(config.TASKS_DIR) / "prompts"
    frozen_path = Path(config.TASKS_DIR) / "FROZEN.sha256"
    if not frozen_path.is_file():
        return None
    frozen = frozen_sha256(frozen_path)
    out = [f'<p class="fig-caption listing-caption">Listing [[LN_TASK_PROMPTS]]. The task prompts in '
           f'<code>tasks/prompts/</code>: each base prompt in full, and its planted copy as a unified difference from '
           f'it, with lines of context. Each file\'s sha256 is the one <code>tasks/FROZEN.sha256</code> records. A '
           f'list of more than {LISTING_MAX_VALUES} allowed values is cut to a marker in italics, in both files '
           f'before the difference is taken.</p>']
    for t in TASK_ORDER:
        names = (f"{t}.base_prompt.txt", f"{t}.planted_prompt.txt")
        texts = []
        for name in names:
            path = prompts / name
            if not path.is_file() or name not in frozen:
                return None
            if sha256_file(path) != frozen[name]:
                raise BuildError(f"tasks/prompts/{name} does not match its sha256 in tasks/FROZEN.sha256")
            texts.append(cut_values(path.read_text(encoding="utf-8").rstrip("\n")))
        base, planted = texts
        out.append(listing_head(f"<code>{esc(names[0])}</code>, sha256 {hash_html(frozen[names[0]])}"))
        out.append(listing_pre(base.split("\n")))
        diff = list(difflib.unified_diff(base.split("\n"), planted.split("\n"), fromfile=names[0], tofile=names[1],
                                         lineterm="", n=1))
        out.append(listing_head(f"<code>{esc(names[1])}</code>, sha256 {hash_html(frozen[names[1]])}, as its "
                                "difference from the base"))
        out.append(listing_pre(diff or ["(no difference)"]))
    return '<div class="listing-group">' + "".join(out) + "</div>"


def frozen_files(layer: str) -> dict[str, str] | None:
    """repo path -> sha256 of the files a freeze (results/frozen/<layer>.json) hashes, or None without it."""
    path = Path(config.FROZEN_DIR) / f"{layer}.json"
    if not path.is_file():
        return None
    files = read_json(path).get("files")
    return {str(k): str(v) for k, v in files.items()} if isinstance(files, Mapping) else None


def _module_hash(module: Any, layers: Mapping[str, Mapping[str, str]]) -> tuple[str, str]:
    """(layer, sha256) of a module's file as its freeze records it; the file on disk must match."""
    rel = Path(module.__file__).resolve().relative_to(ROOT).as_posix()
    for layer, files in layers.items():
        if rel in files:
            if sha256_file(ROOT / rel) != files[rel]:
                raise BuildError(f"{rel} does not match its sha256 in results/frozen/{layer}.json")
            return layer, files[rel]
    raise BuildError(f"{rel} is in no freeze")


def _text_lines(*texts: str) -> list[str]:
    return [line for t in texts for line in str(t).split("\n")]


def judge_sections() -> list[tuple[str, str, list[str]]]:
    """(title, what it shows, lines) of each prompt of the method, read from its module."""
    example = load_task("squad2")
    critic_lines = _text_lines(critic.SYSTEM.format(quote_words=config.QUOTE_MAX_WORDS))
    critic_lines += ["", "Evidence rule line:"] + _text_lines(critic.EVIDENCE_RULE_LINE)
    critic_lines += ["", "Lines of the user message:"] + _text_lines(*critic.LINES.values())
    critic_lines += ["", "Type lines (TYPE:), by value type and grounding:"]
    critic_lines += [f"{shape_words(k)}: {v}" for k, v in critic.TYPE_LINES.items()]
    critic_lines += ["", "Witness formats of the code verdicts:"] + _text_lines(*critic.WITNESS.values())
    second_lines = _text_lines(second.system_text(example))
    second_lines += ["", "Line formats:"] + _text_lines(second.NEVER_EMPTY, second.LIST_LINE, second.LENGTH_LINE,
                                                         second.REPLY_LINE, f"{second.QUERY_LABEL}: {{query}}")
    system, user = induce.build_inducer_prompt(["{flagged value 1}", "{flagged value 2}"], ["{passed value 1}"])
    inducer_lines = _text_lines(system) + ["", "User message:"] + _text_lines(user)
    spec = SimpleNamespace(label="{label}", name="{name}", definition="{definition}", choices=True,
                           choice_values=["{value 1}", "{value 2}"])
    system, user = verify.contradiction_prompt(example, SimpleNamespace(query="{question}"), spec, "{passage}")
    contradiction_lines = _text_lines(system) + ["", "User message:"] + _text_lines(user)
    reflect_lines = ["Feedback call:"] + _text_lines(reflect.FEEDBACK_SYSTEM)
    reflect_lines += ["", "Edit call:"] + _text_lines(reflect.EDIT_SYSTEM.format(marker=reflect.MARKER.format(n=1)))
    reflect_lines += ["", "Lines of the user messages:"] + _text_lines(*reflect.LINES.values())
    reflect_lines += ["", "Lines of the field specification:"] + _text_lines(*reflect.SPEC_LINES.values())
    reflect_lines += ["", "Marker line:"] + _text_lines(reflect.MARKER_LINE)
    return [
        ("The critic", "its system text (with QUOTE_MAX_WORDS filled in), the line formats of its user message, "
                       "its type lines and the witness formats", critic_lines),
        ("The second read", "its system text, shown for squad2 (the preamble, the evidence rule, one note per "
                            "field and the reply line), and its line formats", second_lines),
        ("The inducer", f"its system text and the frame of its user message, which shows at most "
                        f"{config.INDUCER_REJECTED} flagged and {config.INDUCER_ACCEPTED} passed values, each cut to "
                        f"{config.INDUCER_VALUE_CHARS} characters", inducer_lines),
        ("The contradiction check", "its system text and the frame of its user message (the allowed values on a "
                                    "closed field, the question when the item has one)", contradiction_lines),
        ("REFLECT", "the system texts of its feedback and edit calls and its line formats", reflect_lines),
    ]


def listing_judge_prompts() -> str | None:
    """The prompts of the method (critic, second read, inducer, contradiction check, REFLECT) as their modules hold
    them, each with its hash: the module's prompt_sha256() where it has one, else its file's sha256 in the freeze
    that holds it (F2, F3). None while a freeze file is missing."""
    layers = {k: v for k, v in (("F2", frozen_files("F2")), ("F3", frozen_files("F3"))) if v is not None}
    if len(layers) < 2:
        return None
    mods = (critic, second, induce, verify, reflect)
    file_hash = {m.__name__: _module_hash(m, layers) for m in mods}
    out = ['<p class="fig-caption listing-caption">Listing [[LN_JUDGE_PROMPTS]]. The prompts of the method, read '
           'from the frozen modules. A hash is the module\'s prompt hash where the module has one, else the sha256 '
           'of its file in the freeze that holds it. A word in braces, such as {label}, stands for what a call '
           'fills in.</p>']
    for (title, shows, lines), mod in zip(judge_sections(), mods):
        layer, fh = file_hash[mod.__name__]
        fname = f"<code>{esc(Path(mod.__file__).name)}</code>"
        if hasattr(mod, "prompt_sha256"):
            what = f"prompt hash {hash_html(mod.prompt_sha256())}"
            if mod is verify:
                what = f"hash of its system text {hash_html(mod.prompt_sha256())}"
        else:
            what = f"sha256 of the file in {layer} {hash_html(fh)}"
        out.append(listing_head(f"<b>{esc(title)}</b> ({fname}, {what}): {esc(shows)}."))
        out.append(listing_pre(lines))
    return '<div class="listing-group">' + "".join(out) + "</div>"


# --------------------------------------------------------------------------- figures

CAPTIONS: dict[str, str] = {
    "METHOD": "A prompt correction is kept only after its reason and its effect pass every check. The path of one "
              "correction: the outputs of version b, the code checks, the typed critique with its checked quote, "
              "the rule (recurrence, archetype, pattern, revolt guard and confirmation), the template instruction in "
              "the field's rules slot, the sample test, the re-run and re-verification of the whole fold, and the "
              "keep rule. The allowance is the share of protected outputs a content-free (placebo) edit breaks; a "
              "staging may break no more, on its sample controls (K3) and on the whole fold (K5). A staging that "
              "fails K1, K2 or K3, or meets a failed call in the sample, stops there, before the whole-fold re-run.",
    "CR_BASE": "[[CAP_CR_BASE]] Mean paired difference CR minus BASE on held-out items in score points, folds 1 "
               "and 2 pooled, with its 95% item-bootstrap interval; on the right, the items CR helped and hurt.",
    "HURT": "[[CAP_HURT]] Share of held-out items hurt against BASE, for CR and for REFLECT at the same call budget, "
            "folds 1 and 2 pooled; on the right, the counts of items hurt.",
    "FLAGS": "[[CAP_FLAGS]] Share of round-1 flags truly wrong against dev gold, by the first check that stopped "
             "each flag and for the flags behind kept corrections, with Wilson 95% intervals and the chance share "
             "of each row; CR dev runs of folds 1 and 2 pooled.",
    "PLANTED": "[[CAP_PLANTED]] Held-out restoration on the field of each planted cause CR may act on, (corrected "
               "minus planted) over (clean minus planted) on that field, folds 1 and 2 pooled, with its 95% "
               "item-bootstrap interval; 1 is full restoration. Causes planted in one field share its row.",
    "ABLATIONS": "[[CAP_ABLATIONS]] Change in dev net outputs (won minus lost, CR-x minus CR) when one check is "
                 "removed, on the planted prompts of [[ABL_TASKS_MAIN_TEXT]], fold 1, the items of both tasks "
                 "pooled, with its 95% item-bootstrap interval.",
}
FIG_FILES = {"METHOD": "fig1", "CR_BASE": "fig2", "HURT": "fig3", "FLAGS": "fig4", "PLANTED": "fig5",
             "ABLATIONS": "fig6"}


def figure_html(src: str, caption: str, n: int, width_in: float, wide: bool) -> str:
    cls = "figure wide" if wide else "figure"
    return (f'<div class="{cls}"><img src="{src}" style="width:{width_in}in">'
            f'<p class="fig-caption">Fig. {n}. {caption}</p></div>')


def figure_values(body: str, fig_dir: Path = FIG_DIR) -> dict[str, str]:
    """[[FIG_X]] and [[FIGN_X]] for every figure the body names, numbered by its first mention by either key. A
    figure the rules
    left undrawn (fewer than three points, or no interval excluding zero) is filled with nothing and its reason
    goes to [[FIGNOTE_X]]; a figure not built yet stays missing."""
    manifest_path = fig_dir / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    order = first_mentions(body, "FIG", "FIGN")
    vals: dict[str, str] = {}
    n = 0
    for k in order:
        entry = manifest.get(FIG_FILES.get(k, ""), {})
        if entry.get("status") == "no_chart":
            vals[f"FIG_{k}"] = ""
            vals[f"FIGNOTE_{k}"] = entry.get("reason", "")
            continue
        n += 1
        vals[f"FIGN_{k}"] = str(n)
        if entry.get("status") == "drawn" and (fig_dir / entry["file"]).is_file():
            vals[f"FIG_{k}"] = figure_html(f"fig/{entry['file']}", CAPTIONS.get(k, ""), n,
                                           float(entry["width_in"]), wide=k == "METHOD")
            vals[f"FIGLEFT_{k}"] = "; ".join(entry.get("left_out") or []) or "none"
            vals[f"FIGNOTE_{k}"] = ""
    return vals


# --------------------------------------------------------------------------- tables, references, filling

def first_mentions(body: str, *prefixes: str) -> list[str]:
    """The names X of [[<prefix>_X]] in order of first mention, any of the prefixes counting."""
    alt = "|".join(re.escape(p) for p in sorted(prefixes, key=len, reverse=True))
    order: list[str] = []
    for k in re.findall(rf"\[\[(?:{alt})_([A-Z0-9_]+)\]\]", body):
        if k not in order:
            order.append(k)
    return order


def number_tables(body: str, vals: dict[str, str]) -> None:
    """[[TN_X]]: tables in Roman numerals, by first mention of [[TABLE_X]] or [[TN_X]]. The text read includes
    the tables already made, so a table named only in another table's caption is numbered too."""
    text = body + "".join(v for k, v in vals.items() if k.startswith("TABLE_"))
    for n, k in enumerate(first_mentions(text, "TABLE", "TN"), 1):
        vals[f"TN_{k}"] = roman(n)


def number_listings(body: str, vals: dict[str, str]) -> None:
    """[[LN_X]]: listings by first mention of [[LISTING_X]] or [[LN_X]]. The decision record is Listing 1 in its
    own caption (listing_decision), so it must be the first listing the text names."""
    order = first_mentions(body, "LISTING", "LN")
    if "DECISION" in order and order[0] != "DECISION":
        raise BuildError(f"Listing 1 is the decision record, but the text names {order[0]} first")
    for n, k in enumerate(order, 1):
        vals[f"LN_{k}"] = str(n)


def break_out(text: str) -> str:
    """Place each full-width table (between BREAKOUT_OPEN and BREAKOUT_CLOSE) outside the two columns: where it
    sits in the two-column flow, close the columns before it and open them again after it; where a part has
    already placed it outside them, drop the marks."""
    token = re.compile(r"<div\b[^>]*>|</div>|" + re.escape(BREAKOUT_OPEN) + "|" + re.escape(BREAKOUT_CLOSE))
    stack = ["two-col"]
    out: list[str] = []
    pos = 0
    broke: bool | None = None
    for m in token.finditer(text):
        out.append(text[pos:m.start()])
        pos = m.end()
        t = m.group(0)
        if t == BREAKOUT_OPEN:
            if broke is not None:
                raise BuildError("a full-width table inside another")
            broke = bool(stack) and stack[-1] == "two-col"
            if broke:
                stack.pop()
                out.append("</div>")
        elif t == BREAKOUT_CLOSE:
            if broke is None:
                raise BuildError("the end of a full-width table with no start")
            if broke:
                stack.append("two-col")
                out.append('<div class="two-col">')
            broke = None
        elif t.startswith("</"):
            if stack:
                stack.pop()
            out.append(t)
        else:
            cls = re.search(r'class="([^"]*)"', t)
            stack.append(cls.group(1) if cls else "")
            out.append(t)
    out.append(text[pos:])
    if broke is not None:
        raise BuildError("a full-width table with no end")
    return "".join(out)


def number_refs(body: str, refs_html: str) -> tuple[str, str, list[str]]:
    """Replace [[REF:...]] by IEEE numbers in order of first citation and order the reference list to match.
    Returns the body, the reference list HTML and the cited keys with no entry."""
    entries = dict(re.findall(r'(?s)<p class="ref-item" data-key="([a-z0-9_]+)">(.*?)</p>', refs_html))
    order: list[str] = []
    for group in REF.findall(body):
        for key in (k.strip() for k in group.split(",")):
            if key and key not in order:
                order.append(key)
    missing = [k for k in order if k not in entries]
    uncited = sorted(set(entries) - set(order))
    if uncited:
        raise BuildError(f"references never cited: {uncited}")
    num = {k: i for i, k in enumerate(order, 1)}

    def cite(m: re.Match) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        return ", ".join(f'[<a href="#r{num[k]}">{num[k]}</a>]' if k in entries else f"[[REF:{k}]]" for k in keys)

    body = REF.sub(cite, body)
    items = [f'<p class="ref-item" id="r{num[k]}">[{num[k]}] {entries[k].strip()}</p>' for k in order if k in entries]
    refs = '<div class="sec-head">References</div><div class="ref-list">\n' + "\n".join(items) + "\n</div>"
    return body, refs, missing


def fill(text: str, vals: Mapping[str, str], missing: set[str]) -> str:
    def one(m: re.Match) -> str:
        k = m.group(1)
        if k not in vals:
            missing.add(k)
            return m.group(0)
        return str(vals[k])

    for _ in range(3):                      # captions and tables hold keys too (a table number, a setting)
        text = KEY.sub(one, text)
    return text


def check_dashes(text: str) -> None:
    for d in DASHES:
        if d in text:
            i = text.index(d)
            raise BuildError(f"dash U+{ord(d):04X} in the HTML near {text[max(0, i - 40):i + 40]!r}")


PDF_MATCH_CHARS = 24         # the letters and digits of a block's start and of its end looked for in the PDF's text


def _letters(text: str) -> str:
    """The ASCII letters and digits of a text, lower case, accents dropped: what a block and the PDF's extracted
    text are compared on, so hyphenation, ligatures, small caps, spacing and punctuation do not matter."""
    flat = unicodedata.normalize("NFKD", text).lower()
    return "".join(ch for ch in flat if ch.isascii() and ch.isalnum())


class _Blocks(HTMLParser):
    """The text of every paragraph, list item, heading, listing and reference of a built page, and of the first
    cell of every table row."""
    CLASSES = ("sec-head", "subsec-head", "ref-item", "listing-head")

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.open: list[tuple[str, list[str]]] = []
        self.cell = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        cls = (dict(attrs).get("class") or "").split()
        if tag == "tr":
            self.cell = 0
        if tag in ("td", "th"):
            self.cell += 1
        if (tag in ("p", "li", "pre") or (tag == "td" and self.cell == 1)
                or (tag == "div" and any(c in cls for c in self.CLASSES))):
            self.open.append((tag, []))

    def handle_endtag(self, tag: str) -> None:
        if self.open and self.open[-1][0] == tag:
            self.blocks.append("".join(self.open.pop()[1]))

    def handle_data(self, data: str) -> None:
        if self.open:
            self.open[-1][1].append(data)


def check_pdf_text(doc: str, pdf: Path) -> None:
    """Every block of the built HTML must reach the PDF: weasyprint can drop pages of text, or table rows, when a
    table that spans both columns meets a page break. The start and the end of each block (PDF_MATCH_CHARS
    letters and digits) are looked for in the PDF's text (pdftotext), page numbers left out."""
    out = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", str(pdf), "-"], check=True, capture_output=True)
    pages = []
    for page in out.stdout.decode("utf-8").split("\f"):
        lines = page.rstrip().split("\n")
        if lines and lines[-1].strip().isdigit():
            lines = lines[:-1]
        pages.append("\n".join(lines))
    text = _letters("\n".join(pages))
    parser = _Blocks()
    parser.feed(doc[doc.index("<body"):])
    missing = []
    for block in parser.blocks:
        flat = _letters(block)
        if len(flat) < 6:
            continue
        if flat[:PDF_MATCH_CHARS] not in text or flat[-PDF_MATCH_CHARS:] not in text:
            missing.append(" ".join(block.split())[:80])
    if missing:
        raise BuildError(f"{len(missing)} blocks of the HTML are not in the PDF (weasyprint lost them at a page "
                         f"break; move the full-width table or figure before them): {missing[:5]}")


def draft() -> bool:
    return os.environ.get("DRAFT") == "1"


def leakcheck(*paths: Path) -> None:
    """Run the CR_LEAKCHECK command on `paths`. Only a DRAFT build may go on without it (the writing rules ask for
    a leak check before every build that leaves the machine)."""
    cmd = os.environ.get("CR_LEAKCHECK", "").strip()
    if not cmd:
        if not draft():
            raise BuildError("CR_LEAKCHECK is not set: only a DRAFT=1 build may skip the leak check")
        print("leak check not run (CR_LEAKCHECK is not set; DRAFT build)")
        return
    r = subprocess.run(shlex.split(cmd) + [str(p) for p in paths])
    if r.returncode != 0:
        raise BuildError(f"leak check failed on {', '.join(str(p) for p in paths)}")


def parts() -> list[Path]:
    return sorted(PARTS_DIR.glob("*.html"))


def section_values(body: str) -> dict[str, str]:
    """[[SEC_<WORD>]]: the Roman number of each numbered section, by the first word of its heading."""
    return {f"SEC_{title.split()[0].upper()}": num
            for num, title in re.findall(r'<div class="sec-head">([IVXL]+)\. ([^<]+)</div>', body)}


def all_values(body: str) -> dict[str, str]:
    """Every value the text may name. `body` is the whole text (the head and the parts), which numbers the
    figures, tables and listings by first mention."""
    vals: dict[str, str] = section_values(body)
    vals.update(settings_values())
    vals.update(module_values())
    vals.update(night_values())
    vals.update(split_values())
    vals.update(spec_values())
    vals.update(env_values())
    vals.update(count_values())
    vals.update({"TABLE_VERDICTS": table_verdicts(), "TABLE_CHECKS": table_checks(), "TABLE_FIXES": table_fixes(),
                 "TABLE_TEMPLATES": appendix_templates(), "TABLE_QUESTIONS": appendix_questions(),
                 "TABLE_SETTINGS": appendix_settings()})
    for key, make in (("TABLE_TASKS", table_tasks), ("TABLE_CONDITIONS", table_conditions),
                      ("TABLE_MAIN", table_main), ("TABLE_PLANTED", table_planted),
                      ("TABLE_CORRECTIONS", table_corrections), ("TABLE_COST", table_cost),
                      ("TABLE_ABLATIONS", table_ablations), ("TABLE_FLAG_PRECISION", table_flag_precision),
                      ("TABLE_R0", table_r0), ("TABLE_FUNNEL", table_funnel),
                      ("TABLE_CALLS_HELPED", table_calls_helped),
                      ("LISTING_DECISION", listing_decision), ("LISTING_TASK_PROMPTS", listing_task_prompts),
                      ("LISTING_JUDGE_PROMPTS", listing_judge_prompts)):
        made = make()
        if made is not None:
            vals[key] = made
    vals.update(results_values())
    vals.update(figure_values(body))
    number_tables(body, vals)
    number_listings(body, vals)
    return vals


# The prose keys of the results: written in the parts once the numbers exist, never by scripts/make_figdata.py.
PROSE_KEY = re.compile(r"^(R_.*_TEXT|R_DISCUSSION_.*|R_CONCLUSION|R_ROOM_GATE|R_TIERS_REACHED|R_SETTINGS_ORIGIN)$")
RESULT_KEY = re.compile(r"^R_[A-Z0-9_]+$")


def results_values() -> dict[str, str]:
    """[[R_...]]: the numbers the results text names, from results/figdata/values.json (a flat map of key to
    display string, written by scripts/make_figdata.py), if there. A key that is not a results key, a prose key,
    or a value that is not a display string stops the build. A key whose inputs were not reached reads "not run"
    (values_meta.json gives the reason)."""
    path = Path(config.RESULTS_DIR) / "figdata" / "values.json"
    if not path.is_file():
        return {}
    data = read_json(path)
    if not isinstance(data, Mapping):
        raise BuildError("results/figdata/values.json is not a flat map of key to display string")
    bad = sorted(str(k) for k in data if not RESULT_KEY.match(str(k)))
    if bad:
        raise BuildError(f"results/figdata/values.json holds keys that are not results keys: {bad[:5]}")
    prose = sorted(str(k) for k in data if PROSE_KEY.match(str(k)))
    if prose:
        raise BuildError(f"results/figdata/values.json holds prose keys, which the parts write: {prose[:5]}")
    raw = sorted(str(k) for k, v in data.items() if not isinstance(v, str))
    if raw:
        raise BuildError(f"results/figdata/values.json holds values that are not display strings: {raw[:5]}")
    return {str(k): v for k, v in data.items()}


def results_meta() -> dict[str, Any]:
    """results/figdata/values_meta.json (the analysis header and the reason behind each "not run" key), or {}."""
    path = Path(config.RESULTS_DIR) / "figdata" / "values_meta.json"
    if not path.is_file():
        return {}
    data = read_json(path)
    return dict(data) if isinstance(data, Mapping) else {}


def results_deviation(meta: Mapping[str, Any] | None = None) -> str:
    """The deviation text the analysis header records (the script changed after its pre-registration record), or
    "" when there is none."""
    meta = results_meta() if meta is None else meta
    header = meta.get("header") if isinstance(meta.get("header"), Mapping) else {}
    text = meta.get("deviation") or header.get("deviation") or ""
    return " ".join(str(text).split())


LIMITATIONS_FIRST = re.compile(r'(?s)(<div class="sec-head">[IVXL]+\. Limitations</div>\s*<p\b[^>]*>.*?</p>)')


def add_deviation(body: str, deviation: str) -> str:
    """With a deviation, a fixed paragraph after the first paragraph of the Limitations section, stating it."""
    if not deviation:
        return body
    m = LIMITATIONS_FIRST.search(body)
    if m is None:
        raise BuildError("the analysis records a deviation, but the text has no Limitations section to state it in")
    para = ("<p><i>Deviation from the recorded analysis.</i> The analysis script that made these results differs "
            "from the version whose sha256 was recorded before the held-out opening. Its record of the change: "
            f"{esc(deviation)}</p>")
    return body[:m.end()] + "\n" + para + body[m.end():]


def build(*, html_only: bool = False, proof: bool = False) -> Path:
    leakcheck(ROOT)
    body = "\n".join(p.read_text(encoding="utf-8") for p in parts())
    refs_html = (HERE / "refs.html").read_text(encoding="utf-8")
    head = (HERE / "head.html").read_text(encoding="utf-8")
    vals = all_values(head + "\n" + body)
    missing: set[str] = set()
    deviation = results_deviation()
    if deviation:
        print("the analysis records a deviation from its pre-registration record:", deviation)
    body = break_out(add_deviation(fill(body, vals, missing), deviation))
    head = fill(head, vals, missing)
    body, refs, missing_refs = number_refs(body, refs_html)
    missing |= {f"REF:{k}" for k in missing_refs}
    # Anything still in double brackets is a value not filled: a missing key, a missing reference, or a
    # placeholder the patterns above do not read (a misspelled citation such as [[REF:Key]] or [[ref:key]]).
    missing |= set(LEFTOVER.findall(head + body))
    if missing:
        if not draft():
            raise BuildError(f"missing values: {sorted(missing)}")
        print("DRAFT, missing:", ", ".join(sorted(missing)))
    css = (HERE / "style.css").read_text(encoding="utf-8")
    # en-US, not en: the hyphenation dictionary for plain "en" breaks words the British way (candid-ates)
    doc = (f'<!DOCTYPE html><html lang="en-US"><head><meta charset="UTF-8"><title>{TITLE}</title><style>{css}</style>'
           f'</head><body><div class="page">{head}<div class="two-col">{body}{refs}</div></div></body></html>')
    check_dashes(doc)
    OUT_HTML.write_text(doc, encoding="utf-8")
    leakcheck(OUT_HTML)
    print("wrote", OUT_HTML)
    if html_only:
        return OUT_HTML
    subprocess.run(["weasyprint", str(OUT_HTML), str(OUT_PDF)], check=True, cwd=HERE)
    check_pdf_text(doc, OUT_PDF)
    print("wrote", OUT_PDF)
    if proof:
        PROOF_DIR.mkdir(exist_ok=True)
        # 72 pixels per inch: one pixel per point, the size the page prints at
        subprocess.run(["pdftoppm", "-r", "72", "-png", str(OUT_PDF), str(PROOF_DIR / "page")], check=True)
        print("wrote", PROOF_DIR)
    return OUT_PDF


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the paper.")
    ap.add_argument("--figures", action="store_true", help="draw the figures first (paper/figures.py)")
    ap.add_argument("--html-only", action="store_true", help="write the HTML, not the PDF")
    ap.add_argument("--proof", action="store_true", help="render every PDF page to paper/proof/")
    args = ap.parse_args(argv)
    try:
        if args.figures:
            r = subprocess.run([SYSTEM_PY, "-I", "-B", str(HERE / "figures.py")])
            if r.returncode != 0:
                raise BuildError(f"paper/figures.py exited with {r.returncode} (a figure has style problems)")
        build(html_only=args.html_only, proof=args.proof)
    except BuildError as exc:
        print(f"build stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
