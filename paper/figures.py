"""Charts of the paper, built only from raw files under results/:

    /opt/homebrew/bin/python3.11 -I paper/figures.py [--results DIR] [--out DIR] [--only fig2 fig4 ...]

(matplotlib is not a dependency of the package; this script runs under the system Python 3.11 that has it.)

Rules every chart follows, checked by check_style() before it is saved:

* one chart per figure: one axes, no subplots, no insets;
* 3.45 in wide (one column), saved at that size with no tight bounding box; only the method diagram (figure 1)
  uses the text width, 7.1 in; the HTML places each image at its own width, so it prints at the size it was drawn;
* every text element at least 8 pt at that size, in DejaVu Sans (matplotlib's bundled font), and inside the figure;
* every share is shown with its "k of n"; a row with nothing behind it (0 of 0), and a partial row ("complete":
  false, or a pooled planted row with a reason: a fold or task it pools did not run), is left out of the chart and
  named in the figure manifest (by the row's own "reason" when it has one), so the text can name it; a chart needs at
  least three points, else no chart is drawn and the numbers go in a table; figure 6 is drawn only if an interval
  excludes zero.

Inputs. Every figure reads results/figdata/, which scripts/make_figdata.py writes from the sealed runs, in the row
shapes below. Each file is {"format": "checked-reasons/figdata/1", "name", header fields, "left_out": [...],
"rows": [...]}; a row a planned comparison could not fill is still written, with n 0, its numbers null and
"reason": "<job id>: <status>, <reason>". A row of paired.json or scores.json carries "complete", false when a
pooled row misses a fold or a row for all tasks misses a task; such a row keeps the numbers of what ran and its
reason, and no chart or table shows it as the pooled value. Shares, scores and differences are on the 0 to 1
scale (shown here as percent or score points); restoration is a ratio; the ablation deltas are counts of outputs.

    paired.json    rows {"task" (a task or "ALL"), "variant", "fold" ("1", "2", "3", "pooled", "pooled_1_3"),
                         "a", "b" (a minus b), "n", "mean_diff", "lo", "hi", "helped", "hurt", "unchanged",
                         "only_base", "only_other", "sign_p", "p_holm", "p_holm8", "family", "fold_means",
                         "helps", "no_harm", "beats", "cluster_lo", "cluster_hi", "cluster_claim_changed",
                         "fold_free", "subsample", "runs", "reason", "complete"}
                   figure 2: a CR, b BASE, fold "pooled", the four tasks; figure 3: a CR or REFLECT, b BASE,
                   fold "pooled", the share hurt (k = hurt, n = n)
    planted.json   rows {"cause", "group" ("<task>.<field>"), "causes_in_group", "task", "field", "kind",
                         "cr_may_act", "condition", "fold" ("1", "2", "3", "pooled"), "damage", "restoration",
                         "lo", "hi", "n", "undefined", "trials", "found_k", "proposed_k", "kept_k", "named_k",
                         "named_scoped_k", "stopped_by" ({fold: check or null}), "reason"}, plus one row per
                         condition with "cause": "ALL" (the named rate)
                   figure 5: fold "pooled", CR and REFLECT, one row per group of a cause CR may act on
    funnel.json    rows {"bucket", "k", "n", "flags", "chance", "chance_n", "lo", "hi", "reason"}, with a
                         "stopped_any" row (every bucket but kept) that the figure does not draw; also "per_run"
                         and "totals"
                   figure 4
    ablations.json rows {"task" (a task or "e2e+banking77"), "variant", "condition", "fold", "figure",
                         "delta_net", "lo", "hi", "n_items", "won_x", "lost_x", "won_cr", "lost_cr", "kept_x",
                         "kept_cr", "heldout": {"n", "mean_diff", "lo", "hi", "helped", "hurt", "sign_p",
                         "p_holm", "family"}, "reason"}
                   figure 6: the rows with "figure" true (dev net outputs, CR-x minus CR)

paper/build.py reads the same folder for its tables: scores.json (rows {"task", "variant", "fold", "condition",
"field", "subset", "n", "score", "lo", "hi", "fold_free", "reason", "complete"}) and paired.json for the main
results table, planted.json for the planted causes, corrections.json for the kept corrections, cost.json,
calls_helped.json, ablations.json (the rows with "figure" false), flag_precision.json, funnel.json, r0.json and
coverage.json (what ran, for the conditions table) for theirs, and
values.json, a flat {"R_...": text} map of the numbers in the results text (values_meta.json gives the reason for
each "not run").

For each figure the script writes fig/<name>.png and records in fig/manifest.json its size, the style problems
found (none, or the build stops), the rows left out, the reason a chart was not drawn, and the sha256 of every
input file it read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config  # noqa: E402
from checked_reasons.verdicts import VERDICT_KEYS  # noqa: E402

N_VERDICTS = len(VERDICT_KEYS)

FIG_DIR = HERE / "fig"
RESULTS = ROOT / "results"
MANIFEST = "manifest.json"
FIGDATA = "figdata"   # results/figdata/: the rows of every chart, written by scripts/make_figdata.py

COL_W = 3.45          # inches: one column (the column box is about 3.49 in, so nothing is scaled up)
TEXT_W = 7.1          # inches: the text width, for the method diagram only
DPI = 300
MIN_PT = 8.0
FONT = "DejaVu Sans"
MIN_POINTS = 3

# Colors: blue is CR and orange is REFLECT, used for nothing else; every other mark and all text are black or gray.
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, GRAY, PALE = "#191919", "#666666", "#e6e6e6", "#8c8c8c", "#f3f3f3"
SERIES_COLOR = {"CR": BLUE, "REFLECT": ORANGE}
TASKS = ("squad2", "e2e", "banking77", "cord")
VARIANTS = ("natural", "planted")
# Funnel buckets in the order a flag meets the checks (plan 5.3 item 3), "kept" last.
# The funnel buckets of the flag audit, in the order a flag meets the checks (the same tuple as the audit's, which
# a test compares), "kept" last.
FUNNEL_ORDER = ("critic_error", "unparsed", "quote", "claim", "confirm", "recurrence", "venture", "revolt",
                "blocked", "persists", "refused_before", "stale", "not_staged", "non_vacuous", "disc_test", "fixes",
                "breaks", "kind", "floor", "net", "errors", "kept")
FUNNEL_LABEL = {"critic_error": "critic call failed", "unparsed": "unparsed critique", "quote": "quote not found",
                "claim": "claim failed", "confirm": "not confirmed", "recurrence": "too few to recur",
                "venture": "field not produced", "revolt": "revolt guard", "blocked": "blocked",
                "persists": "persists under rule", "refused_before": "refused earlier", "stale": "stale",
                "not_staged": "never staged", "non_vacuous": "K2 non-vacuous", "disc_test": "K3 sample test",
                "fixes": "K4 fixes", "breaks": "K5 breaks", "kind": "K6 kind", "floor": "K7 floor", "net": "K8 net",
                "errors": "K9 errors", "kept": "kept"}

RC = {
    "font.family": FONT, "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8, "figure.titlesize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": DPI, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
}


# --------------------------------------------------------------------------- data (no matplotlib needed)

@dataclass
class Prepared:
    """One figure's rows after the rules: what is drawn, what is left out and why no chart is drawn."""

    name: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    left_out: list[str] = field(default_factory=list)
    no_chart: str = ""
    inputs: dict[str, str] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)


class MissingInput(Exception):
    """An input file of a figure is not there (the figure is skipped)."""


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(results: Path, name: str) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The rows of results/figdata/<name> ({"rows": [...]} or a bare list) and the file's sha256."""
    path = Path(results) / FIGDATA / name
    if not path.is_file():
        raise MissingInput(str(path))
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list of rows")
    return [dict(r) for r in rows], {f"{FIGDATA}/{name}": sha256(path)}


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval of k of n (95% by default)."""
    if n <= 0:
        raise ValueError("Wilson interval of 0 of 0")
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def k_of_n(k: int, n: int) -> str:
    return f"{int(k)} of {int(n)}"


def _min_points(p: Prepared, n: int) -> Prepared:
    if n < MIN_POINTS and not p.no_chart:
        p.no_chart = f"{n} point{'s' if n != 1 else ''}: fewer than {MIN_POINTS}, so the numbers go in a table"
    return p


def _task_order(row: dict[str, Any]) -> tuple:
    t, v = row.get("task", ""), row.get("variant", "")
    return (TASKS.index(t) if t in TASKS else len(TASKS), t, VARIANTS.index(v) if v in VARIANTS else 9, v)


PARTIAL = "partial: a fold or task it pools did not run"


def _partial(r: Mapping[str, Any]) -> bool:
    """True for a row marked "complete": false (a pooled row that misses a fold, or a row for all tasks that
    misses a task): its numbers stand on part of the plan, so no chart draws them as the pooled value."""
    return r.get("complete") is False


def _why_empty(r: Mapping[str, Any]) -> str:
    """Why a row is not drawn: its own reason ("<job id>: <status>, <reason>"), else partial, else 0 of 0."""
    return str(r.get("reason") or (PARTIAL if _partial(r) and int(r.get("n") or 0) > 0 else "0 of 0"))


def _drawable(r: Mapping[str, Any], *keys: str) -> bool:
    """True when a row is complete, has items behind it and every number the chart needs."""
    return not _partial(r) and int(r.get("n") or 0) > 0 and all(r.get(k) is not None for k in keys)


def prep_fig2(paired: list[dict[str, Any]]) -> Prepared:
    """CR minus BASE, folds pooled, one row per task and variant (the rows of all tasks are not drawn)."""
    p = Prepared("fig2")
    for r in sorted((r for r in paired if r.get("task") in TASKS and r.get("a") == "CR" and r.get("b") == "BASE"
                     and str(r.get("fold")) == "pooled"), key=_task_order):
        label = f"{r['task']} {r['variant']}"
        if not _drawable(r, "mean_diff", "lo", "hi", "helped", "hurt"):
            p.left_out.append(f"{label}: {_why_empty(r)}")
            continue
        p.rows.append({"label": label, "x": 100 * float(r["mean_diff"]), "lo": 100 * float(r["lo"]),
                       "hi": 100 * float(r["hi"]), "helped": int(r["helped"]), "hurt": int(r["hurt"]),
                       "n": int(r["n"])})
    return _min_points(p, len(p.rows))


def prep_fig3(paired: list[dict[str, Any]]) -> Prepared:
    """Share of held-out items hurt (vs BASE) for CR and for REFLECT, folds pooled, per task and variant (the rows
    of all tasks are not drawn)."""
    p = Prepared("fig3")
    by: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in paired:
        if (r.get("task") in TASKS and r.get("b") == "BASE" and r.get("a") in SERIES_COLOR
                and str(r.get("fold")) == "pooled"):
            by.setdefault((r["task"], r["variant"]), {})[r["a"]] = r
    for (task, variant) in sorted(by, key=lambda k: _task_order({"task": k[0], "variant": k[1]})):
        label = f"{task} {variant}"
        pair = by[(task, variant)]
        series = {}
        for cond in SERIES_COLOR:
            r = pair.get(cond)
            if r is None or not _drawable(r, "hurt"):
                p.left_out.append(f"{label} {cond}: {_why_empty(r)}" if r is not None else f"{label} {cond}: no run")
                continue
            k, n = int(r["hurt"]), int(r["n"])
            series[cond] = {"x": 100 * k / n, "k": k, "n": n}
        if len(series) < 2:
            continue                                  # a row is a pair; a lone point says nothing about the pair
        ns = {s["n"] for s in series.values()}
        right = (f"{series['CR']['k']} / {series['REFLECT']['k']} of {ns.pop()}" if len(ns) == 1
                 else f"{series['CR']['k']} of {series['CR']['n']} / {series['REFLECT']['k']} of "
                      f"{series['REFLECT']['n']}")
        p.rows.append({"label": label, "series": series, "right": right})
    return _min_points(p, len(p.rows))


def is_dev_run(run_id: str, condition: str) -> bool:
    """True for the id of a dev run of `condition`: "<task>.<fold>.<variant>.<condition>" (the night runner's
    dev_run_id; a condition id may hold a dot, as J1.5 does). A held-out run ("<task>.heldout.<variant>.<condition>")
    and a folder an interrupted run left ("<run id>.interrupted-N") are not."""
    parts = run_id.split(".", 3)
    return len(parts) == 4 and parts[1] != "heldout" and parts[3] == condition


def funnel_rows(audits: Sequence[Mapping[str, Any]], condition: str = "CR") -> list[dict[str, Any]]:
    """Pool the funnels of audit documents ({"funnel": cr_eval.audit.funnel(...)}) of the dev runs of one
    condition (is_dev_run): per bucket, k = flags truly wrong and n = flags with gold, summed over the runs; the
    chance share is the mean of the runs' chance shares weighted by n. scripts/make_figdata.py pools by this rule
    into funnel.json, which figure 4 reads; this function keeps the rule written out next to the figure."""
    acc: dict[str, dict[str, float]] = {}
    for doc in audits:
        funnel = doc.get("funnel", doc)
        if not is_dev_run(str(funnel.get("run", "")), condition):
            continue
        for bucket, b in (funnel.get("buckets") or {}).items():
            a = acc.setdefault(bucket, {"k": 0, "n": 0, "chance_w": 0.0, "chance_n": 0})
            n = int(b.get("with_gold") or 0)
            a["k"] += int(b.get("wrong") or 0)
            a["n"] += n
            if b.get("chance") is not None and n:
                a["chance_w"] += float(b["chance"]) * n
                a["chance_n"] += n
    return [{"bucket": k, "k": a["k"], "n": a["n"],
             "chance": (a["chance_w"] / a["chance_n"]) if a["chance_n"] else None} for k, a in acc.items()]


def prep_fig4(funnel: list[dict[str, Any]]) -> Prepared:
    """Share of flags truly wrong, per check that stopped them and for the kept ones, with the chance share. The
    "stopped_any" row of funnel.json (every bucket but kept) is for the text and is not drawn."""
    p = Prepared("fig4")
    rank = {b: i for i, b in enumerate(FUNNEL_ORDER)}
    for r in sorted((r for r in funnel if r.get("bucket") != "stopped_any"),
                    key=lambda r: (rank.get(r.get("bucket"), len(rank)), str(r.get("bucket")))):
        b = str(r["bucket"])
        label = FUNNEL_LABEL.get(b, b.replace("_", " "))
        k, n = int(r.get("k") or 0), int(r.get("n") or 0)
        if n <= 0:
            p.left_out.append(f"{label}: {_why_empty(r)}")
            continue
        lo, hi = wilson(k, n)
        chance = r.get("chance")
        p.rows.append({"label": label, "x": 100 * k / n, "lo": 100 * lo, "hi": 100 * hi, "k": k, "n": n,
                       "chance": None if chance is None else 100 * float(chance)})
    chances = [r["chance"] for r in p.rows]
    # one vertical chance line only if every row has the same chance share; otherwise a tick on each row
    p.extra["one_chance_line"] = (bool(chances) and None not in chances
                                  and max(chances) - min(chances) < 1e-9)
    return _min_points(p, len(p.rows))


DAMAGE_TOL = 1e-9    # the slack cr_eval.planted uses when a damage of exactly the minimum is compared


def _no_restoration(r: Mapping[str, Any]) -> str:
    """Why a row of a cause CR may act on has no restoration to draw: its reason, partial, a planted damage under
    the minimum, or a statistic that is undefined although the damage passed."""
    if r.get("reason"):
        return str(r["reason"])
    if _partial(r):
        return PARTIAL
    damage = r.get("damage")
    if damage is not None and float(damage) < config.RESTORATION_MIN_DAMAGE - DAMAGE_TOL:
        return f"planted damage under {100 * config.RESTORATION_MIN_DAMAGE:.0f} points"
    return "undefined"


def prep_fig5(planted: list[dict[str, Any]]) -> Prepared:
    """Restoration on the field of each planted cause CR may act on, CR and REFLECT, folds pooled. Restoration is
    measured per field, so causes planted in one field (one group) share one row, labeled with those causes and
    the field. A cause CR may not act on is not drawn and is named; so is every row with no restoration."""
    p = Prepared("fig5")
    groups: dict[str, dict[str, Any]] = {}
    for r in planted:
        cause = str(r.get("cause", ""))
        if cause == "ALL" or str(r.get("fold")) != "pooled":
            continue
        key = str(r.get("group") or f"{r.get('task')}.{r.get('field')}")
        g = groups.setdefault(key, {"task": r.get("task"), "field": r.get("field"), "acts": [], "not": [],
                                    "series": {}, "missing": {}})
        if not r.get("cr_may_act", False):
            if cause not in g["not"]:
                g["not"].append(cause)
            continue
        if cause not in g["acts"]:
            g["acts"].append(cause)
        cond = r.get("condition")
        if cond not in SERIES_COLOR or cond in g["series"] or cond in g["missing"]:
            continue                                  # the rows of one group repeat the group's value
        damage = r.get("damage")
        small = damage is not None and float(damage) < config.RESTORATION_MIN_DAMAGE - DAMAGE_TOL
        # a row with a reason stands on part of its runs (a fold missing), so its value is not the pooled one
        if (small or r.get("reason") or _partial(r) or r.get("restoration") is None or r.get("lo") is None
                or r.get("hi") is None):
            g["missing"][cond] = _no_restoration(r)
        else:
            g["series"][cond] = {"x": float(r["restoration"]), "lo": float(r["lo"]), "hi": float(r["hi"])}
    ordered = sorted(groups.values(), key=lambda g: TASKS.index(g["task"]) if g["task"] in TASKS else len(TASKS))
    for g in ordered:
        drawn = False
        if g["acts"]:
            label = f"{' + '.join(g['acts'])} ({g['field']})"
            missing = {c: g["missing"].get(c, "no run") for c in SERIES_COLOR if c not in g["series"]}
            if not g["series"] and len(set(missing.values())) == 1:
                p.left_out.append(f"{label}: {next(iter(missing.values()))}")    # one reason for the whole row
            else:
                p.left_out.extend(f"{label} {c}: {why}" for c, why in missing.items())
                if g["series"]:
                    p.rows.append({"label": label, "series": g["series"], "task": g["task"]})
                    drawn = True
        for cause in g["not"]:
            p.left_out.append(f"{cause}: CR may not act on it (fixed by design), named in the table"
                              + (f", and it shares the {g['field']} field with {_join(g['acts'])}, so that row's "
                                 "restoration includes its damage" if drawn else ""))
    return _min_points(p, len(p.rows))


def _join(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def prep_fig6(ablations: list[dict[str, Any]]) -> Prepared:
    """Change in dev net outputs per ablation (the rows with "figure" true: the main-tier planted ablation tasks
    pooled); drawn only if some interval excludes zero."""
    p = Prepared("fig6")
    for r in sorted((r for r in ablations if r.get("figure") is True), key=lambda r: str(r["condition"])):
        if r.get("delta_net") is None or r.get("lo") is None or r.get("hi") is None or _partial(r):
            p.left_out.append(f"{r['condition']}: {r.get('reason') or 'no value'}")
            continue
        p.rows.append({"label": str(r["condition"]), "x": float(r["delta_net"]), "lo": float(r["lo"]),
                       "hi": float(r["hi"])})
    if p.rows and not any(r["lo"] > 0 or r["hi"] < 0 for r in p.rows):
        p.no_chart = "every interval includes zero: the rows go to the appendix table"
    return _min_points(p, len(p.rows))


# --------------------------------------------------------------------------- drawing

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(RC)
    return plt


def _measure(fig, texts: Iterable) -> float:
    """Widest of `texts` in inches (after a draw)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    widths = [t.get_window_extent(r).width for t in texts if t.get_visible() and t.get_text()]
    return (max(widths) if widths else 0.0) / fig.dpi


def _rows_axes(fig, labels: Sequence[str], right: Sequence[str] | None, *, legend: bool, xlabel: str,
               header: str = ""):
    """One axes for a horizontal dot plot, placed so the row labels (left), a column of right-hand texts with an
    optional header, the x label and an optional legend (top) all sit inside the figure."""
    ax = fig.add_axes([0.3, 0.2, 0.5, 0.6])
    y = list(range(len(labels)))[::-1]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    w, h = fig.get_size_inches()
    left = _measure(fig, ax.get_yticklabels()) + 0.12
    right_w = 0.0
    if right:
        probe = [fig.text(0, 0, s) for s in list(right) + ([header] if header else [])]
        right_w = _measure(fig, probe) + 0.1
        for t in probe:
            t.remove()
    bottom = BOTTOM_IN
    top = _top_in(legend, bool(header))
    ax.set_position([left / w, bottom / h, (w - left - right_w - 0.08) / w, (h - bottom - top) / h])
    if right:
        for yi, s in zip(y, right):
            ax.annotate(s, xy=(1, yi), xycoords=("axes fraction", "data"), xytext=(6, 0),
                        textcoords="offset points", ha="left", va="center", color=INK, annotation_clip=False)
        if header:
            ax.annotate(header, xy=(1, 1), xycoords="axes fraction", xytext=(6, 3), textcoords="offset points",
                        ha="left", va="bottom", color=INK2, annotation_clip=False)
    return ax, y


BOTTOM_IN = 0.42      # x tick labels and the x label, 8 pt each, with padding


def _top_in(legend: bool, header: bool) -> float:
    if legend:
        return 0.42 if header else 0.3
    return 0.2 if header else 0.08


def _height(n_rows: int, legend: bool, header: bool = False) -> float:
    return BOTTOM_IN + _top_in(legend, header) + 0.24 * max(n_rows, 3)


def _interval(ax, yi: float, lo: float, hi: float, color: str) -> None:
    ax.plot([lo, hi], [yi, yi], color=color, lw=1.0, zorder=2, solid_capstyle="butt")


def _legend(fig, handles) -> None:
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.0),
               handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)


def fig1_method():
    """The method for one correction, as one flow diagram (the only figure at text width)."""
    plt = _plt()
    from matplotlib.patches import FancyBboxPatch

    # Three rows of boxes (steps 1 to 4, steps 8 to 5, the two outcomes), each box a bold title and up to four
    # lines of text; the gap above the outcomes holds the three exit arrows and their labels.
    bw, bh, gap, pad = 1.64, 0.83, 0.14, 0.07
    margin, exit_gap, turn_gap = 0.06, 0.42, 0.32
    rows_y = [margin + 2 * bh + exit_gap + turn_gap, margin + bh + exit_gap, margin]
    height = rows_y[0] + bh + margin
    fig = plt.figure(figsize=(TEXT_W, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, TEXT_W)
    ax.set_ylim(0, height)
    ax.axis("off")
    xs = [margin + i * (bw + gap) for i in range(4)]
    # The numbers come from the settings, so the diagram cannot drift from them (K3: at least HIT_RATE of up to
    # DISC_TARGETS targets change; the breaks among up to DISC_CONTROLS controls stay within the placebo allowance).
    # The text of box 8 names K4 to K9 in order. K1 and K2 (no call) and K3 are decided before the whole fold is
    # re-run, and a failed call in the sample stops the staging for "errors" there too, so these failures leave
    # from box 6 (apply.stage: the early exits). Box 4 follows induce.py steps 5 to 9 (cluster by verdict and
    # archetype, eligibility, pattern, revolt guard, confirmation without peers for rules that can empty an
    # output); box 7 follows verify.py (code checks, pattern test, critic, contradiction check, agreement with
    # the second read).
    steps = [
        ("1. Outputs of version b", "every item, every field"),
        ("2. Code checks", "presence, allowed values,\nformat, range: a witness"),
        ("3. Typed critique", f"one of {N_VERDICTS} verdicts, with a\nquote found in the input"),
        ("4. Rule", f"{config.MIN_SUPPORT} or more checked reasons\nof one verdict and one\n"
                    "archetype; pattern,\nrevolt guard, confirmation"),
        ("5. Instruction", "a frozen template, put in\nthe field's rules slot"),
        ("6. Sample test (K3)", f"{100 * config.HIT_RATE:.0f}% of up to {config.DISC_TARGETS} targets\n"
                                f"change; controls (up to {config.DISC_CONTROLS})\nbreak within the allowance"),
        ("7. Re-run, re-verify", "whole fold: code checks,\npattern test, critic,\ncontradiction check,\n"
                                 "second read"),
        ("8. Keep rule K1 to K9", "fixes; breaks within the\nallowance; kind; floor; net;\nevery call answered"),
    ]
    pos = [(xs[0], rows_y[0]), (xs[1], rows_y[0]), (xs[2], rows_y[0]), (xs[3], rows_y[0]),
           (xs[3], rows_y[1]), (xs[2], rows_y[1]), (xs[1], rows_y[1]), (xs[0], rows_y[1])]
    contained = []

    def box(x, y, title, body, *, w=bw, h=bh, edge=INK2, face=PALE):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=face, ec=edge, lw=0.8)
        ax.add_patch(patch)
        t1 = ax.text(x + pad, y + h - 0.09, title, ha="left", va="top", fontweight="bold", color=INK)
        t2 = ax.text(x + pad, y + h - 0.26, body, ha="left", va="top", color=INK, linespacing=1.15)
        contained.extend([(t1, patch), (t2, patch)])

    for (title, body), (x, y) in zip(steps, pos):
        box(x, y, title, body)
    box(xs[0], rows_y[2], "Kept: version b + r", "its outputs are current;\nthe next candidate is\nstaged on top of it",
        edge=BLUE, face="#eaf2fc")
    # Refused spans from under box 7 to under the left part of box 6, so both exits land on it.
    rx = xs[1]
    early_x = xs[2] + 0.3
    rw = early_x + 0.18 - rx
    box(rx, rows_y[2], "Refused", "prompt and outputs stay at b;\nthe check that failed goes\nto the worklist",
        w=rw)

    arrow = dict(arrowstyle="-|>", color=INK, lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=8)
    mid = rows_y[0] + bh / 2
    for i in range(3):
        ax.annotate("", xy=(xs[i + 1], mid), xytext=(xs[i] + bw, mid), arrowprops=arrow)
    ax.annotate("", xy=(xs[3] + bw / 2, rows_y[1] + bh), xytext=(xs[3] + bw / 2, rows_y[0]), arrowprops=arrow)
    mid2 = rows_y[1] + bh / 2
    for i in (3, 2, 1):
        ax.annotate("", xy=(xs[i - 1] + bw, mid2), xytext=(xs[i], mid2), arrowprops=arrow)
    top2 = rows_y[2] + bh
    exit_mid = (rows_y[1] + top2) / 2
    down_x = xs[0] + bw / 2
    ax.annotate("", xy=(down_x, top2), xytext=(down_x, rows_y[1]), arrowprops=arrow)
    start = (xs[0] + bw - 0.08, rows_y[1])
    ax.annotate("", xy=(rx + 0.45, top2), xytext=start, arrowprops=arrow)
    ax.annotate("", xy=(early_x, top2), xytext=(early_x, rows_y[1]), arrowprops=arrow)
    ax.text(down_x - 0.07, exit_mid, "all pass", ha="right", va="center", color=INK2)
    ax.text(start[0] + 0.36, rows_y[1] - 0.12, "one fails", ha="left", va="center", color=INK2)
    ax.text(early_x + 0.08, exit_mid, "K1, K2 or K3 fails,\nor a sample call fails (errors)", ha="left",
            va="center", color=INK2, linespacing=1.15)
    ax.text(rx + rw + 0.15, rows_y[2] + bh / 2, "Kept or refused, every staging writes a decision\n"
            "record for each flagged or changed output.\nA reason that is not checked, or does not recur,\n"
            "is recorded in the worklist, never acted on.", ha="left", va="center", color=INK2, linespacing=1.15)
    fig.cr_contained = contained
    return fig


def fig2_cr_vs_base(p: Prepared):
    plt = _plt()
    rows = p.rows
    fig = plt.figure(figsize=(COL_W, _height(len(rows), False, True)))
    right = [f"+{r['helped']} / -{r['hurt']}" for r in rows]
    ax, y = _rows_axes(fig, [r["label"] for r in rows], right, legend=False,
                       xlabel="CR minus BASE, score points (95% interval)", header="helped / hurt")
    ax.axvline(0, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for yi, r in zip(y, rows):
        _interval(ax, yi, r["lo"], r["hi"], BLUE)
        ax.scatter([r["x"]], [yi], s=22, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
    return fig


def fig3_hurt(p: Prepared):
    plt = _plt()
    from matplotlib.lines import Line2D

    rows = p.rows
    fig = plt.figure(figsize=(COL_W, _height(len(rows), True, True)))
    ax, y = _rows_axes(fig, [r["label"] for r in rows], [r["right"] for r in rows], legend=True,
                       xlabel="held-out items hurt (vs BASE)", header="CR / REFLECT")
    for yi, r in zip(y, rows):
        xs = [r["series"][c]["x"] for c in SERIES_COLOR]
        ax.plot([min(xs), max(xs)], [yi, yi], color=GRAY, lw=0.8, zorder=1)
        for c, color in SERIES_COLOR.items():
            ax.scatter([r["series"][c]["x"]], [yi], s=22, color=color, edgecolor="white", lw=0.6, zorder=3)
    ax.xaxis.set_major_formatter(_percent())
    ax.set_xlim(left=0)
    _legend(fig, [Line2D([0], [0], lw=0, marker="o", mfc=c, mec="white", ms=5.5, label=k)
                  for k, c in SERIES_COLOR.items()])
    return fig


def fig4_flags(p: Prepared):
    plt = _plt()
    rows = p.rows
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(COL_W, _height(len(rows), True)))
    ax, y = _rows_axes(fig, [r["label"] for r in rows], [k_of_n(r["k"], r["n"]) for r in rows], legend=True,
                       xlabel="flagged outputs truly wrong (95% interval)")
    if p.extra.get("one_chance_line"):
        ax.axvline(rows[0]["chance"], color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for yi, r in zip(y, rows):
        _interval(ax, yi, r["lo"], r["hi"], INK)
        ax.scatter([r["x"]], [yi], s=22, color=INK, edgecolor="white", lw=0.6, zorder=3)
        if r["chance"] is not None and not p.extra.get("one_chance_line"):
            ax.plot([r["chance"]], [yi], marker="|", ms=9, mew=1.2, color=INK2, zorder=2)
    ax.xaxis.set_major_formatter(_percent())
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    chance = (Line2D([0], [0], color=INK2, lw=0.9, ls=(0, (4, 3)), label="chance share")
              if p.extra.get("one_chance_line") else
              Line2D([0], [0], lw=0, marker="|", ms=9, mew=1.2, color=INK2, label="chance share"))
    _legend(fig, [Line2D([0], [0], color=INK, lw=1.0, marker="o", mfc=INK, mec="white", ms=5.5,
                         label="truly wrong"), chance])
    return fig


def fig5_planted(p: Prepared):
    plt = _plt()
    from matplotlib.lines import Line2D

    rows = p.rows
    fig = plt.figure(figsize=(COL_W, _height(len(rows), True)))
    ax, y = _rows_axes(fig, [r["label"] for r in rows], None, legend=True,
                       xlabel="restoration (95% interval)")
    ax.axvline(0, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axvline(1, color=INK2, lw=0.9, ls=(0, (1, 2)), zorder=1)
    offsets = {"CR": 0.14, "REFLECT": -0.14}
    for yi, r in zip(y, rows):
        for c, s in r["series"].items():
            _interval(ax, yi + offsets[c], s["lo"], s["hi"], SERIES_COLOR[c])
            ax.scatter([s["x"]], [yi + offsets[c]], s=20, color=SERIES_COLOR[c], edgecolor="white", lw=0.6,
                       zorder=3)
    _legend(fig, [Line2D([0], [0], lw=1.0, color=c, marker="o", mfc=c, mec="white", ms=5.5, label=k)
                  for k, c in SERIES_COLOR.items()])
    return fig


def fig6_ablations(p: Prepared):
    plt = _plt()
    rows = p.rows
    fig = plt.figure(figsize=(COL_W, _height(len(rows), False)))
    ax, y = _rows_axes(fig, [r["label"] for r in rows], None, legend=False,
                       xlabel="dev net outputs, CR-x minus CR")
    ax.axvline(0, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    for yi, r in zip(y, rows):
        _interval(ax, yi, r["lo"], r["hi"], INK)
        ax.scatter([r["x"]], [yi], s=22, color=INK, edgecolor="white", lw=0.6, zorder=3)
    return fig


def _percent():
    """A tick formatter that writes 25 as "25%"."""
    from matplotlib.ticker import FuncFormatter

    return FuncFormatter(lambda x, _pos=None: f"{x:.0f}%")


# --------------------------------------------------------------------------- style check

def _hidden_tick_labels(fig) -> set[int]:
    """Ids of tick labels outside the view limits: matplotlib keeps them but does not draw them."""
    out: set[int] = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = (hi - lo) * 1e-9 + 1e-12
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not (lo - tol <= tick.get_loc() <= hi + tol):
                    out.update({id(tick.label1), id(tick.label2)})
    return out


def check_style(fig, width_in: float, *, min_pt: float = MIN_PT) -> list[str]:
    """Problems with a figure, or []: its width, one axes and no insets, and every visible text element at least
    `min_pt` points in DejaVu Sans and inside the figure (and inside its box, for diagram texts)."""
    from matplotlib.text import Text

    problems: list[str] = []
    w, _h = fig.get_size_inches()
    if abs(w - width_in) > 1e-6:
        problems.append(f"width {w:.3f} in, not {width_in} in")
    if len(fig.axes) != 1:
        problems.append(f"{len(fig.axes)} axes: one chart per figure")
    for ax in fig.axes:
        if ax.child_axes:
            problems.append("an inset axes")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fb = fig.bbox
    hidden = _hidden_tick_labels(fig)
    for t in fig.findobj(Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        if t.get_fontsize() < min_pt - 1e-9:
            problems.append(f"text {t.get_text()!r} at {t.get_fontsize():.1f} pt")
        if t.get_fontname() != FONT:
            problems.append(f"text {t.get_text()!r} in {t.get_fontname()}")
        bb = t.get_window_extent(renderer)
        if bb.x0 < fb.x0 - 0.5 or bb.y0 < fb.y0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y1 > fb.y1 + 0.5:
            problems.append(f"text {t.get_text()!r} runs off the figure")
    for t, patch in getattr(fig, "cr_contained", []):
        bb, pb = t.get_window_extent(renderer), patch.get_window_extent(renderer)
        if bb.x0 < pb.x0 or bb.x1 > pb.x1 or bb.y0 < pb.y0 or bb.y1 > pb.y1:
            problems.append(f"text {t.get_text()!r} runs out of its box")
    return problems


# --------------------------------------------------------------------------- building

FIGURES: dict[str, dict[str, Any]] = {
    "fig1": {"file": "method.png", "width": TEXT_W, "input": None, "prep": None, "draw": fig1_method},
    "fig2": {"file": "cr_vs_base.png", "width": COL_W, "input": "paired.json", "prep": prep_fig2,
             "draw": fig2_cr_vs_base},
    "fig3": {"file": "hurt.png", "width": COL_W, "input": "paired.json", "prep": prep_fig3, "draw": fig3_hurt},
    "fig4": {"file": "flags.png", "width": COL_W, "input": "funnel.json", "prep": prep_fig4, "draw": fig4_flags},
    "fig5": {"file": "planted.png", "width": COL_W, "input": "planted.json", "prep": prep_fig5,
             "draw": fig5_planted},
    "fig6": {"file": "ablations.png", "width": COL_W, "input": "ablations.json", "prep": prep_fig6,
             "draw": fig6_ablations},
}


def prepare(name: str, results: Path) -> Prepared:
    spec = FIGURES[name]
    if spec["input"] is None:
        return Prepared(name)
    rows, inputs = load_rows(results, spec["input"])
    p = spec["prep"](rows)
    p.inputs = inputs
    return p


def build(name: str, results: Path, out: Path) -> dict[str, Any]:
    """Prepare, draw, check and save one figure; returns its manifest entry."""
    spec = FIGURES[name]
    try:
        p = prepare(name, results)
    except MissingInput as exc:
        return {"status": "skipped", "missing": str(exc)}
    entry: dict[str, Any] = {"file": spec["file"], "width_in": spec["width"], "inputs": p.inputs,
                             "left_out": p.left_out, "rows": len(p.rows)}
    if p.no_chart:
        entry.update(status="no_chart", reason=p.no_chart)
        return entry
    plt = _plt()
    fig = spec["draw"]() if spec["input"] is None else spec["draw"](p)
    problems = check_style(fig, spec["width"])
    w, h = fig.get_size_inches()
    entry.update(height_in=round(float(h), 4), problems=problems)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / spec["file"], dpi=DPI, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    entry["status"] = "drawn" if not problems else "style_problems"
    entry["sha256"] = sha256(out / spec["file"])
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Draw the paper's figures from results/.")
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--out", type=Path, default=FIG_DIR)
    ap.add_argument("--only", nargs="*", default=None, choices=sorted(FIGURES))
    args = ap.parse_args(argv)
    names = args.only or list(FIGURES)
    manifest_path = args.out / MANIFEST
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = 0
    for name in names:
        entry = build(name, args.results, args.out)
        manifest[name] = entry
        if entry["status"] == "style_problems":
            status = 1
            print(f"{name}: style problems: {entry['problems']}", file=sys.stderr)
        elif entry["status"] == "skipped":
            print(f"skip {name}: {entry['missing']} not found")
        elif entry["status"] == "no_chart":
            print(f"{name}: no chart ({entry['reason']})")
        else:
            left = f" (left out: {'; '.join(entry['left_out'])})" if entry["left_out"] else ""
            print(f"wrote {entry['file']}{left}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return status


if __name__ == "__main__":
    sys.exit(main())
