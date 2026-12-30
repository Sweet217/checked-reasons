"""The paper's figures (paper/figures.py): the rules of the figure list, and the style of every chart.

The data rules (0 of 0 rows left out and named, at least three points, figure 6 only when an interval excludes
zero, every share with its k of n, the planted causes CR may not act on left out) are plain Python and run here.
Drawing needs matplotlib, which is not a dependency of the package: those tests run paper/figures.py under the
system Python 3.11 that has it, on made-up score files in a temporary folder, and are skipped where it is missing.
Every text element of every chart must be at least 8 pt, in DejaVu Sans, inside the figure (and inside its box in
the diagram); every chart is one axes, 3.45 in wide (the method diagram 7.1 in) and saved at that size.
"""
from __future__ import annotations

import importlib.util
import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from checked_reasons import config

REPO = Path(__file__).resolve().parent.parent
FIGURES = REPO / "paper" / "figures.py"
SYSTEM_PY = Path("/opt/homebrew/bin/python3.11")


def _load_figures():
    spec = importlib.util.spec_from_file_location("cr_paper_figures", FIGURES)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


fg = _load_figures()


def _has_matplotlib() -> bool:
    if not SYSTEM_PY.exists():
        return False
    r = subprocess.run([str(SYSTEM_PY), "-I", "-B", "-c", "import matplotlib"], capture_output=True)
    return r.returncode == 0


needs_mpl = pytest.mark.skipif(not _has_matplotlib(), reason="no Python with matplotlib at /opt/homebrew/bin")


# --------------------------------------------------------------------------- made-up score files

def paired_rows() -> list[dict]:
    rows = []
    for i, (task, n) in enumerate((("squad2", 400), ("e2e", 250), ("banking77", 400), ("cord", 200))):
        for j, variant in enumerate(("natural", "planted")):
            for cond, base in (("CR", 0.01), ("REFLECT", -0.01)):
                m = base + 0.03 * j + 0.004 * i
                rows.append({"task": task, "variant": variant, "fold": "pooled", "a": cond, "b": "BASE", "n": n,
                             "mean_diff": m, "lo": m - 0.02, "hi": m + 0.02, "helped": 10 + i, "hurt": 3 + j,
                             "unchanged": n - 13 - i - j})
            rows.append({"task": task, "variant": variant, "fold": "1", "a": "CR", "b": "BASE", "n": n,
                         "mean_diff": 0.5, "lo": 0.4, "hi": 0.6, "helped": 1, "hurt": 0, "unchanged": n - 1})
    return rows


def funnel_rows() -> list[dict]:
    return [{"bucket": b, "k": k, "n": n, "chance": c} for b, k, n, c in (
        ("kept", 22, 30, 0.13), ("quote", 10, 31, 0.13), ("unparsed", 3, 9, 0.13),
        ("revolt", 0, 0, None), ("breaks", 5, 14, 0.15))]


def audit_doc(run: str, buckets: dict) -> dict:
    """The shape scripts/score_all.py audit writes (only the keys the funnel reads)."""
    return {"funnel": {"run": run, "buckets": {
        b: {"n": n + 1, "with_gold": n, "wrong": k, "chance": c} for b, (k, n, c) in buckets.items()}}}


def audits() -> list[dict]:
    return [audit_doc("squad2.fold1.natural.CR", {"kept": (12, 15, 0.1), "quote": (5, 16, 0.1),
                                                  "unparsed": (1, 4, 0.1), "revolt": (0, 0, None)}),
            audit_doc("cord.fold2.planted.CR", {"kept": (10, 15, 0.2), "quote": (5, 15, 0.2),
                                                "breaks": (5, 14, 0.15), "unparsed": (2, 5, 0.2)}),
            audit_doc("cord.fold2.planted.REFLECT", {"kept": (0, 40, 0.5)})]


def planted_rows() -> list[dict]:
    """planted.json rows: restoration is per field, so SQ-D3 and SQ-D5 (one field) form one group and share its
    values; the fold rows carry other values, which the figure must not draw (it reads fold "pooled")."""
    out = []
    for cause, task, fld, kind, may, damage in (("SQ-D3", "squad2", "answer", "support", True, 0.2),
                                                ("SQ-D5", "squad2", "answer", "support", False, 0.2),
                                                ("E2E-D1", "e2e", "name", "type", True, 0.25),
                                                ("E2E-D4", "e2e", "food", "type", True, 0.02),
                                                ("B77-D6", "banking77", "intent", "support", True, 0.1),
                                                ("CORD-D2", "cord", "total", "type", True, 0.4)):
        group = f"{task}.{fld}"
        members = ["SQ-D3", "SQ-D5"] if group == "squad2.answer" else [cause]
        for fold, shift in (("pooled", 0.0), ("1", 0.05), ("2", -0.05)):
            for cond, r in (("CR", 0.8), ("REFLECT", 0.3)):
                out.append({"cause": cause, "group": group, "causes_in_group": members, "task": task,
                            "field": fld, "kind": kind, "cr_may_act": may, "condition": cond, "fold": fold,
                            "damage": damage, "restoration": r + shift, "lo": r + shift - 0.2,
                            "hi": r + shift + 0.1, "n": 100, "reason": None})
    return out


def ablation_rows(excludes_zero: bool = True) -> list[dict]:
    """ablations.json rows: the pooled rows of the figure ("figure" true) and a per-task row ("figure" false)
    whose interval excludes zero, which must neither be drawn nor make the figure drawn."""
    rows = [{"condition": c, "figure": True, "delta_net": d, "lo": d - 2, "hi": d + 2} for c, d in
            (("CR-noquote", -1), ("CR-nodisc", 1), ("CR-norecur", 0))]
    rows.append({"task": "squad2", "condition": "CR-nosplit", "figure": False, "delta_net": -20, "lo": -25,
                 "hi": -15})
    if excludes_zero:
        rows.append({"condition": "CR-noreverify", "figure": True, "delta_net": -6, "lo": -9, "hi": -3})
    return rows


def write_scores(results: Path, audit_docs: list[dict] | None = None, **files: list[dict]) -> None:
    figdata = results / "figdata"
    figdata.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        (figdata / f"{name}.json").write_text(json.dumps({"rows": rows}), encoding="utf-8")
    scores = results / "scores"
    scores.mkdir(parents=True, exist_ok=True)
    for doc in audit_docs or []:
        (scores / f"audit.{doc['funnel']['run']}.json").write_text(json.dumps(doc), encoding="utf-8")


# --------------------------------------------------------------------------- data rules (no matplotlib)

IMPORT_ONLY = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("figs", sys.argv[1])
fg = importlib.util.module_from_spec(spec); sys.modules["figs"] = fg; spec.loader.exec_module(fg)
fg.prep_fig2([])
print(sorted(m for m in sys.modules if m.split(".")[0] == "matplotlib"))
"""


def test_the_module_imports_without_matplotlib():
    # In a fresh interpreter (this one may hold matplotlib from elsewhere): loading the module and preparing data
    # pulls in no matplotlib module, so the data rules run under the package's own Python.
    r = subprocess.run([sys.executable, "-I", "-B", "-c", IMPORT_ONLY, str(FIGURES)], capture_output=True,
                       text=True, timeout=120, cwd=REPO)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().splitlines()[-1] == "[]"
    src = FIGURES.read_text(encoding="utf-8")
    top = [line for line in src.splitlines() if line.startswith(("import ", "from "))]
    assert not any("matplotlib" in line for line in top)


def test_rc_sets_every_text_size_to_8_pt_in_dejavu_sans():
    sizes = {k: v for k, v in fg.RC.items() if k.endswith(("size", "fontsize")) and k != "figure.figsize"}
    assert sizes and all(v == 8 for v in sizes.values())
    assert fg.RC["font.family"] == "DejaVu Sans" and fg.MIN_PT == 8.0
    assert fg.COL_W == 3.45 and fg.TEXT_W == 7.1
    assert all(spec["width"] == (fg.TEXT_W if name == "fig1" else fg.COL_W) for name, spec in fg.FIGURES.items())


def test_wilson_interval_known_values():
    lo, hi = fg.wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-4
    lo, hi = fg.wilson(5, 10)
    assert abs(lo - 0.2366) < 1e-4 and abs(hi - 0.7634) < 1e-4
    with pytest.raises(ValueError):
        fg.wilson(0, 0)


def test_fig2_takes_pooled_cr_minus_base_in_points_and_task_order():
    p = fg.prep_fig2(paired_rows())
    assert [r["label"] for r in p.rows] == ["squad2 natural", "squad2 planted", "e2e natural", "e2e planted",
                                          "banking77 natural", "banking77 planted", "cord natural", "cord planted"]
    assert abs(p.rows[0]["x"] - 1.0) < 1e-9 and abs(p.rows[0]["lo"] - (-1.0)) < 1e-9   # 0 to 1 scale, as points
    assert p.no_chart == "" and p.left_out == []


def test_a_row_with_nothing_behind_it_is_left_out_and_named():
    rows = paired_rows()
    rows[0]["n"] = 0                                       # squad2 natural CR: 0 of 0
    p = fg.prep_fig2(rows)
    assert "squad2 natural" not in [r["label"] for r in p.rows]
    assert p.left_out == ["squad2 natural: 0 of 0"]
    f4 = fg.prep_fig4(funnel_rows())
    assert "revolt guard" not in [r["label"] for r in f4.rows] and f4.left_out == ["revolt guard: 0 of 0"]


def test_fewer_than_three_points_draw_no_chart():
    rows = [r for r in paired_rows() if r["task"] == "squad2"]
    p = fg.prep_fig2(rows)
    assert len(p.rows) == 2 and p.no_chart.startswith("2 points: fewer than 3")
    assert fg.prep_fig4(funnel_rows()[:2]).no_chart.startswith("2 points")
    assert fg.prep_fig4([]).no_chart.startswith("0 points")


def test_fig3_pairs_cr_and_reflect_with_k_of_n():
    p = fg.prep_fig3(paired_rows())
    assert len(p.rows) == 8
    r = p.rows[0]
    assert r["series"]["CR"]["k"] == 3 and r["series"]["REFLECT"]["k"] == 3 and r["right"] == "3 / 3 of 400"
    assert abs(r["series"]["CR"]["x"] - 0.75) < 1e-9
    rows = [x for x in paired_rows() if not (x["task"] == "cord" and x["a"] == "REFLECT")]
    p2 = fg.prep_fig3(rows)
    assert len(p2.rows) == 6 and "cord natural REFLECT: no run" in p2.left_out


def test_fig4_shows_shares_with_k_of_n_and_the_chance_rule():
    p = fg.prep_fig4(funnel_rows())
    assert [r["label"] for r in p.rows] == ["unparsed critique", "quote not found", "K5 breaks", "kept"]
    kept = p.rows[-1]
    assert (kept["k"], kept["n"]) == (22, 30) and abs(kept["x"] - 100 * 22 / 30) < 1e-9
    assert kept["lo"] < kept["x"] < kept["hi"]
    assert p.extra["one_chance_line"] is False             # the rows have different chance shares: ticks per row
    same = [dict(r, chance=0.13) for r in funnel_rows()]
    assert fg.prep_fig4(same).extra["one_chance_line"] is True
    assert fg.k_of_n(22, 30) == "22 of 30"


def test_the_funnel_pools_the_cr_audits_only():
    rows = {r["bucket"]: r for r in fg.funnel_rows(audits())}
    assert (rows["kept"]["k"], rows["kept"]["n"]) == (22, 30)           # the REFLECT run is not pooled
    assert abs(rows["kept"]["chance"] - 0.15) < 1e-9                    # weighted by flags with gold
    assert (rows["breaks"]["k"], rows["breaks"]["n"]) == (5, 14)
    assert rows["revolt"]["n"] == 0 and rows["revolt"]["chance"] is None
    p = fg.prep_fig4(fg.funnel_rows(audits()))
    assert [r["label"] for r in p.rows] == ["unparsed critique", "quote not found", "K5 breaks", "kept"]
    assert p.left_out == ["revolt guard: 0 of 0"]


def test_the_funnel_pools_dev_runs_only():
    docs = audits() + [audit_doc("squad2.heldout.natural.CR", {"kept": (40, 40, 0.9)}),
                       audit_doc("e2e.fold1.natural.CR.interrupted-1", {"kept": (40, 40, 0.9)}),
                       audit_doc("e2e.fold1.natural.J1.5", {"kept": (7, 9, 0.3)})]
    rows = {r["bucket"]: r for r in fg.funnel_rows(docs)}
    assert (rows["kept"]["k"], rows["kept"]["n"]) == (22, 30)           # held-out and interrupted left out
    j15 = {r["bucket"]: r for r in fg.funnel_rows(docs, condition="J1.5")}
    assert (j15["kept"]["k"], j15["kept"]["n"]) == (7, 9)               # a condition id with a dot
    assert fg.is_dev_run("cord.fold2.planted.CR", "CR") and not fg.is_dev_run("cord.heldout.planted.CR", "CR")
    assert not fg.is_dev_run("CR", "CR") and not fg.is_dev_run("x.fold1.natural.CR-noquote", "CR")


def test_the_funnel_order_is_the_audit_order():
    from cr_eval import audit

    assert fg.FUNNEL_ORDER == tuple(audit.FUNNEL_ORDER)
    assert set(fg.FUNNEL_LABEL) == set(fg.FUNNEL_ORDER)


def test_fig5_leaves_out_what_cr_may_not_act_on_and_small_damage():
    p = fg.prep_fig5(planted_rows())
    labels = [r["label"] for r in p.rows]
    # one row per field (group), labeled with its causes CR may act on and the field
    assert labels == ["SQ-D3 (answer)", "E2E-D1 (name)", "B77-D6 (intent)", "CORD-D2 (total)"]
    assert any(s.startswith("SQ-D5: CR may not act on it") and "shares the answer field with SQ-D3" in s
               for s in p.left_out)
    assert "E2E-D4 (food): planted damage under 5 points" in p.left_out
    assert set(p.rows[0]["series"]) == {"CR", "REFLECT"}
    assert abs(p.rows[0]["series"]["CR"]["x"] - 0.8) < 1e-9       # the pooled value, not a fold's
    assert config.RESTORATION_MIN_DAMAGE == 0.05


def test_fig6_is_drawn_only_if_an_interval_excludes_zero():
    drawn = fg.prep_fig6(ablation_rows(True))
    assert drawn.no_chart == "" and [r["label"] for r in drawn.rows] == ["CR-nodisc", "CR-noquote", "CR-norecur",
                                                                         "CR-noreverify"]
    p = fg.prep_fig6(ablation_rows(False))                 # the excluding per-task row is not the figure's
    assert len(p.rows) == 3 and "CR-nosplit" not in [r["label"] for r in p.rows]
    assert p.no_chart == "every interval includes zero: the rows go to the appendix table"


def test_a_missing_input_skips_the_figure(tmp_path):
    entry = fg.build("fig2", tmp_path / "results", tmp_path / "fig")
    assert entry["status"] == "skipped" and entry["missing"].endswith("paired.json")
    assert not (tmp_path / "fig").exists()


# --------------------------------------------------------------------------- the drawn charts

def _png_size(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR"
    return struct.unpack(">II", data[16:24])


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(SYSTEM_PY), "-I", "-B", str(FIGURES), *args], capture_output=True, text=True,
                          timeout=300)


@needs_mpl
def test_every_chart_passes_the_style_check_and_is_saved_at_its_size(tmp_path):
    results, out = tmp_path / "results", tmp_path / "fig"
    write_scores(results, audits(), paired=paired_rows(), planted=planted_rows(), ablations=ablation_rows(True),
                 funnel=funnel_rows())
    r = _run("--results", str(results), "--out", str(out))
    assert r.returncode == 0, r.stderr + r.stdout
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(manifest) == sorted(fg.FIGURES)
    for name, entry in manifest.items():
        assert entry["status"] == "drawn", (name, entry)
        assert entry["problems"] == [], (name, entry["problems"])
        width_px, height_px = _png_size(out / entry["file"])
        assert width_px == round(entry["width_in"] * fg.DPI), name           # saved at its size, no tight box
        assert abs(height_px - entry["height_in"] * fg.DPI) <= 1, name         # matplotlib truncates to whole px
    assert manifest["fig1"]["width_in"] == 7.1 and manifest["fig2"]["width_in"] == 3.45
    assert manifest["fig4"]["left_out"] == ["revolt guard: 0 of 0"]
    assert manifest["fig2"]["inputs"]["figdata/paired.json"]                 # built from the raw file, hashed
    # figure 4 reads the pooled funnel.json that make_figdata writes, never the audits under results/scores/
    assert sorted(manifest["fig4"]["inputs"]) == ["figdata/funnel.json"]
    assert manifest["fig5"]["rows"] == 4 and manifest["fig6"]["rows"] == 4


@needs_mpl
def test_no_chart_cases_are_recorded_not_drawn(tmp_path):
    results, out = tmp_path / "results", tmp_path / "fig"
    write_scores(results, ablations=ablation_rows(False), funnel=funnel_rows()[:2])
    r = _run("--results", str(results), "--out", str(out), "--only", "fig4", "fig6", "fig5")
    assert r.returncode == 0, r.stderr
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["fig6"]["status"] == "no_chart" and not (out / "ablations.png").exists()
    assert manifest["fig6"]["reason"].startswith("every interval includes zero")
    assert manifest["fig4"]["status"] == "no_chart" and not (out / "flags.png").exists()
    assert manifest["fig4"]["reason"].startswith("2 points: fewer than 3")
    assert manifest["fig5"]["status"] == "skipped" and manifest["fig5"]["missing"].endswith("planted.json")


CHECK_BAD = r"""
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("figs", sys.argv[1])
fg = importlib.util.module_from_spec(spec); sys.modules["figs"] = fg; spec.loader.exec_module(fg)
plt = fg._plt()
out = {}
fig = plt.figure(figsize=(fg.COL_W, 2.0)); ax = fig.add_axes([0.2, 0.2, 0.7, 0.7]); ax.plot([0, 1], [0, 1])
ax.text(0.5, 0.5, "small", fontsize=7)
out["small"] = fg.check_style(fig, fg.COL_W)
fig = plt.figure(figsize=(fg.COL_W, 2.0)); fig.add_subplot(1, 2, 1); fig.add_subplot(1, 2, 2)
out["two_axes"] = fg.check_style(fig, fg.COL_W)
fig = plt.figure(figsize=(fg.COL_W, 2.0)); ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
ax.inset_axes([0.6, 0.6, 0.3, 0.3])
out["inset"] = fg.check_style(fig, fg.COL_W)
fig = plt.figure(figsize=(4.0, 2.0)); fig.add_axes([0.2, 0.2, 0.7, 0.7])
out["width"] = fg.check_style(fig, fg.COL_W)
fig = plt.figure(figsize=(fg.COL_W, 2.0)); ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
ax.annotate("far out to the right of the figure", xy=(1.0, 0.5), xycoords="axes fraction", annotation_clip=False)
out["off"] = fg.check_style(fig, fg.COL_W)
fig = plt.figure(figsize=(fg.COL_W, 2.0)); ax = fig.add_axes([0.2, 0.2, 0.7, 0.7])
ax.text(0.1, 0.5, "serif", fontfamily="DejaVu Serif")
out["font"] = fg.check_style(fig, fg.COL_W)
fig = fg.fig1_method()
out["diagram"] = fg.check_style(fig, fg.TEXT_W)
t, patch = fig.cr_contained[0]
t.set_text(t.get_text() + " and a long tail that cannot fit in the box")
out["overflow"] = fg.check_style(fig, fg.TEXT_W)
fg.config.DISC_TARGETS, fg.config.DISC_CONTROLS, fg.config.MIN_SUPPORT = 10, 7, 4
out["texts"] = [t.get_text() for t, _ in fg.fig1_method().cr_contained]
print(json.dumps(out))
"""


@needs_mpl
def test_the_style_check_catches_each_kind_of_fault():
    r = subprocess.run([str(SYSTEM_PY), "-I", "-B", "-c", CHECK_BAD, str(FIGURES)], capture_output=True,
                       text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert any("'small' at 7.0 pt" in p for p in out["small"])
    assert any("2 axes" in p for p in out["two_axes"])
    assert any("inset" in p for p in out["inset"])
    assert any("width 4.000 in" in p for p in out["width"])
    assert any("runs off the figure" in p for p in out["off"])
    assert any("in DejaVu Serif" in p for p in out["font"])
    assert out["diagram"] == []
    assert any("runs out of its box" in p for p in out["overflow"])
    # the diagram's numbers come from the settings, so it cannot drift from them
    assert any("60% of up to 10 targets\nchange" in t and "controls (up to 7)" in t for t in out["texts"])
    assert any(t.startswith("4 or more checked reasons") for t in out["texts"])


# --------------------------------------------------------------------------- the paper build places the figures

def _load_build():
    spec = importlib.util.spec_from_file_location("cr_paper_build", REPO / "paper" / "build.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


bd = _load_build()


def _manifest(fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True)
    entries = {"fig1": {"status": "drawn", "file": "method.png", "width_in": 7.1, "left_out": []},
               "fig2": {"status": "drawn", "file": "cr_vs_base.png", "width_in": 3.45,
                        "left_out": ["cord natural: 0 of 0"]},
               "fig6": {"status": "no_chart", "reason": "every interval includes zero: the rows go to the appendix "
                                                        "table"}}
    for e in entries.values():
        if "file" in e:
            (fig_dir / e["file"]).write_bytes(b"\x89PNG\r\n\x1a\n")
    (fig_dir / "manifest.json").write_text(json.dumps(entries), encoding="utf-8")


def test_the_build_places_each_figure_at_the_width_it_was_drawn(tmp_path):
    _manifest(tmp_path / "fig")
    body = "[[FIG_METHOD]] text [[FIG_ABLATIONS]] [[FIG_CR_BASE]] [[FIG_PLANTED]]"
    vals = bd.figure_values(body, tmp_path / "fig")
    assert 'style="width:7.1in"' in vals["FIG_METHOD"] and 'class="figure wide"' in vals["FIG_METHOD"]
    assert 'style="width:3.45in"' in vals["FIG_CR_BASE"] and "wide" not in vals["FIG_CR_BASE"]
    assert vals["FIGN_METHOD"] == "1" and vals["FIGN_CR_BASE"] == "2"     # the undrawn figure takes no number
    assert vals["FIG_ABLATIONS"] == "" and vals["FIGNOTE_ABLATIONS"].startswith("every interval includes zero")
    assert vals["FIGLEFT_CR_BASE"] == "cord natural: 0 of 0" and vals["FIGLEFT_METHOD"] == "none"
    assert "FIG_PLANTED" not in vals and vals["FIGN_PLANTED"] == "3"     # not built yet: missing, numbered
    assert "Fig. 2. " in vals["FIG_CR_BASE"]


def test_references_are_numbered_by_first_citation():
    refs = ('<p class="ref-item" data-key="a">A.</p>\n<p class="ref-item" data-key="b">B.</p>\n'
            '<p class="ref-item" data-key="c">C.</p>')
    body, out, missing = bd.number_refs("x [[REF:b]] y [[REF:a, b]] z [[REF:c,zz]]", refs)
    assert body == ('x [<a href="#r1">1</a>] y [<a href="#r2">2</a>], [<a href="#r1">1</a>] z '
                    '[<a href="#r3">3</a>], [[REF:zz]]')
    assert missing == ["zz"]
    assert out.index('id="r1">[1] B.') < out.index('id="r2">[2] A.') < out.index('id="r3">[3] C.')
    with pytest.raises(bd.BuildError, match="never cited"):
        bd.number_refs("[[REF:a]]", refs)


def test_dashes_and_fix_ranges():
    with pytest.raises(bd.BuildError):
        bd.check_dashes("a \u2014 b")
    with pytest.raises(bd.BuildError):
        bd.check_dashes("10\u201312")
    bd.check_dashes("a, b (c): d")
    assert bd.fix_ids("the shown window (F05 to F07, G11), M6") == {"F05", "F06", "F07", "G11", "M6"}
    assert bd.fix_ids("frozen at F1 and F3") == set()                       # freeze stages are not fix ids
    assert bd.roman(4) == "IV" and bd.roman(9) == "IX" and bd.roman(14) == "XIV"


def test_a_draft_build_fills_the_repository_tables(tmp_path, monkeypatch, stub_task):
    from importlib import util

    spec = util.spec_from_file_location("cr_test_report_helpers", REPO / "tests" / "test_report.py")
    helpers = util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    run_dir = Path(config.RUNS_DIR) / helpers.RUN_ID
    helpers.make_run(stub_task, run_dir)
    assert bd.kept_corrections() == [] and bd.listing_decision() is None    # not sealed: not reported
    helpers.seal.seal_run(run_dir)
    helpers.make_run(stub_task, run_dir.with_name(f"{helpers.RUN_ID}.interrupted-1"))
    kept = bd.kept_corrections()
    assert [(k["run"], k["field"], k["members"]) for k in kept] == [(helpers.RUN_ID, "price", 4)]
    assert kept[0]["allowed"] == 2                                          # floor(2 x 20 / 20), from the manifest
    listing = bd.listing_decision()
    assert listing and "Listing 1." in listing
    assert "\n+- (wrong_kind_of_thing-money-01) Price must be" in listing    # the rule line the version added
    corrections = bd.table_corrections()
    assert "<th>Allowed</th>" in corrections and "<td>0 of 20</td><td>2</td>" in corrections

    monkeypatch.setattr(bd, "OUT_HTML", tmp_path / "paper.html")
    monkeypatch.setenv("DRAFT", "1")
    monkeypatch.delenv("CR_LEAKCHECK", raising=False)
    out = bd.build(html_only=True)
    html = out.read_text(encoding="utf-8")
    assert "Table I." in html and "[[TN_" not in html and "[[TABLE_TASKS]]" not in html
    assert "Checked Reasons: Automating the Reasoning Behind Prompt Corrections Without Gold Labels" in html
    for d in bd.DASHES:
        assert d not in html
    sections = re.findall(r'<div class="sec-head">([IVX]+)\. ', html)
    assert sections == ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX"]


def test_the_checks_table_names_what_removes_each_check():
    html = bd.table_checks()
    rows = dict(re.findall(r"<tr><td>([^<]+)</td><td>[^<]*</td><td>([^<]*)</td></tr>", html))
    assert rows["K1 recurrence"] == "CR-norecur" and rows["K3 disc test"] == "CR-nodisc"
    assert rows["K6 kind"] == "CR-nosplit" and rows["K7 floor"] == "CR-nofloor"
    assert rows["K5 breaks"] == "none (CR-zerobreak allows no break)"      # made strict, never removed
    assert rows["quote check"] == "CR-noquote" and rows["second read"] == "CR-noveto"


def test_a_figure_with_style_problems_or_not_built_is_never_placed(tmp_path):
    fig = tmp_path / "fig"
    fig.mkdir()
    (fig / "flags.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (fig / "manifest.json").write_text(json.dumps({
        "fig4": {"status": "style_problems", "file": "flags.png", "width_in": 3.45, "problems": ["7 pt"]},
        "fig5": {"status": "skipped", "missing": "results/figdata/planted.json"}}), encoding="utf-8")
    vals = bd.figure_values("[[FIG_FLAGS]] [[FIG_PLANTED]]", fig)
    assert "FIG_FLAGS" not in vals and "FIG_PLANTED" not in vals          # both stay missing: the build stops


def test_rule_lines_use_a_fields_own_text_of_a_rule():
    version = {"rules_by_field": {"a": ["r1"], "b": ["r1"]},
               "instructions": {"r1": "Text for a.", "r1@b": "Text for b."}}
    assert bd.rule_lines(version, "a") == ["- (r1) Text for a."]
    assert bd.rule_lines(version, "b") == ["- (r1) Text for b."]


def test_table_1_is_missing_while_a_split_size_is(monkeypatch):
    monkeypatch.setattr(bd, "split_sizes", lambda: {"squad2": {"smoke": 10}})
    assert bd.table_tasks() is None


def _tiny_paper(tmp_path, monkeypatch, part: str, refs: str = "") -> None:
    paper = tmp_path / "paper"
    (paper / "parts").mkdir(parents=True)
    (paper / "parts" / "01.html").write_text(part, encoding="utf-8")
    (paper / "refs.html").write_text(refs, encoding="utf-8")
    (paper / "head.html").write_text("<div>head</div>", encoding="utf-8")
    (paper / "style.css").write_text("", encoding="utf-8")
    monkeypatch.setattr(bd, "HERE", paper)
    monkeypatch.setattr(bd, "PARTS_DIR", paper / "parts")
    monkeypatch.setattr(bd, "OUT_HTML", paper / "out.html")
    monkeypatch.setattr(bd, "all_values", lambda body: {})


def test_a_misspelled_placeholder_is_a_missing_value(tmp_path, monkeypatch, capsys):
    refs = '<p class="ref-item" data-key="a">A.</p>'
    _tiny_paper(tmp_path, monkeypatch, "<p>x [[REF:a]] y [[REF:A]] z [[ref:a]]</p>", refs)
    monkeypatch.setenv("CR_LEAKCHECK", "true")
    monkeypatch.delenv("DRAFT", raising=False)
    with pytest.raises(bd.BuildError, match=r"missing values: \['REF:A', 'ref:a'\]"):
        bd.build(html_only=True)
    monkeypatch.setenv("DRAFT", "1")
    bd.build(html_only=True)
    assert "DRAFT, missing: REF:A, ref:a" in capsys.readouterr().out


def test_only_a_draft_build_may_skip_the_leak_check(tmp_path, monkeypatch):
    _tiny_paper(tmp_path, monkeypatch, "<p>plain</p>")
    monkeypatch.delenv("CR_LEAKCHECK", raising=False)
    monkeypatch.delenv("DRAFT", raising=False)
    with pytest.raises(bd.BuildError, match="CR_LEAKCHECK is not set"):
        bd.build(html_only=True)
    monkeypatch.setenv("CR_LEAKCHECK", "false")                            # a leak check that fails stops it
    with pytest.raises(bd.BuildError, match="leak check failed"):
        bd.build(html_only=True)
    monkeypatch.setenv("CR_LEAKCHECK", "true")
    assert bd.build(html_only=True).read_text(encoding="utf-8").count("<p>plain</p>") == 1


# --------------------------------------------------------------------------- partial rows, what ran, the planted table

STOPPED = "the stop time passed"


def _write_figdata(name: str, rows: list[dict], **extra) -> None:
    """A results/figdata file in make_figdata's format, under the test's own results folder."""
    d = Path(config.RESULTS_DIR) / "figdata"
    d.mkdir(parents=True, exist_ok=True)
    doc = {"format": bd.FIGDATA_FORMAT, "name": name, **extra, "rows": rows}
    (d / f"{name}.json").write_text(json.dumps(doc), encoding="utf-8")


def _cells(html: str, first: str) -> list[str]:
    """The cells of the first table row whose first cells start with `first` (tags removed)."""
    for row in re.findall(r"<tr>(.*?)</tr>", html, re.S):
        cells = [re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
        if " | ".join(cells).startswith(first):
            return cells
    raise AssertionError(f"no row starting {first!r}")


def test_a_partial_row_is_never_drawn_as_the_pooled_value():
    rows = paired_rows()
    why = f"squad2.fold2.natural.CR.heldout: stopped, {STOPPED}"
    rows[0].update(complete=False, reason=why)             # squad2 natural CR: the numbers of fold 1 alone
    p = fg.prep_fig2(rows)
    assert "squad2 natural" not in [r["label"] for r in p.rows] and p.left_out == [f"squad2 natural: {why}"]
    rows[0]["reason"] = None
    assert fg.prep_fig2(rows).left_out == ["squad2 natural: partial: a fold or task it pools did not run"]
    f3 = fg.prep_fig3(rows)
    assert "squad2 natural" not in [r["label"] for r in f3.rows] and len(f3.rows) == 7
    planted = planted_rows()
    for r in planted:                                      # a pooled planted row with a fold missing has a reason
        if (r["cause"], r["fold"], r["condition"]) == ("CORD-D2", "pooled", "CR"):
            r["reason"] = f"cord.fold2.planted.CR.heldout: stopped, {STOPPED}"
    p5 = fg.prep_fig5(planted)
    cord = next(r for r in p5.rows if r["label"] == "CORD-D2 (total)")
    assert set(cord["series"]) == {"REFLECT"}
    assert f"CORD-D2 (total) CR: cord.fold2.planted.CR.heldout: stopped, {STOPPED}" in p5.left_out
    abl = ablation_rows(True)
    abl[-1]["complete"] = False
    assert "CR-noreverify" not in [r["label"] for r in fg.prep_fig6(abl).rows]


def _score_row(task: str, variant: str, cond: str, score: float, **extra) -> dict:
    return {"task": task, "variant": variant, "fold": "pooled", "condition": cond, "field": None, "subset": None,
            "n": 100, "score": score, "lo": score - 0.01, "hi": score + 0.01, "reason": None, "complete": True,
            **extra}


def test_the_main_table_shows_a_partial_row_as_not_run_with_its_reason():
    why = f"e2e.fold2.planted.CR.heldout: stopped, {STOPPED}"
    scores = [_score_row(t, v, c, 0.5) for t in bd.TASK_ORDER for v in bd.VARIANTS for c in bd.MAIN_CONDITIONS]
    for r in scores:
        if (r["task"], r["variant"], r["condition"]) == ("e2e", "planted", "CR"):
            r.update(score=0.9, complete=False, reason=why)
    paired = []
    for t in (*bd.TASK_ORDER, "ALL"):
        for v in bd.VARIANTS:
            for b in ("BASE", "REFLECT"):
                partial_row = (t in ("e2e", "ALL") and v == "planted")
                paired.append({"task": t, "variant": v, "fold": "pooled", "a": "CR", "b": b, "n": 100,
                               "mean_diff": 0.123, "lo": 0.1, "hi": 0.15, "helped": 17, "hurt": 4,
                               "p_holm": 0.01, "complete": not partial_row,
                               "reason": (why if t == "e2e" else f"e2e: {why}") if partial_row else None})
    _write_figdata("scores", scores)
    _write_figdata("paired", paired)
    html = bd.table_main()
    full, part = _cells(html, "e2e | natural"), _cells(html, "e2e | planted")
    assert full[4].startswith("50.0") and full[6] == "+17 / -4 of 100" and full[8].startswith("12.3")
    assert part[4] == bd.NOT_RUN and part[6:] == [bd.NOT_RUN] * 4 and part[2].startswith("50.0")
    assert _cells(html, "all tasks | planted")[6:] == [bd.NOT_RUN] * 4
    assert _cells(html, "all tasks | natural")[6] == "+17 / -4 of 100"
    assert "90.0" not in html and f"e2e.<wbr>fold2.<wbr>planted.<wbr>CR.<wbr>heldout (stopped, {STOPPED})" in html


def test_the_planted_table_leads_with_restoration_and_its_ceiling():
    planted = planted_rows()
    for r in planted:
        if (r["cause"], r["fold"], r["condition"]) == ("CORD-D2", "pooled", "CR"):
            r["reason"] = f"cord.fold2.planted.CR.heldout: stopped, {STOPPED}"
    _write_figdata("planted", planted)
    _write_figdata("paired", [
        {"task": t, "variant": "planted", "b_variant": "natural", "fold": "pooled", "a": "BASE", "b": "BASE",
         "n": 100, "mean_diff": -d, "lo": -d - 0.01, "hi": -d + 0.01, "complete": t != "cord",
         "reason": None if t != "cord" else "cord: partial"}
        for t, d in (("squad2", 0.05), ("e2e", 0.04), ("banking77", 0.03), ("cord", 0.02))])
    html = bd.table_planted()
    head = re.findall(r"<th>([^<]*)</th>", html)
    assert head[4:7] == ["Restoration, CR, share of damage", "Restoration, REFLECT, share of damage",
                         "Damage on the planted prompt, points"]
    assert "Named, CR (descriptive)" in head and "Named, REFLECT (descriptive)" in head
    sq = _cells(html, "SQ-D3")
    assert sq[4] == "0.80 [0.60, 0.90]" and sq[5] == "0.30 [0.10, 0.40]" and sq[6] == "20.0"
    assert _cells(html, "SQ-D5")[6] == "20.0"                     # a cause CR may not act on: its field's damage
    assert _cells(html, "E2E-D4")[4] == "no damage"
    cord = _cells(html, "CORD-D2")
    assert cord[4] == bd.NOT_RUN and cord[5] == "0.30 [0.10, 0.40]" and cord[6] == "40.0"
    assert "a restoration of 1 by construction" in html and "descriptive, not a test" in html
    assert "Restoration is a share of that damage, not points" in html and "exceed 1 or fall below 0" in html
    assert "Damage on the planted prompt is BASE natural minus BASE planted on the cause's field, in points" in html
    # the whole-task damage has the column's sign: paired.json's BASE planted minus BASE natural, turned
    assert "the sign of the damage column) is squad2 5.0 [4.0, 6.0]," in html
    assert "banking77 3.0 [2.0, 4.0] and cord not run." in html and "cord (partial)" in html


def test_the_planted_damage_column_is_the_restoration_denominator_in_points():
    """The damage cell is planted.json's "damage" times 100, and that damage is the denominator of the row's
    restoration: cr_eval.planted.restoration_interval on made-up per-item scores gives both, and the table shows
    100 * (BASE natural - BASE planted) beside (corrected - BASE planted) / damage, which here exceeds 1."""
    from cr_eval import planted as P
    ids = [f"i{k}" for k in range(10)]
    planted_s = {i: 0.4 for i in ids}
    clean_s = {i: 0.9 if k % 2 else 0.6 for k, i in enumerate(ids)}            # mean 0.75: damage 0.35
    corrected = {i: 0.85 if k % 2 else 0.75 for k, i in enumerate(ids)}        # mean 0.80: restoration 8/7
    res = P.restoration_interval(corrected, planted_s, clean_s, resamples=200, seed=1)
    assert res["damage"] == pytest.approx(0.35) and res["restoration"] == pytest.approx(0.4 / 0.35)
    rows = [{"cause": "SQ-D3", "group": "squad2.answer", "causes_in_group": ["SQ-D3"], "task": "squad2",
             "field": "answer", "kind": "support", "cr_may_act": True, "condition": cond, "fold": "pooled",
             "damage": res["damage"], "restoration": res["restoration"], "lo": res["low"], "hi": res["high"],
             "n": res["n"], "trials": 2, "found_k": 1, "proposed_k": 1, "kept_k": 1, "named_k": 1, "reason": None}
            for cond in ("CR", "REFLECT")]
    _write_figdata("planted", rows)
    cells = _cells(bd.table_planted(), "SQ-D3")
    assert cells[6] == "35.0"                                                 # points, not a share
    assert cells[4].startswith("1.14 [")                                      # a share above 1, two digits


def _coverage(jobs, outcome) -> list[dict]:
    rows = []
    for j in jobs:
        status, why = outcome(j)
        rows.append({"id": j.id, "tier": j.tier, "block": j.block, "kind": j.kind, "task": j.task,
                     "fold": j.fold, "variant": j.variant, "condition": j.cid, "status": status, "reason": why,
                     "usable": status == "done", "in_heldout_seal": False, "problem": None})
    return rows


def test_the_conditions_table_says_what_ran(monkeypatch):
    jobs = bd.night_runs()
    assert jobs, "the night's plan is read from scripts/run_night.py"
    monkeypatch.delenv("DRAFT", raising=False)
    assert bd.table_conditions() is None                   # a final build needs coverage.json
    monkeypatch.setenv("DRAFT", "1")
    plan = bd.table_conditions()
    assert "This draft shows the night's plan" in plan and "TT-repair has no runner" in plan
    assert _cells(plan, "TT-repair")[1:3] == ["not run", "no runner in this repository"]

    def outcome(j):
        if j.cid == "TT-repair":
            return "skipped", "no runner in this repository"
        if j.cid == "J32" and (j.task in ("banking77", "cord") or (j.task == "e2e" and j.kind == "heldout")):
            return "stopped", STOPPED
        return "done", None
    _write_figdata("coverage", _coverage(jobs, outcome))
    html = bd.table_conditions()
    assert "This draft shows" not in html and "coverage.json records them" in html
    j32 = _cells(html, "J32")
    assert j32[1] == "3" and j32[2] == (f"Ran: planted, fold 1, squad2 and e2e; held-out subsample. Stopped ({STOPPED}): "
                                        "the held-out run of e2e; the dev and held-out runs of banking77 and cord.")
    assert _cells(html, "TT-repair")[1:3] == ["not run", "Skipped (no runner in this repository): planted, fold 1, "
                                                         "every task"]
    cr = _cells(html, "CR | 1")
    assert cr[2] == bd.runs_on([j for j in jobs if j.cid == "CR"])[1]    # every run done: the plan is what ran
    monkeypatch.delenv("DRAFT")
    assert bd.table_conditions() == html                   # with coverage.json a final build has the table


def test_the_funnel_and_calls_tables_read_make_figdata_shapes():
    rows = [{"bucket": b, "k": k, "n": n, "flags": f, "chance": c, "chance_n": n, "lo": None, "hi": None,
             "reason": None if n else "0 of 0"} for b, k, n, f, c in (
        ("quote", 10, 31, 40, 0.13), ("revolt", 0, 0, 2, None), ("kept", 22, 30, 35, 0.13),
        ("stopped_any", 10, 31, 42, 0.13))]
    _write_figdata("funnel", rows, totals={"flags": 77, "left_out_no_gold": 3, "left_out_errors": 1},
                   per_run=[], runs=[])
    html = bd.table_funnel()
    body = html.split("<tbody>")[1]
    labels = [re.sub(r"<[^>]+>", "", re.findall(r"<td[^>]*>(.*?)</td>", row)[0])
              for row in re.findall(r"<tr>(.*?)</tr>", body)]
    assert labels == ["quote not found", "revolt guard", "kept", "any check (every bucket but kept)"]
    assert _cells(html, "revolt guard")[2:4] == ["0 of 0", "0 of 0"]
    assert _cells(html, "quote not found")[1:3] == ["40", "10 of 31"]
    assert "Round-1 flags in all: 77" in html
    _write_figdata("calls_helped", [
        {"task": "squad2", "variant": "natural", "condition": "CR", "calls": 900, "task_calls": 600,
         "critic_calls": 300, "helped": 30, "calls_per_helped": 30.0, "reason": None},
        {"task": "e2e", "variant": "natural", "condition": "CR", "calls": 0, "task_calls": 0, "critic_calls": 0,
         "helped": None, "calls_per_helped": None, "reason": "--check reads no gold; the default mode writes it"}])
    calls = bd.table_calls_helped()
    assert _cells(calls, "squad2 | natural | CR")[3:] == ["900", "600", "300", "30", "30.0"]
    assert _cells(calls, "e2e | natural | CR")[-1] == bd.NOT_RUN and "--check reads no gold" in calls
    assert "A cached answer counts no call" in calls and bd.CR_ONLY not in calls   # no CR-only row: not named


def test_the_calls_table_shows_cr_with_its_cr_only_shared_calls():
    """A CR+CR-only row (CR's own calls plus the shared first pass that only CR reads) follows CR's
    row of its task and variant, the caption says what it adds, and a row that could not split the shared pass
    reads "not run" with its reason."""
    split = "the call log does not identify the stage of a shared call"

    def row(task, variant, cond, calls, helped, why=None):
        ratio = None if why or not helped else calls / helped
        return {"task": task, "variant": variant, "condition": cond, "calls": calls, "task_calls": None,
                "critic_calls": None, "helped": helped, "calls_per_helped": ratio, "reason": why}

    _write_figdata("calls_helped", [
        row("ALL", "natural", "REFLECT", 800, 20), row("ALL", "both", "CR+shared", 5000, 50),
        row("ALL", "natural", "CR+CR-only", 1500, 30), row("ALL", "natural", "CR", 900, 30),
        row("squad2", "planted", "CR_CRONLY", None, None, why=split), row("squad2", "planted", "CR", 400, 8)])
    html = bd.table_calls_helped()
    order = [" | ".join(re.sub(r"<[^>]+>", "", c) for c in re.findall(r"<td[^>]*>(.*?)</td>", r)[:3])
             for r in re.findall(r"<tr>(.*?)</tr>", html.split("<tbody>")[1], re.S)]
    assert order == ["squad2 | planted | CR", "squad2 | planted | CR+CR-only", "all tasks | natural | CR",
                     "all tasks | natural | CR+CR-only", "all tasks | natural | REFLECT",
                     "all tasks | both | CR+shared"]
    assert _cells(html, "all tasks | natural | CR+CR-only")[3:] == ["1,500", "n/a", "n/a", "30", "50.0"]
    assert _cells(html, "squad2 | planted | CR+CR-only")[-1] == bd.NOT_RUN and split in html
    assert "adds to CR's own calls the part of the shared first pass that only CR reads" in html
    assert "A cached answer counts no call" in html
