"""The statistics of scripts/make_figdata.py on small synthetic inputs whose answers are known by hand.

Against the analysis spec (sections 3.3, 4.1 to 4.6, 6.2, 8.1 and 11) and plan 5.5: the direction of paired
differences (condition minus BASE), fold pooling, the equal-weight task-stratified bootstrap across tasks, every
Holm family in its fixed order, the cluster-bootstrap sensitivity check and its clusters, Wilson intervals with
k of n, ablation dev accounting, subsample conditions scored on their own items, rows with nothing behind them
left out and named, and the use of cr_eval.stats instead of a second implementation. Section 14.A: the strict
reading of kept corrections, kept corrections per round, worklist counts, round-1 protected outputs right by dev
gold, and REFLECT's calls against its matched CR budget.

No gold, reference file or held-out data is read. Held-out item scores come from a stub, dev gold is the stub
task's, every path points into pytest's tmp_path, and any gold read through cr_eval.reference fails the test.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from checked_reasons import config
from cr_eval import reference, stats

from conftest import STUB_GOLD

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "make_figdata.py"

PLAN_RESAMPLES = config.BOOTSTRAP_RESAMPLES       # read before any fixture changes it
PLAN_SEED = config.SEED


def _load():
    name = "cr_script_make_figdata"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


mf = _load()
night = mf.night
Job = night.Job
TASKS = tuple(night.TASKS)
VARIANTS = ("natural", "planted")


# --------------------------------------------------------------------------- fixtures and builders

@pytest.fixture(autouse=True)
def _guard(monkeypatch, tmp_path):
    """Gold reads fail the test; data/ points at an empty tmp folder."""
    def refuse(*_a, **_k):
        raise AssertionError("a test read gold through cr_eval.reference")

    monkeypatch.setattr(reference, "load_reference", refuse)
    monkeypatch.setattr(reference, "load_opening", refuse)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")


@pytest.fixture
def fast(monkeypatch):
    """Fewer resamples for the structural tests (every expected interval is computed under the same setting)."""
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 300)


@pytest.fixture
def item_clusters(monkeypatch):
    """One cluster per item, so compute_pairs never reads data/ or gold for the cluster check."""
    calls: list[tuple[str, list[str]]] = []

    def fake(ctx, task, ids):
        ids = sorted(set(ids))
        calls.append((task, ids))
        return {i: "c:" + i for i in ids}

    monkeypatch.setattr(mf, "cluster_map", fake)
    return calls


def ho(task: str, fold: str, variant: str, cond: str) -> str:
    return night.dev_run_id(task, f"fold{fold}", variant, cond) + ".heldout"


def fx(task: str, variant: str, cond: str) -> str:
    return night.fixed_run_id(task, variant, cond)


def ho_job(task, fold, variant, cond, *, tier=1, sub=0) -> Any:
    return Job(ho(task, fold, variant, cond), "B", "heldout", tier, task=task, fold=f"fold{fold}",
               variant=variant, condition=cond, subsample=sub)


def fx_job(task, variant, cond, *, run_id="", tier=1, sub=0) -> Any:
    return Job(run_id or fx(task, variant, cond), "B", "fixed", tier, task=task, variant=variant, condition=cond,
               subsample=sub)


def dev_job(task, fold, variant, cond, *, tier=1) -> Any:
    return Job(night.dev_run_id(task, f"fold{fold}", variant, cond), "B", "loop", tier, task=task,
               fold=f"fold{fold}", variant=variant, condition=cond)


def dev_seal_of(jobs, *, without=()):
    """A dev stage seal that lists the main-tier dev runs (tier 1, folds 1 and 2) of `jobs`, as the night's
    dev_seal job lists them, except `without` (spec 14c.6)."""
    return {"stage": "dev", "runs": {j.id: "sha256-of-" + j.id for j in jobs
                                     if j.kind in ("loop", "reflect", "oracle") and j.tier == 1
                                     and j.fold in night.MAIN_FOLDS and j.id not in without}}


def make_ctx(jobs, *, bad=None, natural=None, gold=True, registry=None, dev_seal=None):
    conds = {j.condition: {} for j in jobs if j.condition}
    ctx = mf.Ctx(gold=gold, night_id=mf.STUDIES["v1"]["night"], deviation=None, conds=conds, jobs=list(jobs),
                 d_tier2=True, queue={}, natural=natural, room=None, registry=registry,
                 dev_seal=dev_seal_of(jobs) if dev_seal is None else dev_seal, heldout_seal=None)
    for j in jobs:
        ctx.status[j.id] = {"status": "done", "usable": True}
    for jid, (status, why) in (bad or {}).items():
        ctx.status[jid] = {"status": status, "reason": why, "usable": False}
    return ctx


class FakeHeldout:
    """Item scores of held-out runs, given by the test (the place of Heldout, which reads gold)."""

    def __init__(self, ctx, scores):
        self.ctx, self.scores = ctx, scores

    def items(self, rid):
        if not self.ctx.usable(rid):
            return None
        if rid not in self.scores:
            self.ctx.mark(rid, "its held-out outputs do not read: test")
            return None
        return dict(self.scores[rid])

    def field(self, rid, name):
        return None

    def gold(self, rid):
        return None


def with_fold3(jobs, scores):
    """Fold 3 of every CR and REFLECT held-out run, a copy of fold 1 (the night plans fold 3 for every task and
    variant in tier 2); it never changes the pooled rows of folds 1 and 2."""
    have = {j.id for j in jobs}
    for j in list(jobs):
        if j.kind == "heldout" and j.fold == "fold1" and j.condition in ("CR", "REFLECT"):
            rid = ho(j.task, "3", j.variant, j.condition)
            if rid not in have:
                jobs.append(ho_job(j.task, "3", j.variant, j.condition, tier=2))
                if j.id in scores:
                    scores[rid] = dict(scores[j.id])
    return jobs, scores


def comp_of(ctx, token):
    return next(c for c in mf.comparisons(ctx) if c.token == token)


def row_of(out, task, variant, fold, a, b):
    hits = [r for r in out["rows"] if (r["task"], r["variant"], r["fold"], r["a"], r["b"]) ==
            (task, variant, fold, a, b)]
    assert len(hits) == 1, (task, variant, fold, a, b, len(hits))
    return hits[0]


def ids_of(task: str, n: int) -> list[str]:
    return [f"{task[:3]}{k:02d}" for k in range(n)]


def approx(x):
    return pytest.approx(x, abs=1e-12)


# --------------------------------------------------------------------------- 4.1 and 4.2: direction and pooling

def _two_fold_world(*, fold3=False):
    t, v = "banking77", "planted"
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR")]
    scores = {fx(t, v, "BASE"): {"i1": 0.5, "i2": 0.5, "i3": 0.5, "i4": 0.5},
              ho(t, "1", v, "CR"): {"i1": 0.7, "i2": 0.4, "i3": 0.5},
              ho(t, "2", v, "CR"): {"i1": 0.9, "i2": 0.4, "i4": 0.8}}
    if fold3:
        jobs.append(ho_job(t, "3", v, "CR", tier=2))
        scores[ho(t, "3", v, "CR")] = {"i1": 0.5, "i2": 0.6}
    ctx = make_ctx(jobs)
    return ctx, FakeHeldout(ctx, scores), t, v


def test_per_fold_rows_are_condition_minus_base(fast):
    ctx, H, t, v = _two_fold_world(fold3=True)
    d = mf.task_comparison(ctx, H, comp_of(ctx, "CR_BASE"), t, v)
    r1, r2 = d["rows"]["1"], d["rows"]["2"]
    # fold 1: CR - BASE = +0.2, -0.1, 0 on i1, i2, i3; i4 has no CR output
    assert (r1["a"], r1["b"]) == ("CR", "BASE")
    assert r1["mean_diff"] == approx(0.1 / 3)
    assert (r1["n"], r1["helped"], r1["hurt"], r1["unchanged"]) == (3, 1, 1, 1)
    assert (r1["only_base"], r1["only_other"]) == (1, 0)
    assert r1["sign_p"] == approx(1.0)
    assert r1["runs"] == [ho(t, "1", v, "CR"), fx(t, v, "BASE")]
    # fold 2: +0.4, -0.1, +0.3 on i1, i2, i4
    assert r2["mean_diff"] == approx(0.2)
    assert (r2["n"], r2["helped"], r2["hurt"]) == (3, 2, 1)
    assert d["diffs"]["1"] == {"i1": approx(0.2), "i2": approx(-0.1), "i3": approx(0.0)}
    _, lo, hi = stats.bootstrap_mean([0.7 - 0.5, 0.4 - 0.5, 0.0])
    assert (r1["lo"], r1["hi"]) == (approx(lo), approx(hi))


def test_pooled_row_averages_each_item_over_folds_1_and_2(fast):
    ctx, H, t, v = _two_fold_world(fold3=True)
    d = mf.task_comparison(ctx, H, comp_of(ctx, "CR_BASE"), t, v)
    p = d["rows"]["pooled"]
    # per item over the folds that scored it: i1 (0.2 + 0.4) / 2, i2 -0.1, i3 0 (fold 1 only), i4 0.3 (fold 2 only)
    want = {"i1": 0.3, "i2": -0.1, "i3": 0.0, "i4": 0.3}
    assert d["diffs"]["pooled"] == {k: approx(x) for k, x in want.items()}
    assert p["mean_diff"] == approx(0.125)
    assert (p["n"], p["helped"], p["hurt"], p["unchanged"]) == (4, 2, 1, 1)
    _, lo, hi = stats.bootstrap_mean([want[k] for k in sorted(want)])
    assert (p["lo"], p["hi"]) == (approx(lo), approx(hi))
    assert p["sign_p"] == approx(stats.sign_test(2, 1))
    assert p["fold_means"] == [approx(0.1 / 3), approx(0.2)]
    assert p["helps"] == stats.claim_helps(lo, [0.1 / 3, 0.2])
    assert (p["only_base"], p["only_other"]) == (2, 0)
    # fold 3 stays out of "pooled" and enters only the "pooled_1_3" sensitivity row
    p13 = d["rows"]["pooled_1_3"]
    assert d["diffs"]["pooled_1_3"]["i1"] == approx(0.2)                 # (0.2 + 0.4 + 0.0) / 3
    assert d["diffs"]["pooled_1_3"]["i2"] == approx(-0.1 / 3)            # (-0.1 - 0.1 + 0.1) / 3
    assert p13["mean_diff"] == approx((0.2 - 0.1 / 3 + 0.0 + 0.3) / 4)
    assert len(p13["fold_means"]) == 3
    for row_label in ("3", "pooled_1_3"):
        assert d["rows"][row_label]["helps"] is None and d["rows"][row_label]["no_harm"] is None


def test_folds_1_and_2_pool_when_fold_3_is_not_planned(fast):
    """Fold 3 is tier 2. A comparison whose fold 3 is not in the plan still gets its pooled row of folds 1 and 2,
    and its "pooled_1_3" row names fold 3 as not planned."""
    ctx, H, t, v = _two_fold_world(fold3=False)
    d = mf.task_comparison(ctx, H, comp_of(ctx, "CR_BASE"), t, v)
    assert "3" not in d["rows"]
    assert d["rows"]["pooled"]["mean_diff"] == approx(0.125)
    assert "fold 3 not planned" in d["rows"]["pooled_1_3"]["reason"]


def test_no_harm_reads_both_main_folds_and_the_five_percent_cap(fast):
    t, v = "cord", "planted"
    ids = ids_of(t, 20)
    base = {i: 0.5 for i in ids}
    # 5 helped, 1 hurt of 20 in each fold: hurt <= helped and 1 <= 5% of 20, so no harm
    cr = {i: 0.5 + (0.1 if k < 5 else -0.1 if k == 5 else 0.0) for k, i in enumerate(ids)}
    # a fold with 2 hurt of 20 breaks the 5% cap
    cr_bad = {i: 0.5 + (0.1 if k < 5 else -0.1 if k in (5, 6) else 0.0) for k, i in enumerate(ids)}
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR"), ho_job(t, "3", v, "CR", tier=2)]
    f3 = {ho(t, "3", v, "CR"): cr}
    ctx = make_ctx(jobs)
    ok = mf.task_comparison(ctx, FakeHeldout(ctx, {fx(t, v, "BASE"): base, ho(t, "1", v, "CR"): cr,
                                                   ho(t, "2", v, "CR"): cr, **f3}), comp_of(ctx, "CR_BASE"), t, v)
    assert ok["rows"]["pooled"]["no_harm"] is True
    ctx = make_ctx(jobs)
    bad = mf.task_comparison(ctx, FakeHeldout(ctx, {fx(t, v, "BASE"): base, ho(t, "1", v, "CR"): cr,
                                                    ho(t, "2", v, "CR"): cr_bad, **f3}), comp_of(ctx, "CR_BASE"), t, v)
    assert bad["rows"]["pooled"]["no_harm"] is False
    # a missing fold enters with n = 0, which fails the claim
    ctx = make_ctx(jobs, bad={ho(t, "2", v, "CR"): ("failed", "crashed")})
    one = mf.task_comparison(ctx, FakeHeldout(ctx, {fx(t, v, "BASE"): base, ho(t, "1", v, "CR"): cr, **f3}),
                             comp_of(ctx, "CR_BASE"), t, v)
    assert one["rows"]["pooled"]["no_harm"] is False
    assert one["rows"]["pooled"]["helps"] is False


def test_placebo_and_planted_damage_rows_are_fold_free_and_signed(fast):
    t = "cord"
    jobs = [fx_job(t, "natural", "BASE"), fx_job(t, "natural", "PLACEBO"), fx_job(t, "planted", "BASE")]
    scores = {fx(t, "natural", "BASE"): {"c1": 0.8, "c2": 0.6},
              fx(t, "natural", "PLACEBO"): {"c1": 0.9, "c2": 0.6},
              fx(t, "planted", "BASE"): {"c1": 0.4, "c2": 0.5}}
    ctx = make_ctx(jobs)
    H = FakeHeldout(ctx, scores)
    pl = mf.task_comparison(ctx, H, comp_of(ctx, "PLACEBO_BASE"), t, "natural")
    assert list(pl["rows"]) == ["pooled"]
    r = pl["rows"]["pooled"]
    assert r["fold_free"] is True and r["mean_diff"] == approx(0.05) and r["family"] == "descriptive"
    dmg = mf.task_comparison(ctx, H, comp_of(ctx, "BASE_PLA_NAT"), t, "planted")
    r = dmg["rows"]["pooled"]
    # BASE planted minus BASE natural: the planted damage is negative
    assert r["mean_diff"] == approx(((0.4 - 0.8) + (0.5 - 0.6)) / 2)
    assert r["runs"] == [fx(t, "planted", "BASE"), fx(t, "natural", "BASE")]
    assert r["b_variant"] == "natural" and r["hurt"] == 2


# --------------------------------------------------------------------------- 4.3: across tasks

def _across_world():
    v = "planted"
    jobs, scores = [], {}
    # squad2 pooled diffs 0.4 and 0.6 (task mean 0.5); e2e 0, 0.1, 0.1, 0.2 (task mean 0.1)
    per = {"squad2": [0.4, 0.6], "e2e": [0.0, 0.1, 0.1, 0.2]}
    for t, ds in per.items():
        ids = ids_of(t, len(ds))
        jobs += [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR")]
        scores[fx(t, v, "BASE")] = {i: 0.2 for i in ids}
        # fold 1 a little above the pooled value, fold 2 a little below, so the mean over folds is the pooled value
        scores[ho(t, "1", v, "CR")] = {i: 0.2 + d + 0.02 for i, d in zip(ids, ds)}
        scores[ho(t, "2", v, "CR")] = {i: 0.2 + d - 0.02 for i, d in zip(ids, ds)}
    with_fold3(jobs, scores)
    return jobs, scores, per


def test_all_tasks_row_is_the_equal_weight_task_stratified_bootstrap(fast, item_clusters):
    jobs, scores, per = _across_world()
    ctx = make_ctx(jobs)
    out, data = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    r = row_of(out, "ALL", "planted", "pooled", "CR", "BASE")
    # equal weight: (0.5 + 0.1) / 2 = 0.3, not the item-weighted 1.4 / 6
    assert r["mean_diff"] == approx(0.3)
    groups = {t: [data[("CR_BASE", t, "planted")]["diffs"]["pooled"][i] for i in sorted(ids_of(t, len(ds)))]
              for t, ds in per.items()}
    for t, ds in per.items():
        assert groups[t] == [approx(x) for x in ds]
    point, lo, hi = stats.stratified_bootstrap_mean(groups)
    assert (r["mean_diff"], r["lo"], r["hi"]) == (approx(point), approx(lo), approx(hi))
    # helped, hurt and n are sums over tasks; p is the sign test on the summed counts
    assert (r["n"], r["helped"], r["hurt"], r["unchanged"]) == (6, 5, 0, 1)
    assert r["sign_p"] == approx(stats.sign_test(5, 0))
    # across-task fold means: per fold, the plain mean over tasks of the per-fold mean_diff
    assert r["fold_means"] == [approx((0.52 + 0.12) / 2), approx((0.48 + 0.08) / 2)]
    assert r["helps"] == stats.claim_helps(lo, r["fold_means"])
    # no harm takes one case per (task, fold): e2e fold 2 hurts 1 of 4 items (above 5%), though no item is hurt
    # once the folds are pooled
    assert r["no_harm"] is False
    assert data[("CR_BASE", "squad2", "planted")]["rows"]["pooled"]["no_harm"] is True
    assert data[("CR_BASE", "e2e", "planted")]["rows"]["pooled"]["no_harm"] is False
    assert sorted(r["runs"]) == sorted(x for t in per for x in (ho(t, "1", "planted", "CR"),
                                                                   fx(t, "planted", "BASE"),
                                                                   ho(t, "2", "planted", "CR"),
                                                                   fx(t, "planted", "BASE")))


def test_all_tasks_row_names_a_task_without_data(fast, item_clusters):
    jobs, scores, per = _across_world()
    del scores[ho("e2e", "1", "planted", "CR")]
    ctx = make_ctx(jobs, bad={ho("e2e", "2", "planted", "CR"): ("failed", "timeout")})
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    r = row_of(out, "ALL", "planted", "pooled", "CR", "BASE")
    assert r["mean_diff"] == approx(0.5)                         # squad2 alone
    assert "e2e" in r["reason"] and "e2e.fold2.planted.CR.heldout: failed, timeout" in r["reason"]
    assert r["fold_means"] == [None, None] and r["helps"] is False


# --------------------------------------------------------------------------- 4.4: Holm families

# (helped, hurt) of CR - BASE per variant and task; every task also has 2 unchanged items
COUNTS = {("natural", "squad2"): (8, 0), ("natural", "e2e"): (6, 1), ("natural", "banking77"): (3, 3),
          ("natural", "cord"): (0, 5), ("planted", "squad2"): (5, 0), ("planted", "e2e"): (2, 2),
          ("planted", "banking77"): (7, 0), ("planted", "cord"): (1, 4)}
ABL_SUB = 5


def family_world():
    """CR, REFLECT (folds 1 and 2, the same scores) and BASE on every task and variant, the six ablations on e2e
    planted (fold-1 subsample of 5; CR-norevolt returned only 3 items), ORACLE, PLACEBO, CR fold 3 and CR-none on
    squad2 planted."""
    jobs, scores = [], {}
    for v in VARIANTS:
        for t in TASKS:
            h, k = COUNTS[(v, t)]
            ids = ids_of(t, h + k + 2)
            deltas = [0.1] * h + [-0.1] * k + [0.0, 0.0]
            jobs.append(fx_job(t, v, "BASE"))
            scores[fx(t, v, "BASE")] = {i: 0.5 for i in ids}
            for f in ("1", "2"):
                jobs += [ho_job(t, f, v, "CR"), ho_job(t, f, v, "REFLECT")]
                scores[ho(t, f, v, "CR")] = {i: 0.5 + d for i, d in zip(ids, deltas)}
                scores[ho(t, f, v, "REFLECT")] = {i: 0.5 + (0.05 if n % 3 == 0 else -0.05 if n % 3 == 1 else 0.0)
                                                  for n, i in enumerate(ids)}
    t, v = "e2e", "planted"
    ids = sorted(scores[ho(t, "1", v, "CR")])
    cr = scores[ho(t, "1", v, "CR")]
    for j, x in enumerate(night.ABLATIONS):
        jobs.append(ho_job(t, "1", v, x, sub=ABL_SUB))
        keep = ids[:3] if x == "CR-norevolt" else ids[:ABL_SUB]
        # CR - CR-x helps on the first j + 1 items of the subsample and ties on the rest
        scores[ho(t, "1", v, x)] = {i: cr[i] - (0.1 if n <= j else 0.0) for n, i in enumerate(keep)}
    t = "squad2"
    sq = sorted(scores[fx(t, v, "BASE")])
    jobs += [ho_job(t, "1", v, "ORACLE"), fx_job(t, v, "PLACEBO"), ho_job(t, "3", v, "CR", tier=2),
             ho_job(t, "1", v, "CR-none", tier=2)]
    scores[ho(t, "1", v, "ORACLE")] = {i: 0.9 for i in sq}
    scores[fx(t, v, "PLACEBO")] = {i: 0.5 for i in sq}
    scores[ho(t, "3", v, "CR")] = {i: 0.55 for i in sq}
    scores[ho(t, "1", v, "CR-none")] = {i: 0.45 for i in sq}
    return with_fold3(jobs, scores)


def _pooled_counts(scores, t, v, a, b):
    """Independent of the script: per item, CR or REFLECT (identical over folds) minus b, then counts."""
    sa = scores[ho(t, "1", v, a)]
    sb = scores[fx(t, v, "BASE")] if b == "BASE" else scores[ho(t, "1", v, b)]
    ds = [sa[i] - sb[i] for i in sorted(set(sa) & set(sb))]
    return sum(d > 1e-12 for d in ds), sum(d < -1e-12 for d in ds)


def test_holm_families_members_order_and_values(fast, item_clusters):
    jobs, scores = family_world()
    ctx = make_ctx(jobs)
    vals = mf.Values()
    out, data = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    fams = out["families"]
    assert set(fams) == {"P", "S", "PT.nat", "PT.pla", "ST.nat", "ST.pla", "A.e2e.planted"}
    for name in ("P", "S"):
        assert [(e["task"], e["variant"], e["fold"]) for e in fams[name]] == [("ALL", "natural", "pooled"),
                                                                             ("ALL", "planted", "pooled")]
    assert [(e["a"], e["b"]) for e in fams["P"]] == [("CR", "BASE")] * 2
    assert [(e["a"], e["b"]) for e in fams["S"]] == [("CR", "REFLECT")] * 2
    for name in ("PT.nat", "PT.pla", "ST.nat", "ST.pla"):
        assert [e["task"] for e in fams[name]] == list(TASKS)
        assert {e["fold"] for e in fams[name]} == {"pooled"}
    # PT by hand: sign_test(8,0)=1/128, (6,1)=1/8, (3,3)=1, (0,5)=1/16; Holm over four
    pt_nat = [e["p_holm"] for e in fams["PT.nat"]]
    assert pt_nat == [approx(0.03125), approx(0.25), approx(1.0), approx(0.1875)]
    # planted: (5,0)=1/16, (2,2)=1, (7,0)=1/64, (1,4)=3/8
    pt_pla = [e["p_holm"] for e in fams["PT.pla"]]
    assert pt_pla == [approx(0.1875), approx(1.0), approx(0.0625), approx(0.75)]
    for e, t in zip(fams["PT.nat"], TASKS):
        assert row_of(out, t, "natural", "pooled", "CR", "BASE")["p_holm"] == e["p_holm"]
        assert row_of(out, t, "natural", "pooled", "CR", "BASE")["family"] == "PT.nat"
    # P: the summed counts over tasks (natural 17 helped, 9 hurt; planted 15 and 6), Holm over two
    p_nat, p_pla = stats.sign_test(17, 9), stats.sign_test(15, 6)
    assert [e["p"] for e in fams["P"]] == [approx(p_nat), approx(p_pla)]
    assert [e["p_holm"] for e in fams["P"]] == [approx(x) for x in stats.holm([p_nat, p_pla])]
    assert row_of(out, "ALL", "planted", "pooled", "CR", "BASE")["family"] == "P"
    # S and ST from the counts of CR - REFLECT
    for v, name in (("natural", "ST.nat"), ("planted", "ST.pla")):
        ps = [stats.sign_test(*_pooled_counts(scores, t, v, "CR", "REFLECT")) for t in TASKS]
        assert [e["p"] for e in fams[name]] == [approx(p) for p in ps]
        assert [e["p_holm"] for e in fams[name]] == [approx(p) for p in stats.holm(ps)]
    sums = {v: [sum(c) for c in zip(*[_pooled_counts(scores, t, v, "CR", "REFLECT") for t in TASKS])]
            for v in VARIANTS}
    ps = [stats.sign_test(*sums["natural"]), stats.sign_test(*sums["planted"])]
    assert [e["p_holm"] for e in fams["S"]] == [approx(p) for p in stats.holm(ps)]


def test_holm_over_eight_is_a_check_beside_holm_over_four(fast, item_clusters):
    jobs, scores = family_world()
    ctx = make_ctx(jobs)
    vals = mf.Values()
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    # by hand, Holm over the eight PT rows (natural then planted, in task order)
    want = {("natural", "squad2"): 0.0625, ("natural", "e2e"): 0.5, ("natural", "banking77"): 1.0,
            ("natural", "cord"): 0.375, ("planted", "squad2"): 0.375, ("planted", "e2e"): 1.0,
            ("planted", "banking77"): 0.109375, ("planted", "cord"): 1.0}
    for (v, t), p in want.items():
        assert row_of(out, t, v, "pooled", "CR", "BASE")["p_holm8"] == approx(p)
    # only squad2 natural reads differently at 0.05 (0.03125 against 0.0625)
    assert vals.raw["R_PT_HOLM8_CHANGES"] == 1


def test_ablation_family_is_cr_minus_cr_x_on_the_fold_1_subsample(fast, item_clusters):
    jobs, scores = family_world()
    ctx = make_ctx(jobs)
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    fam = out["families"]["A.e2e.planted"]
    assert [e["b"] for e in fam] == list(night.ABLATIONS)
    assert {e["a"] for e in fam} == {"CR"} and {e["fold"] for e in fam} == {"1"}
    # CR - CR-x helped on 1..5 items (CR-norevolt: 3 of its 3 items); sign p 1, 1/2, 1/4, 1/8, 1/16, 1/4
    assert [e["p"] for e in fam] == [approx(p) for p in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.25)]
    assert [e["p_holm"] for e in fam] == [approx(p) for p in (1.0, 1.0, 1.0, 0.625, 0.375, 1.0)]
    r = row_of(out, "e2e", "planted", "1", "CR", "CR-nosplit")
    assert r["mean_diff"] == approx(0.1) and (r["n"], r["helped"], r["hurt"]) == (5, 5, 0)
    assert r["subsample"] == ABL_SUB and r["only_other"] == 1          # CR has 6 items, the subsample 5
    short = row_of(out, "e2e", "planted", "1", "CR", "CR-norevolt")
    assert short["n"] == 3 and short["only_other"] == 3                 # its own n, never padded


def test_a_planned_test_without_usable_runs_enters_with_p_one(fast, item_clusters):
    jobs, scores = family_world()
    bad = {ho("cord", f, "natural", "CR"): ("failed", "crashed") for f in ("1", "2")}
    ctx = make_ctx(jobs, bad=bad)
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    fam = out["families"]["PT.nat"]
    assert [e["task"] for e in fam] == list(TASKS)                      # m stays 4
    assert fam[3]["missing"] is True and fam[3]["p"] == 1.0
    assert [e["p_holm"] for e in fam[:3]] == [approx(p) for p in (0.03125, 0.375, 1.0)]
    r = row_of(out, "cord", "natural", "pooled", "CR", "BASE")
    assert r["n"] == 0 and r["p_holm"] is None and r["family"] == "PT.nat"
    assert "cord.fold1.natural.CR.heldout: failed, crashed" in r["reason"]
    assert "enters family PT.nat with p = 1" in r["reason"]
    allr = row_of(out, "ALL", "natural", "pooled", "CR", "BASE")
    assert allr["sign_p"] == approx(stats.sign_test(17, 4)) and "cord" in allr["reason"]


def test_a_natural_arm_the_room_gate_closed_is_in_no_family(fast, item_clusters):
    jobs, scores = family_world()
    closed = [j.id for j in jobs if j.task == "cord" and j.variant == "natural" and j.condition != "BASE"]
    bad = {jid: ("skipped", "NO_ROOM") for jid in closed}
    for jid in closed:
        scores.pop(jid, None)
    ctx = make_ctx(jobs, bad=bad, natural={"cord": False})
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    fam = out["families"]
    assert [e["task"] for e in fam["PT.nat"]] == ["squad2", "e2e", "banking77"]
    assert [e["task"] for e in fam["ST.nat"]] == ["squad2", "e2e", "banking77"]
    assert [e["p_holm"] for e in fam["PT.nat"]] == [approx(p) for p in (0.0234375, 0.25, 1.0)]
    assert row_of(out, "cord", "natural", "pooled", "CR", "BASE")["family"] == "descriptive"
    allr = row_of(out, "ALL", "natural", "pooled", "CR", "BASE")
    assert allr["sign_p"] == approx(stats.sign_test(17, 4))
    assert "cord: the room gate closed its natural arm" in allr["reason"]
    # Holm over eight becomes Holm over the seven planned rows
    n8 = [r for r in out["rows"] if r["a"] == "CR" and r["b"] == "BASE" and r["task"] != "ALL"
          and r["fold"] == "pooled" and r["p_holm8"] is not None]
    assert len(n8) == 7


def test_descriptive_comparisons_get_no_holm_p(fast, item_clusters):
    jobs, scores = family_world()
    ctx = make_ctx(jobs)
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    for r in out["rows"]:
        in_family = r["family"] != "descriptive"
        expect = ((r["a"], r["b"]) in (("CR", "BASE"), ("CR", "REFLECT")) and r["fold"] == "pooled") or \
                 (r["a"] == "CR" and r["b"] in night.ABLATIONS and r["fold"] == "1" and r["task"] != "ALL")
        assert in_family == expect, (r["task"], r["variant"], r["fold"], r["a"], r["b"], r["family"])
        if not in_family:
            assert r["p_holm"] is None
    for a, b, fold in (("ORACLE", "BASE", "1"), ("PLACEBO", "BASE", "pooled"), ("REFLECT", "BASE", "pooled"),
                       ("CR", "BASE", "3"), ("CR", "BASE", "pooled_1_3"), ("CR-none", "BASE", "1")):
        r = row_of(out, "squad2", "planted", fold, a, b)
        assert r["family"] == "descriptive" and r["p_holm"] is None and r["n"] > 0


# --------------------------------------------------------------------------- 4.6: cluster check

def test_cluster_interval_and_a_claim_that_reads_differently(item_clusters, monkeypatch):
    """Three clusters of 30 items, pooled CR - BASE +0.2, -0.05, +0.2. The item bootstrap puts the lower bound
    well above 0; drawing cluster B three times (1 in 27, above the 2.5% tail) puts the cluster lower bound at
    -0.05, so "helps" reads differently."""
    t, v = "squad2", "planted"
    ids = ids_of(t, 90)
    cl = {i: "ABC"[n // 30] for n, i in enumerate(ids)}
    delta = {"A": 0.2, "B": -0.05, "C": 0.2}
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR")]
    cr = {i: 0.5 + delta[cl[i]] for i in ids}
    scores = {fx(t, v, "BASE"): {i: 0.5 for i in ids}, ho(t, "1", v, "CR"): cr, ho(t, "2", v, "CR"): cr}
    with_fold3(jobs, scores)
    monkeypatch.setattr(mf, "cluster_map", lambda ctx, task, got: {i: cl[i] for i in got})
    ctx = make_ctx(jobs)
    vals = mf.Values()
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    r = row_of(out, t, v, "pooled", "CR", "BASE")
    assert r["lo"] > 0.08 and r["helps"] is True
    assert r["cluster_lo"] == approx(-0.05) and r["cluster_hi"] == approx(0.2)
    _, clo, chi = stats.cluster_bootstrap_mean([0.5 + delta[cl[i]] - 0.5 for i in sorted(ids)],
                                               [cl[i] for i in sorted(ids)])
    assert (r["cluster_lo"], r["cluster_hi"]) == (approx(clo), approx(chi))
    assert r["cluster_claim_changed"] is True
    assert vals.raw["R_SQUAD2_CLUSTERS"] == 3
    assert vals.raw["R_CLUSTER_CLAIMS_CHANGED"] == 1
    assert vals.raw["R_SQUAD2_PLA_CR_BASE_CLO"] == r["cluster_lo"]


def test_cluster_check_covers_the_pooled_squad2_and_e2e_rows_only(fast, item_clusters):
    jobs, scores = family_world()
    ctx = make_ctx(jobs)
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    assert sorted(t for t, _ in item_clusters) == ["e2e", "squad2"]
    for r in out["rows"]:
        want = (r["task"] in ("squad2", "e2e") and r["fold"] == "pooled"
                and (r["a"], r["b"]) in (("CR", "BASE"), ("CR", "REFLECT"), ("REFLECT", "BASE")) and r["n"] > 0)
        assert (r["cluster_lo"] is not None) == want, (r["task"], r["variant"], r["fold"], r["a"], r["b"])
        if want:
            beats = r["a"] == "CR" and r["b"] == "REFLECT"
            claim = stats.claim_beats if beats else (lambda lo: stats.claim_helps(lo, r["fold_means"]))
            assert r["cluster_claim_changed"] == (claim(r["lo"]) != claim(r["cluster_lo"]))


def test_cluster_map_reads_the_article_and_the_record(monkeypatch, tmp_path):
    d = Path(config.DATA_DIR) / "squad2"
    d.mkdir(parents=True)
    rows = [{"id": "q1", "meta": {"article_index": 3, "article": "Oxygen"}}, {"id": "q2", "meta": {"article_index": 3}},
            {"id": "q3", "meta": {"article": "Oxygen"}}, {"id": "q4", "meta": {}},
            {"id": "q9", "meta": {"article_index": 7}}]
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    got = mf.cluster_map(None, "squad2", ["q4", "q1", "q2", "q3", "q5"])
    assert got == {"q1": "3", "q2": "3", "q3": "Oxygen", "q4": "item:q4", "q5": "item:q5"}

    asked = []

    def fake_reference(task, ids, *, kind):
        asked.append((task, list(ids), kind))
        rec = {"e1": {"name": "Aromi", "area": "city centre"}, "e2": {"area": "city centre", "name": "Aromi"},
               "e3": {"name": "Bibimbap House", "area": "riverside"}}
        return {i: rec[i] for i in ids}

    monkeypatch.setattr(reference, "load_reference", fake_reference)
    got = mf.cluster_map(None, "e2e", ["e3", "e1", "e2"])
    assert asked == [("e2e", ["e1", "e2", "e3"], "heldout")]
    assert got["e1"] == got["e2"] != got["e3"]                         # one record, whatever the key order
    assert len(set(got.values())) == 2


# --------------------------------------------------------------------------- Wilson intervals with k of n

def test_wilson_rows_carry_k_of_n():
    w = mf._wilson(3, 10)
    lo, hi = stats.wilson(3, 10)
    assert w == {"k": 3, "n": 10, "share": approx(0.3), "lo": approx(lo), "hi": approx(hi)}
    assert mf._wilson(0, 0) == {"k": 0, "n": 0, "share": None, "lo": None, "hi": None}


def test_r0_rows_are_wilson_on_flips_of_answered_calls():
    rd = Path(config.RUNS_DIR)
    (rd / "A0").mkdir(parents=True)
    (rd / "A1").mkdir(parents=True)
    (rd / "A0" / "manifest.json").write_text(json.dumps(
        {"r0": {"calls": 20, "errors": 2, "flips_raw": 3, "flips_parsed": 1}}))
    (rd / "A1" / "manifest.json").write_text(json.dumps({"r0_critic": {"flips": 2, "repeats": 40}}))
    vals = mf.Values()
    out = mf.compute_r0(make_ctx([]), vals)
    by = {r["role"]: r for r in out["rows"]}
    assert (by["task"]["k"], by["task"]["n"]) == (3, 18)                # 20 calls less 2 errors
    assert (by["task"]["lo"], by["task"]["hi"]) == tuple(approx(x) for x in stats.wilson(3, 18))
    assert (by["task_parsed"]["k"], by["task_parsed"]["n"]) == (1, 18)
    assert (by["critic"]["k"], by["critic"]["n"]) == (2, 40)
    assert (vals.raw["R_R0_TASK_K"], vals.raw["R_R0_TASK_N"]) == (3, 18)
    assert vals.raw["R_R0_TASK_PCT"] == approx(3 / 18)
    assert vals.raw["R_R0_SECOND_K"] is None
    assert [x["reason"] for x in out["left_out"]] == ["the A1 r0_second record is missing"]


def test_funnel_and_flag_precision_are_wilson_on_pooled_k_of_n(monkeypatch, fast):
    """Two main-tier CR dev runs. Funnel: k = wrong, n = with gold, summed over runs; chance weighted by with gold.
    Flag precision: wrong of flagged, and wrong of the population, summed over runs; lift over (run, item) units."""
    ra, rb = night.dev_run_id("squad2", "fold1", "planted", "CR"), night.dev_run_id("e2e", "fold2", "natural", "CR")
    funnels = {ra: {"buckets": {"kept": {"wrong": 3, "with_gold": 4, "n": 5, "chance": 0.5},
                                "floor": {"wrong": 0, "with_gold": 0, "n": 1, "chance": None}},
                    "flags": 6, "left_out_no_gold": 1, "left_out_errors": 0},
               rb: {"buckets": {"kept": {"wrong": 1, "with_gold": 2, "n": 2, "chance": 0.2}},
                    "flags": 2, "left_out_no_gold": 0, "left_out_errors": 0}}
    # per (run, item): flagged, flagged_wrong, population, population_wrong of kind "type"
    cells = {ra: {"u1": (1, 1, 2, 1), "u2": (1, 0, 2, 0)}, rb: {"u3": (2, 2, 3, 1)}}

    def fake_funnel(run_dir, gold, *, task=None, round=1):
        return {"run": Path(run_dir).name, **funnels[Path(run_dir).name]}

    def fake_fp(run_dir, gold, *, task=None, round=1, resamples=None, seed=None):
        mine = {i: c for i, c in cells[Path(run_dir).name].items() if i in gold}
        tot = [sum(x) for x in zip(*mine.values())] if mine else [0, 0, 0, 0]
        c = dict(zip(("flagged", "flagged_wrong", "population", "population_wrong"), tot))
        kinds = {"type": {"all": dict(c), "checked": dict(c)}} if mine else {}
        return {"verdicts": {}, "kinds": kinds, "items": sorted(mine)}

    monkeypatch.setattr(mf.audit, "funnel", fake_funnel)
    monkeypatch.setattr(mf.audit, "flag_precision", fake_fp)
    jobs = [dev_job("squad2", "1", "planted", "CR"), dev_job("e2e", "2", "natural", "CR")]
    ctx = make_ctx(jobs)
    for j in jobs:
        ctx._tasks[j.task] = object()
        ctx._dev_gold[j.id] = {i: {} for i in cells[j.id]}
    vals = mf.Values()
    fdoc, pdoc = mf.compute_flags(ctx, vals)
    by = {r["bucket"]: r for r in fdoc["rows"]}
    kept = by["kept"]
    assert (kept["k"], kept["n"], kept["flags"]) == (4, 6, 7)
    assert (kept["lo"], kept["hi"]) == tuple(approx(x) for x in stats.wilson(4, 6))
    assert kept["chance"] == approx((0.5 * 4 + 0.2 * 2) / 6)
    assert (by["floor"]["n"], by["floor"]["lo"], by["floor"]["reason"]) == (0, None, "0 of 0")
    assert (vals.raw["R_FLAGS_KEPT_K"], vals.raw["R_FLAGS_KEPT_N"]) == (4, 6)
    r = next(x for x in pdoc["rows"] if (x["group"], x["name"], x["set"]) == ("kind", "type", "all"))
    assert (r["flagged"], r["flagged_wrong"], r["population"], r["population_wrong"]) == (4, 3, 7, 2)
    assert (r["p_lo"], r["p_hi"]) == tuple(approx(x) for x in stats.wilson(3, 4))
    assert (r["c_lo"], r["c_hi"]) == tuple(approx(x) for x in stats.wilson(2, 7))
    assert r["lift"] == approx((3 / 4) / (2 / 7))
    units = [cells[ra]["u1"], cells[ra]["u2"], cells[rb]["u3"]]

    def lift(us):
        a, b, c, d = (sum(u[k] for u in us) for k in range(4))
        return None if not a or not c or not d else (b / a) / (d / c)

    point, lo, hi, undef = stats.bootstrap_statistic(units, lift)
    assert (r["lift_lo"], r["lift_hi"], r["undefined"]) == (approx(lo), approx(hi), undef)
    assert pdoc["units"] == 3


def test_planted_named_rate_and_mcnemar(monkeypatch):
    reg = {"by_cause": {
        "SQ-D1": {"cause": "SQ-D1", "task": "squad2", "field": "answer", "kinds": ["scope"], "cr_may_act": True},
        "E2E-D1": {"cause": "E2E-D1", "task": "e2e", "field": "name", "kinds": ["type"], "cr_may_act": True},
        "SQ-D5": {"cause": "SQ-D5", "task": "squad2", "field": "answer", "kinds": ["split"], "cr_may_act": False}}}
    jobs = [dev_job(t, f, "planted", c) for t in ("squad2", "e2e") for f in ("1", "2") for c in ("CR", "REFLECT")]
    bad = {night.dev_run_id("e2e", "fold2", "planted", "CR"): ("failed", "crashed")}
    ctx = make_ctx(jobs, bad=bad, registry=reg)
    N = {"named": True, "found": True, "proposed": True, "kept": True}
    NOT = {"named": False, "found": True, "proposed": False, "kept": False, "stopped_by": "veto"}
    table = {
        ("squad2.fold1.planted.CR", "SQ-D1"): N, ("squad2.fold2.planted.CR", "SQ-D1"): NOT,
        ("e2e.fold1.planted.CR", "E2E-D1"): N,
        ("squad2.fold1.planted.REFLECT", "SQ-D1"): {**NOT, "named_scoped": False},
        ("squad2.fold2.planted.REFLECT", "SQ-D1"): {**N, "named_scoped": False},
        ("e2e.fold1.planted.REFLECT", "E2E-D1"): {**N, "named_scoped": False},
        ("e2e.fold2.planted.REFLECT", "E2E-D1"): {**N, "named_scoped": True},
    }

    def judge(run_dir, cause, *, registry=None, condition=None):
        key = (Path(run_dir).name, cause["cause"])
        return dict(table.get(key, {**N, "named_scoped": True}))     # SQ-D5 is always named, and never counted

    monkeypatch.setattr(mf.planted, "judge_run", judge)
    vals = mf.Values()
    out = mf.compute_planted(ctx, FakeHeldout(ctx, {}), vals)
    summ = {r["condition"]: r for r in out["rows"] if r["cause"] == "ALL"}
    # CR: named on 2 of the 3 judged trials (e2e fold 2 is not judged; SQ-D5 has cr_may_act false)
    cr = summ["CR"]
    assert (cr["named_k"], cr["n"]) == (2, 3)
    assert (cr["wilson_lo"], cr["wilson_hi"]) == tuple(approx(x) for x in stats.wilson(2, 3))
    assert (summ["REFLECT"]["named_k"], summ["REFLECT"]["n"]) == (3, 4)
    assert summ["REFLECT"]["named_scoped_k"] == 1
    # McNemar on the 3 trials judged for both: b = CR only (SQ-D1 fold 1), c = REFLECT only (SQ-D1 fold 2)
    assert (cr["mcnemar_b"], cr["mcnemar_c"], cr["mcnemar_p"]) == (1, 1, approx(stats.mcnemar_exact(1, 1)))
    assert (cr["mcnemar_scoped_b"], cr["mcnemar_scoped_c"]) == (2, 0)
    assert cr["mcnemar_scoped_p"] == approx(stats.mcnemar_exact(2, 0))
    assert summ["ORACLE"]["n"] == 0 and summ["ORACLE"]["wilson_lo"] is None
    assert summ["ORACLE"]["reason"] == "no trial judged"
    assert (vals.raw["R_PLANTED_CR_NAMED_K"], vals.raw["R_PLANTED_CR_NAMED_N"]) == (2, 3)
    assert vals.raw["R_PLANTED_CR_NAMED_LO"] == approx(stats.wilson(2, 3)[0])
    assert (vals.raw["R_PLANTED_CR_KEPT_K"], vals.raw["R_PLANTED_CR_KEPT_N"]) == (2, 3)
    assert any(x["job"] == "e2e.fold2.planted.CR" and "failed, crashed" in x["reason"] for x in out["left_out"])


# --------------------------------------------------------------------------- 8.1: ablation dev accounting

def _write_run(rid, items, decisions, versions):
    rd = Path(config.RUNS_DIR) / rid
    rd.mkdir(parents=True)
    (rd / "manifest.json").write_text(json.dumps({"task": "stub", "items": items}))
    if decisions:
        (rd / "decisions_round1.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions))
    if versions:
        (rd / "history.json").write_text(json.dumps({"versions": versions, "rules": {}}))


def _dec(rule, item, field, old, new, kept=True):
    return {"rule_id": rule, "item_id": item, "field": field, "staged_field": field, "old_value": old,
            "new_value": new, "kept": kept}


@pytest.fixture
def ablation_ctx(stub_task):
    v, x = "planted", "CR-noquote"
    e_cr, e_x = (night.dev_run_id("e2e", "fold1", v, c) for c in ("CR", x))
    b_cr, b_x = (night.dev_run_id("banking77", "fold1", v, c) for c in ("CR", x))
    e_items = ["s01", "s02", "s03", "s04"]
    _write_run(e_cr, e_items, [_dec("r1", "s01", "price", "24", "2"),               # lost
                               _dec("r1", "s02", "status", "in stock", "sold out"),  # won
                               _dec("r1", "s03", "price", "1", "2")],                # neutral
               [{"id": "v0"}, {"id": "v1", "rule_id": "r1"}])
    _write_run(e_x, e_items, [_dec("r1", "s02", "status", "in stock", "sold out"),   # won
                              _dec("r1", "s03", "price", "1", "2"),                  # neutral
                              _dec("r2", "s04", "price", "12", "120"),               # won
                              _dec("r2", "s01", "price", "24", "2", kept=False),     # refused: not counted
                              _dec("r2", "s01", "status", "in stock", "in stock")],  # unchanged
               [{"id": "v0"}, {"id": "v1", "rule_id": "r1"}, {"id": "v2", "rule_id": "r2"}, {"id": "v3"}])
    _write_run(b_cr, ["s01", "s05"], [], [])
    _write_run(b_x, ["s01", "s05"], [_dec("r1", "s01", "price", "24", "2")],          # lost
               [{"id": "v0"}, {"id": "v1", "rule_id": "r1"}])
    jobs = [dev_job(t, "1", v, c) for t in ("e2e", "banking77") for c in ("CR", x)]
    ctx = make_ctx(jobs)
    for t in ("e2e", "banking77"):
        ctx._tasks[t] = stub_task
    for j in jobs:
        ctx._dev_gold[j.id] = dict(STUB_GOLD)
    return ctx


def test_ablation_dev_accounting_won_lost_neutral(ablation_ctx, fast):
    vals = mf.Values()
    out = mf.compute_ablations(ablation_ctx, vals, {})
    e = next(r for r in out["rows"] if not r["figure"] and r["task"] == "e2e")
    # net per item (won - lost; neutral, unchanged and refused count 0): CR s01 -1, s02 +1; CR-noquote s02 +1,
    # s04 +1. delta = net_CR-x - net_CR = +1, 0, 0, +1 on s01..s04
    assert e["delta_net"] == 2 and e["n_items"] == 4
    assert (e["won_x"], e["lost_x"], e["won_cr"], e["lost_cr"]) == (2, 0, 1, 1)
    assert (e["kept_x"], e["kept_cr"]) == (2, 1)
    _, lo, hi, _ = stats.bootstrap_statistic([1, 0, 0, 1], lambda us: float(sum(us)))
    assert (e["lo"], e["hi"]) == (approx(lo), approx(hi))
    assert e["reason"] is None and e["heldout"] is None
    b = next(r for r in out["rows"] if not r["figure"] and r["task"] == "banking77")
    assert b["delta_net"] == -1 and b["n_items"] == 2                  # s05 has no decision: 0
    assert (b["won_x"], b["lost_x"], b["won_cr"], b["lost_cr"]) == (0, 1, 0, 0)


def test_ablation_figure_row_pools_the_main_tier_tasks(ablation_ctx, fast):
    assert tuple(night.ABL_TASKS_MAIN) == ("e2e", "banking77")
    vals = mf.Values()
    out = mf.compute_ablations(ablation_ctx, vals, {})
    fig = {r["condition"]: r for r in out["rows"] if r["figure"]}
    assert list(fig) == list(night.ABLATIONS)
    r = fig["CR-noquote"]
    assert r["task"] == "e2e+banking77" and r["variant"] == "planted"
    # units drawn over the items of both tasks: e2e +1, 0, 0, +1 and banking77 -1, 0
    assert r["delta_net"] == 1 and r["n_items"] == 6
    _, lo, hi, _ = stats.bootstrap_statistic([1, 0, 0, 1, -1, 0], lambda us: float(sum(us)))
    assert (r["lo"], r["hi"]) == (approx(lo), approx(hi))
    assert (r["won_x"], r["lost_x"], r["won_cr"], r["lost_cr"], r["kept_x"], r["kept_cr"]) == (2, 1, 1, 1, 3, 1)
    assert vals.raw["R_ABL_NOQUOTE_DNET"] == 1 and vals.raw["R_ABL_NOQUOTE_KEPT"] == 3
    # an ablation with no run is written empty and named
    none = fig["CR-norecur"]
    assert none["delta_net"] is None and "e2e: not planned" in none["reason"]
    assert "banking77: not planned" in none["reason"]
    assert vals.raw["R_ABL_NORECUR_DNET"] is None


def test_an_ablation_dev_net_reads_no_dev_gold_of_a_cr_run_outside_the_dev_seal(ablation_ctx, fast, monkeypatch):
    """14c.6: the e2e CR fold-1 run is not in the dev seal, so the e2e ablation row reads no dev gold and names it;
    its kept counts (no gold) stay. The banking77 row, whose CR run is listed, is unchanged."""
    e_cr = night.dev_run_id("e2e", "fold1", "planted", "CR")
    ablation_ctx.dev_seal = dev_seal_of(ablation_ctx.jobs, without=(e_cr,))
    read = []
    gold = mf.Ctx.dev_gold.__get__(ablation_ctx)
    monkeypatch.setattr(ablation_ctx, "dev_gold", lambda rid, task: read.append(rid) or gold(rid, task))
    vals = mf.Values()
    out = mf.compute_ablations(ablation_ctx, vals, {})
    e = next(r for r in out["rows"] if not r["figure"] and r["task"] == "e2e")
    assert e["delta_net"] is None and e["reason"] == f"{e_cr}: not in the dev stage seal"
    assert (e["kept_x"], e["kept_cr"]) == (2, 1)
    assert not [r for r in read if r.startswith("e2e.")] and read
    assert any(x["job"] == night.dev_run_id("e2e", "fold1", "planted", "CR-noquote")
               and "dev stage seal" in x["reason"] for x in out["left_out"])
    b = next(r for r in out["rows"] if not r["figure"] and r["task"] == "banking77")
    assert b["delta_net"] == -1 and b["reason"] is None
    fig = next(r for r in out["rows"] if r["figure"] and r["condition"] == "CR-noquote")
    assert fig["delta_net"] is None and e_cr in fig["reason"]


# --------------------------------------------------------------------------- subsample conditions

def _subsample_world():
    t, v = "banking77", "planted"
    ids = ids_of(t, 10)
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR"),
            ho_job(t, "1", v, "CR-noveto", tier=2, sub=6), ho_job(t, "1", v, "SELF8", tier=3, sub=6),
            fx_job(t, v, "SELF8", run_id=fx(t, v, "BASE-SELF8"), tier=3, sub=6)]
    scores = {fx(t, v, "BASE"): {i: 0.5 for i in ids},
              ho(t, "1", v, "CR"): {i: 0.6 for i in ids},
              ho(t, "2", v, "CR"): {i: 0.8 for i in ids},
              ho(t, "1", v, "CR-noveto"): {i: 0.7 for i in ids[:4]},          # 4 items of a planned 6
              ho(t, "1", v, "SELF8"): {i: 0.3 for i in ids[:6]},
              fx(t, v, "BASE-SELF8"): {i: 0.2 for i in ids[:6]}}
    with_fold3(jobs, scores)
    return t, v, ids, jobs, scores


def test_subsample_conditions_are_paired_on_their_own_items(fast):
    t, v, ids, jobs, scores = _subsample_world()
    ctx = make_ctx(jobs)
    H = FakeHeldout(ctx, scores)
    r = mf.task_comparison(ctx, H, comp_of(ctx, "CRNOVETO_BASE"), t, v)["rows"]["1"]
    assert (r["a"], r["b"]) == ("CR-noveto", "BASE")
    assert r["n"] == 4 and r["only_base"] == 6 and r["subsample"] == 6
    assert r["mean_diff"] == approx(0.2)
    r = mf.task_comparison(ctx, H, comp_of(ctx, "CRNOVETO_CR"), t, v)["rows"]["1"]
    assert (r["a"], r["b"]) == ("CR-noveto", "CR")
    assert r["n"] == 4 and r["mean_diff"] == approx(0.1)               # against CR fold 1, not fold 2
    r = mf.task_comparison(ctx, H, comp_of(ctx, "SELF8_BASE"), t, v)["rows"]["1"]
    assert (r["a"], r["b"]) == ("SELF8", "BASE-SELF8")
    assert r["runs"] == [ho(t, "1", v, "SELF8"), fx(t, v, "BASE-SELF8")]
    assert r["n"] == 6 and r["mean_diff"] == approx(0.1) and r["only_base"] == 0


def test_subsample_scores_use_their_own_items(fast):
    t, v, ids, jobs, scores = _subsample_world()
    ctx = make_ctx(jobs)
    out = mf.compute_scores(ctx, FakeHeldout(ctx, scores), mf.Values())
    by = {(r["condition"], r["fold"]): r for r in out["rows"] if r["field"] is None and r["subset"] is None}
    assert by[("CR-noveto", "1")]["n"] == 4 and by[("CR-noveto", "1")]["score"] == approx(0.7)
    assert by[("BASE-SELF8", "pooled")]["n"] == 6 and by[("BASE-SELF8", "pooled")]["fold_free"] is True
    assert by[("SELF8", "1")]["n"] == 6
    assert by[("BASE", "pooled")]["n"] == 10 and by[("BASE", "pooled")]["score"] == approx(0.5)
    # pooled CR: each item averaged over folds 1 and 2 first
    assert by[("CR", "pooled")]["n"] == 10 and by[("CR", "pooled")]["score"] == approx(0.7)
    m, lo, hi = stats.bootstrap_mean([0.7] * 10)
    assert (by[("CR", "pooled")]["lo"], by[("CR", "pooled")]["hi"]) == (approx(lo), approx(hi))


# --------------------------------------------------------------------------- rows with nothing behind them

def test_rows_without_runs_are_written_empty_and_named(fast, item_clusters):
    t, v = "banking77", "planted"
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR"), ho_job(t, "1", v, "ORACLE")]
    scores = {fx(t, v, "BASE"): {"b1": 0.5, "b2": 0.5}, ho(t, "1", v, "CR"): {"b1": 0.6, "b2": 0.7},
              ho(t, "1", v, "ORACLE"): {"x9": 0.9}}
    with_fold3(jobs, scores)
    ctx = make_ctx(jobs, bad={ho(t, "2", v, "CR"): ("failed", "timeout")})
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    r2 = row_of(out, t, v, "2", "CR", "BASE")
    assert r2["n"] == 0 and r2["reason"] == "banking77.fold2.planted.CR.heldout: failed, timeout"
    for k in ("mean_diff", "lo", "hi", "helped", "hurt", "sign_p", "p_holm"):
        assert r2[k] is None, k
    p = row_of(out, t, v, "pooled", "CR", "BASE")
    assert p["n"] == 2 and "banking77.fold2.planted.CR.heldout: failed, timeout" in p["reason"]
    assert p["fold_means"][1] is None and p["helps"] is False
    o = row_of(out, t, v, "1", "ORACLE", "BASE")
    assert o["n"] == 0 and o["reason"] == "the two runs share no item"
    named = {x["what"]: x["reason"] for x in out["left_out"]}
    assert named[f"paired {t} {v} fold 2 CR - BASE"] == r2["reason"]
    assert named[f"paired {t} {v} fold 1 ORACLE - BASE"] == "the two runs share no item"
    assert all(x["reason"] for x in out["left_out"])
    sc = mf.compute_scores(ctx, FakeHeldout(ctx, scores), mf.Values())
    left = {x["what"]: x["reason"] for x in sc["left_out"]}
    assert left[f"scores {t} {v} fold 2 CR"] == r2["reason"]


# --------------------------------------------------------------------------- 10.3: calls per helped item

def _calls_world(monkeypatch, tmp_path, *, gold):
    """Every task's CR and REFLECT dev runs of folds 1 and 2; each run made 10 calls (6 task, 4 critic), and the
    shared first pass is one experiment prefix of 10 calls."""
    jobs = [dev_job(t, f, v, c) for t in TASKS for v in VARIANTS for c in ("CR", "REFLECT") for f in ("1", "2")]
    ctx = make_ctx(jobs, gold=gold)
    monkeypatch.setattr(mf, "runs_dir", lambda: tmp_path / "runs")
    monkeypatch.setattr(night, "run_calls", lambda rid, **_k: {"total": 10, "task_calls": 6, "critic_calls": 4})
    slim = tmp_path / "slim.jsonl"
    slim.write_text(json.dumps({"experiment": "A0/BASE/fold1/x"}) + "\n", encoding="utf-8")
    return ctx, slim


def _all_row(out, variant, cond):
    hits = [r for r in out["rows"] if (r["task"], r["variant"], r["condition"]) == ("ALL", variant, cond)]
    assert len(hits) == 1
    return hits[0]


def test_check_mode_sums_the_calls_of_the_all_rows(monkeypatch, tmp_path):
    """Spec 1.2: --check computes the calls of 10.3. Without gold no row has a helped count, but the call sums of
    the ALL rows and of the CR+shared row are still written; only helped and the ratio are null."""
    ctx, slim = _calls_world(monkeypatch, tmp_path, gold=False)
    out = mf.compute_calls_helped(ctx, mf.Values(), slim, {}, True)
    for v in VARIANTS:
        for cond in ("CR", "REFLECT"):
            r = _all_row(out, v, cond)
            n = 2 * len(TASKS)
            assert (r["calls"], r["task_calls"], r["critic_calls"]) == (10 * n, 6 * n, 4 * n)
            assert r["helped"] is None and r["calls_per_helped"] is None and mf.NO_GOLD_MODE in r["reason"]
    shared = _all_row(out, "both", "CR+shared")
    assert shared["calls"] == 2 * 10 * 2 * len(TASKS) + 10
    assert shared["helped"] is None and shared["calls_per_helped"] is None and shared["reason"]
    assert out["shared_first_pass_calls"] == 10


def test_a_task_without_helped_keeps_the_call_sums_but_not_the_ratio(monkeypatch, tmp_path):
    ctx, slim = _calls_world(monkeypatch, tmp_path, gold=True)
    fold = {"n": 5, "helped": 2, "reason": None}
    data = {("CR_BASE", t, v): {"rows": {"1": dict(fold), "2": dict(fold)}} for t in TASKS for v in VARIANTS
            if (t, v) != ("cord", "natural")}
    out = mf.compute_calls_helped(ctx, mf.Values(), slim, data, True)
    n = 2 * len(TASKS)
    full = _all_row(out, "planted", "CR")
    assert (full["calls"], full["helped"]) == (10 * n, 4 * len(TASKS))
    assert full["calls_per_helped"] == approx(10 * n / (4 * len(TASKS))) and full["reason"] is None
    part = _all_row(out, "natural", "CR")
    assert part["calls"] == 10 * n and part["helped"] is None and part["calls_per_helped"] is None
    assert part["reason"].startswith("cord: ")
    shared = _all_row(out, "both", "CR+shared")
    assert shared["calls"] == 2 * 10 * n + 10 and shared["helped"] is None and shared["calls_per_helped"] is None


# --------------------------------------------------------------------------- the statistics come from cr_eval.stats

def test_intervals_and_p_values_come_from_cr_eval_stats(item_clusters, monkeypatch):
    """Each stats function is replaced by a marker; the rows carry the marker, so the script computed nothing of
    its own."""
    jobs, scores = family_world()
    monkeypatch.setattr(stats, "bootstrap_mean", lambda vals, **k: (sum(vals) / len(vals), -7.0, 7.0))
    monkeypatch.setattr(stats, "stratified_bootstrap_mean", lambda groups, **k: (0.123, -8.0, 8.0))
    monkeypatch.setattr(stats, "holm", lambda ps: [0.777] * len(ps))
    monkeypatch.setattr(stats, "cluster_bootstrap_mean", lambda vals, cl, **k: (0.0, -9.0, 9.0))
    ctx = make_ctx(jobs)
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    sq = row_of(out, "squad2", "planted", "pooled", "CR", "BASE")
    assert (sq["lo"], sq["hi"], sq["p_holm"], sq["p_holm8"]) == (-7.0, 7.0, 0.777, 0.777)
    assert (sq["cluster_lo"], sq["cluster_hi"]) == (-9.0, 9.0)
    assert (row_of(out, "squad2", "planted", "1", "CR", "BASE")["lo"]) == -7.0     # through paired_summary
    al = row_of(out, "ALL", "planted", "pooled", "CR", "BASE")
    assert (al["mean_diff"], al["lo"], al["hi"], al["p_holm"]) == (0.123, -8.0, 8.0, 0.777)
    monkeypatch.setattr(stats, "wilson", lambda k, n: (-1.0, 2.0))
    assert (mf._wilson(1, 2)["lo"], mf._wilson(1, 2)["hi"]) == (-1.0, 2.0)


def test_the_script_has_no_statistics_of_its_own():
    src = SCRIPT.read_text(encoding="utf-8")
    code = "\n".join(line.split("#", 1)[0] for line in src.splitlines())
    for banned in ("import random", "from random", "random.", "math.sqrt", "math.comb", "sqrt(", "comb(",
                   "numpy", "scipy", "statistics.", "def holm", "def wilson", "def sign_test", "def bootstrap",
                   "def pool_folds", "def paired(", "def mcnemar_exact", "def percentile", "def claim_"):
        assert banned not in code, banned
    assert "from cr_eval import audit, planted, reference, score, stats" in src
    called = set(re.findall(r"\bstats\.([a-z_]+)\(", code))
    assert called and called <= set(stats.__all__), called - set(stats.__all__)
    for name in ("paired_summary", "paired", "pool_folds", "bootstrap_mean", "stratified_bootstrap_mean",
                 "cluster_bootstrap_mean", "bootstrap_statistic", "holm", "sign_test", "mcnemar_exact", "wilson",
                 "claim_helps", "claim_no_harm", "claim_beats"):
        assert name in called, name


def test_bootstrap_settings_are_the_plan_and_the_script_passes_none():
    assert PLAN_RESAMPLES == 10000 and PLAN_SEED == 0
    lines = [line for line in SCRIPT.read_text(encoding="utf-8").splitlines() if "stats." in line]
    assert lines
    for line in lines:
        assert "resamples=" not in line and "seed=" not in line, line


# --------------------------------------------------------------------------- partial rows: a missing fold or task

def _fold2_missing_world(*, fold2_bad=True):
    """banking77 planted: CR is right on every item where BASE and REFLECT are wrong; CR's fold 2 held-out run
    failed (unless fold2_bad is False). Every fold-1 difference is +1, so every fold-1 interval is (1, 1)."""
    t, v = "banking77", "planted"
    ids = ids_of(t, 6)
    jobs = [fx_job(t, v, "BASE")] + [ho_job(t, f, v, c) for f in ("1", "2") for c in ("CR", "REFLECT")]
    scores = {fx(t, v, "BASE"): {i: 0.0 for i in ids}}
    for f in ("1", "2"):
        scores[ho(t, f, v, "CR")] = {i: 1.0 for i in ids}
        scores[ho(t, f, v, "REFLECT")] = {i: 0.0 for i in ids}
    bad = {ho(t, "2", v, "CR"): ("failed", "timeout")} if fold2_bad else {}
    return make_ctx(jobs, bad=bad), scores, t, v


def test_a_pooled_row_with_a_fold_missing_is_kept_out_of_families_claims_and_keys(fast, item_clusters):
    """5.5 pools folds 1 and 2. A "pooled" row built from fold 1 alone keeps its numbers and its reason in
    paired.json, but it is not the planned test: it enters its Holm family with p = 1, carries no claim (beats
    REFLECT included, whose rule reads only the pooled bound) and fills no values.json key."""
    ctx, scores, t, v = _fold2_missing_world()
    vals = mf.Values()
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    failed = f"{ho(t, '2', v, 'CR')}: failed, timeout"
    for b in ("BASE", "REFLECT"):
        p = row_of(out, t, v, "pooled", "CR", b)
        assert (p["n"], p["mean_diff"], p["lo"]) == (6, approx(1.0), approx(1.0))     # fold 1's numbers stay
        assert p["complete"] is False and failed in p["reason"]
        assert p["p_holm"] is None and p["p_holm8"] is None
        assert "with p = 1" in p["reason"]
    assert row_of(out, t, v, "pooled", "CR", "BASE")["helps"] is False
    assert row_of(out, t, v, "pooled", "CR", "REFLECT")["beats"] is False     # lo is 1, yet fold 2 is missing
    fam = {r["task"]: r for r in out["families"]["PT.pla"]}
    assert fam[t]["p"] == 1.0 and fam[t]["missing"] is True
    allrow = row_of(out, "ALL", v, "pooled", "CR", "REFLECT")
    assert allrow["complete"] is False and allrow["beats"] is False and allrow["p_holm"] is None
    for key in ("R_BANKING77_PLA_CR_BASE_DIFF", "R_BANKING77_PLA_CR_BASE_PHOLM", "R_BANKING77_PLA_CR_REFLECT_BEATS",
                "R_BANKING77_PLA_CR_HURT_PCT", "R_ALL_PLA_CR_BASE_DIFF", "R_ALL_PLA_CR_REFLECT_BEATS"):
        assert vals.raw[key] is None, key
        assert failed in vals.why[key], key
    # the fold rows keep their keys' sources: fold 1 is a full row
    assert row_of(out, t, v, "1", "CR", "BASE")["complete"] is True
    # with fold 2 there, the same world fills every key and claim
    ctx, scores, t, v = _fold2_missing_world(fold2_bad=False)
    vals = mf.Values()
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    assert row_of(out, t, v, "pooled", "CR", "REFLECT")["beats"] is True
    assert row_of(out, t, v, "pooled", "CR", "BASE")["p_holm"] is not None
    assert vals.raw["R_BANKING77_PLA_CR_BASE_DIFF"] == approx(1.0)
    assert vals.raw["R_ALL_PLA_CR_REFLECT_BEATS"] is True


def test_an_across_task_row_with_a_task_missing_fills_no_key(fast, item_clusters):
    """An equal-weight mean over some of the open tasks is not the across-task estimate: the ALL row keeps it with
    the missing task named, enters family P with p = 1, and its keys read "not run"."""
    jobs, scores, per = _across_world()
    del scores[ho("e2e", "1", "planted", "CR")]
    ctx = make_ctx(jobs, bad={ho("e2e", "2", "planted", "CR"): ("failed", "timeout")})
    vals = mf.Values()
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    r = row_of(out, "ALL", "planted", "pooled", "CR", "BASE")
    assert r["mean_diff"] == approx(0.5) and r["complete"] is False      # squad2 alone, as before
    assert r["p_holm"] is None and "enters family P with p = 1" in r["reason"]
    assert {x["variant"]: x["p"] for x in out["families"]["P"]}["planted"] == 1.0
    assert vals.raw["R_ALL_PLA_CR_BASE_DIFF"] is None and "e2e" in vals.why["R_ALL_PLA_CR_BASE_DIFF"]
    assert vals.raw["R_ALL_PLA_CR_BASE_N"] is None and vals.raw["R_ALL_PLA_CR_HURT_K"] is None
    assert vals.raw["R_SQUAD2_PLA_CR_BASE_DIFF"] == approx(0.5)          # the complete task row keeps its key


def test_a_fold_1_condition_reached_on_some_tasks_has_no_all_tasks_key(fast, item_clusters):
    """As on the night, where J32 reached the held-out split of squad2 only: the ALL row of J32 - BASE is
    written with the other tasks named, and R_ALL_PLA_J32_BASE_* read "not run" instead of squad2's number."""
    v = "planted"
    jobs, scores = [], {}
    for t in ("squad2", "e2e"):
        ids = ids_of(t, 4)
        jobs += [fx_job(t, v, "BASE"), ho_job(t, "1", v, "J32", tier=3, sub=4)]
        scores[fx(t, v, "BASE")] = {i: 0.25 for i in ids}
        scores[ho(t, "1", v, "J32")] = {i: 0.5 for i in ids}
    ctx = make_ctx(jobs, bad={ho("e2e", "1", v, "J32"): ("stopped", "the stop time passed")})
    vals = mf.Values()
    out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    r = row_of(out, "ALL", v, "1", "J32", "BASE")
    assert r["n"] == 4 and r["mean_diff"] == approx(0.25) and r["complete"] is False
    assert "e2e" in r["reason"] and r["family"] == "descriptive"
    assert vals.raw["R_ALL_PLA_J32_BASE_DIFF"] is None
    assert "the stop time passed" in vals.why["R_ALL_PLA_J32_BASE_DIFF"]
    assert vals.raw["R_SQUAD2_PLA_J32_BASE_DIFF"] == approx(0.25)
    assert vals.raw["R_E2E_PLA_J32_BASE_DIFF"] is None


def test_a_pooled_score_with_a_fold_missing_fills_no_key(fast):
    """scores.json keeps the pooled CR row of fold 1 alone with its reason; R_<TASK>_<V>_CR_SCORE is the pooled
    score of folds 1 and 2, so it reads "not run"."""
    ctx, scores, t, v = _fold2_missing_world()
    vals = mf.Values()
    sc = mf.compute_scores(ctx, FakeHeldout(ctx, scores), vals)
    pooled = [r for r in sc["rows"] if (r["task"], r["variant"], r["fold"], r["condition"], r["field"],
                                        r["subset"]) == (t, v, "pooled", "CR", None, None)]
    assert len(pooled) == 1 and pooled[0]["score"] == approx(1.0) and pooled[0]["complete"] is False
    assert vals.raw["R_BANKING77_PLA_CR_SCORE"] is None
    assert "failed, timeout" in vals.why["R_BANKING77_PLA_CR_SCORE"]
    assert vals.raw["R_BANKING77_PLA_REFLECT_SCORE"] == approx(0.0)
    assert vals.raw["R_BANKING77_PLA_BASE_SCORE"] == approx(0.0)


class FieldHeldout(FakeHeldout):
    """Field scores equal to the item scores (one field per task in these tests)."""

    def field(self, rid, name):
        return self.items(rid)


def test_a_pooled_restoration_with_a_fold_missing_fills_no_key(fast):
    """Restoration pooled over folds 1 and 2: with CR's fold 2 missing, the row keeps fold 1's restoration and
    the reason, the R_REST keys of CR read "not run" and the group counts as plotted only through REFLECT."""
    reg = {"by_cause": {"B77-D1": {"cause": "B77-D1", "task": "banking77", "field": "intent", "kinds": ["type"],
                                   "cr_may_act": True}}}
    t = "banking77"
    ids = ids_of(t, 4)
    jobs = [fx_job(t, "planted", "BASE"), fx_job(t, "natural", "BASE")]
    jobs += [ho_job(t, f, "planted", c) for f in ("1", "2") for c in ("CR", "REFLECT")]
    scores = {fx(t, "planted", "BASE"): {i: 0.25 for i in ids}, fx(t, "natural", "BASE"): {i: 0.75 for i in ids}}
    for f in ("1", "2"):
        scores[ho(t, f, "planted", "CR")] = {i: 0.75 for i in ids}
        scores[ho(t, f, "planted", "REFLECT")] = {i: 0.5 for i in ids}
    ctx = make_ctx(jobs, bad={ho(t, "2", "planted", "CR"): ("failed", "timeout")}, registry=reg)
    vals = mf.Values()
    out = mf.compute_planted(ctx, FieldHeldout(ctx, scores), vals)
    cr = [r for r in out["rows"] if r["cause"] == "B77-D1" and r["condition"] == "CR" and r["fold"] == "pooled"]
    assert len(cr) == 1 and cr[0]["restoration"] == approx(1.0) and "failed, timeout" in cr[0]["reason"]
    assert vals.raw["R_REST_B77_D1_CR"] is None and "failed, timeout" in vals.why["R_REST_B77_D1_CR"]
    assert vals.raw["R_REST_B77_D1_CR_LO"] is None
    assert vals.raw["R_REST_B77_D1_REFLECT"] == approx(0.5)
    assert vals.raw["R_REST_B77_D1_DAMAGE"] == approx(0.5)
    assert vals.raw["R_REST_PLOTTED_N"] == 1


def test_a_partial_pooled_row_gets_no_cluster_check_and_no_fold_3_sign(fast, item_clusters):
    """The cluster check and R_F3_SAME_SIGN compare claims and signs of the pooled rows: a row with fold 2
    missing is not one, so it gets no cluster interval and is not counted."""
    t, v = "squad2", "planted"
    ids = ids_of(t, 6)
    jobs = [fx_job(t, v, "BASE")] + [ho_job(t, f, v, "CR", tier=1 if f != "3" else 2) for f in ("1", "2", "3")]
    scores = {fx(t, v, "BASE"): {i: 0.0 for i in ids}}
    for f in ("1", "2", "3"):
        scores[ho(t, f, v, "CR")] = {i: 1.0 for i in ids}
    for bad in (False, True):
        ctx = make_ctx(jobs, bad={ho(t, "2", v, "CR"): ("failed", "timeout")} if bad else None)
        vals = mf.Values()
        out, _ = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
        p = row_of(out, t, v, "pooled", "CR", "BASE")
        if bad:
            assert p["cluster_lo"] is None and p["cluster_claim_changed"] is None
            assert vals.raw["R_CLUSTER_CLAIMS_CHANGED"] is None
            assert vals.raw["R_F3_SAME_SIGN_N"] is None
        else:
            assert p["cluster_lo"] == approx(1.0) and p["cluster_claim_changed"] is False
            assert vals.raw["R_CLUSTER_CLAIMS_CHANGED"] == 0
            assert (vals.raw["R_F3_SAME_SIGN_K"], vals.raw["R_F3_SAME_SIGN_N"]) == (1, 1)


# --------------------------------------------------------------------------- spec 14.A, part A
# strict reading, rounds, worklist, protected outputs, REFLECT budget

def _jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _sdec(rule, version, item, field, old, new, strict_kept, by, rnd=1, kept=True):
    return {**_dec(rule, item, field, old, new, kept=kept), "staged_version": version, "round": rnd,
            "strict_kept": strict_kept, "strict_decided_by": by, "decided_by": "kept" if kept else "net"}


def _loop_run(rid, items, decisions, versions, work):
    rd = Path(config.RUNS_DIR) / rid
    rd.mkdir(parents=True)
    counts = {}
    for w in work:
        counts[w["kind"]] = counts.get(w["kind"], 0) + 1
    (rd / "manifest.json").write_text(json.dumps({"task": "stub", "items": items, "models": {"task": "m"},
                                                  "worklist": counts}))
    _jsonl(rd / "decisions_round1.jsonl", [d for d in decisions if d["round"] == 1])
    _jsonl(rd / "decisions_round2.jsonl", [d for d in decisions if d["round"] == 2])
    (rd / "history.json").write_text(json.dumps({"versions": versions, "rules": {}}))
    _jsonl(rd / "worklist.jsonl", work)


@pytest.fixture
def strict_ctx(stub_task):
    a, b, c = (night.dev_run_id("squad2", f, v, "CR") for f, v in (("fold1", "natural"), ("fold2", "planted"),
                                                                    ("fold3", "natural")))
    _loop_run(a, ["s01", "s02", "s03"],
              [_sdec("r1", "v1", "s01", "price", "24", "2", False, "breaks"),                 # lost
               _sdec("r1", "v1", "s02", "status", "in stock", "sold out", False, "breaks"),   # won
               _sdec("r2", "v2", "s03", "price", "1", "9", True, "kept", rnd=2),              # won, strict keeps it
               _sdec("r3", "v9", "s03", "price", "1", "2", False, "net", kept=False)],        # refused: no correction
              [{"id": "v0", "round": 0}, {"id": "v1", "rule_id": "r1", "field": "price", "round": 1},
               {"id": "v2", "rule_id": "r2", "field": "price", "round": 2}],
              [{"kind": "below_min_support"}, {"kind": "below_min_support"}, {"kind": "refused"},
               {"kind": "withheld"}])
    _loop_run(b, ["s04"], [_sdec("r1", "v1", "s04", "price", "12", "120", False, "disc_test")],     # won
              [{"id": "v0", "round": 0}, {"id": "v1", "rule_id": "r1", "field": "price", "round": 1}],
              [{"kind": "needs_emptying"}] * 3)
    _loop_run(c, ["s05"], [_sdec("r1", "v1", "s05", "price", "35", "3", False, "breaks")],          # tier 2: out
              [{"id": "v0", "round": 0}, {"id": "v1", "rule_id": "r1", "field": "price", "round": 1}],
              [{"kind": "unchecked"}] * 5)
    jobs = [dev_job("squad2", "1", "natural", "CR"), dev_job("squad2", "2", "planted", "CR"),
            dev_job("squad2", "3", "natural", "CR", tier=2)]
    ctx = make_ctx(jobs)
    ctx.conds = {}
    ctx._tasks["squad2"] = stub_task
    for j in jobs:
        ctx._dev_gold[j.id] = dict(STUB_GOLD)
    return ctx


def test_strict_reading_rounds_and_worklist_over_main_tier_cr_runs(strict_ctx, tmp_path):
    vals = mf.Values()
    corr, runs = mf.compute_runs(strict_ctx, FakeHeldout(strict_ctx, {}), vals, tmp_path / "no_log.jsonl")
    raw = vals.raw
    # kept: run a v1 (strict refuses, breaks), run a v2 (strict keeps), run b v1 (strict refuses, disc_test)
    assert (raw["R_STRICT_KEPT_N"], raw["R_STRICT_REFUSE_K"]) == (3, 2)
    # dev accounting per rule: a r1 won s02, lost s01; b r1 won s04 (a r2 is kept by the strict reading)
    assert (raw["R_STRICT_REFUSED_WON"], raw["R_STRICT_REFUSED_LOST"]) == (2, 1)
    s = corr["summary"]["strict"]
    assert (s["k"], s["n"], s["won"], s["lost"]) == (2, 3, 2, 1)
    assert (s["lo"], s["hi"]) == tuple(approx(x) for x in stats.wilson(2, 3))
    assert s["by_check"] == {"breaks": 1, "disc_test": 1}
    assert (raw["R_KEPT_ROUND1_N"], raw["R_KEPT_ROUND2_N"], raw["R_KEPT_ROUND3_N"]) == (2, 1, 0)
    assert corr["summary"]["kept_by_round"] == {"1": 2, "2": 1, "3": 0}
    rows = {(r["run"], r["version"]): r for r in corr["rows"]}
    a = night.dev_run_id("squad2", "fold1", "natural", "CR")
    v1 = rows[(a, "v1")]
    assert (v1["round"], v1["strict_kept"], v1["strict_records"]) == (1, False, 2)
    assert rows[(a, "v2")]["strict_decided_by"] == "kept"
    want = {"BELOW_MIN_SUPPORT": 2, "REFUSED": 1, "WITHHELD": 1, "NEEDS_EMPTYING": 3, "UNCHECKED": 0,
            "PERSISTS_UNDER_RULE": 0}
    assert {k: raw[f"R_WORKLIST_{k}_N"] for k in want} == want              # the tier-2 run's 5 unchecked: out
    assert all(r["worklist_agrees"] for r in runs["rows"])


def test_strict_reading_without_gold_counts_but_names_won_and_lost(strict_ctx, tmp_path):
    strict_ctx.gold = False
    vals = mf.Values()
    mf.compute_runs(strict_ctx, FakeHeldout(strict_ctx, {}), vals, tmp_path / "no_log.jsonl")
    assert (vals.raw["R_STRICT_KEPT_N"], vals.raw["R_STRICT_REFUSE_K"]) == (3, 2)
    assert vals.raw["R_STRICT_REFUSED_WON"] is None and vals.why["R_STRICT_REFUSED_WON"] == mf.NO_GOLD_MODE


def test_a_kept_correction_without_a_strict_record_and_a_missing_worklist_are_named(strict_ctx, tmp_path):
    b = night.dev_run_id("squad2", "fold2", "planted", "CR")
    rd = Path(config.RUNS_DIR) / b
    (rd / "decisions_round1.jsonl").write_text("")
    (rd / "worklist.jsonl").unlink()
    vals = mf.Values()
    corr, runs = mf.compute_runs(strict_ctx, FakeHeldout(strict_ctx, {}), vals, tmp_path / "no_log.jsonl")
    assert vals.raw["R_STRICT_KEPT_N"] == 3
    for k in ("R_STRICT_REFUSE_K", "R_STRICT_REFUSED_WON", "R_WORKLIST_REFUSED_N"):
        assert vals.raw[k] is None and b in vals.why[k], k
    assert "no kept decision record" in vals.why["R_STRICT_REFUSE_K"]
    assert any(x["job"] == b and "worklist" in x["what"] for x in runs["left_out"])
    assert vals.raw["R_KEPT_ROUND1_N"] == 2                                  # the round is in history.json


# protected outputs: round-1 outputs, critiques, second read (gold: STUB_GOLD)
_P_OUT = {("s01", "product"): "Blue Kettle", ("s01", "status"): "in stock", ("s01", "price"): "2",
          ("s02", "product"): "Harbor Lamp", ("s02", "status"): "in stock", ("s02", "price"): "58",
          ("s03", "product"): "Field Notebook", ("s03", "status"): "preorder", ("s03", "price"): "1"}
_P_OK = {("s01", "product"), ("s01", "status"), ("s01", "price"), ("s02", "product"), ("s02", "status"),
         ("s03", "status")}                                                  # 6 ok, 4 right (s01 price, s02 status)
_P_SECOND = {**_P_OUT, ("s01", "price"): "24", ("s03", "status"): "sold out"}  # 7 agree, 5 right


def _protected_run(rid, task, fold, outputs, ok, second, agreement):
    rd = Path(config.RUNS_DIR) / rid
    rd.mkdir(parents=True)
    items = sorted({i for i, _ in outputs})
    (rd / "manifest.json").write_text(json.dumps({
        "task": "stub", "items": items, "second_read": {"on": True, "given": False, "values": len(second)},
        "rounds": [{"round": 1, "head": "v0", "agreement": agreement}]}))
    _jsonl(rd / "outputs_v0.jsonl", [{"key": f"{i}::{f}", "value": v} for (i, f), v in outputs.items()])
    _jsonl(rd / "critiques_round1.jsonl", [{"key": f"{i}::{f}", "item_id": i, "field": f, "value": v,
                                            "status": "ok" if (i, f) in ok else "fault", "verdict": ""}
                                           for (i, f), v in outputs.items()])
    _jsonl(Path(config.RUNS_DIR) / "A1" / "second" / f"{task}.{fold}.jsonl",
           [{"key": f"{i}::{f}", "value": v} for (i, f), v in second.items()])


def test_protected_outputs_right_by_dev_gold_per_task_and_pooled(monkeypatch, stub_task):
    monkeypatch.setattr(mf.audit, "funnel", lambda rd, gold, *, task=None, round=1: {
        "run": Path(rd).name, "buckets": {}, "flags": 0, "left_out_no_gold": 0, "left_out_errors": 0})
    monkeypatch.setattr(mf.audit, "flag_precision", lambda rd, gold, *, task=None, round=1, resamples=None,
                        seed=None: {"verdicts": {}, "kinds": {}, "items": []})
    p, q = night.dev_run_id("squad2", "fold1", "natural", "CR"), night.dev_run_id("banking77", "fold2", "planted", "CR")
    agree = {"agree": 7, "contested": 2, "only_output": 0, "only_second": 0, "both_empty": 0}
    _protected_run(p, "squad2", "fold1", _P_OUT, _P_OK, _P_SECOND, agree)
    q_out = {(i, f): STUB_GOLD[i][f] for i in ("s04", "s05") for f in ("product", "status", "price")}
    wrong = {"agree": 5, "contested": 1, "only_output": 0, "only_second": 0, "both_empty": 0}   # not what it gives
    _protected_run(q, "banking77", "fold2", q_out, set(q_out), q_out, wrong)
    jobs = [Job("A1", "A1", "judges", 0), dev_job("squad2", "1", "natural", "CR"),
            dev_job("banking77", "2", "planted", "CR")]
    ctx = make_ctx(jobs)
    for t in ("squad2", "banking77"):
        ctx._tasks[t] = stub_task
    for j in jobs[1:]:
        ctx._dev_gold[j.id] = dict(STUB_GOLD)
    vals = mf.Values()
    fdoc, _ = mf.compute_flags(ctx, vals)
    raw = vals.raw
    assert (raw["R_SQUAD2_PROTECTED_RIGHT_K"], raw["R_SQUAD2_PROTECTED_RIGHT_N"]) == (4, 6)
    assert (raw["R_BANKING77_PROTECTED_RIGHT_K"], raw["R_BANKING77_PROTECTED_RIGHT_N"]) == (6, 6)
    assert (raw["R_PROTECTED_RIGHT_K"], raw["R_PROTECTED_RIGHT_N"]) == (10, 12)
    assert (raw["R_PROTECTED_RIGHT_LO"], raw["R_PROTECTED_RIGHT_HI"]) == tuple(approx(x) for x in stats.wilson(10, 12))
    assert (raw["R_SQUAD2_AGREE_RIGHT_K"], raw["R_SQUAD2_AGREE_RIGHT_N"]) == (5, 7)
    assert (raw["R_AGREE_RIGHT_K"], raw["R_AGREE_RIGHT_N"]) == (5, 7)       # q's second read does not fit its run
    assert (raw["R_AGREE_RIGHT_LO"], raw["R_AGREE_RIGHT_HI"]) == tuple(approx(x) for x in stats.wilson(5, 7))
    assert raw["R_BANKING77_AGREE_RIGHT_K"] is None and "manifest records" in vals.why["R_BANKING77_AGREE_RIGHT_K"]
    assert raw["R_E2E_PROTECTED_RIGHT_N"] is None
    assert vals.why["R_E2E_PROTECTED_RIGHT_N"] == "no main-tier CR dev run of e2e was usable"
    rows = {(r["set"], r["task"]): r for r in fdoc["protected"]["rows"]}
    assert len(rows) == 2 * (len(TASKS) + 1)
    assert rows[("agree", "ALL")]["left_out"] and rows[("agree", "ALL")]["runs"] == [p]
    assert fdoc["runs"] == [p, q]                                           # both stay in the flag audit


def _reflect_run(rid, budget, spent, *, floor, excess=None):
    rd = Path(config.RUNS_DIR) / rid
    rd.mkdir(parents=True)
    nj = {"job": {"id": rid}, "budget_from": rid.replace("REFLECT-raw", "CR").replace("REFLECT", "CR")}
    if budget is not None:
        nj["budget"] = {**budget, "total": budget["task_calls"] + budget["critic_calls"], "source": "call_log"}
    (rd / "night.json").write_text(json.dumps(nj))
    rj = {"budget": {**(budget or {}), "total_calls": None}, "spent": {**spent, "total_calls": None},
          "excess": {**(excess or {"task_calls": 0, "critic_calls": 0}), "total_calls": None}, "floor_applied": floor,
          "limit": {**spent, "total_calls": None}}
    (rd / "reflect.json").write_text(json.dumps(rj))


def test_reflect_runs_against_their_matched_cr_budget():
    def rj(t, f, v, c="REFLECT", tier=1):
        return Job(night.dev_run_id(t, f, v, c), "C", "reflect", tier, task=t, fold=f, variant=v, condition=c)

    over, within, failed, raw_, nobudget = (rj("squad2", "fold1", "natural"), rj("squad2", "fold2", "natural"),
                                            rj("squad2", "fold1", "planted"),
                                            rj("squad2", "fold1", "planted", "REFLECT-raw", 2),
                                            rj("cord", "fold1", "natural"))
    _reflect_run(over.id, {"task_calls": 10, "critic_calls": 5}, {"task_calls": 12, "critic_calls": 7}, floor=True,
                 excess={"task_calls": 2, "critic_calls": 2})
    _reflect_run(within.id, {"task_calls": 20, "critic_calls": 10}, {"task_calls": 20, "critic_calls": 9}, floor=False)
    _reflect_run(raw_.id, {"task_calls": 1, "critic_calls": 1}, {"task_calls": 5, "critic_calls": 5}, floor=True)
    _reflect_run(nobudget.id, None, {"task_calls": 1, "critic_calls": 1}, floor=False)
    ctx = make_ctx([over, within, failed, raw_, nobudget], bad={failed.id: ("failed", "synthetic")})
    vals = mf.Values()
    doc = mf.reflect_budget(ctx, vals, [])
    assert (vals.raw["R_REFLECT_BUDGET_RUNS_N"], vals.raw["R_REFLECT_OVER_BUDGET_N"]) == (2, 1)
    assert (vals.raw["R_REFLECT_EXCESS_CALLS"], vals.raw["R_REFLECT_FLOOR_N"]) == (4, 1)
    rows = {r["run"]: r for r in doc["rows"]}
    assert len(rows) == 5
    four = {"task_calls": 2, "critic_calls": 2, "total": 4}
    assert rows[over.id]["excess"] == four == rows[over.id]["excess_recorded"]
    assert rows[over.id]["budget_agrees"] and rows[over.id]["budget_from"] == night.dev_run_id("squad2", "fold1",
                                                                                                "natural", "CR")
    assert rows[raw_.id]["over_budget"] is True                               # written, not in the REFLECT keys
    assert {x["job"] for x in doc["left_out"]} == {failed.id, nobudget.id}
    assert "records no budget" in rows[nobudget.id]["reason"] and rows[failed.id]["reason"].startswith(failed.id)
    assert doc["summary"]["over_budget"]["k"] == 1 and doc["summary"]["over_budget"]["n"] == 2


def test_reflect_budget_keys_are_named_when_no_run_reads():
    j = Job(night.dev_run_id("squad2", "fold1", "natural", "REFLECT"), "C", "reflect", 1, task="squad2",
            fold="fold1", variant="natural", condition="REFLECT")
    ctx = make_ctx([j], bad={j.id: ("stopped", "07:00 reached")})
    vals = mf.Values()
    doc = mf.reflect_budget(ctx, vals, [])
    for k in ("R_REFLECT_BUDGET_RUNS_N", "R_REFLECT_OVER_BUDGET_N", "R_REFLECT_EXCESS_CALLS", "R_REFLECT_FLOOR_N"):
        assert vals.raw[k] is None and vals.why[k], k
    assert doc["summary"] is None and doc["rows"][0]["reason"]


def test_a_one_limit_budget_counts_its_excess_in_the_total():
    """reflect.excess_over gives a one-limit budget its excess in total_calls, which Budget.total does not add."""
    j = Job(night.dev_run_id("e2e", "fold1", "planted", "REFLECT"), "C", "reflect", 1, task="e2e", fold="fold1",
            variant="planted", condition="REFLECT")
    _reflect_run(j.id, {"task_calls": 0, "critic_calls": 0, "total_calls": 10}, {"task_calls": 8, "critic_calls": 5},
                 floor=False)
    vals = mf.Values()
    row = mf.reflect_budget(make_ctx([j]), vals, [])["rows"][0]
    assert row["excess"]["total"] == 3 and row["over_budget"] is True
    assert (vals.raw["R_REFLECT_OVER_BUDGET_N"], vals.raw["R_REFLECT_EXCESS_CALLS"]) == (1, 3)


# --------------------------------------------------------------------------- spec 14.B: additions before the record

def _abl_base_world():
    """e2e planted: BASE on 8 items, CR folds 1 and 2, CR-noreverify and CR-nodisc on a 5-item subsample, their
    dev runs planned but not usable (so the ablation rows are written with a reason); banking77 planted: BASE and
    a CR-nodisc held-out run that failed."""
    t, v = "e2e", "planted"
    ids = ids_of(t, 8)
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR"),
            ho_job(t, "1", v, "CR-noreverify", sub=5), ho_job(t, "1", v, "CR-nodisc", sub=5),
            dev_job(t, "1", v, "CR"), dev_job(t, "1", v, "CR-noreverify"),
            fx_job("banking77", v, "BASE"), ho_job("banking77", "1", v, "CR-nodisc", sub=5)]
    rv = [0.4, 0.4, 0.4, 0.6, 0.5]                                     # minus BASE: 3 hurt, 1 helped, 1 tie
    scores = {fx(t, v, "BASE"): {i: 0.5 for i in ids},
              ho(t, "1", v, "CR"): {i: 0.6 for i in ids}, ho(t, "2", v, "CR"): {i: 0.6 for i in ids},
              ho(t, "1", v, "CR-noreverify"): dict(zip(ids[:5], rv)),
              ho(t, "1", v, "CR-nodisc"): {i: 0.5 for i in ids[:5]},
              fx("banking77", v, "BASE"): {i: 1.0 for i in ids_of("banking77", 4)}}
    bad = {night.dev_run_id(t, "fold1", v, c): ("failed", "synthetic") for c in ("CR", "CR-noreverify")}
    bad[ho("banking77", "1", v, "CR-nodisc")] = ("failed", "synthetic")
    return t, v, ids, jobs, scores, bad


def test_ablation_minus_base_is_paired_on_the_subsample_and_descriptive(fast, item_clusters):
    t, v, ids, jobs, scores, bad = _abl_base_world()
    ctx = make_ctx(jobs, bad=bad)
    vals = mf.Values()
    out, data = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    assert not [r for r in out["rows"] if r["b"] == "BASE" and r["a"] in mf.BASE_ABLATIONS]   # not in paired.json
    assert not [e for fam in out["families"].values() for e in fam if e["a"] in mf.BASE_ABLATIONS]
    r = data[("ABL_NOREVERIFY_BASE", t, v)]["rows"]["1"]
    assert (r["a"], r["b"], r["family"], r["p_holm"]) == ("CR-noreverify", "BASE", "descriptive", None)
    assert (r["n"], r["helped"], r["hurt"], r["only_base"], r["subsample"]) == (5, 1, 3, 3, 5)
    diffs = [x - 0.5 for x in (0.4, 0.4, 0.4, 0.6, 0.5)]
    m, lo, hi = stats.bootstrap_mean(diffs)
    assert (r["mean_diff"], r["lo"], r["hi"]) == (approx(m), approx(lo), approx(hi))
    assert r["sign_p"] == approx(stats.sign_test(1, 3))
    abl = mf.compute_ablations(ctx, vals, data)
    raw, why = vals.raw, vals.why
    assert (raw["R_E2E_ABL_NOREVERIFY_BASE_DIFF"], raw["R_E2E_ABL_NOREVERIFY_BASE_LO"],
            raw["R_E2E_ABL_NOREVERIFY_BASE_HI"]) == (approx(m), approx(lo), approx(hi))
    assert (raw["R_E2E_ABL_NOREVERIFY_BASE_N"], raw["R_E2E_ABL_NOREVERIFY_BASE_HELPED"],
            raw["R_E2E_ABL_NOREVERIFY_BASE_HURT"]) == (5, 1, 3)
    assert (raw["R_E2E_ABL_NODISC_BASE_N"], raw["R_E2E_ABL_NODISC_BASE_DIFF"]) == (5, approx(0.0))
    b = ho("banking77", "1", v, "CR-nodisc")
    for suf in ("DIFF", "LO", "HI", "N", "HELPED", "HURT"):
        assert raw[f"R_BANKING77_ABL_NODISC_BASE_{suf}"] is None and b in why[f"R_BANKING77_ABL_NODISC_BASE_{suf}"]
    assert "R_BANKING77_ABL_NOREVERIFY_BASE_N" not in raw                  # not planned: no key
    assert not [k for k in raw if "ABL_NOREVERIFY_BASE_P" in k or "ABL_NODISC_BASE_P" in k]   # no test, no claim
    row = next(x for x in abl["rows"] if not x["figure"] and (x["task"], x["condition"]) == (t, "CR-noreverify"))
    assert row["reason"] and row["heldout_base"]["n"] == 5 and row["heldout_base"]["family"] == "descriptive"
    assert row["heldout_base"]["mean_diff"] == approx(m) and row["heldout"]["n"] == 5     # CR - CR-x beside it
    assert all(x["heldout_base"] is None for x in abl["rows"] if x["figure"])


def test_ablation_minus_base_keys_are_declared_for_planned_tasks_only():
    t, v, ids, jobs, scores, bad = _abl_base_world()
    ctx = make_ctx(jobs, bad=bad)
    ctx.conds = {}                                     # the tier-2 keys read conditions.json; not needed here
    vals = mf.Values()
    mf.declare_skeleton(ctx, vals, "skeleton")
    assert {k for k in vals.raw if "_ABL_" in k and k.endswith("_BASE_N") and "_ABL_CR_" not in k} == {
        "R_E2E_ABL_NOREVERIFY_BASE_N", "R_E2E_ABL_NODISC_BASE_N", "R_BANKING77_ABL_NODISC_BASE_N"}
    # 14c.3: CR minus BASE on the subsample where CR fold 1, BASE and an ablation are planned (not banking77)
    assert {k for k in vals.raw if "_ABL_CR_BASE_" in k} == {f"R_E2E_ABL_CR_BASE_{s}" for s in (
        "DIFF", "LO", "HI", "N", "HELPED", "HURT")}
    assert all(f"R_MINSIG_{mf.task_tok(x)}_D10" in vals.raw and f"R_MINSIG_ABL_{mf.task_tok(x)}_D20" in vals.raw
               for x in TASKS)


class FieldScores(FakeHeldout):
    """Field scores given per (run, field) by the test."""

    def __init__(self, ctx, fields):
        super().__init__(ctx, {})
        self.fields = fields

    def field(self, rid, name):
        return dict(self.fields[(rid, name)]) if self.ctx.usable(rid) and (rid, name) in self.fields else None


def _norecur_world():
    t, v, x = "e2e", "planted", "CR-norecur"
    rid = night.dev_run_id(t, "fold1", v, x)
    _loop_run(rid, ["s01"], [],
              [{"id": "v0", "round": 0}, {"id": "v1", "rule_id": "r1", "field": "price", "round": 1},
               {"id": "v2", "rule_id": "r2", "field": "price", "round": 1},
               {"id": "v3", "rule_id": "r3", "field": "status", "round": 2}], [])
    jobs = [dev_job(t, "1", v, x), ho_job(t, "1", v, x, sub=3), fx_job(t, v, "BASE")]
    ctx = make_ctx(jobs)
    ctx.conds = {}
    ctx._tasks[t] = type("FieldTask", (), {"name": t, "field_names": ("product", "status", "price")})()
    base, ho_id = fx(t, v, "BASE"), ho(t, "1", v, x)
    four = ("a", "b", "c", "d")
    fields = {(base, f): {i: 0.5 for i in four} for f in ("product", "status", "price")}
    fields[(ho_id, "price")] = {i: 0.6 for i in four[:3]}                       # helped on all 3: carries over
    fields[(ho_id, "status")] = {"a": 0.4, "b": 0.5, "c": 0.5}                  # hurt on 1
    fields[(ho_id, "product")] = {i: 0.5 for i in four[:3]}                     # unchanged, no kept rule
    return ctx, fields, rid, ho_id, base


def test_norecur_held_out_attribution_by_field_is_descriptive(fast, tmp_path):
    ctx, fields, rid, ho_id, base = _norecur_world()
    vals = mf.Values()
    corr, _ = mf.compute_runs(ctx, FieldScores(ctx, fields), vals, tmp_path / "no_log.jsonl")
    assert corr["rows"] == [] and corr["fields"] == []                         # CR's own rows stay CR's
    assert vals.raw["R_ATTR_FIELD_ROWS"] is None
    nr = corr["norecur"]
    assert nr["role"] == "descriptive"
    fr = {f["field"]: f for f in nr["fields"]}
    assert set(fr) == {"product", "status", "price"} and {f["condition"] for f in fr.values()} == {"CR-norecur"}
    assert all(f["run"] == ho_id and f["n"] == 3 for f in fr.values())
    s = stats.paired_summary(fields[(base, "price")], fields[(ho_id, "price")])
    assert (fr["price"]["mean_diff"], fr["price"]["lo"], fr["price"]["hi"]) == (
        approx(s["mean_diff"]), approx(s["low"]), approx(s["high"]))
    assert (fr["status"]["helped"], fr["status"]["hurt"]) == (0, 1)
    assert (fr["price"]["has_kept_rule"], fr["status"]["has_kept_rule"], fr["product"]["has_kept_rule"]) == (
        True, True, False)
    rows = {r["version"]: r for r in nr["rows"]}
    assert set(rows) == {"v1", "v2", "v3"} and rows["v3"]["round"] == 2
    assert rows["v1"]["attribution"]["shared_with"] == ["v2"] and rows["v1"]["attribution"]["n"] == 3
    assert rows["v3"]["attribution"]["hurt"] == 1
    sm = nr["summary"]
    assert (sm["runs"], sm["kept"], sm["field_rows"], sm["other_rows"]) == (1, 3, 2, 1)
    assert sm["field_above0"] == (s["low"] > 0) and sm["reason"] is None


def test_norecur_summary_names_what_it_lacks(tmp_path):
    ctx, fields, rid, ho_id, base = _norecur_world()
    ctx.gold = False
    corr, _ = mf.compute_runs(ctx, FieldScores(ctx, fields), mf.Values(), tmp_path / "no_log.jsonl")
    sm = corr["norecur"]["summary"]
    assert (sm["runs"], sm["kept"]) == (1, 3) and sm["field_rows"] is None and sm["reason"] == mf.NO_GOLD_MODE
    assert corr["norecur"]["fields"] == [] and all(r["attribution"] is None for r in corr["norecur"]["rows"])
    ctx.gold = True
    ctx.status[rid] = {"status": "stopped", "reason": "07:00 reached", "usable": False}
    corr, _ = mf.compute_runs(ctx, FieldScores(ctx, fields), mf.Values(), tmp_path / "no_log.jsonl")
    sm = corr["norecur"]["summary"]
    assert sm["kept"] is None and sm["field_above0"] is None and "no usable CR-norecur" in sm["reason"]


@pytest.mark.parametrize("n, pct, d, k", [(150, 5, 8, 8), (250, 5, 13, 11), (150, 10, 15, 12), (40, 10, 4, None)])
def test_smallest_significant_split_by_hand(n, pct, d, k):
    """Exact binomial tails by hand: d = 8, all 8 helped, p = 2/256; d = 13, 11 of 13, p = 2 * 92/8192 (10 of 13
    gives 2 * 378/8192, above 0.05); d = 15, 12 of 15, p = 2 * 576/32768 (11 gives 2 * 1941/32768); d = 4: even
    4 of 4 gives p = 1/8. d rounds half up: 5% of 250 is 12.5, so 13."""
    sp = mf.minsig_split(n, pct)
    assert (sp["d"], sp["k"]) == (d, k)
    if k is None:
        assert sp["diff"] is None and sp["p"] is None and "no split of 4" in sp["reason"]
    else:
        assert sp["diff"] == approx((2 * k - d) / n) and sp["hurt"] == d - k and sp["p"] < 0.05
        assert sp["p"] == approx(stats.sign_test(k, d - k)) and stats.sign_test(k - 1, d - k + 1) >= 0.05


def _outputs(rid, ids):
    rd = Path(config.RUNS_DIR) / rid
    rd.mkdir(parents=True, exist_ok=True)
    (rd / "outputs_heldout.jsonl").write_text("".join(json.dumps({"id": i, "values": {}}) + "\n" for i in ids))


def test_smallest_significant_difference_reads_held_out_ids_without_gold(monkeypatch):
    """n is the number of items the two runs' outputs share: main CR - BASE pools folds 1 and 2, an ablation's key
    takes the smallest n over the planted ablations of its task; natural rows are written, not keyed."""
    calls = []
    monkeypatch.setattr(stats, "sign_test", lambda h, k: calls.append((h, k)) or (0.01 if h >= 2 * k + 1 else 0.5))
    t, v = "e2e", "planted"
    ids = ids_of(t, 200)
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR"),
            ho_job(t, "1", v, "CR-noreverify", sub=120), ho_job(t, "1", v, "CR-nodisc", sub=120),
            ho_job(t, "1", v, "CR-noquote", sub=120), fx_job(t, "natural", "BASE"), ho_job(t, "1", "natural", "CR")]
    _outputs(fx(t, v, "BASE"), ids)
    _outputs(ho(t, "1", v, "CR"), ids[:150])
    _outputs(ho(t, "2", v, "CR"), ids[100:])                                # union of the shares: 200
    _outputs(ho(t, "1", v, "CR-noreverify"), ids[:120])
    _outputs(ho(t, "1", v, "CR-nodisc"), ids[:100])                         # 100 shared with CR fold 1
    ctx = make_ctx(jobs, bad={ho(t, "1", v, "CR-noquote"): ("failed", "synthetic")}, gold=False)
    vals = mf.Values()
    doc = mf.compute_minsig(ctx, vals, {})
    rows = {(r["scope"], r["task"], r["variant"], r["condition"]): r for r in doc["rows"]}
    main = rows[("main", t, v, "CR")]
    assert main["n"] == 200 and main["paired_n"] is None and main["n_agrees"] is None
    assert [sp["d"] for sp in main["splits"]] == [10, 20, 40]
    assert rows[("ablation", t, v, "CR-noreverify")]["n"] == 120 and rows[("ablation", t, v, "CR-nodisc")]["n"] == 100
    assert rows[("ablation", t, v, "CR-noquote")]["n"] is None
    assert ho(t, "1", v, "CR-noquote") in rows[("ablation", t, v, "CR-noquote")]["reason"]
    assert rows[("main", t, "natural", "CR")]["n"] is None                  # fold 2 natural is not planned
    raw = vals.raw
    # stub test: p 0.01 once helped is at least 2 * hurt + 1; d = 10 gives k = 7, (14 - 10) / 200
    assert raw["R_MINSIG_E2E_D05"] == approx((2 * 7 - 10) / 200)
    k = next(k for k in range(3, 6) if k >= 2 * (5 - k) + 1)               # d = 5 on n = 100
    assert raw["R_MINSIG_ABL_E2E_D05"] == approx((2 * k - 5) / 100)
    assert calls and vals.kind["R_MINSIG_E2E_D05"] == "points"
    for x in TASKS:
        if x != t:
            for suf in ("D05", "D10", "D20"):
                for pre in ("R_MINSIG", "R_MINSIG_ABL"):
                    key = f"{pre}_{mf.task_tok(x)}_{suf}"
                    assert raw[key] is None and vals.why[key] != mf.NO_GOLD_MODE, key
    assert {x["what"] for x in doc["left_out"]} >= {f"smallest significant difference, ablation CR-noquote on {t} {v}"}


def test_smallest_significant_difference_sets_the_paired_n_beside_its_own(monkeypatch):
    t, v = "banking77", "planted"
    ids = ids_of(t, 20)
    jobs = [fx_job(t, v, "BASE"), ho_job(t, "1", v, "CR"), ho_job(t, "2", v, "CR")]
    for rid in (fx(t, v, "BASE"), ho(t, "1", v, "CR"), ho(t, "2", v, "CR")):
        _outputs(rid, ids)
    ctx = make_ctx(jobs)
    pooled = {"n": 19, "complete": True, "sign_p": 0.5}
    doc = mf.compute_minsig(ctx, mf.Values(), {("CR_BASE", t, v): {"rows": {"pooled": pooled}}})
    r = next(r for r in doc["rows"] if (r["scope"], r["task"], r["variant"]) == ("main", t, v))
    assert (r["n"], r["paired_n"], r["n_agrees"]) == (20, 19, False)


def test_planted_mcnemar_is_descriptive_with_no_claim_key(monkeypatch):
    src = SCRIPT.read_text(encoding="utf-8")
    assert "favors CR" in mf.MCNEMAR_NOTE and "descriptive" in mf.MCNEMAR_NOTE
    vals = mf.Values()
    ctx = make_ctx([])
    mf.declare_skeleton(ctx, vals, "skeleton")
    mc = [k for k in vals.raw if "MCNEMAR" in k]
    assert sorted(mc) == sorted(f"R_PLANTED_{n}_{s}" for n in ("MCNEMAR", "MCNEMAR_SCOPED") for s in ("B", "C", "P"))
    assert all(vals.kind[k] != "claim" for k in mc)
    assert '"mcnemar_role": "descriptive"' in src and "PHOLM" not in "".join(mc)


# --------------------------------------------------------------------------- spec 14c: last additions before the record

def test_reflect_budget_keys_have_a_main_tier_scope_and_wilson_intervals():
    """14c.1 and 14c.2: the all-runs keys count every REFLECT run (fold 3 of tier 2 too); the _MAIN keys count tier
    1, folds 1 and 2, the runs the confirmatory CR - REFLECT rows read. Both over-budget shares carry a Wilson
    interval. Without a main-tier run the _MAIN keys read "not run" with their reason."""
    def rj(f, tier=1, t="e2e"):
        return Job(night.dev_run_id(t, f, "natural", "REFLECT"), "C", "reflect", tier, task=t, fold=f,
                   variant="natural", condition="REFLECT")

    over1, within, over3 = rj("fold1"), rj("fold2"), rj("fold3", 2)
    _reflect_run(over1.id, {"task_calls": 10, "critic_calls": 5}, {"task_calls": 12, "critic_calls": 5}, floor=True)
    _reflect_run(within.id, {"task_calls": 10, "critic_calls": 5}, {"task_calls": 9, "critic_calls": 5}, floor=False)
    _reflect_run(over3.id, {"task_calls": 1, "critic_calls": 1}, {"task_calls": 4, "critic_calls": 3}, floor=True)
    vals = mf.Values()
    doc = mf.reflect_budget(make_ctx([over1, within, over3]), vals, [])
    raw = vals.raw
    assert (raw["R_REFLECT_BUDGET_RUNS_N"], raw["R_REFLECT_OVER_BUDGET_N"], raw["R_REFLECT_EXCESS_CALLS"],
            raw["R_REFLECT_FLOOR_N"]) == (3, 2, 2 + 5, 2)
    assert (raw["R_REFLECT_MAIN_BUDGET_RUNS_N"], raw["R_REFLECT_MAIN_OVER_BUDGET_N"],
            raw["R_REFLECT_MAIN_EXCESS_CALLS"], raw["R_REFLECT_MAIN_FLOOR_N"]) == (2, 1, 2, 1)
    assert (raw["R_REFLECT_OVER_BUDGET_LO"], raw["R_REFLECT_OVER_BUDGET_HI"]) == tuple(
        approx(x) for x in stats.wilson(2, 3))
    assert (raw["R_REFLECT_MAIN_OVER_BUDGET_LO"], raw["R_REFLECT_MAIN_OVER_BUDGET_HI"]) == tuple(
        approx(x) for x in stats.wilson(1, 2))
    assert vals.kind["R_REFLECT_MAIN_OVER_BUDGET_LO"] == "pct" == vals.kind["R_REFLECT_OVER_BUDGET_HI"]
    main = doc["summary"]["main"]
    assert (main["runs"], main["over_budget"]["k"], main["over_budget"]["n"], main["excess_calls"]) == (1 + 1, 1, 2, 2)
    only3 = rj("fold3", 2, "cord")
    _reflect_run(only3.id, {"task_calls": 3, "critic_calls": 1}, {"task_calls": 3, "critic_calls": 1}, floor=False)
    vals = mf.Values()
    doc = mf.reflect_budget(make_ctx([only3]), vals, [])
    assert vals.raw["R_REFLECT_BUDGET_RUNS_N"] == 1 and doc["summary"]["main"] is None
    for k in ("R_REFLECT_MAIN_BUDGET_RUNS_N", "R_REFLECT_MAIN_OVER_BUDGET_N", "R_REFLECT_MAIN_OVER_BUDGET_LO",
              "R_REFLECT_MAIN_OVER_BUDGET_HI", "R_REFLECT_MAIN_EXCESS_CALLS", "R_REFLECT_MAIN_FLOOR_N"):
        assert vals.raw[k] is None and "main-tier" in vals.why[k], k


def test_planted_found_proposed_and_kept_rates_carry_wilson_intervals(monkeypatch):
    """14c.2: k of n over the judged CR trials of folds 1 and 2, with stats.wilson; no trial judged is named."""
    reg = {"by_cause": {"E2E-D1": {"cause": "E2E-D1", "task": "e2e", "field": "name", "kinds": ["type"],
                                   "cr_may_act": True}}}
    jobs = [dev_job("e2e", f, "planted", c) for f in ("1", "2") for c in ("CR", "REFLECT")]
    none = {"named": False, "named_scoped": False, "found": False, "proposed": False, "kept": False}
    table = {"e2e.fold1.planted.CR": {"named": True, "found": True, "proposed": True, "kept": True},
             "e2e.fold2.planted.CR": {**none, "found": True, "stopped_by": "veto"}}
    monkeypatch.setattr(mf.planted, "judge_run", lambda run_dir, cause, **_k: dict(table.get(Path(run_dir).name,
                                                                                              none)))
    vals = mf.Values()
    ctx = make_ctx(jobs, registry=reg)
    mf.compute_planted(ctx, FakeHeldout(ctx, {}), vals)
    for stage, k in (("FOUND", 2), ("PROPOSED", 1), ("KEPT", 1)):
        base = f"R_PLANTED_CR_{stage}"
        assert (vals.raw[base + "_K"], vals.raw[base + "_N"]) == (k, 2), stage
        assert (vals.raw[base + "_LO"], vals.raw[base + "_HI"]) == tuple(approx(x) for x in stats.wilson(k, 2))
        assert vals.kind[base + "_LO"] == "pct"
    bad = {j.id: ("failed", "synthetic") for j in jobs if j.condition == "CR"}
    ctx = make_ctx(jobs, registry=reg, bad=bad)
    vals = mf.Values()
    mf.compute_planted(ctx, FakeHeldout(ctx, {}), vals)
    assert vals.raw["R_PLANTED_CR_FOUND_LO"] is None and vals.why["R_PLANTED_CR_FOUND_LO"] == "no trial judged"


def test_strict_refusals_carry_a_wilson_interval(strict_ctx, tmp_path):
    """14c.2: k = R_STRICT_REFUSE_K of n = R_STRICT_KEPT_N; a kept correction without a strict decision leaves the
    interval "not run", naming the run."""
    vals = mf.Values()
    mf.compute_runs(strict_ctx, FakeHeldout(strict_ctx, {}), vals, tmp_path / "no_log.jsonl")
    assert (vals.raw["R_STRICT_REFUSE_LO"], vals.raw["R_STRICT_REFUSE_HI"]) == tuple(
        approx(x) for x in stats.wilson(2, 3))
    assert vals.kind["R_STRICT_REFUSE_HI"] == "pct"
    b = night.dev_run_id("squad2", "fold2", "planted", "CR")
    (Path(config.RUNS_DIR) / b / "decisions_round1.jsonl").write_text("")
    vals = mf.Values()
    mf.compute_runs(strict_ctx, FakeHeldout(strict_ctx, {}), vals, tmp_path / "no_log.jsonl")
    for k in ("R_STRICT_REFUSE_LO", "R_STRICT_REFUSE_HI"):
        assert vals.raw[k] is None and b in vals.why[k], k


def test_cr_minus_base_is_read_on_the_ablation_subsample_items(fast, item_clusters):
    """14c.3: the CR fold-1 run the ablations are compared with, minus BASE, on the items the ablation runs scored
    (5 of BASE's 8), so CR-x minus BASE and CR minus BASE share their items. Descriptive, not in paired.json,
    keyed where it is planned (not banking77, whose CR fold-1 run is not planned)."""
    t, v, ids, jobs, scores, bad = _abl_base_world()
    ctx = make_ctx(jobs, bad=bad)
    vals = mf.Values()
    out, data = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), vals)
    r = data[(mf.ABL_CR_BASE, t, v)]["rows"]["1"]
    assert (r["a"], r["b"], r["family"], r["p_holm"], r["subsample"]) == ("CR", "BASE", "descriptive", None, 5)
    assert (r["n"], r["helped"], r["hurt"], r["unchanged"], r["reason"]) == (5, 5, 0, 0, None)
    m, lo, hi = stats.bootstrap_mean([0.6 - 0.5] * 5)
    assert (r["mean_diff"], r["lo"], r["hi"]) == (approx(m), approx(lo), approx(hi))
    assert sorted(r["items_from"]) == sorted(ho(t, "1", v, x) for x in ("CR-noreverify", "CR-nodisc"))
    assert not [x for x in out["rows"] if (x["a"], x["b"], x["n"]) == ("CR", "BASE", 5)]
    assert (mf.ABL_CR_BASE, "banking77", v) not in data
    abl = mf.compute_ablations(ctx, vals, data)
    raw = vals.raw
    assert (raw["R_E2E_ABL_CR_BASE_N"], raw["R_E2E_ABL_CR_BASE_HELPED"], raw["R_E2E_ABL_CR_BASE_HURT"]) == (5, 5, 0)
    assert (raw["R_E2E_ABL_CR_BASE_DIFF"], raw["R_E2E_ABL_CR_BASE_LO"]) == (approx(m), approx(lo))
    assert "R_BANKING77_ABL_CR_BASE_N" not in raw and not [k for k in raw if "ABL_CR_BASE_P" in k]
    rows = [x for x in abl["rows"] if not x["figure"] and x["task"] == t]
    assert rows and all(x["heldout_cr_base"]["n"] == 5 == x["heldout_base"]["n"] for x in rows)
    assert all(x["heldout_cr_base"] is None for x in abl["rows"] if x["figure"])
    # one ablation run left out: the other's items still define the row, and the run is named
    nodisc = ho(t, "1", v, "CR-nodisc")
    ctx = make_ctx(jobs, bad={**bad, nodisc: ("failed", "synthetic")})
    _, data = mf.compute_pairs(ctx, FakeHeldout(ctx, scores), mf.Values())
    r = data[(mf.ABL_CR_BASE, t, v)]["rows"]["1"]
    assert r["n"] == 5 and r["items_from"] == [ho(t, "1", v, "CR-noreverify")]
    assert len(r["items_left_out"]) == 1 and nodisc in r["items_left_out"][0]
    # ablation runs that scored different items: no numbers, named, and no key
    ctx = make_ctx(jobs, bad=bad)
    odd = {**scores, nodisc: {i: 0.5 for i in ids[:4]}}
    vals = mf.Values()
    _, data = mf.compute_pairs(ctx, FakeHeldout(ctx, odd), vals)
    r = data[(mf.ABL_CR_BASE, t, v)]["rows"]["1"]
    assert r["n"] == 0 and r["mean_diff"] is None and "did not score one item set" in r["reason"]
    mf.compute_ablations(ctx, vals, data)
    assert vals.raw["R_E2E_ABL_CR_BASE_N"] is None and "did not score one item set" in vals.why["R_E2E_ABL_CR_BASE_N"]


def _shared_world(monkeypatch, tmp_path, *, extra=()):
    """e2e CR dev runs of folds 1 and 2 (10 calls each: 6 task, 4 critic), A0 and A1 usable, and a slim call log
    of the shared first pass: 3 calls both methods read (A0 BASE, A1 BASE-natural), and 7 only CR reads. Of
    those, A0 PLACEBO p-nat and p-pla and A1 PLACEBO-planted k-pla are in the row files; p-old is in none (an
    earlier prompt); two second reads carry e2e's second-read prompt version, one carries another."""
    t = "e2e"
    jobs = [dev_job(t, f, v, "CR") for f in ("1", "2") for v in VARIANTS]
    jobs += [Job("A0", "A0", "passes", 1), Job("A1", "A1", "judges", 1)]
    ctx = make_ctx(jobs)
    real = night.run_calls
    monkeypatch.setattr(night, "run_calls", lambda rid, **k: {"total": 10, "task_calls": 6, "critic_calls": 4}
                        if rid.endswith(".CR") else real(rid, **k))
    runs = Path(config.RUNS_DIR)
    for f in ("fold1", "fold2"):
        for v in VARIANTS:
            p_ids = {("fold1", "natural"): ["p-nat"], ("fold1", "planted"): ["p-pla"]}.get((f, v), [])
            k_ids = ["k-pla"] if (f, v) == ("fold1", "planted") else []
            _jsonl(runs / "A0" / "passes" / f"{t}.{f}.{v}.placebo.jsonl", [{"id": "x", "call_id": c} for c in p_ids])
            _jsonl(runs / "A1" / "critiques" / f"{t}.{f}.{v}.placebo.jsonl",
                   [{"item_id": "x", "call_id": c} for c in k_ids])
    sv = sorted(mf.second_versions(ctx, t))[0]
    tm, cm = config.TASK_MODEL, config.CRITIC_MODEL
    serial = iter(range(10_000))

    def line(exp, model, **kw):
        n = next(serial)
        return {"experiment": exp, "status": 200, "requested": model, "served": model, "prompt_id": "x",
                "finish_reason": "stop", "messages_sha256": f"m{n}", "call_id": f"c{n}", "params": {"max_tokens": 64},
                **kw}

    lines = [line("A0/BASE/fold1", tm), line("A0/BASE/fold1", tm), line("A1/BASE-natural/fold1", cm),
             line("A0/PLACEBO/fold1", tm, call_id="p-nat"), line("A0/PLACEBO/fold1", tm, call_id="p-pla"),
             line("A0/PLACEBO/fold1", tm, call_id="p-old"), line("A1/PLACEBO-planted/fold1", cm, call_id="k-pla"),
             line("A1/SECOND/fold1", cm, prompt_version=sv), line("A1/SECOND/fold1", cm, prompt_version="deadbeef"),
             line("A1/SECOND/fold2", cm, prompt_version=sv)] + [line(e, cm) for e in extra]
    slim = tmp_path / "slim.jsonl"
    slim.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    fold = {"n": 5, "helped": 2, "reason": None}
    data = {("CR_BASE", t, v): {"rows": {"1": dict(fold), "2": dict(fold)}} for v in VARIANTS}
    return ctx, slim, data


def test_the_shared_first_pass_splits_by_stage_and_charges_cr_only_calls_to_cr_runs(monkeypatch, tmp_path):
    """14c.4: R_SHARED_BOTH_CALLS + R_SHARED_CR_ONLY_CALLS = R_SHARED_FIRST_PASS_CALLS. A CR-only call goes to the
    CR runs whose row files record it (a second read to both variants of its task and fold); calls no row file
    records are counted, not charged. CR+CR-only rows: CR's own calls plus those, over CR's helped items."""
    from checked_reasons import llm, second
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    task = ctx.task("e2e")
    assert task.layout != "per_field"
    assert mf.second_versions(ctx, "e2e") == {llm.sha8(second.system_text(task, second.asked_fields(task)))}
    vals = mf.Values()
    out = mf.compute_calls_helped(ctx, vals, slim, data, True)
    raw = vals.raw
    assert (raw["R_SHARED_FIRST_PASS_CALLS"], raw["R_SHARED_BOTH_CALLS"], raw["R_SHARED_CR_ONLY_CALLS"]) == (10, 3, 7)
    split = out["shared_split"]
    assert split["unattributed"] == {"A0/PLACEBO/fold1": 1, "A1/SECOND/fold1": 1}
    assert {p: x["stage"] for p, x in split["by_prefix"].items()} == {
        "A0/BASE/fold1": "both", "A1/BASE-natural/fold1": "both", "A0/PLACEBO/fold1": "cr_only",
        "A1/PLACEBO-planted/fold1": "cr_only", "A1/SECOND/fold1": "cr_only", "A1/SECOND/fold2": "cr_only"}
    per = {(r["task"], r["fold"], r["variant"]): r for r in split["per_run"]}
    assert (per[("e2e", "fold1", "natural")]["task_calls"], per[("e2e", "fold1", "natural")]["critic_calls"]) == (1, 1)
    assert per[("e2e", "fold1", "planted")]["total"] == 3 and per[("e2e", "fold1", "planted")]["second_read_calls"] == 1
    assert per[("e2e", "fold2", "natural")]["total"] == 1 == per[("e2e", "fold2", "planted")]["total"]
    rows = {(r["task"], r["variant"]): r for r in out["rows"] if r["condition"] == mf.CR_ONLY_ROW}
    nat, pla = rows[("e2e", "natural")], rows[("e2e", "planted")]
    assert (nat["calls"], nat["task_calls"], nat["critic_calls"], nat["cronly_calls"]) == (23, 13, 10, 3)
    assert (pla["calls"], pla["cronly_calls"], pla["helped"]) == (24, 4, 4) and pla["reason"] is None
    assert raw["R_E2E_NAT_CR_CRONLY_CALLS_PER_HELPED"] == approx(23 / 4)
    assert raw["R_E2E_PLA_CR_CRONLY_CALLS_PER_HELPED"] == approx(24 / 4)
    assert raw["R_ALL_PLA_CR_CRONLY_CALLS_PER_HELPED"] == approx(24 / 4) and rows[("ALL", "planted")]["calls"] == 24
    assert raw["R_ALL_NAT_CR_CALLS_PER_HELPED"] == approx(20 / 4)               # CR's own row is unchanged


def test_a_shared_stage_the_log_does_not_name_leaves_the_split_not_run(monkeypatch, tmp_path):
    ctx, slim, data = _shared_world(monkeypatch, tmp_path, extra=("A1/OTHER/fold1",))
    vals = mf.Values()
    out = mf.compute_calls_helped(ctx, vals, slim, data, True)
    assert vals.raw["R_SHARED_FIRST_PASS_CALLS"] == 11
    for k in ("R_SHARED_BOTH_CALLS", "R_SHARED_CR_ONLY_CALLS", "R_E2E_NAT_CR_CRONLY_CALLS_PER_HELPED",
              "R_ALL_PLA_CR_CRONLY_CALLS_PER_HELPED"):
        assert vals.raw[k] is None and "names no stage for A1/OTHER/fold1" in vals.why[k], k
    assert all(r["calls"] is None for r in out["rows"] if r["condition"] == mf.CR_ONLY_ROW)
    assert mf.shared_stage("A1/BASE-other/fold1") is None and mf.shared_stage("A0/PLACEBO-natural/fold1") is None


def test_a_second_read_prompt_two_tasks_share_charges_no_second_read(monkeypatch, tmp_path):
    """A second-read prompt version that two tasks share names no one task: nothing is charged and the CR+CR-only
    rows name why, while the stage split, a call-log count, stays."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    sv = sorted(mf.second_versions(ctx, "e2e"))[0]
    monkeypatch.setattr(mf, "second_versions", lambda c, t: {sv} if t in ("e2e", "cord") else {f"v-{t}"})
    vals = mf.Values()
    out = mf.compute_calls_helped(ctx, vals, slim, data, True)
    split = out["shared_split"]
    assert (vals.raw["R_SHARED_BOTH_CALLS"], vals.raw["R_SHARED_CR_ONLY_CALLS"]) == (3, 7)
    assert split["per_run"] == [] and split["attribution_reason"] == (
        f"a second-read prompt version belongs to more than one task: {sv}")
    for k in ("R_E2E_NAT_CR_CRONLY_CALLS_PER_HELPED", "R_ALL_PLA_CR_CRONLY_CALLS_PER_HELPED"):
        assert vals.raw[k] is None and "more than one task" in vals.why[k], k
    assert all(r["calls"] is None for r in out["rows"] if r["condition"] == mf.CR_ONLY_ROW)


def test_without_the_shared_pass_runs_the_cr_only_rows_are_named(monkeypatch, tmp_path):
    """The stage split reads the log only; charging calls to CR runs needs A0's and A1's row files."""
    ctx, slim = _calls_world(monkeypatch, tmp_path, gold=False)
    vals = mf.Values()
    out = mf.compute_calls_helped(ctx, vals, slim, {}, True)
    assert (vals.raw["R_SHARED_BOTH_CALLS"], vals.raw["R_SHARED_CR_ONLY_CALLS"]) == (10, 0)
    crs = [r for r in out["rows"] if r["condition"] == mf.CR_ONLY_ROW]
    assert len(crs) == 2 * (len(TASKS) + 1) and all(r["calls"] is None and "A0: not in the plan" in r["reason"]
                                                     for r in crs)
    assert vals.why["R_ALL_NAT_CR_CRONLY_CALLS_PER_HELPED"].startswith("squad2: A0: not in the plan")


def test_a_main_tier_dev_run_outside_the_dev_seal_is_left_out_of_dev_gold(strict_ctx, tmp_path):
    """14c.6: run a is not listed in the dev seal, so its dev accounting is not read and the keys that need it name
    it; the gold-free strict counts keep it; the tier-2 fold-3 run needs no listing."""
    a = night.dev_run_id("squad2", "fold1", "natural", "CR")
    c = night.dev_run_id("squad2", "fold3", "natural", "CR")
    strict_ctx.dev_seal = dev_seal_of(strict_ctx.jobs, without=(a,))
    assert mf.dev_seal_problem(strict_ctx, a) == f"{a}: not in the dev stage seal"
    assert mf.dev_seal_problem(strict_ctx, c) is None
    vals = mf.Values()
    corr, runs = mf.compute_runs(strict_ctx, FakeHeldout(strict_ctx, {}), vals, tmp_path / "no_log.jsonl")
    ra = [r for r in corr["rows"] if r["run"] == a]
    assert ra and all(r["won"] is None and r["dev_reason"] == f"{a}: not in the dev stage seal" for r in ra)
    assert all(r["won"] is not None and r["dev_reason"] is None for r in corr["rows"] if r["run"] != a)
    assert any(x["what"] == f"dev accounting of {a}" and "dev stage seal" in x["reason"] for x in runs["left_out"])
    for k in ("R_CR_DEV_WON", "R_STRICT_REFUSED_WON", "R_STRICT_REFUSED_LOST"):
        assert vals.raw[k] is None and f"{a}: not in the dev stage seal" in vals.why[k], k
    assert (vals.raw["R_STRICT_KEPT_N"], vals.raw["R_STRICT_REFUSE_K"]) == (3, 2)
    strict_ctx.dev_seal = {}
    assert mf.dev_seal_problem(strict_ctx, a) == f"{a}: not in the dev stage seal"
    strict_ctx.dev_seal = None
    assert mf.dev_seal_problem(strict_ctx, a) == f"{a}: the dev stage is not sealed"


def test_the_funnel_reads_no_dev_gold_of_a_run_outside_the_dev_seal(monkeypatch):
    ra, rb = night.dev_run_id("squad2", "fold1", "planted", "CR"), night.dev_run_id("e2e", "fold2", "natural", "CR")
    read = []
    monkeypatch.setattr(mf.audit, "funnel", lambda run_dir, gold, **_k: {
        "run": Path(run_dir).name, "buckets": {"kept": {"wrong": 1, "with_gold": 2, "n": 2, "chance": 0.5}},
        "flags": 2, "left_out_no_gold": 0, "left_out_errors": 0})
    monkeypatch.setattr(mf.audit, "flag_precision", lambda *a, **k: {"verdicts": {}, "kinds": {}, "items": []})
    monkeypatch.setattr(mf, "item_units", lambda *a, **k: [])
    monkeypatch.setattr(mf, "protected_rows", lambda *a, **k: [])
    jobs = [dev_job("squad2", "1", "planted", "CR"), dev_job("e2e", "2", "natural", "CR")]
    ctx = make_ctx(jobs, dev_seal=dev_seal_of(jobs, without=(rb,)))
    for j in jobs:
        ctx._tasks[j.task] = object()
    monkeypatch.setattr(ctx, "dev_gold", lambda rid, task: read.append(rid) or {})
    vals = mf.Values()
    fdoc, pdoc = mf.compute_flags(ctx, vals)
    assert read == [ra] and fdoc["runs"] == [ra] == pdoc["runs"]
    assert [(x["job"], x["reason"]) for x in fdoc["left_out"]] == [(rb, f"{rb}: not in the dev stage seal")]
    assert vals.raw["R_FLAGS_KEPT_K"] == 1


@pytest.mark.parametrize("n, pct, m, d, k", [(250, 5, 4, 13, 12), (250, 5, 6, 13, 12), (400, 5, 4, 20, 16),
                                             (150, 5, 6, 8, 8), (150, 10, 4, 15, 13)])
def test_the_holm_bar_split_by_hand(n, pct, m, d, k):
    """14c.5, binomial tails by hand at 0.05 / m: d = 13, 12 of 13 gives 2 * 14/8192 = 0.0034 and 11 of 13 gives
    2 * 92/8192 = 0.0225, above 0.0125 and 0.0083; d = 20, 16 of 20 gives 2 * 6196/1048576 = 0.0118, below
    0.0125, and 15 gives 2 * 21700/1048576 = 0.0414; d = 8, 8 of 8 gives 2/256 = 0.0078, below 0.0083; d = 15,
    13 of 15 gives 2 * 121/32768 = 0.0074 and 12 gives 2 * 576/32768 = 0.0352."""
    sp = mf.minsig_split(n, pct, mf.MINSIG_ALPHA / m)
    assert (sp["d"], sp["k"], sp["alpha"]) == (d, k, approx(0.05 / m))
    assert sp["diff"] == approx((2 * k - d) / n) and sp["p"] < 0.05 / m <= stats.sign_test(k - 1, d - k + 1)


def test_smallest_significant_difference_has_a_holm_bar_per_family():
    """14c.5: a main row's family is the per-task CR - BASE tests of its variant (4 when every task is planned),
    an ablation row's the CR - CR-x tests of its task and variant (6); the _H keys use 0.05 / m, the bar the
    strongest test of the family must clear. The values are points, and the doc states their reading."""
    v, t = "planted", "e2e"
    jobs = [j for x in TASKS for j in (fx_job(x, v, "BASE"), ho_job(x, "1", v, "CR"), ho_job(x, "2", v, "CR"))]
    jobs += [ho_job(t, "1", v, x, sub=150) for x in night.ABLATIONS]
    ids = ids_of(t, 400)
    for rid in (fx(t, v, "BASE"), ho(t, "1", v, "CR"), ho(t, "2", v, "CR")):
        _outputs(rid, ids)
    for x in night.ABLATIONS:
        _outputs(ho(t, "1", v, x), ids[:150])
    ctx = make_ctx(jobs, gold=False)
    vals = mf.Values()
    doc = mf.compute_minsig(ctx, vals, {})
    rows = {(r["scope"], r["task"], r["condition"]): r for r in doc["rows"] if r["variant"] == v}
    main, abl = rows[("main", t, "CR")], rows[("ablation", t, "CR-nodisc")]
    assert (main["n"], main["holm_m"], main["holm_alpha"]) == (400, 4, approx(0.0125))
    assert main["splits_holm"] == [mf.minsig_split(400, pct, 0.05 / 4) for _, pct in mf.MINSIG_SHARES]
    assert (abl["n"], abl["holm_m"]) == (150, 6)
    raw = vals.raw
    assert (raw["R_MINSIG_E2E_D05"], raw["R_MINSIG_E2E_D05_H"]) == (approx(10 / 400), approx(12 / 400))
    assert raw["R_MINSIG_ABL_E2E_D05_H"] == approx(8 / 150) == raw["R_MINSIG_ABL_E2E_D05"]
    assert vals.kind["R_MINSIG_ABL_E2E_D20_H"] == "points" and raw["R_MINSIG_SQUAD2_D10_H"] is None
    assert doc["unit"] == "points" and doc["reading"] == mf.MINSIG_NOTE
    assert "threshold, not power" in mf.MINSIG_NOTE and "whole item score" in mf.MINSIG_NOTE
    natural = next(r for r in doc["rows"] if (r["scope"], r["task"], r["variant"]) == ("main", t, "natural"))
    assert natural["holm_m"] == 0 and natural["splits_holm"] == []
    skel = mf.Values()
    ctx.conds = {}
    mf.declare_skeleton(ctx, skel, "skeleton")
    assert all(f"R_MINSIG{p}_{mf.task_tok(x)}_{s}_H" in skel.raw for x in TASKS for p in ("", "_ABL")
               for s in ("D05", "D10", "D20"))


# --------------------------------------------------------------------------- spec 14c.10 to 14c.12: decisions w, x, y

def test_reflect_budget_counts_runs_over_cr_total_and_runs_cr_spent_nothing_on():
    """14c.10 and 14c.11: over_budget counts a run whose one part went over; over_total compares the totals, and
    total_excess is the positive gap between them. A run whose CR budget is 0 calls is a zero-budget run, and the
    excess of those runs is summed on its own."""
    def rj(f, t):
        return Job(night.dev_run_id(t, f, "natural", "REFLECT"), "C", "reflect", 1, task=t, fold=f,
                   variant="natural", condition="REFLECT")

    both_over, part_over = rj("fold1", "e2e"), rj("fold2", "e2e")
    zero, within = rj("fold1", "cord"), rj("fold2", "cord")
    _reflect_run(both_over.id, {"task_calls": 10, "critic_calls": 5}, {"task_calls": 12, "critic_calls": 6}, floor=True)
    _reflect_run(part_over.id, {"task_calls": 10, "critic_calls": 5}, {"task_calls": 8, "critic_calls": 7}, floor=True)
    _reflect_run(zero.id, {"task_calls": 0, "critic_calls": 0}, {"task_calls": 3, "critic_calls": 2}, floor=True)
    _reflect_run(within.id, {"task_calls": 10, "critic_calls": 5}, {"task_calls": 9, "critic_calls": 5}, floor=False)
    vals = mf.Values()
    doc = mf.reflect_budget(make_ctx([both_over, part_over, zero, within]), vals, [])
    raw = vals.raw
    rows = {r["run"]: r for r in doc["rows"]}
    assert [(rows[j.id]["over_budget"], rows[j.id]["over_total"], rows[j.id]["total_excess"], rows[j.id]["zero_budget"])
            for j in (both_over, part_over, zero, within)] == [
        (True, True, 3, False), (True, False, 0, False), (True, True, 5, True), (False, False, 0, False)]
    for p in ("R_REFLECT", "R_REFLECT_MAIN"):
        assert (raw[f"{p}_OVER_BUDGET_N"], raw[f"{p}_EXCESS_CALLS"]) == (3, 3 + 2 + 5)
        assert (raw[f"{p}_OVER_TOTAL_N"], raw[f"{p}_TOTAL_EXCESS_CALLS"]) == (2, 3 + 5)
        assert (raw[f"{p}_ZERO_BUDGET_N"], raw[f"{p}_ZERO_BUDGET_EXCESS_CALLS"]) == (1, 5)
        assert (raw[f"{p}_OVER_TOTAL_LO"], raw[f"{p}_OVER_TOTAL_HI"]) == tuple(approx(x) for x in stats.wilson(2, 4))
        assert vals.kind[f"{p}_OVER_TOTAL_LO"] == "pct" and vals.kind[f"{p}_ZERO_BUDGET_N"] == "count"
    main = doc["summary"]["main"]
    assert main["zero_budget"] == {"runs": [zero.id], "excess_calls": 5} and main["total_excess_calls"] == 8
    vals = mf.Values()
    mf.reflect_budget(make_ctx([]), vals, [])
    for k in ("R_REFLECT_MAIN_OVER_TOTAL_N", "R_REFLECT_MAIN_OVER_TOTAL_LO", "R_REFLECT_MAIN_TOTAL_EXCESS_CALLS",
              "R_REFLECT_MAIN_ZERO_BUDGET_N", "R_REFLECT_MAIN_ZERO_BUDGET_EXCESS_CALLS", "R_REFLECT_ZERO_BUDGET_N"):
        assert vals.raw[k] is None and "budget reads" in vals.why[k], k


def _v0_files(ids_by_file, *, v0=True):
    """A v0 row file of every task, fold and variant under A0's passes and A1's critiques, empty unless named (with
    v0=False, none), and an empty placebo row file wherever _shared_world wrote none."""
    runs = Path(config.RUNS_DIR)
    for f in ("fold1", "fold2"):
        for t in TASKS:
            for v in VARIANTS:
                for job, sub in (("A0", "passes"), ("A1", "critiques")):
                    if v0:
                        name = f"{job}/{sub}/{t}.{f}.{v}.v0.jsonl"
                        _jsonl(runs / name, [{"id": "x", "call_id": c} for c in ids_by_file.get(name, [])])
                    placebo = runs / job / sub / f"{t}.{f}.{v}.placebo.jsonl"
                    if not placebo.is_file():
                        _jsonl(placebo, [])


def test_shared_calls_no_row_file_records_are_counted_per_stage(monkeypatch, tmp_path):
    """14c.12: an A0 BASE call is recorded when A0's v0 pass file of its fold holds its call id, an A1 BASE-<v>
    call when A1's v0 critique file of its fold and variant does; the rest are counted as unattributed both-stage
    calls. The CR-only count sums the placebo and second-read calls no row file records."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    # c0 and c1: A0/BASE/fold1; c2: A1/BASE-natural/fold1. c0 is recorded; c2 sits in the planted file, so it is not
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0"], "A1/critiques/e2e.fold1.planted.v0.jsonl": ["c2"]})
    vals = mf.Values()
    out = mf.compute_calls_helped(ctx, vals, slim, data, True)
    split = out["shared_split"]
    assert split["unattributed_both"] == {"A0/BASE/fold1": 1, "A1/BASE-natural/fold1": 1}
    assert (vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"], vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"]) == (2, 2)
    _v0_files({"A0/passes/e2e.fold2.planted.v0.jsonl": ["c0", "c1"],
               "A1/critiques/e2e.fold1.natural.v0.jsonl": ["c2"]})
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert split["unattributed_both"] == {"A0/BASE/fold1": 2} and vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 2
    _v0_files({"A0/passes/e2e.fold1.planted.v0.jsonl": ["c0", "c1"],
               "A1/critiques/e2e.fold1.natural.v0.jsonl": ["c2"]})
    vals = mf.Values()
    mf.compute_calls_helped(ctx, vals, slim, data, True)
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 0 and vals.raw["R_SHARED_BOTH_CALLS"] == 3


def test_a_missing_v0_row_file_leaves_the_both_stage_count_not_run(monkeypatch, tmp_path):
    """Without A0's and A1's v0 row files every both-stage call would look unrecorded: the count is not run and
    names the files, while the CR-only count, which reads the placebo files, stays."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({}, v0=False)
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert split["unattributed_both_calls"] is None
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] is None
    assert "A0/passes/squad2.fold1.natural.v0.jsonl does not exist" in vals.why["R_SHARED_BOTH_UNATTRIBUTED_CALLS"]
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] == 2


def test_a_split_with_no_stage_leaves_the_unattributed_counts_not_run(monkeypatch, tmp_path):
    ctx, slim, data = _shared_world(monkeypatch, tmp_path, extra=("A1/OTHER/fold1",))
    vals = mf.Values()
    mf.compute_calls_helped(ctx, vals, slim, data, True)
    for k in ("R_SHARED_BOTH_UNATTRIBUTED_CALLS", "R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"):
        assert vals.raw[k] is None and "names no stage for A1/OTHER/fold1" in vals.why[k], k


def test_a_one_limit_budget_gives_its_total_and_zero_budget_from_total_calls():
    """14c.10 and 14c.11 on a one-limit budget (total_calls set, as ORACLE's is): the totals come from total_calls."""
    over, zero = (Job(night.dev_run_id("e2e", f, "planted", "REFLECT"), "C", "reflect", 1, task="e2e", fold=f,
                      variant="planted", condition="REFLECT") for f in ("fold1", "fold2"))
    _reflect_run(over.id, {"task_calls": 0, "critic_calls": 0, "total_calls": 10}, {"task_calls": 8, "critic_calls": 5},
                 floor=False)
    _reflect_run(zero.id, {"task_calls": 0, "critic_calls": 0, "total_calls": 0}, {"task_calls": 2, "critic_calls": 1},
                 floor=True)
    vals = mf.Values()
    rows = {r["run"]: r for r in mf.reflect_budget(make_ctx([over, zero]), vals, [])["rows"]}
    o = rows[over.id]
    assert (o["over_total"], o["total_excess"], o["zero_budget"]) == (True, 3, False)
    assert (rows[zero.id]["over_total"], rows[zero.id]["total_excess"], rows[zero.id]["zero_budget"]) == (True, 3, True)
    assert (vals.raw["R_REFLECT_OVER_TOTAL_N"], vals.raw["R_REFLECT_TOTAL_EXCESS_CALLS"]) == (2, 6)
    assert (vals.raw["R_REFLECT_ZERO_BUDGET_N"], vals.raw["R_REFLECT_ZERO_BUDGET_EXCESS_CALLS"]) == (1, 3)


def test_a_row_file_counts_only_for_its_own_job_and_variant(monkeypatch, tmp_path):
    """An A0 BASE call id found only in an A1 critiques file is not recorded; an A1 BASE-natural call id in both
    variants' critiques files is recorded by the natural one."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({"A1/critiques/e2e.fold1.natural.v0.jsonl": ["c0", "c1", "c2"],
               "A1/critiques/e2e.fold1.planted.v0.jsonl": ["c2"]})
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert split["unattributed_both"] == {"A0/BASE/fold1": 2} and vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 2


def test_a_placebo_call_id_two_files_record_is_charged_to_no_run(monkeypatch, tmp_path):
    """p-nat is in the natural and the planted placebo pass file of fold 1: it names no one run, so it is counted
    as unattributed and charged to neither."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    runs = Path(config.RUNS_DIR)
    _jsonl(runs / "A0" / "passes" / "e2e.fold1.planted.placebo.jsonl", [{"id": "x", "call_id": c}
                                                                        for c in ("p-pla", "p-nat")])
    _v0_files({})
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert split["unattributed"] == {"A0/PLACEBO/fold1": 2, "A1/SECOND/fold1": 1}
    per = {(r["task"], r["fold"], r["variant"]): r for r in split["per_run"]}
    assert per[("e2e", "fold1", "natural")]["task_calls"] == 0 and per[("e2e", "fold1", "planted")]["task_calls"] == 1
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] == 3


def test_an_unreadable_v0_file_or_a_both_stage_count_mismatch_leaves_only_the_both_count_not_run(
        monkeypatch, tmp_path):
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0", "c1"]})
    (Path(config.RUNS_DIR) / "A1" / "critiques" / "e2e.fold2.planted.v0.jsonl").write_text("{not json\n")
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] is None
    assert "A1/critiques/e2e.fold2.planted.v0.jsonl does not read" in vals.why["R_SHARED_BOTH_UNATTRIBUTED_CALLS"]
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] == 2 and split["per_run"]
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0", "c1"]})
    real = night.run_calls
    monkeypatch.setattr(night, "run_calls", lambda rid, **k: {"total": 5, "task_calls": 5, "critic_calls": 0}
                        if rid == "A0/BASE/fold1" else real(rid, **k))
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] is None
    assert vals.why["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == "A0/BASE/fold1: 2 counted lines against 5 calls"
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] == 2 and split["attribution_reason"] is None
    assert vals.raw["R_E2E_PLA_CR_CRONLY_CALLS_PER_HELPED"] is not None


def test_a_missing_placebo_file_or_a_shared_second_read_prompt_leaves_only_the_cr_only_count_not_run(
        monkeypatch, tmp_path):
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0", "c1"],
               "A1/critiques/e2e.fold1.natural.v0.jsonl": ["c2"]})
    (Path(config.RUNS_DIR) / "A1" / "critiques" / "cord.fold2.natural.placebo.jsonl").unlink()
    vals = mf.Values()
    mf.compute_calls_helped(ctx, vals, slim, data, True)
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] is None
    assert "A1/critiques/cord.fold2.natural.placebo.jsonl does not exist" in vals.why[
        "R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"]
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 0
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0", "c1"],
               "A1/critiques/e2e.fold1.natural.v0.jsonl": ["c2"]})
    sv = sorted(mf.second_versions(ctx, "e2e"))[0]
    monkeypatch.setattr(mf, "second_versions", lambda c, t: {sv} if t in ("e2e", "cord") else {f"v-{t}"})
    vals = mf.Values()
    mf.compute_calls_helped(ctx, vals, slim, data, True)
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] is None
    assert "more than one task" in vals.why["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"]
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 0


def test_a_v0_call_id_two_files_of_its_fold_record_counts_as_recorded(monkeypatch, tmp_path):
    """An A0 BASE label names no variant: an id in both variants' v0 pass files of its fold is recorded."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0", "c1"], "A0/passes/e2e.fold1.planted.v0.jsonl": ["c0"],
               "A1/critiques/e2e.fold1.natural.v0.jsonl": ["c2"]})
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert split["unattributed_both"] == {} and vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 0


def test_a_cr_only_count_mismatch_charges_nothing_and_keeps_the_both_count(monkeypatch, tmp_path):
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({"A0/passes/e2e.fold1.natural.v0.jsonl": ["c0", "c1"],
               "A1/critiques/e2e.fold1.natural.v0.jsonl": ["c2"]})
    real = night.run_calls
    monkeypatch.setattr(night, "run_calls", lambda rid, **k: {"total": 9, "task_calls": 9, "critic_calls": 0}
                        if rid == "A0/PLACEBO/fold1" else real(rid, **k))
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    assert split["per_run"] == [] and split["unattributed"] == {}
    assert vals.raw["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] is None
    assert vals.why["R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"] == "A0/PLACEBO/fold1: 3 counted lines against 9 calls"
    assert vals.raw["R_SHARED_BOTH_UNATTRIBUTED_CALLS"] == 0


def test_with_a0_not_usable_both_unattributed_counts_name_it(monkeypatch, tmp_path):
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({})
    ctx.status["A0"] = {"status": "failed", "reason": "its seal does not verify", "usable": False}
    vals = mf.Values()
    mf.compute_calls_helped(ctx, vals, slim, data, True)
    for k in ("R_SHARED_BOTH_UNATTRIBUTED_CALLS", "R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"):
        assert vals.raw[k] is None and vals.why[k].startswith("A0: ") and "seal does not verify" in vals.why[k], k


def test_a_missing_a0_placebo_file_of_the_other_variant_names_itself_in_the_run_row(monkeypatch, tmp_path):
    """Whether an A0 placebo id is in one file or two needs both variants' files, so a missing one is named in the
    other variant's per-run row too, and its CR+CR-only key is not run."""
    ctx, slim, data = _shared_world(monkeypatch, tmp_path)
    _v0_files({})
    (Path(config.RUNS_DIR) / "A0" / "passes" / "e2e.fold1.natural.placebo.jsonl").unlink()
    vals = mf.Values()
    split = mf.compute_calls_helped(ctx, vals, slim, data, True)["shared_split"]
    per = {(r["task"], r["fold"], r["variant"]): r for r in split["per_run"]}
    assert "A0/passes/e2e.fold1.natural.placebo.jsonl does not exist" in per[("e2e", "fold1", "planted")]["reason"]
    assert per[("e2e", "fold2", "planted")]["reason"] is None
    assert vals.raw["R_E2E_PLA_CR_CRONLY_CALLS_PER_HELPED"] is None
    assert "e2e.fold1.natural.placebo.jsonl does not exist" in vals.why["R_E2E_PLA_CR_CRONLY_CALLS_PER_HELPED"]

