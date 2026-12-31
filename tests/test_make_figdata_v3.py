"""scripts/make_figdata.py under study v3 (Witnessed Repair), on synthetic records in tmp_path.

Every test sets study v3 itself (config.study_settings, as a process started with CR_STUDY=v3 holds it, with the
paths in tmp_path). No model is called, no socket is opened and no gold is read: held-out item scores come from a
stub, every item is synthetic, and any read through cr_eval.reference fails the test unless the test serves its
own synthetic gold.

Cases:

* the study row and its tasks (config.STUDY_TASKS), the study's planted registry (C16) and tasks through
  studytask.study_task;
* the 9 Holm families and their 24 tests in their fixed order (fixes sections B and E), Holm within each family,
  and a member without a complete row entering with p = 1;
* the claim rules (helps, no harm, beats) and their claim lines, a null reading "no difference detected", S on
  banking77 computed with p = 1 when every difference is zero, an across-tasks row with a task missing, which
  neither helps nor does no harm, and descriptive rows outside every family;
* the refusals: a repair run made from another BASE, or one whose outputs fail the BASE-equality check (C6), with
  --deviation or without, before any score; a WR or REFLECT-gate run outside the held-out stage seal, or made from
  a run that is (C3); a REFLECT held-out run whose dev run is not in the dev stage seal, and the REFLECT-gate run
  made from it;
* REFLECT's "rounds" budget (C5), the funnels, the per-condition scores, the e2e row without items whose meaning
  representation is in a v1 or v2 split (C9) and the cord row without the near-duplicate receipts (C12);
* the R0 keys of a second read and of critic repeats, which v3 leaves out of values.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import socket
from pathlib import Path
from typing import Any

import pytest

from checked_reasons import config, llm
from checked_reasons.types import is_empty
from cr_eval import planted, reference, stats

from eval_tree import load_script

REPO = Path(__file__).resolve().parent.parent
mf = load_script("make_figdata")
night = load_script("run_night")
Job = night.Job

V3_TASKS = ("e2e", "banking77", "cord")
VARIANTS = ("natural", "planted")
FOLDS = ("1", "2")
GATE = "REFLECT-gate"
FAMILY_ORDER = ["P", "PT.nat", "PT.pla", "R", "RT.nat", "RT.pla", "S", "ST.nat", "ST.pla"]
N_ITEMS = {"e2e": 20, "banking77": 20, "cord": 84}
R_LINE = ("repairing only witnessed cells beats a critic-led prompt rewrite; the gate is part of the method, so "
          "this does not say the repaired values are better")
S_LINE = "the repaired values beat REFLECT's values on the same cells"


# --------------------------------------------------------------------------- guards and the study

@pytest.fixture(autouse=True)
def guards(monkeypatch: pytest.MonkeyPatch) -> None:
    def chat(*a: Any, **k: Any) -> Any:
        raise AssertionError("make_figdata called llm.chat")

    def connect(self: Any, *a: Any, **k: Any) -> Any:
        raise AssertionError(f"make_figdata opened a socket to {a}")

    def gold(*a: Any, **k: Any) -> Any:
        raise AssertionError("a test read gold")

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: connect(None, *a))
    monkeypatch.setattr(reference, "load_reference", gold)
    monkeypatch.setattr(reference, "load_opening", gold)
    monkeypatch.setattr(planted, "REGISTRY_FILE", planted.REGISTRY_FILE)     # restored after each test


def use_study(monkeypatch: pytest.MonkeyPatch, study: str, root: Path) -> None:
    """config as a process started with CR_STUDY=`study` holds it, every path under `root`, the task specs a copy
    of the repo's tasks/ and data/ empty (each test writes the synthetic items it needs)."""
    for k, v in config.study_settings(study, root).items():
        monkeypatch.setattr(config, k, v)
    if not (Path(root) / "tasks").exists():
        shutil.copytree(REPO / "tasks", Path(root) / "tasks")
    for k, sub in (("TASKS_DIR", "tasks"), ("DATA_DIR", "data"), ("REFERENCE_DIR", "reference")):
        monkeypatch.setattr(config, k, Path(root) / sub)


@pytest.fixture
def v3(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    use_study(monkeypatch, "v3", tmp_path)
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 300)
    return tmp_path


@pytest.fixture
def quiet(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """No e2e meaning representation is read (cluster_map and the earlier studies' MRs are stubs); the stub MR of
    an item is its id, and no earlier study holds any."""
    calls: list[str] = []

    def mrs(ctx: Any, task: str, ids: Any) -> dict[str, str]:
        calls.append(task)
        return {i: "mr:" + i for i in ids}

    monkeypatch.setattr(mf, "cluster_map", mrs)
    monkeypatch.setattr(mf, "prior_split_mrs", lambda task, prior: (set(), {"study": prior}))
    return calls


# --------------------------------------------------------------------------- a synthetic v3 plan

def fx(task: str, variant: str, cond: str) -> str:
    return night.fixed_run_id(task, variant, cond)


def ho(task: str, fold: str, variant: str, cond: str) -> str:
    return night.dev_run_id(task, f"fold{fold}", variant, cond) + ".heldout"


def dv(task: str, fold: str, variant: str) -> str:
    return night.dev_run_id(task, f"fold{fold}", variant, "REFLECT")


def v3_jobs(tasks: tuple[str, ...] = V3_TASKS, *, without: tuple[str, ...] = ()) -> list[Any]:
    """The tier-1 runs of v3's plan as run_night.plan_v3 lays them out (BASE, WR, REFLECT's dev and held-out runs,
    REFLECT-gate), except `without`."""
    jobs: list[Any] = []
    for t in tasks:
        for v in VARIANTS:
            base = fx(t, v, "BASE")
            jobs += [Job(base, "H0", "fixed", 1, task=t, variant=v, condition="BASE"),
                     Job(fx(t, v, "WR"), "H", "repair_fixed", 1, task=t, variant=v, condition="WR", source=base)]
            for f in FOLDS:
                jobs += [Job(dv(t, f, v), "H", "reflect", 1, task=t, fold=f"fold{f}", variant=v, condition="REFLECT"),
                         Job(ho(t, f, v, "REFLECT"), "H", "heldout", 1, task=t, fold=f"fold{f}", variant=v,
                             condition="REFLECT", source=dv(t, f, v)),
                         Job(ho(t, f, v, GATE), "G", "reflectgate", 1, task=t, fold=f"fold{f}", variant=v,
                             condition=GATE, source=ho(t, f, v, "REFLECT"))]
    return [j for j in jobs if j.id not in without]


def make_ctx(jobs: list[Any], *, gold: bool = True, bad: dict[str, str] | None = None, deviation: str | None = None,
             dev_seal: dict[str, Any] | None = None, registry: dict[str, Any] | None = None) -> Any:
    conds = {j.condition: {} for j in jobs if j.condition}
    ctx = mf.Ctx(gold=gold, night_id="2099-03-01", deviation=deviation, conds=conds, jobs=list(jobs), d_tier2=False,
                 queue={}, natural=None, room=None, registry=registry, dev_seal=dev_seal, heldout_seal=None)
    for j in jobs:                              # the rows coverage_status writes
        ctx.status[j.id] = {"id": j.id, "tier": j.tier, "block": j.block, "kind": j.kind, "task": j.task or None,
                            "fold": j.fold or None, "variant": j.variant or None, "condition": j.condition or None,
                            "status": "done", "reason": None, "seconds": 1.0, "usable": True,
                            "in_heldout_seal": j.kind != "reflect", "problem": None}
    for jid, why in (bad or {}).items():
        ctx.status[jid].update(status="failed", reason=why, usable=False)
    return ctx


class FakeHeldout:
    """Item scores of held-out runs, given by the test (the place of Heldout, which reads gold)."""

    def __init__(self, ctx: Any, scores: dict[str, dict[str, float]]) -> None:
        self.ctx, self.scores = ctx, scores

    def items(self, rid: str) -> dict[str, float] | None:
        if not self.ctx.usable(rid) or rid not in self.scores:
            return None
        return dict(self.scores[rid])

    def field(self, rid: str, name: str) -> dict[str, float] | None:
        return None

    def gold(self, rid: str) -> dict[str, Any] | None:
        return None


def ids_of(task: str) -> list[str]:
    return [f"{task[:3]}-{k:03d}" for k in range(N_ITEMS[task])]


def world_scores(jobs: list[Any]) -> dict[str, dict[str, float]]:
    """BASE 0.5 on every item; WR 0.9 on the first half, 0.5 on the rest (it helps and hurts none); REFLECT as
    BASE in both folds; REFLECT-gate as WR on banking77 (every WR minus REFLECT-gate difference is zero) and as
    REFLECT elsewhere."""
    out: dict[str, dict[str, float]] = {}
    for j in jobs:
        ids = ids_of(j.task)
        base = {i: 0.5 for i in ids}
        wr = {i: (0.9 if k < len(ids) // 2 else 0.5) for k, i in enumerate(ids)}
        if j.kind == "fixed":
            out[j.id] = base
        elif j.kind == "repair_fixed":
            out[j.id] = wr
        elif j.kind == "heldout":
            out[j.id] = dict(base)
        elif j.kind == "reflectgate":
            out[j.id] = dict(wr) if j.task == "banking77" else dict(base)
    return out


def world(*, without: tuple[str, ...] = (), scores: dict[str, dict[str, float]] | None = None) -> tuple[Any, Any]:
    jobs = v3_jobs(without=without)
    got = world_scores(jobs)
    got.update(scores or {})
    ctx = make_ctx(jobs)
    return ctx, FakeHeldout(ctx, got)


def entry(doc: dict[str, Any], family: str, task: str, variant: str) -> dict[str, Any]:
    hits = [e for e in doc["families"][family] if (e["task"], e["variant"]) == (task, variant)]
    assert len(hits) == 1, (family, task, variant)
    return hits[0]


def row_of(doc: dict[str, Any], task: str, variant: str, fold: str, a: str, b: str) -> dict[str, Any]:
    want = (task, variant, fold, a, b)
    hits = [r for r in doc["rows"] if (r["task"], r["variant"], r["fold"], r["a"], r["b"]) == want]
    assert len(hits) == 1, (task, variant, fold, a, b, len(hits))
    return hits[0]


# --------------------------------------------------------------------------- the study

def test_the_v3_row_and_its_tasks(v3, monkeypatch, tmp_path):
    row = mf.STUDIES["v3"]
    assert (row["prior"], row["priors"], row["record_before"]) == ("v2", ("v1", "v2"), "runs")
    assert row["neardup"] == "v3/cord_neardup.json"
    assert mf.is_v3() and mf.tasks() == V3_TASKS
    assert mf.V3_OUTPUTS == ("coverage", "paired", "scores", "planted", "funnel", "runs", "cost", "r0")
    assert mf.output_names(False)[:5] == ["coverage", "funnel", "runs", "cost", "r0"]
    doc = json.loads((REPO / "tasks" / row["neardup"]).read_text(encoding="utf-8"))
    assert doc["task"] == "cord" and len({r["id"] for r in doc["near_duplicates"]}) == 10
    for study in ("v1", "v2"):
        use_study(monkeypatch, study, tmp_path / study)
        assert not mf.is_v3() and mf.tasks() == tuple(night.TASKS)
        assert mf.output_names(True)[: len(mf.OUTPUTS)] == list(mf.OUTPUTS)


def test_load_context_switches_to_the_study_registry_first(v3, monkeypatch):
    monkeypatch.setattr(planted, "REGISTRY_FILE", "planted_registry.json")
    with pytest.raises(mf.Refused):
        mf.load_context(gold=False, night_id="2099-03-01")          # no queue: refused after the switch
    assert planted.REGISTRY_FILE == config.PLANTED_REGISTRY == "v3/planted_registry.json"
    assert planted.registry_path() == config.TASKS_DIR / "v3" / "planted_registry.json"


def test_tasks_are_loaded_through_study_task(v3, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(mf.studytask, "study_task", lambda name: seen.append(name) or ("task", name))
    ctx = make_ctx([])
    assert ctx.task("cord") == ("task", "cord") and ctx.task("cord") == ("task", "cord")
    assert seen == ["cord"]
    code = (REPO / "scripts" / "make_figdata.py").read_text(encoding="utf-8")
    assert "JsonTask.load(" not in code


def test_no_dash_in_the_script_or_these_tests():
    for p in (REPO / "scripts" / "make_figdata.py", Path(__file__)):
        text = p.read_text(encoding="utf-8")
        assert "\u2013" not in text and "\u2014" not in text, p.name


# --------------------------------------------------------------------------- the families

def test_nine_families_and_24_tests_in_their_order(v3, quiet):
    ctx, H = world()
    doc, _ = mf.compute_pairs_v3(ctx, H, mf.Values())
    fams = doc["families"]
    assert list(fams) == FAMILY_ORDER
    assert [len(fams[f]) for f in FAMILY_ORDER] == [2, 3, 3] * 3
    assert sum(len(v) for v in fams.values()) == 24
    for letter, b in (("P", "BASE"), ("R", "REFLECT"), ("S", GATE)):
        assert [(e["task"], e["variant"]) for e in fams[letter]] == [("ALL", "natural"), ("ALL", "planted")]
        for vs, v in (("nat", "natural"), ("pla", "planted")):
            got = fams[f"{letter}T.{vs}"]
            assert [(e["task"], e["variant"]) for e in got] == [(t, v) for t in V3_TASKS]
        for f in [letter, f"{letter}T.nat", f"{letter}T.pla"]:
            assert {(e["a"], e["b"]) for e in fams[f]} == {("WR", b)}
            assert [e["p_holm"] for e in fams[f]] == stats.holm([e["p"] for e in fams[f]])
            assert all(not e["missing"] for e in fams[f])
    # WR minus BASE is fold-free; WR minus REFLECT and WR minus REFLECT-gate pool REFLECT's folds 1 and 2
    assert entry(doc, "PT.nat", "e2e", "natural")["fold"] == "pooled"
    assert row_of(doc, "e2e", "natural", "pooled", "WR", "BASE")["fold_free"] is True
    r = row_of(doc, "e2e", "natural", "pooled", "WR", "REFLECT")
    assert r["fold_means"] == [pytest.approx(0.2), pytest.approx(0.2)] and r["n"] == N_ITEMS["e2e"]
    assert r["runs"] == [fx("e2e", "natural", "WR"), ho("e2e", "1", "natural", "REFLECT"),
                         fx("e2e", "natural", "WR"), ho("e2e", "2", "natural", "REFLECT")]
    assert [c["family"] for c in doc["claims"]] == [f for f in FAMILY_ORDER for _ in fams[f]]


def test_claim_lines_and_rules(v3, quiet):
    ctx, H = world()
    vals = mf.Values()
    doc, _ = mf.compute_pairs_v3(ctx, H, vals)
    for fam in ("P", "PT.nat", "PT.pla"):
        for e in doc["families"][fam]:
            assert e["claims"] == {"helps": True, "no_harm": True}
            assert e["line"] == "Witnessed Repair helps; it does no harm"
    for fam in ("R", "RT.nat", "RT.pla"):
        for e in doc["families"][fam]:
            assert e["claims"] == {"beats": True} and e["line"] == R_LINE
    s = entry(doc, "ST.nat", "banking77", "natural")
    row = row_of(doc, "banking77", "natural", "pooled", "WR", GATE)
    assert (row["n"], row["helped"], row["hurt"], row["mean_diff"]) == (20, 0, 0, 0.0)
    assert s["p"] == 1.0 and s["p_holm"] == 1.0 and not s["missing"]
    assert s["claims"] == {"beats": False} and s["line"] == "no difference detected"
    assert entry(doc, "ST.nat", "e2e", "natural")["line"] == S_LINE
    assert vals.raw["R_BANKING77_NAT_WR_REFLECTGATE_LINE"] == "no difference detected"
    assert vals.raw["R_E2E_PLA_WR_BASE_HELPS"] is True and vals.raw["R_E2E_PLA_WR_BASE_NOHARM"] is True
    assert vals.raw["R_ALL_NAT_WR_REFLECT_BEATS"] is True
    assert vals.raw["R_CORD_NAT_WR_HURT_K"] == 0 and vals.raw["R_CORD_NAT_WR_HURT_N"] == 84
    # descriptive rows: in no family, with no claim
    for a, b in (("REFLECT", "BASE"), (GATE, "BASE")):
        r = row_of(doc, "e2e", "planted", "pooled", a, b)
        assert r["family"] == "descriptive" and (r["helps"], r["no_harm"], r["beats"]) == (None, None, None)
        assert "claim_line" not in r
    pn = row_of(doc, "cord", "planted", "pooled", "BASE", "BASE")
    assert pn["b_variant"] == "natural" and pn["family"] == "descriptive"
    assert not any(k.startswith("R_ALL_") and "REFLECT_BASE" in k and k.endswith("_PHOLM") for k in vals.raw)


def test_a_null_and_a_harm_read_as_the_wording_rule(v3, quiet):
    ids = ids_of("cord")
    hurt5 = {i: (0.9 if k < 10 else 0.3 if k < 15 else 0.5) for k, i in enumerate(ids)}     # 10 helped, 5 hurt
    flat = {i: 0.5 for i in ids_of("e2e")}
    ctx, H = world(scores={fx("cord", "natural", "WR"): hurt5, fx("e2e", "planted", "WR"): flat})
    doc, _ = mf.compute_pairs_v3(ctx, H, mf.Values())
    e = entry(doc, "PT.nat", "cord", "natural")
    assert e["claims"]["no_harm"] is False and e["line"].endswith("; it does not pass the no-harm rule")
    assert entry(doc, "P", "ALL", "natural")["claims"]["no_harm"] is False        # every task must pass
    e = entry(doc, "PT.pla", "e2e", "planted")
    assert e["claims"] == {"helps": False, "no_harm": True}                       # nothing helped, nothing hurt
    assert e["line"] == "no difference detected; it does no harm"


def test_no_harm_allows_at_most_five_percent_hurt_per_task(v3, quiet):
    ids = ids_of("cord")
    for hurt, want in ((4, True), (5, False)):
        wr = {i: (0.9 if k < 10 else 0.3 if k < 10 + hurt else 0.5) for k, i in enumerate(ids)}
        ctx, H = world(scores={fx("cord", "natural", "WR"): wr})
        doc, _ = mf.compute_pairs_v3(ctx, H, mf.Values())
        row = row_of(doc, "cord", "natural", "pooled", "WR", "BASE")
        assert (row["n"], row["helped"], row["hurt"]) == (84, 10, hurt)
        assert row["no_harm"] is want


def test_claim_rules_on_rows():
    comps = {c.token: c for c in mf.comparisons_v3(None)}
    r = {"n": 10, "lo": 0.01, "fold_means": None, "complete": True}
    mf.set_claims_v3(comps["WR_BASE"], r, [{"helped": 2, "hurt": 0, "n": 10}])
    assert (r["helps"], r["no_harm"]) == (True, True)
    r = {"n": 10, "lo": 0.0, "fold_means": None, "complete": True}
    mf.set_claims_v3(comps["WR_BASE"], r, [{"helped": 1, "hurt": 2, "n": 10}])
    assert (r["helps"], r["no_harm"]) == (False, False)
    for token in ("WR_REFLECT", "WR_REFLECTGATE"):
        for lo, fm, complete, want in ((0.1, [0.2, 0.1], True, True), (0.1, [0.2, 0.0], True, False),
                                       (0.1, [0.2, None], True, False), (0.0, [0.2, 0.1], True, False),
                                       (0.1, [0.2, 0.1], False, False)):
            r = {"n": 5, "lo": lo, "fold_means": fm, "complete": complete}
            mf.set_claims_v3(comps[token], r, [])
            assert r["beats"] is want, (token, lo, fm, complete)
    r = {"n": 5, "lo": 1.0, "fold_means": [1.0, 1.0], "complete": True}
    mf.set_claims_v3(comps["REFLECT_BASE"], r, [])
    assert set(r) == {"n", "lo", "fold_means", "complete"}                       # descriptive: no claim


def test_a_missing_member_enters_with_p_1(v3, quiet):
    gone = tuple(ho("cord", f, v, GATE) for f in FOLDS for v in VARIANTS) + (ho("e2e", "2", "natural", "REFLECT"),)
    ctx, H = world(without=gone)
    vals = mf.Values()
    doc, _ = mf.compute_pairs_v3(ctx, H, vals)
    fams = doc["families"]
    assert [len(fams[f]) for f in FAMILY_ORDER] == [2, 3, 3] * 3                # still every member
    for vs, v in (("nat", "natural"), ("pla", "planted")):
        e = entry(doc, f"ST.{vs}", "cord", v)
        assert e["missing"] and e["p"] == 1.0 and e["p_holm"] == 1.0
        assert e["claims"] == {"beats": None} and e["line"] is None
        assert "not planned" in [c for c in doc["claims"] if c["family"] == f"ST.{vs}"][2]["reason"]
        ps = [x["p"] for x in fams[f"ST.{vs}"]]
        assert ps[2] == 1.0 and [x["p_holm"] for x in fams[f"ST.{vs}"]] == stats.holm(ps)
        a = entry(doc, "S", "ALL", v)                                             # cord is missing from it
        assert a["missing"] and a["p"] == 1.0
    e = entry(doc, "RT.nat", "e2e", "natural")                                    # a fold is missing
    assert e["missing"] and e["p"] == 1.0 and e["line"] is None
    r = row_of(doc, "e2e", "natural", "pooled", "WR", "REFLECT")
    assert r["n"] == 20 and r["beats"] is False and "fold 2 not planned" in r["reason"]
    assert entry(doc, "R", "ALL", "natural")["missing"] and not entry(doc, "R", "ALL", "planted")["missing"]
    assert vals.raw["R_CORD_NAT_WR_REFLECTGATE_PHOLM"] is None
    assert vals.why["R_CORD_NAT_WR_REFLECTGATE_PHOLM"] == "not planned; enters family ST.nat with p = 1"


def test_an_unusable_run_leaves_its_member_at_p_1(v3, quiet):
    jobs = v3_jobs()
    ctx = make_ctx(jobs, bad={fx("banking77", "planted", "WR"): "it failed"})
    doc, _ = mf.compute_pairs_v3(ctx, FakeHeldout(ctx, world_scores(jobs)), mf.Values())
    for fam in ("PT.pla", "RT.pla", "ST.pla"):
        e = entry(doc, fam, "banking77", "planted")
        assert e["missing"] and e["p"] == 1.0
    assert "it failed" in row_of(doc, "banking77", "planted", "pooled", "WR", "BASE")["reason"]


@pytest.mark.parametrize("how", ["failed", "not planned"])
def test_an_all_row_with_a_task_missing_neither_helps_nor_does_no_harm(v3, quiet, how):
    gone = fx("cord", "planted", "WR")
    jobs = v3_jobs() if how == "failed" else v3_jobs(without=(gone,))
    ctx = make_ctx(jobs, bad={gone: "it failed"} if how == "failed" else None)
    doc, _ = mf.compute_pairs_v3(ctx, FakeHeldout(ctx, world_scores(jobs)), mf.Values())
    row = row_of(doc, "ALL", "planted", "pooled", "WR", "BASE")
    assert row["n"] == N_ITEMS["e2e"] + N_ITEMS["banking77"] and row["lo"] > 0     # e2e and banking77 alone help
    assert row["complete"] is False and "cord" in row["reason"]
    assert row["helps"] is False and row["no_harm"] is False
    e = entry(doc, "P", "ALL", "planted")
    assert e["missing"] and e["p"] == 1.0 and e["line"] is None
    whole = row_of(doc, "ALL", "natural", "pooled", "WR", "BASE")                 # every task of it is there
    assert whole["complete"] is True and (whole["helps"], whole["no_harm"]) == (True, True)


def test_the_real_plan_has_no_planted_banking77_and_the_families_keep_their_size(v3, quiet):
    """run_night's own v3 plan (config.PLANTED_TASKS: no planted banking77): 24 members in 9 families, the planted
    members of banking77 and of all tasks enter with p = 1 and carry no claim, every other member is complete."""
    conds = night.load_study_conditions(REPO / "tasks" / "conditions_v3.json")
    jobs = [j for j in night.plan(conds) if j.condition]
    ctx = make_ctx(jobs)
    H = FakeHeldout(ctx, world_scores(jobs))
    declared, vals = mf.Values(), mf.Values()
    mf.declare_skeleton_v3(ctx, declared, "not run")
    doc, _ = mf.compute_pairs_v3(ctx, H, vals)
    fams = doc["families"]
    assert list(fams) == FAMILY_ORDER and [len(fams[f]) for f in FAMILY_ORDER] == [2, 3, 3] * 3
    gone = {(f, e["task"], e["variant"]) for f, es in fams.items() for e in es if e["missing"]}
    assert gone == {(x, "ALL", "planted") for x in "PRS"} | {(f"{x}T.pla", "banking77", "planted") for x in "PRS"}
    for f, es in fams.items():
        assert [e["p_holm"] for e in es] == stats.holm([e["p"] for e in es])
        for e in es:
            assert (e["p"] == 1.0 and e["line"] is None) if e["missing"] else e["line"], (f, e["task"])
    row = row_of(doc, "ALL", "planted", "pooled", "WR", "BASE")
    assert row["n"] == N_ITEMS["e2e"] + N_ITEMS["cord"] and row["helps"] is False and row["no_harm"] is False
    assert "banking77: not planned" in row["reason"]
    assert vals.raw["R_BANKING77_PLA_WR_BASE_DIFF"] is None and vals.raw["R_ALL_PLA_WR_BASE_DIFF"] is None
    assert vals.raw["R_ALL_NAT_WR_BASE_HELPS"] is True and set(vals.raw) <= set(declared.raw)


# --------------------------------------------------------------------------- C6: the BASE-equality gate

E2E_ITEMS = [{"id": "syn-0001", "split": "syn",
              "parts": {"text": "The Golden Palace is a cheap coffee shop in the city centre near the river."}},
             {"id": "syn-0002", "split": "syn",
              "parts": {"text": "Blue Spice serves Italian food in riverside and is family friendly."}}]
E2E_FIELDS = ("name", "eatType", "food", "priceRange", "customerRating", "area", "familyFriendly", "near")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_items(root: Path) -> None:
    d = root / "data" / "e2e"
    d.mkdir(parents=True, exist_ok=True)
    (d / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in E2E_ITEMS), encoding="utf-8")


def base_cells() -> dict[str, Any]:
    """BASE's e2e cells: every field empty (no witness) but syn-0001's name, which is not in its text (a code
    witness)."""
    cells: dict[str, Any] = {f"{r['id']}::{f}": None for r in E2E_ITEMS for f in E2E_FIELDS}
    cells["syn-0001::name"] = "Nowhere Inn"
    return cells


def write_run(rid: str, cells: dict[str, Any], *, manifest: dict[str, Any] | None = None) -> Path:
    rd = mf.runs_dir() / rid
    rd.mkdir(parents=True, exist_ok=True)
    out = rd / "outputs_heldout.jsonl"
    out.write_text("".join(json.dumps({"key": k, "value": v}) + "\n" for k, v in cells.items()), encoding="utf-8")
    (rd / "seal.json").write_text(json.dumps({"files": {"outputs_heldout.jsonl": sha(out)}}), encoding="utf-8")
    if manifest is not None:
        (rd / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return rd


def info(rid: str) -> dict[str, Any]:
    rd = mf.runs_dir() / rid
    return {"run": rid, "path": f"results/v3/runs/{rid}/outputs_heldout.jsonl",
            "sha256": sha(rd / "outputs_heldout.jsonl"), "seal_sha256": sha(rd / "seal.json")}


def gate_world(*, wr_cells: dict[str, Any] | None = None, base_record: dict[str, Any] | None = None,
               with_gate: bool = False, gate_source: dict[str, Any] | None = None) -> tuple[Any, dict[str, str]]:
    t, v = "e2e", "natural"
    ids = {"base": fx(t, v, "BASE"), "wr": fx(t, v, "WR"), "refl": ho(t, "1", v, "REFLECT"),
           "gate": ho(t, "1", v, GATE)}
    write_run(ids["base"], base_cells())
    wr = base_cells()
    wr["syn-0001::name"] = None                                   # the witnessed cell, cleared
    write_run(ids["wr"], wr if wr_cells is None else wr_cells,
              manifest={"base": info(ids["base"]) if base_record is None else base_record})
    jobs = [j for j in v3_jobs(("e2e",)) if j.id in (ids["base"], ids["wr"])]
    if with_gate:
        write_run(ids["refl"], base_cells())
        write_run(ids["gate"], wr, manifest={"base": info(ids["base"]), "source": gate_source or {
            "kind": "repair", "repair_source": "reflect", "base": info(ids["base"]), "wr": info(ids["wr"]),
            "reflect": info(ids["refl"])}})
        jobs += [j for j in v3_jobs(("e2e",)) if j.id in (dv(t, "1", v), ids["refl"], ids["gate"])]
    return make_ctx(jobs), ids


def test_a_repair_run_that_keeps_base_passes_the_gate(v3):
    write_items(v3)
    ctx, ids = gate_world(with_gate=True)
    got = mf.repair_gate(ctx)
    assert [g["run"] for g in got] == [ids["wr"], ids["gate"]]
    assert {(g["base"], g["cells"], g["witnessed"], g["changed"]) for g in got} == {(ids["base"], 16, 1, 1)}
    assert ctx.usable(ids["wr"]) and ctx.usable(ids["gate"])


@pytest.mark.parametrize("deviation", [None, "a stated deviation"])
def test_a_repair_run_made_from_another_base_is_refused(v3, deviation):
    write_items(v3)
    ctx, ids = gate_world()
    rec = info(ids["base"])
    (mf.runs_dir() / ids["wr"] / "manifest.json").write_text(json.dumps({"base": {**rec, "sha256": "0" * 64}}),
                                                            encoding="utf-8")
    ctx.deviation = deviation
    with pytest.raises(mf.Refused, match="was made from another BASE.*--deviation does not let it through"):
        mf.repair_gate(ctx)
    (mf.runs_dir() / ids["wr"] / "manifest.json").write_text(json.dumps({"base": {**rec, "seal_sha256": "x"}}),
                                                            encoding="utf-8")
    with pytest.raises(mf.Refused, match="another seal of its BASE run"):
        mf.repair_gate(ctx)
    (mf.runs_dir() / ids["wr"] / "manifest.json").write_text(json.dumps({}), encoding="utf-8")
    with pytest.raises(mf.Refused, match="records no sha256"):
        mf.repair_gate(ctx)


@pytest.mark.parametrize("deviation", [None, "a stated deviation"])
def test_a_repair_run_that_breaks_base_equality_is_refused_before_any_score(v3, monkeypatch, deviation):
    write_items(v3)
    wr = base_cells()
    wr["syn-0002::food"] = "Italian"                              # an unwitnessed cell changed
    ctx, ids = gate_world(wr_cells=wr)
    ctx.deviation = deviation

    def scored(*a: Any, **k: Any) -> Any:
        raise AssertionError("a score was computed before the BASE-equality gate")

    monkeypatch.setattr(mf, "Heldout", scored)
    monkeypatch.setattr(mf, "compute_pairs_v3", scored)
    for gold in (True, False):
        ctx.gold = gold
        with pytest.raises(mf.Refused, match="fails the BASE-equality check.*unwitnessed cell syn-0002::food"):
            mf.analyse_v3(ctx)
    wr = base_cells()
    del wr["syn-0002::near"]                                      # a BASE key missing
    write_run(ids["wr"], wr, manifest={"base": info(ids["base"])})
    with pytest.raises(mf.Refused, match="do not hold BASE's keys"):
        mf.repair_gate(ctx)


def test_a_reflectgate_run_derived_from_other_outputs_is_refused(v3):
    write_items(v3)
    ctx, ids = gate_world(with_gate=True)
    man = json.loads((mf.runs_dir() / ids["gate"] / "manifest.json").read_text(encoding="utf-8"))
    man["source"]["wr"]["sha256"] = "f" * 64
    (mf.runs_dir() / ids["gate"] / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(mf.Refused, match="derived from other wr outputs"):
        mf.repair_gate(ctx)


def test_a_repair_run_whose_source_is_unusable_is_left_out(v3):
    write_items(v3)
    ctx, ids = gate_world(with_gate=True)
    ctx.status[ids["refl"]] = {"status": "failed", "reason": "it failed", "usable": False}
    got = mf.repair_gate(ctx)
    assert [g["run"] for g in got] == [ids["wr"]]
    assert not ctx.usable(ids["gate"]) and ids["refl"] in ctx.why(ids["gate"])


# --------------------------------------------------------------------------- C3: the held-out stage seal

def test_repair_runs_must_be_in_the_heldout_seal_with_their_sources(v3):
    jobs = v3_jobs(("e2e",))
    dev = {"stage": "dev", "runs": {j.id: "x" for j in jobs if j.kind == "reflect"}}
    ctx = make_ctx(jobs, dev_seal=dev)
    hs: dict[str, str] = {}
    for j in jobs:
        rd = mf.runs_dir() / j.id
        rd.mkdir(parents=True)
        (rd / "seal.json").write_text(json.dumps({"run": j.id}), encoding="utf-8")
        ctx._verify[j.id] = []
        if j.kind != "reflect":
            hs[j.id] = sha(rd / "seal.json")
    for j in jobs:
        if j.kind == "heldout":
            (mf.runs_dir() / j.id / "manifest.json").write_text(json.dumps(
                {"source": {"seal_sha256": sha(mf.runs_dir() / j.source / "seal.json")}}), encoding="utf-8")
    wr, gate = ctx.by_id[fx("e2e", "natural", "WR")], ctx.by_id[ho("e2e", "1", "natural", GATE)]
    assert mf._run_problem(ctx, wr, hs) is None and mf._run_problem(ctx, gate, hs) is None
    late = {k: x for k, x in hs.items() if k != wr.id}                     # WR made after the held-out seal
    assert mf._run_problem(ctx, wr, late) == "not in the held-out stage seal"
    assert mf._run_problem(ctx, gate, late) == (f"its source run {wr.id} does not check: "
                                                "not in the held-out stage seal")
    other = {**hs, wr.id: "0" * 64}
    assert mf._run_problem(ctx, wr, other) == "its seal is not the one the held-out stage seal lists"
    no_base = {k: x for k, x in hs.items() if k != fx("e2e", "natural", "BASE")}
    assert "not in the held-out stage seal" in mf._run_problem(ctx, wr, no_base)
    refl = ho("e2e", "1", "natural", "REFLECT")                            # REFLECT made from another dev run
    (mf.runs_dir() / refl / "manifest.json").write_text(json.dumps({"source": {"seal_sha256": "0" * 64}}),
                                                         encoding="utf-8")
    p = mf._run_problem(ctx, gate, hs)
    assert p.startswith(f"its source run {refl} does not check: its manifest names another seal of its dev run")


def sealed(ctx: Any, jobs: list[Any]) -> dict[str, str]:
    """Each job's run sealed and checking (no seal.verify_run), each held-out REFLECT run's manifest naming its dev
    run's seal; returns the held-out stage seal's runs (every job but the dev runs)."""
    hs: dict[str, str] = {}
    for j in jobs:
        rd = mf.runs_dir() / j.id
        rd.mkdir(parents=True)
        (rd / "seal.json").write_text(json.dumps({"run": j.id}), encoding="utf-8")
        ctx._verify[j.id] = []
        if j.kind != "reflect":
            hs[j.id] = sha(rd / "seal.json")
    for j in jobs:
        if j.kind == "heldout":
            (mf.runs_dir() / j.id / "manifest.json").write_text(json.dumps(
                {"source": {"seal_sha256": sha(mf.runs_dir() / j.source / "seal.json")}}), encoding="utf-8")
    return hs


def test_a_reflect_dev_run_outside_the_dev_seal_leaves_its_heldout_and_gate_runs_out(v3):
    jobs = v3_jobs(("e2e",))
    late = dv("e2e", "2", "planted")                                       # the one dev run the dev seal leaves out
    dev = {"stage": "dev", "runs": {j.id: "x" for j in jobs if j.kind == "reflect" and j.id != late}}
    ctx = make_ctx(jobs, dev_seal=dev)
    hs = sealed(ctx, jobs)
    ctx.heldout_seal, ctx.queue_jobs = {"stage": "heldout", "runs": hs}, {j.id: {"status": "done"} for j in jobs}
    refl, gate = ho("e2e", "2", "planted", "REFLECT"), ho("e2e", "2", "planted", GATE)
    want = f"its dev run {late}: not in the dev stage seal"
    assert mf._run_problem(ctx, ctx.by_id[refl], hs) == want
    assert mf._run_problem(ctx, ctx.by_id[gate], hs) == f"its source run {refl} does not check: {want}"
    mf.coverage_status(ctx)
    for rid in (refl, gate):
        assert not ctx.usable(rid) and "not in the dev stage seal" in ctx.why(rid)
    others = [j.id for j in jobs if j.kind != "reflect" and j.id not in (refl, gate)]
    assert len(others) == 10 and all(ctx.usable(rid) for rid in others)


# --------------------------------------------------------------------------- C5: REFLECT's rounds budget

def test_reflect_budget_reads_the_rounds_budget(v3):
    jobs = [j for j in v3_jobs(("e2e",)) if j.kind == "reflect"][:3]
    ctx = make_ctx(jobs)
    caps = {"task_calls": 90, "critic_calls": 30, "total": 120, "source": "rounds", "rounds": 3}
    plan = [({"budget": caps, "budget_from": "rounds"}, {"task_calls": 50, "critic_calls": 10}, "rounds"),
            ({"budget": caps, "budget_from": "rounds"}, {"task_calls": 100, "critic_calls": 30}, "budget"),
            ({"budget": caps, "budget_from": "e2e.fold1.natural.CR"}, {"task_calls": 1, "critic_calls": 1}, "rounds")]
    for j, (nj, spent, stop) in zip(jobs, plan):
        rd = mf.runs_dir() / j.id
        rd.mkdir(parents=True)
        (rd / "night.json").write_text(json.dumps(nj), encoding="utf-8")
        (rd / "reflect.json").write_text(json.dumps({"spent": spent, "rounds": 3, "stop": stop,
                                                     "floor_applied": False}), encoding="utf-8")
    vals = mf.Values()
    doc = mf.reflect_budget(ctx, vals, [])
    rows = {r["run"]: r for r in doc["rows"]}
    a, b, c = (rows[j.id] for j in jobs)
    assert a["budget_from"] == "rounds" and a["budget"]["total"] == 120 and a["over_budget"] is False
    assert (a["rounds"], a["stop"], a["stopped_on_budget"]) == (3, "rounds", False)
    assert b["over_budget"] is True and b["excess"]["total"] == 10 and b["stopped_on_budget"] is True
    assert c["reason"].endswith("not the rounds budget of study v3")
    assert vals.raw["R_REFLECT_BUDGET_RUNS_N"] == 2 and vals.raw["R_REFLECT_BUDGET_STOPS_N"] == 1
    assert vals.raw["R_REFLECT_OVER_BUDGET_N"] == 1


# --------------------------------------------------------------------------- descriptive rows

def test_scores_of_the_four_conditions(v3):
    jobs = v3_jobs(("banking77",))
    ctx = make_ctx(jobs)
    vals = mf.Values()
    doc = mf.compute_scores(ctx, FakeHeldout(ctx, world_scores(jobs)), vals)
    assert vals.raw["R_BANKING77_NAT_BASE_SCORE"] == pytest.approx(0.5)
    assert vals.raw["R_BANKING77_NAT_WR_SCORE"] == pytest.approx(0.7)
    assert vals.raw["R_BANKING77_PLA_REFLECT_SCORE"] == pytest.approx(0.5)
    assert vals.raw["R_BANKING77_PLA_REFLECTGATE_SCORE"] == pytest.approx(0.7)
    pooled = [r for r in doc["rows"] if r["condition"] == GATE and r["fold"] == "pooled"]
    assert len(pooled) == 2 and all(r["complete"] for r in pooled)


def test_the_e2e_row_without_meaning_representations_of_v1_or_v2(v3, monkeypatch):
    ids = ids_of("e2e")
    monkeypatch.setattr(mf, "cluster_map", lambda ctx, task, got: {i: "mr:" + i for i in got})
    seen: list[str] = []

    def prior(task: str, study: str) -> tuple[set[str], dict[str, Any]]:
        seen.append(study)
        return ({"mr:" + i for i in ids[:3]} if study == "v1" else {"mr:" + ids[3], "mr:elsewhere"}), {"study": study}

    monkeypatch.setattr(mf, "prior_split_mrs", prior)
    ctx, H = world()
    vals = mf.Values()
    doc, _ = mf.compute_pairs_v3(ctx, H, vals)
    mr = doc["mr_sensitivity"]
    assert seen == ["v1", "v2"] and (mr["shared"], mr["items"], mr["prior_mrs"]) == (4, 20, 5)
    assert [r["n"] for r in mr["rows"]] == [16, 16]
    assert vals.raw["R_E2E_MR_SHARED_K"] == 4 and vals.raw["R_E2E_NAT_WR_BASE_NEWMR_N"] == 16
    assert vals.raw["R_MR_CLAIMS_CHANGED"] == 0


def test_prior_split_mrs_reads_every_opened_split_of_each_study(v3, monkeypatch):
    reads: list[tuple[str, str, str]] = []
    for name, splits in (("splits.json", ("smoke", "room", "fold1", "fold2", "fold3", "heldout")),
                         ("splits_v2.json", ("smoke", "fold1", "fold2", "heldout"))):
        doc = {"tasks": {"e2e": {"splits": {s: [f"{name}:{s}"] for s in splits}}}}
        (v3 / "data").mkdir(exist_ok=True)
        (v3 / "data" / name).write_text(json.dumps(doc), encoding="utf-8")
    monkeypatch.setattr(reference, "opening_ids", lambda task, kind, **k: [f"{config.STUDY}:{kind}"])

    def load(task: str, got: Any, *, kind: str) -> dict[str, Any]:
        reads.append((config.STUDY, config.SPLITS_FILE, kind))
        return {i: {"mr": i} for i in got}

    monkeypatch.setattr(reference, "load_reference", load)
    v1, rec1 = mf.prior_split_mrs("e2e", "v1")
    v2, rec2 = mf.prior_split_mrs("e2e", "v2")
    assert reads == [("v1", "splits.json", "room"), ("v1", "splits.json", "dev"), ("v1", "splits.json", "heldout"),
                     ("v2", "splits_v2.json", "dev"), ("v2", "splits_v2.json", "heldout")]
    assert len(v1) == 3 and len(v2) == 2 and config.STUDY == "v3"
    assert rec1["not_read"] == ["smoke"] and rec2["not_read"] == ["smoke"]
    assert rec1["read"]["dev"]["splits"] == ["fold1", "fold2", "fold3"]


def test_the_cord_row_without_near_duplicate_receipts(v3, quiet):
    near = ids_of("cord")[:2] + ["cor-not-held-out"]
    (v3 / "tasks" / "v3" / "cord_neardup.json").write_text(json.dumps(
        {"task": "cord", "near_duplicates": [{"id": i} for i in near]}), encoding="utf-8")
    ctx, H = world()
    vals = mf.Values()
    doc, _ = mf.compute_pairs_v3(ctx, H, vals)
    nd = doc["cord_neardup"]
    assert (nd["listed"], nd["items"], nd["left_out"]) == (3, 84, ids_of("cord")[:2])
    assert [r["n"] for r in nd["rows"]] == [82, 82] and all(r["family"] == "descriptive" for r in nd["rows"])
    assert vals.raw["R_CORD_NEARDUP_K"] == 2 and vals.raw["R_CORD_PLA_WR_BASE_NONEAR_N"] == 82
    assert vals.raw["R_NEARDUP_CLAIMS_CHANGED"] == 0
    (v3 / "tasks" / "v3" / "cord_neardup.json").unlink()
    doc, _ = mf.compute_pairs_v3(ctx, H, mf.Values())
    assert doc["cord_neardup"]["reason"].endswith("does not read as the cord near-duplicate list")


def test_funnels_of_wr_and_reflectgate(v3):
    jobs = [j for j in v3_jobs(("cord",)) if j.kind in ("repair_fixed", "reflectgate")]
    ctx = make_ctx(jobs, bad={fx("cord", "planted", "WR"): "it failed"})
    wr, gate = fx("cord", "natural", "WR"), ho("cord", "2", "natural", GATE)
    for rid, doc in ((wr, {"witnessed": 9, "by_kind": {"code": 4, "relation": 5}, "outcomes": {
            "cleared": 2, "derived": 5, "kept": 1, "still_fires": 1}, "calls": 3, "changed": 8,
            "errors_in_outputs": 0}), (gate, {"witnessed": 9, "outcomes": {"reflect": 6, "fallback": 3}})):
        (mf.runs_dir() / rid).mkdir(parents=True)
        (mf.runs_dir() / rid / "funnel.json").write_text(json.dumps({"format": mf.repair.FUNNEL_FORMAT, **doc}),
                                                         encoding="utf-8")
    vals = mf.Values()
    out = mf.compute_funnels_v3(ctx, vals)
    assert vals.raw["R_CORD_NAT_WR_WITNESSED"] == 9 and vals.raw["R_CORD_NAT_WR_RELATION"] == 5
    assert vals.raw["R_CORD_NAT_WR_LEXICAL"] == 0 and vals.raw["R_CORD_NAT_WR_REFUSED"] == 1
    assert vals.raw["R_CORD_NAT_WR_DERIVED"] == 5 and vals.raw["R_CORD_NAT_WR_CALLS"] == 3
    assert vals.raw["R_CORD_NAT_REFLECTGATE_F2_FROM_REFLECT"] == 6
    assert vals.raw["R_CORD_NAT_REFLECTGATE_F2_FALLBACK"] == 3
    assert vals.raw["R_CORD_PLA_WR_WITNESSED"] is None and "it failed" in vals.why["R_CORD_PLA_WR_WITNESSED"]
    assert {x["job"] for x in out["left_out"]} >= {fx("cord", "planted", "WR"), ho("cord", "1", "natural", GATE)}


def test_every_family_key_is_declared_by_the_skeleton(v3, quiet):
    ctx, H = world()
    declared = mf.Values()
    mf.declare_skeleton_v3(ctx, declared, "not run")
    vals = mf.Values()
    mf.compute_pairs_v3(ctx, H, vals)
    fam = [k for k in vals.raw if re.match(r"^R_[A-Z0-9]+_(NAT|PLA)_WR_(BASE|REFLECT|REFLECTGATE)_", k)]
    assert len(fam) > 24 and set(fam) <= set(declared.raw)
    assert sum(k.endswith("_PHOLM") for k in fam) == 24


def test_values_json_has_no_r0_second_or_critic_key(v3):
    ctx = make_ctx(v3_jobs())
    (mf.runs_dir() / "A0").mkdir(parents=True)
    (mf.runs_dir() / "A0" / "manifest.json").write_text(json.dumps(
        {"r0": {"calls": 40, "errors": 0, "flips_raw": 2, "flips_parsed": 1}}), encoding="utf-8")
    vals = mf.Values()
    mf.declare_skeleton_v3(ctx, vals, "not run")
    mf.compute_r0(ctx, vals)
    mf.omit_unplanned(ctx, vals)
    out = mf.assemble(ctx, {}, vals, mf.V3_OUTPUTS)
    shown, meta = out["values"], out["values_meta"]
    why = "study v3 makes no second read and no R0 judge repeats (its block A1 runs critiques only)"
    for base in ("R_R0_CRITIC", "R_R0_SECOND"):
        for suf in ("K", "N", "PCT"):
            key = f"{base}_{suf}"
            assert key not in shown and key not in meta["left_out"] and meta["absent"][key] == why, key
    assert not [k for k in shown if k.startswith(("R_R0_CRITIC_", "R_R0_SECOND_"))]
    assert (shown["R_R0_TASK_K"], shown["R_R0_TASK_N"]) == ("2", "40")           # the task's R0 stays
    assert not [k for k in meta["absent"] if k.startswith(("R_R0_TASK_", "R_R0_TASKPARSED_"))]


class FieldHeldout(FakeHeldout):
    """FakeHeldout with field scores given by the test."""

    def __init__(self, ctx: Any, scores: dict[str, dict[str, float]],
                 fields: dict[tuple[str, str], dict[str, float]]) -> None:
        super().__init__(ctx, scores)
        self.fields = fields

    def field(self, rid: str, name: str) -> dict[str, float] | None:
        return dict(self.fields[(rid, name)]) if self.ctx.usable(rid) and (rid, name) in self.fields else None


def test_restoration_per_cause_from_the_v3_registry(v3):
    planted.REGISTRY_FILE = config.PLANTED_REGISTRY
    reg = planted.load_registry()
    # the dropped spares back in: a second e2e cause whose field has no scores, and two causes of one field
    reg["by_cause"].update({c["cause"]: c for c in reg["causes"] if c["cause"] in ("E2E-3C-s", "B77-3A2-s", "B77-3B-s")})
    jobs = v3_jobs(("e2e",))
    ctx = make_ctx(jobs, registry=reg)
    ids = ["e1", "e2", "e3", "e4"]
    fs = {(fx("e2e", "planted", "BASE"), "customerRating"): {i: 0.0 for i in ids},
          (fx("e2e", "natural", "BASE"), "customerRating"): {i: 1.0 for i in ids},
          (fx("e2e", "planted", "WR"), "customerRating"): {i: 1.0 for i in ids}}
    for f, (refl, gate) in zip(FOLDS, ((0.5, 0.75), (0.5, 0.25))):
        fs[(ho("e2e", f, "planted", "REFLECT"), "customerRating")] = {i: refl for i in ids}
        fs[(ho("e2e", f, "planted", GATE), "customerRating")] = {i: gate for i in ids}
    vals = mf.Values()
    doc = mf.compute_planted_v3(ctx, FieldHeldout(ctx, {}, fs), vals)
    rows = {(r["cause"], r["condition"]): r for r in doc["rows"]}
    assert {c for c, _ in rows} == set(reg["by_cause"])
    assert rows[("E2E-3A", "WR")]["restoration"] == pytest.approx(1.0)
    assert rows[("E2E-3A", "REFLECT")]["restoration"] == pytest.approx(0.5)
    assert rows[("E2E-3A", GATE)]["restoration"] == pytest.approx(0.5) and rows[("E2E-3A", GATE)]["folds"] == ["1", "2"]
    assert vals.raw["R_REST_E2E_3A_WR"] == pytest.approx(1.0)
    assert vals.raw["R_REST_E2E_3A_REFLECTGATE"] == pytest.approx(0.5)
    assert vals.raw["R_REST_PLOTTED_N"] == 1
    e = rows[("E2E-3A", "WR")]
    assert (e["probed_with_v2_gold"], e["known_clear_fixable"], e["cr_may_act"]) == (True, True, True)
    assert rows[("E2E-3C-s", "WR")]["restoration"] is None and rows[("E2E-3C-s", "WR")]["reason"]
    assert rows[("B77-3B-s", "WR")]["reason"] == "not planned"
    assert rows[("B77-3A2-s", "WR")]["causes_in_group"] == ["B77-3A2-s", "B77-3B-s"]
    assert set(doc["probed_with_v2_gold"]) == set(reg["by_cause"]) - {"B77-3B-s"}
    assert set(doc["known_clear_fixable"]) == {"E2E-3A", "CORD-3B"}


def test_wr_without_the_lexical_witness_is_derived_with_no_call(v3, monkeypatch):
    write_items(v3)
    t, v = "e2e", "natural"
    base_id, wr_id = fx(t, v, "BASE"), fx(t, v, "WR")
    base = base_cells()
    base.update({"syn-0001::eatType": "pub", "syn-0002::customerRating": "5", "syn-0002::area": "city centre"})
    write_run(base_id, base)
    write_run(wr_id, {k: None for k in base}, manifest={"base": info(base_id)})   # every witnessed cell cleared
    jobs = [j for j in v3_jobs((t,)) if j.id in (base_id, wr_id)]
    ctx = make_ctx(jobs)

    class GoldHeldout(FakeHeldout):
        def gold(self, rid: str) -> dict[str, Any] | None:
            return {"synthetic": True} if self.ctx.usable(rid) else None

    def score_run(task: Any, outputs: dict[str, dict[str, Any]], gold: Any) -> dict[str, Any]:
        assert gold == {"synthetic": True}
        return {"items": {i: sum(is_empty(x) for x in row.values()) / len(row) for i, row in outputs.items()}}

    monkeypatch.setattr(mf.score, "score_run", score_run)
    H = GoldHeldout(ctx, {base_id: {"syn-0001": 0.75, "syn-0002": 0.75}, wr_id: {"syn-0001": 1.0, "syn-0002": 1.0}})
    vals = mf.Values()
    doc = mf.wr_without_lexical(ctx, H, vals)
    row = next(r for r in doc["rows"] if r["task"] == t)
    assert row["cells_restored"] == 2 and row["label"] == "WR without the lexical witness"
    assert (row["n"], row["mean_diff"], row["helped"], row["hurt"]) == (2, pytest.approx(0.125), 2, 0)
    assert vals.raw["R_E2E_NAT_WRNOLEX_BASE_DIFF"] == pytest.approx(0.125)
    assert doc["role"] == "descriptive" and row["family"] == "descriptive"
