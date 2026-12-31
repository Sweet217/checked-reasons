"""The night runner under study v3: the queue's blocks, order and dependencies (S, A0, A1, H0, H, G and the seals),
no squad2, no placebo pass and no second reads, the refusals study v3 shares with v2 (after_v1), the refusal of a
conditions file that moves a place setting, REFLECT's rounds budget (exact caps, and a stubbed 3-round REFLECT on
each real task spec at v3's dev sizes that never stops on "budget"), the WR held-out runner on a sealed BASE run,
REFLECT-gate's sealed inputs, the refusal of every held-out kind once the held-out stage is sealed or its gold is
open, a whole synthetic 3-task queue through both stage seals, and the pilot (scripts/pilot_v3.py) on stubs.

Every test sets study v3 itself (`use_study`). No test calls a model or the gateway, and no test reads the gold or
the inputs of a v3 dev-fold or held-out id: items are synthetic, and data/splits_v3.json is read for its ids only.
"""
from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from checked_reasons import conditions, config, critic, evidence, llm, prompts, reflect, repair, studytask
from checked_reasons.types import CallMeta, Critique, Item, encode_value, key_str
from cr_eval import reference

from eval_tree import REPO, load_script
from test_study_v2 import use_study

night_mod = load_script("run_night")
seal_mod = load_script("seal")
passes_mod = load_script("run_task_passes")
judges_mod = load_script("run_judges")
pilot = load_script("pilot_v3")

TASKS = ("e2e", "banking77", "cord")
VARIANTS = ("natural", "planted")
PLANTED_TASKS = ("e2e", "cord")           # banking77 has no planted variant in v3 (config.PLANTED_TASKS)
TV = [(t, v) for t in ("e2e", "banking77", "cord") for v in VARIANTS if v == "natural" or t in PLANTED_TASKS]
FOLDS = ("fold1", "fold2")
DEV_SIZES = {"e2e": 72, "banking77": 120, "cord": 72}
RECEIPT = "NASI GORENG 1 45,000\nSUBTOTAL 45,000\nTOTAL 45,000\nCASH 50,000\nCHANGE 5,000"


@pytest.fixture
def v3(monkeypatch):
    use_study(monkeypatch, "v3")
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    monkeypatch.setattr(config, "DATA_DIR", REPO / "data")
    return night_mod.load_study_conditions(REPO / "tasks" / "conditions_v3.json")


def _digest(rows) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


class Synthetic:
    """A real task spec whose items are synthetic: `items(split)` gives only the splits it was handed (so a test
    that reached another split fails), everything else is the real task's."""

    def __init__(self, task, splits):
        self._task = task
        self._splits = {k: list(v) for k, v in splits.items()}

    def __getattr__(self, name):
        return getattr(self._task, name)

    def items(self, split):
        assert split in self._splits, f"split {split} read"
        return list(self._splits[split])

    def item(self, item_id):
        return next(i for its in self._splits.values() for i in its if i.id == item_id)


def synthetic_items(task, n, prefix="x", text=None):
    return [Item(id=f"{prefix}{i:03d}", parts={p: text or f"synthetic {p} {i}" for p in task.parts},
                 evidence_parts=task.evidence_parts) for i in range(n)]


def night(conds, **kw):
    return night_mod.Night(night_id="t", gateway="http://127.0.0.1:9", conds=conds, log=lambda s: None, **kw)


# --------------------------------------------------------------------------- the queue

def test_v3_queue_blocks_order_and_dependencies(v3):
    jobs = night_mod.plan(v3)
    ids = [j.id for j in jobs]
    by_id = {j.id: j for j in jobs}
    assert len(ids) == len(set(ids)) == 3 + 5 + 5 + 10 + 10 + 10 + 3 == 46
    assert not any("banking77" in i and "planted" in i for i in ids)
    assert ids[:3] == ["smoke", "A0", "A1"] and ids[-3:] == ["dev_seal", "dev_opening", "heldout_seal"]
    assert [j.block for j in jobs] == (["S", "A0", "A1"] + ["H0"] * 5 + ["H"] * 25 + ["G"] * 10 + ["seal"] * 3)
    assert not any("squad2" in i or "PLACEBO" in i or ".CR" in i for i in ids)
    assert {j.kind for j in jobs} == {"smoke", "passes", "judges", "fixed", "repair_fixed", "reflect", "heldout",
                                      "reflectgate", "seal_dev", "open_dev", "seal_heldout"}
    # S, A0 and A1: no placebo pass anywhere, critiques only in A1
    s, a0, a1 = jobs[:3]
    assert s.kind == "smoke" and s.passes == ("smoke",) and s.depends == () and s.no_placebo
    assert a0.passes == ("dev", "r0") and a0.depends == ("smoke",) and a0.no_placebo and not a0.no_second
    assert a1.kind == "judges" and a1.depends == ("A0",) and a1.no_placebo and a1.no_second
    assert s.tasks == a0.tasks == a1.tasks == TASKS
    # H0: BASE natural and planted per task, held-out, after the smoke
    base = jobs[3:8]
    assert [j.id for j in base] == [f"{t}.heldout.{v}.BASE" for t, v in TV]
    assert all(j.kind == "fixed" and j.condition == "BASE" and j.depends == ("smoke",) for j in base)
    # H: WR first (fold-free, on its BASE run), then REFLECT on each dev fold (after A1), then its held-out runs
    wr = jobs[8:13]
    assert [j.id for j in wr] == [f"{t}.heldout.{v}.WR" for t, v in TV]
    assert all(j.kind == "repair_fixed" and j.condition == "WR" and not j.fold for j in wr)
    assert all(j.source == j.id.replace(".WR", ".BASE") and j.depends == (j.source,) for j in wr)
    dev = jobs[13:23]
    assert [j.id for j in dev] == [f"{t}.{f}.{v}.REFLECT" for f in FOLDS for t, v in TV]
    assert all(j.kind == "reflect" and j.depends == ("A1",) and not j.source for j in dev)
    held = jobs[23:33]
    assert [j.id for j in held] == [j.id + ".heldout" for j in dev]
    assert all(j.kind == "heldout" and j.source == j.id.removesuffix(".heldout") and j.depends == (j.source,)
               for j in held)
    # G: REFLECT-gate, derived from the REFLECT held-out run, WR and BASE of the same task and variant
    gate = jobs[33:43]
    assert [j.id for j in gate] == [f"{t}.{f}.{v}.REFLECT-gate.heldout" for f in FOLDS for t, v in TV]
    for g in gate:
        t, f, v = g.id.split(".")[:3]
        assert g.kind == "reflectgate" and g.fold == f and g.source == f"{t}.{f}.{v}.REFLECT.heldout"
        assert g.depends == (g.source, f"{t}.heldout.{v}.WR", f"{t}.heldout.{v}.BASE")
    # every dependency comes earlier in the queue
    for j in jobs:
        assert all(ids.index(d) < ids.index(j.id) for d in j.depends), j.id
    assert by_id["dev_opening"].depends == ("dev_seal",)


def test_v3_seal_lists_and_the_plan_printout(v3):
    pre = night_mod.preregistered(v3)
    expect = night_mod.expected_heldout(pre)
    assert len(expect) == 30 and not any("squad2" in r for r in expect)
    assert sum(r.endswith(".WR") for r in expect) == 5 and sum(".REFLECT-gate." in r for r in expect) == 10
    assert sum(r.endswith(".BASE") for r in expect) == 5 and sum(r.endswith(".REFLECT.heldout") for r in expect) == 10
    assert night_mod.main_tier_dev_runs(pre) == [f"{t}.{f}.{v}.REFLECT" for f in FOLDS for t, v in TV]
    lines: list[str] = []
    assert night_mod.main(["--plan"], log=lines.append) == 0
    assert any("46 jobs" in line and "expects 30" in line and "waits for 10" in line for line in lines), lines
    assert any("budget of 3 rounds" in line for line in lines)
    assert any("repairs cord.heldout.planted.BASE" in line for line in lines)


def test_v3_plan_refuses_squad2_and_a_condition_it_cannot_run(v3):
    with pytest.raises(ValueError, match="squad2"):
        night_mod.plan(v3, tasks=["e2e", "squad2"])
    bad = dict(v3)
    bad["WR"] = dataclasses.replace(v3["WR"], overrides={**v3["WR"].overrides, "REPAIR_SOURCE": "reflect"})
    with pytest.raises(ValueError):
        night_mod.plan(bad)
    lines: list[str] = []
    assert night_mod.main(["--plan", "--tasks", "squad2"], log=lines.append) == 2
    assert any(line.startswith("refused:") and "squad2" in line for line in lines), lines


def test_v1_and_v2_queues_are_unchanged(monkeypatch):
    """The v1 and v2 queues, held-out lists and main-tier dev lists are the ones the runner made before v3 (the
    digests of their job records, computed with the v2 runner on an empty results root)."""
    want = {
        "v1": ("conditions.json", "0222aa97bf51c03299ecffb65753a3ccc053dadf4e46b349491d31ab47647eea",
               "9bbe20642192feeb34fc8ade8c24fafa9069fcb01899fedf88dd349668c06f96",
               "08b1587c9ac53bf91a7ce435912b841259249412cae3dc33898e68cccf0db151",
               "d7d33bbceb0fc96c0ae026acea35126b0ce6c0248db9deccf77227e85abc7ceb",
               "af7be34da4994d5cd3622a0558e3e8e48888355818461d7dfb994ec71d0a71cf"),
        "v2": ("conditions_v2.json", "869beee40f11981c2e02d1047c2a5387d902e12129f49d5f2d12384e5aff6036",
               "869beee40f11981c2e02d1047c2a5387d902e12129f49d5f2d12384e5aff6036",
               "869beee40f11981c2e02d1047c2a5387d902e12129f49d5f2d12384e5aff6036",
               "a6fade50d104ede0837b0ccd525c57cae65df9459029a7cf8c75e6672e8e4c5d",
               "111b8ce4a4454ced76a8aea3da5474574c04ae00a673a0c7265e61db5d02d3d3"),
    }
    for study, (cfile, p123, p123d2, p1, expected, main_dev) in want.items():
        use_study(monkeypatch, study)
        conds = conditions.load_conditions(REPO / "tasks" / cfile)
        assert _digest([j.to_dict() for j in night_mod.plan(conds, tiers=(1, 2, 3))]) == p123, study
        assert _digest([j.to_dict() for j in night_mod.plan(conds, tiers=(1, 2, 3), d_tier2=True)]) == p123d2
        assert _digest([j.to_dict() for j in night_mod.plan(conds, tiers=(1,))]) == p1, study
        pre = night_mod.preregistered(conds)
        assert _digest(night_mod.expected_heldout(pre)) == expected, study
        assert _digest(night_mod.main_tier_dev_runs(pre)) == main_dev, study
        assert not any(j.no_placebo or j.no_second for j in night_mod.plan(conds, tiers=(1, 2, 3)))


def test_a_synthetic_three_task_queue_reaches_both_seals(v3, monkeypatch):
    """Every run of the v3 queue as a finished, sealed run folder (stubbed runners, no call): the dev seal holds
    the 10 REFLECT dev runs and the held-out seal the 30 held-out runs of e2e, banking77 and cord."""
    jobs = night_mod.plan(v3)
    pre = night_mod.preregistered(v3)
    nt = night(v3, expect_heldout=night_mod.expected_heldout(pre), main_dev=night_mod.main_tier_dev_runs(pre))
    ran: list[str] = []

    def fake_run(job, nt_):
        d = nt_.runs_dir / job.id
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"run_id": job.id, "task": job.task,
                                                     "config_sha256": "0" * 64}), encoding="utf-8")
        (d / "prompt_final.json").write_text(json.dumps({"system": "x"}), encoding="utf-8")
        if job.kind in night_mod.HELDOUT_KINDS:
            (d / "outputs_heldout.jsonl").write_text("", encoding="utf-8")
        ran.append(job.id)
        return night_mod._seal(job, nt_)

    def no_run(job, nt_, *a):
        ran.append(job.id)
        return {}

    runners = dict(night_mod.RUNNERS)
    for kind in ("fixed", "repair_fixed", "reflect", "heldout", "reflectgate"):
        runners[kind] = fake_run
    for kind in ("smoke", "passes", "judges"):
        runners[kind] = no_run
    monkeypatch.setattr(night_mod, "RUNNERS", runners)
    monkeypatch.setattr(night_mod, "STAGE_RUNNERS", {**night_mod.STAGE_RUNNERS, "open_dev": no_run})
    state = night_mod.run_queue(jobs, nt)
    assert state["counts"] == {"done": 46}, state["counts"]
    assert ran == [j.id for j in jobs if j.kind not in ("seal_dev", "seal_heldout")]
    dev = json.loads(seal_mod.stage_path("dev").read_text(encoding="utf-8"))
    held = json.loads(seal_mod.stage_path("heldout").read_text(encoding="utf-8"))
    dev_runs = [r if isinstance(r, str) else r.get("run_id") for r in dev["runs"]]
    held_runs = [r if isinstance(r, str) else r.get("run_id") for r in held["runs"]]
    assert sorted(dev_runs) == sorted(nt.main_dev) and len(dev_runs) == 10
    assert sorted(held_runs) == sorted(nt.expect_heldout) and len(held_runs) == 30
    assert {r.split(".")[0] for r in held_runs} == set(TASKS)


# --------------------------------------------------------------------------- no placebo, no second reads

def test_no_placebo_pass_and_no_second_read_in_v3(v3, monkeypatch):
    jobs = {j.id: j for j in night_mod.plan(v3)}
    for jid in ("smoke", "A0"):
        got = night_mod._task_passes(jobs[jid])
        assert got and not any(p.version == "placebo" for p in got), jid
    assert {p.split for p in night_mod._task_passes(jobs["A0"])} == {"fold1", "fold2"}
    for block, folds in (("smoke", []), ("dev", [1, 2]), ("heldout", [])):           # no planted pass of banking77
        got = {(p.task, p.variant) for p in passes_mod.plan([block], list(TASKS), folds, placebo=False)}
        assert got == set(TV), block
    assert len(passes_mod.plan(["dev"], list(TASKS), [1, 2], placebo=False)) == 10
    seen: list[list[str]] = []
    monkeypatch.setattr(passes_mod, "main", lambda argv, log=None: seen.append(list(argv)) or 0)
    monkeypatch.setattr(night_mod, "stale_passes", lambda job, nt_: [])
    nt = night(v3)
    night_mod.run_passes(jobs["A0"], nt)
    assert "--no-placebo" in seen[0] and seen[0][seen[0].index("--blocks") + 1:][:3] == ["dev", "r0", "--tasks"]
    calls: list[dict] = []
    monkeypatch.setattr(judges_mod, "run", lambda tasks, **kw: calls.append(kw) or {"finished": "now"})
    night_mod.run_judge_block(jobs["A1"], nt)
    assert calls[0]["placebo"] is False and calls[0]["second_reads"] is False
    assert calls[0]["r0_critic_n"] == 0 and calls[0]["r0_second_n"] == 0
    # v2's A1 passes neither setting, so its judges run as before
    use_study(monkeypatch, "v2")
    assert len(passes_mod.plan(["dev"], list(TASKS), [1, 2])) == 24                 # and so do its task passes
    assert len(passes_mod.plan(["dev"], list(TASKS), [1, 2], placebo=False)) == 12
    a1 = next(j for j in night_mod.plan(conditions.load_conditions(REPO / "tasks" / "conditions_v2.json"))
              if j.id == "A1")
    calls.clear()
    night_mod.run_judge_block(a1, nt)
    assert "placebo" not in calls[0] and "second_reads" not in calls[0] and calls[0]["r0_critic_n"] > 0


# --------------------------------------------------------------------------- refusals shared with v2

def test_v3_refuses_what_v2_refuses(v3, monkeypatch, tmp_path):
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: pytest.fail("the queue ran"))
    for argv in (["--tiers", "1", "2"], ["--tiers", "3"], ["--d-tier2"]):
        lines: list[str] = []
        assert night_mod.main(argv + ["--plan"], log=lines.append) == 2
        assert any("study v3 plans tier 1 only" in line for line in lines), lines
    args = ["--no-caffeinate", "--no-health-check", "--no-freeze-check", "--stop-at", "none", "--night", "n",
            "--gateway", "http://127.0.0.1:9"]
    for extra, why in ((["--blocks"], "--blocks names no block"),
                       (["--call-log", str(tmp_path / "other.jsonl")], "(no --call-log)"),
                       (["--only"], "--only names no job")):
        for mode in ([], ["--plan"]):
            lines = []
            assert night_mod.main(args + extra + mode, log=lines.append) == 2
            assert any(line.startswith("refused:") and why in line for line in lines), (extra, lines)
    lines = []
    assert night_mod.main(["--plan", "--blocks", "B"], log=lines.append) == 2
    assert any("no block B" in line for line in lines)
    # no room gate: every natural arm runs, whatever a room_gate.json says
    gate = Path(config.RESULTS_DIR) / "room_gate.json"
    gate.parent.mkdir(parents=True, exist_ok=True)
    gate.write_text(json.dumps({"natural_arm": {t: False for t in TASKS}}), encoding="utf-8")
    lines = []
    assert night_mod.main(["--plan"], log=lines.append) == 0
    assert any("has no room gate" in line for line in lines) and not any("natural arm closed" in x for x in lines)
    # the analysis record and the gateway's start record
    lines = []
    assert night_mod.main(args + ["--only", "A0"], log=lines.append) == 2
    assert ("refused: no analysis record (results/v3/frozen/analysis.json): make it before any run "
            "(docs/V3-RUNBOOK.md)") in lines
    problems = night_mod.gateway_log_problems("http://127.0.0.1:8100")
    assert problems == ["no start record of the experiment gateway (results/v3/run/gateway8100.json): start it "
                        "with CR_STUDY=v3 sh scripts/gateway_experiment_v3.sh (docs/V3-RUNBOOK.md)"]
    rec = Path(config.FROZEN_DIR) / night_mod.ANALYSIS_RECORD
    rec.parent.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({"study": "v3", "freeze_contents": {}}), encoding="utf-8")
    monkeypatch.setattr(night_mod, "healthy", lambda u, timeout=5.0: True)
    lines = []
    health = [a for a in args if a != "--no-health-check"]
    assert night_mod.main(health + ["--only", "A0"], log=lines.append) == 2
    assert any("no start record" in line and "gateway_experiment_v3.sh" in line for line in lines), lines


def test_a_conditions_file_that_moves_a_place_is_refused(v3, tmp_path):
    doc = json.loads((REPO / "tasks" / "conditions_v3.json").read_text(encoding="utf-8"))
    for name, value in (("STUDY_TASKS", ["e2e", "banking77", "cord", "squad2"]), ("RESULTS_PLACE", "results/v2"),
                        ("PLANTED_PROMPTS", ""), ("REPAIR_RELATIONS", "")):
        d = json.loads(json.dumps(doc))
        next(c for c in d["conditions"] if c["id"] == "WR").setdefault("overrides", {})[name] = value
        path = tmp_path / f"conditions_{name}.json"
        path.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(conditions.ConditionError, match=name):
            night_mod.load_study_conditions(path)
        lines: list[str] = []
        assert night_mod.main(["--plan", "--conditions", str(path)], log=lines.append) == 2, name
        assert any(line.startswith("refused:") and name in line for line in lines), lines
    assert set(night_mod.load_study_conditions(REPO / "tasks" / "conditions_v3.json")) >= {"BASE", "REFLECT", "WR",
                                                                                           "REFLECT-gate"}


# --------------------------------------------------------------------------- REFLECT's rounds budget

def test_the_rounds_budget_caps_are_exact(v3):
    splits = json.loads((REPO / "data" / "splits_v3.json").read_text(encoding="utf-8"))["tasks"]
    want = {"e2e": ((110, 884), (330, 2652)), "banking77": ((158, 162), (474, 486)),
            "cord": ((110, 774), (330, 2322))}
    for name, ((t1, c1), (t3, c3)) in want.items():
        task = studytask.study_task(name)
        for fold in FOLDS:
            assert len(splits[name]["splits"][fold]) == DEV_SIZES[name]          # ids only
        n = DEV_SIZES[name]
        one = night_mod.reflect_round_calls(task, n)
        assert (one.task_calls, one.critic_calls) == (t1, c1), name
        cap = night_mod.reflect_rounds_budget(task, n)
        assert (cap.task_calls, cap.critic_calls) == (t3, c3) == (3 * t1, 3 * c1), name
        floor = reflect.floor_budget(task, n)
        assert cap.task_calls >= floor.task_calls and cap.critic_calls >= floor.critic_calls
    small = night_mod.reflect_rounds_budget(task, 10, rounds=1)       # cord: nothing stale, 2 candidates on 10
    assert (small.task_calls, small.critic_calls) == (2 * 10, 2 * 2 + 2 * 10 * 7)
    with pytest.raises(night_mod.JobError):
        night_mod.reflect_rounds_budget(task, 10, rounds=0)


class StubReflectWorld:
    """Every REFLECT call stubbed for the worst case: each rewrite changes every output (evidence.same is False),
    every call is charged, and a rewrite of depth d (lines "Keep answers short (cN)" in the prompt) turns more
    critiques ok, so each round accepts its best candidate and the run goes the full 3 rounds."""

    DEPTH = re.compile(r"Keep answers short \(c\d+\)")
    VALUE = re.compile(r"d(\d+)")

    def __init__(self, monkeypatch):
        self.ids = itertools.count(1)
        self.critic_ids: set[str] = set()
        self.task = None
        monkeypatch.setattr(llm, "chat", self.chat)
        monkeypatch.setattr(llm, "ask", self.ask)
        monkeypatch.setattr(critic, "critique_outputs", self.critique_outputs)
        monkeypatch.setattr(evidence, "same", lambda *a, **k: False)
        monkeypatch.setattr(reflect.Reflector, "_fresh", staticmethod(lambda meta: True))
        monkeypatch.setattr(reflect.Reflector, "_new_call_ids", staticmethod(lambda before: set(self.critic_ids)))
        monkeypatch.setattr(reflect.Reflector, "needs_call",
                            lambda self_, key, value: self_.task.field(key[1]).settled_by != "code")

    def chat(self, role, messages, *, model, max_tokens, temperature=None, seed=None, prompt_version="",
             experiment="", use_cache=True):
        assert role == "task", role
        depth = len(self.DEPTH.findall(messages[0]["content"]))
        reply = json.dumps({f.name: f"d{depth}" for f in self.task.fields})
        return reply, CallMeta(role=role, model=model, call_id=f"t{next(self.ids)}")

    def ask(self, role, system, user, *, model, max_tokens, temperature=None, seed=None, experiment="", **kw):
        if role == reflect.FEEDBACK_ROLE:
            return "Be shorter.", CallMeta(role=role, model=model, call_id=f"f{next(self.ids)}")
        current = user.split("<prompt>\n", 1)[1].split("\n</prompt>", 1)[0]
        n = next(self.ids)
        return (f"<prompt>\n{current}\nKeep answers short (c{n})\n</prompt>",
                CallMeta(role=role, model=model, call_id=f"e{n}"))

    @staticmethod
    def rank(key) -> int:
        return int(hashlib.sha256(f"{key[0]}|{key[1]}".encode("utf-8")).hexdigest(), 16) % 4

    def critique_outputs(self, task, items, outputs, *, peers=None, keys=None, experiment="", **kw):
        out = {}
        for key in (list(outputs) if keys is None else keys):
            value = outputs[key]
            m = self.VALUE.search(str(value))
            ok = self.rank(key) <= (int(m.group(1)) if m else 0)
            by_code = task.field(key[1]).settled_by == "code"
            cid = "" if by_code else f"k{next(self.ids)}"
            if cid:
                self.critic_ids.add(cid)
            out[key] = Critique(item_id=key[0], field=key[1], value=value, verdict="ok" if ok else "contradicted",
                                status="ok" if ok else "fault", call_id=cid,
                                settled_by="code" if by_code else "critic")
        return out


def test_a_stubbed_three_round_reflect_never_stops_on_budget(v3, monkeypatch, tmp_path):
    world = StubReflectWorld(monkeypatch)
    for name in TASKS:
        task = studytask.study_task(name)
        world.task = task
        items = synthetic_items(task, DEV_SIZES[name])
        budget = night_mod.reflect_rounds_budget(task, len(items), selection=True)
        with conditions.applied(v3["REFLECT"]), config.override({"RUN_ID": f"{name}.t"}):
            res = night_mod._call_with_settings(reflect.run_reflect, dict(
                task=task, items=items, fold="fold1", fold_seed=1, variant="natural", budget=budget,
                run_id=f"{name}.t", out_dir=tmp_path / name), v3["REFLECT"].settings, "run_reflect")
        assert res.stop == "rounds" and res.rounds == 3, (name, res.stop, res.rounds)
        assert [r["decision"] for r in res.round_records] == ["accepted"] * 3
        assert res.limit.task_calls == budget.task_calls and res.limit.critic_calls == budget.critic_calls
        assert 0 < res.spent.task_calls <= budget.task_calls and 0 < res.spent.critic_calls <= budget.critic_calls


def test_a_rounds_mode_reflect_job_records_its_budget(v3, monkeypatch):
    monkeypatch.setattr(night_mod, "cr_budget", lambda *a, **k: pytest.fail("cr_budget read under rounds"))
    seen: dict = {}

    def fake_reflect(task, *, items, budget, **kw):
        seen["budget"] = budget
        return SimpleNamespace()

    monkeypatch.setattr(reflect, "run_reflect", fake_reflect)
    monkeypatch.setattr(night_mod, "_finish_free_run", lambda job, nt_, task, res, extra: dict(extra))
    job = next(j for j in night_mod.plan(v3) if j.id == "cord.fold1.planted.REFLECT")
    nt = night(v3)
    real = studytask.study_task("cord")
    nt._tasks["cord"] = Synthetic(real, {"fold1": synthetic_items(real, 72)})
    extra = night_mod.run_reflect_job(job, nt)
    assert extra["budget_from"] == "rounds"
    assert extra["budget"] == {"task_calls": 330, "critic_calls": 2322, "total": 2652, "source": "rounds",
                               "rounds": 3, "items": 72, "per_round": {"task_calls": 110, "critic_calls": 774}}
    assert (seen["budget"].task_calls, seen["budget"].critic_calls) == (330, 2322)
    monkeypatch.setattr(config, "REFLECT_BUDGET", "other")
    with pytest.raises(night_mod.JobError, match="unknown REFLECT_BUDGET"):
        night_mod.run_reflect_job(job, nt)


# --------------------------------------------------------------------------- WR and REFLECT-gate on held-out

def _cord_heldout(nt, monkeypatch):
    """cord with 2 synthetic held-out receipts, and a sealed BASE run of each variant in the night's runs folder."""
    real = studytask.study_task("cord")
    items = synthetic_items(real, 2, prefix="r", text=RECEIPT)
    nt._tasks["cord"] = Synthetic(real, {"heldout": items})
    names = [f.name for f in real.fields]
    row = {"subtotal": "45000", "tax": "12", "total": "50000", "cash": "50000", "change": "5000", "items": "1"}
    for variant in VARIANTS:
        d = nt.runs_dir / f"cord.heldout.{variant}.BASE"
        d.mkdir(parents=True)
        p = d / "outputs_heldout.jsonl"
        p.write_text("".join(json.dumps({"key": key_str((i.id, n)), "value": encode_value(row.get(n, ""))}) + "\n"
                             for i in items for n in names), encoding="utf-8")
        (d / "seal.json").write_text(json.dumps({"run_id": d.name, "files": {p.name: seal_mod.sha256_file(p)}}),
                                     encoding="utf-8")
    monkeypatch.setattr(repair.apply, "run_version", lambda *a, **k: pytest.fail("a task call"))
    return items


def test_the_wr_heldout_runner_writes_its_files_and_refuses_a_broken_base_equality(v3, monkeypatch):
    jobs = {j.id: j for j in night_mod.plan(v3)}
    nt = night(v3)
    _cord_heldout(nt, monkeypatch)
    info = night_mod.run_repair_fixed_job(jobs["cord.heldout.natural.WR"], nt)
    d = nt.runs_dir / "cord.heldout.natural.WR"
    assert {p.name for p in d.iterdir()} == set(repair.RUN_FILES) | {"seal.json", night_mod.LABEL_FILE}
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    base_dir = nt.runs_dir / "cord.heldout.natural.BASE"
    assert m["base"]["sha256"] == seal_mod.sha256_file(base_dir / "outputs_heldout.jsonl")
    assert m["base"]["seal_sha256"] == seal_mod.sha256_file(base_dir / "seal.json")
    assert m["repair"]["base_equal"] is True and m["experiment"] == "cord.heldout.natural.WR/heldout"
    assert m["condition"] == "WR" and m["subsample"] == 0 and info["changed"] == m["repair"]["changed"] > 0
    assert night_mod.is_done(jobs["cord.heldout.natural.WR"], nt)
    # a repair that changes a cell no witness names breaks the BASE equality: nothing is written, nothing sealed
    real_apply = repair.apply_plan

    def broken(task, items, variant, base, *a, **k):
        res = real_apply(task, items, variant, base, *a, **k)
        res.outputs[(items[0].id, "items")] = "7"
        return res

    monkeypatch.setattr(repair, "apply_plan", broken)
    with pytest.raises(night_mod.JobError, match="cord.heldout.planted.WR"):
        night_mod.run_repair_fixed_job(jobs["cord.heldout.planted.WR"], nt)
    bad = nt.runs_dir / "cord.heldout.planted.WR"
    assert not any(bad.iterdir()) and not night_mod.is_done(jobs["cord.heldout.planted.WR"], nt)
    # an unsealed BASE is refused before anything runs
    (nt.runs_dir / "cord.heldout.planted.BASE" / "seal.json").unlink()
    with pytest.raises(night_mod.JobError, match="BASE run cord.heldout.planted.BASE is not sealed"):
        night_mod.run_repair_fixed_job(jobs["cord.heldout.planted.WR"], nt)


def test_reflect_gate_reads_only_sealed_runs(v3, monkeypatch):
    jobs = {j.id: j for j in night_mod.plan(v3)}
    nt = night(v3)
    _cord_heldout(nt, monkeypatch)
    gate = jobs["cord.fold1.natural.REFLECT-gate.heldout"]
    with pytest.raises(night_mod.JobError, match="WR run cord.heldout.natural.WR is not sealed"):
        night_mod.run_reflectgate_job(gate, nt)
    night_mod.run_repair_fixed_job(jobs["cord.heldout.natural.WR"], nt)
    with pytest.raises(night_mod.JobError, match="REFLECT held-out run cord.fold1.natural.REFLECT.heldout"):
        night_mod.run_reflectgate_job(gate, nt)
    src = nt.runs_dir / "cord.fold1.natural.REFLECT.heldout"
    src.mkdir()
    base = nt.runs_dir / "cord.heldout.natural.BASE" / "outputs_heldout.jsonl"
    (src / "outputs_heldout.jsonl").write_bytes(base.read_bytes())
    (src / "seal.json").write_text(json.dumps({"files": {"outputs_heldout.jsonl": seal_mod.sha256_file(base)}}),
                                   encoding="utf-8")
    info = night_mod.run_reflectgate_job(gate, nt)
    m = json.loads((nt.runs_dir / gate.id / "manifest.json").read_text(encoding="utf-8"))
    assert m["source"]["repair_source"] == "reflect" and m["repair"]["calls"] == 0 and info["calls"] == 0
    assert m["reflect_run"] == src.name and m["fold"] == "fold1" and m["condition"] == "REFLECT-gate"
    assert (nt.runs_dir / gate.id / "seal.json").is_file()


def test_every_heldout_kind_is_refused_once_the_heldout_stage_is_sealed_or_open(v3, monkeypatch):
    jobs = night_mod.plan(v3)
    held = [j for j in jobs if j.kind in night_mod.HELDOUT_KINDS]
    assert {j.kind for j in held} == {"fixed", "repair_fixed", "heldout", "reflectgate"}
    pick = [next(j for j in held if j.kind == k) for k in ("fixed", "repair_fixed", "heldout", "reflectgate")]
    dev = next(j for j in jobs if j.kind == "reflect")
    ran: list[str] = []
    monkeypatch.setattr(night_mod, "RUNNERS", {k: (lambda job, nt_: ran.append(job.id) or {})
                                               for k in night_mod.RUNNERS})
    free = [dataclasses.replace(j, depends=()) for j in pick + [dev]]
    for why, setup in (("the held-out stage is sealed", "seal"), ("the held-out gold is open", "open")):
        ran.clear()
        if setup == "seal":
            path = seal_mod.stage_path("heldout")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}", encoding="utf-8")
        else:
            seal_mod.stage_path("heldout").unlink()
            monkeypatch.setattr(reference, "opened", lambda kind: kind == "heldout")
        nt = night(v3)
        nt.night_id = setup
        state = night_mod.run_queue(free, nt)
        for j in pick:
            st = state["jobs"][j.id]
            assert st["status"] == "failed" and st["error"].startswith(f"refused: {why}"), (j.id, st)
        assert ran == [dev.id], ran                          # a dev run is not a held-out run
        for runner in (night_mod.run_repair_fixed_job, night_mod.run_reflectgate_job):
            with pytest.raises(night_mod.JobError, match=f"refused: {why}"):
                runner(pick[1] if runner is night_mod.run_repair_fixed_job else pick[3], nt)


# --------------------------------------------------------------------------- the pilot

def test_the_effect_split_shares_no_id_with_v3s_folds_or_heldout():
    splits = json.loads((REPO / "data" / "splits_v3.json").read_text(encoding="utf-8"))["tasks"]
    assert set(splits) == set(TASKS)
    for name, entry in splits.items():
        s = entry["splits"]
        effect = set(s["effect"])
        assert effect and len(effect) == len(s["effect"])
        for other in ("fold1", "fold2", "heldout"):
            assert not effect & set(s[other]), (name, other)


def test_the_pilot_refuses_any_split_but_effect_and_any_study_but_v3(v3, monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("a call"))
    for split in ("fold1", "fold2", "heldout", "smoke", "dev"):
        lines: list[str] = []
        assert pilot.main(["--split", split, "--no-health-check", "--no-caffeinate"], log=lines.append) == 2
        assert lines and lines[0].startswith("refused: the pilot runs on the effect split only"), lines
        with pytest.raises(pilot.PilotError):
            pilot.run_pilot([], v3, split=split)
    lines = []
    assert pilot.main(["--tasks", "squad2", "--no-caffeinate"], log=lines.append) == 2
    assert "squad2" in lines[0]
    lines = []
    assert pilot.main(["--dry-run"], log=lines.append) == 0
    assert len(lines) == 4 and "20 steps" in lines[-1] and "pilot/" in lines[-1]
    assert not (Path(config.RESULTS_DIR) / "pilot").exists()
    use_study(monkeypatch, "v2")
    lines = []
    assert pilot.main(["--dry-run"], log=lines.append) == 2 and "study v3" in lines[0]


def test_the_pilot_on_stubs_writes_every_step_under_pilot(v3, monkeypatch):
    """BASE, WR, a one-round REFLECT and its prompt, and REFLECT-gate on 4 synthetic effect receipts of cord,
    every call under the "pilot/" prefix, records under results/v3/pilot/, and the planted effect check."""
    real = studytask.study_task("cord")
    items = synthetic_items(real, 4, prefix="e", text=RECEIPT)
    task = Synthetic(real, {"effect": items})
    natural_sys = real.system_text(prompts.v0(real, "natural"))
    planted_sys = real.system_text(prompts.v0(real, "planted"))
    row = {"subtotal": "45000", "tax": "", "total": "45000", "cash": "50000", "change": "5000", "items": "1"}
    experiments: list[str] = []

    def chat(role, messages, *, model, max_tokens, temperature=None, seed=None, prompt_version="",
             experiment="", use_cache=True):
        assert role == "task"
        experiments.append(experiment)
        system = messages[0]["content"]
        values = dict(row)
        if system == planted_sys:
            values.update(tax="10", service="0")
        else:
            assert system == natural_sys or "Keep answers short." in system, system[:80]
        return json.dumps({f.name: values.get(f.name, "") for f in real.fields}), CallMeta(
            role=role, model=model, call_id=f"c{len(experiments)}")

    rounds: list[dict] = []

    def fake_reflect(task, *, items, fold, fold_seed, variant, budget, run_id, out_dir, experiment, call_log,
                     **kw):
        rounds.append({"rounds": config.REFLECT_ROUNDS, "fold": fold, "experiment": experiment, "budget": budget})
        system = real.system_text(prompts.v0(real, variant)) + "\nKeep answers short."
        (out_dir / "prompt_final.json").write_text(json.dumps({"system": system, "prompt_sha8": "abcd1234"}),
                                                   encoding="utf-8")
        (out_dir / "reflect.json").write_text(json.dumps({"rounds": 1}), encoding="utf-8")
        return SimpleNamespace(rounds=1, stop="rounds", spent=reflect.Budget(critic_calls=2, task_calls=10))

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(reflect, "run_reflect", fake_reflect)
    summary = pilot.run_pilot([task], v3, log=lambda s: None)
    out = Path(config.RESULTS_DIR) / "pilot"
    assert out == Path(config.RESULTS_DIR).parent / "v3" / "pilot"
    want = {f"cord.effect.{v}.{c}" for v in VARIANTS for c in ("BASE", "WR", "REFLECT", "REFLECT.apply",
                                                                "REFLECT-gate")}
    assert {p.name for p in out.iterdir() if p.is_dir()} == want
    assert not (Path(config.RUNS_DIR)).exists() or not any(Path(config.RUNS_DIR).iterdir())
    assert experiments and all(e.startswith("pilot/") for e in experiments)
    assert [r["rounds"] for r in rounds] == [1, 1] and {r["fold"] for r in rounds} == {"effect"}
    assert all(r["experiment"].startswith("pilot/") for r in rounds)
    one = night_mod.reflect_rounds_budget(real, 4, rounds=1)
    assert all((r["budget"].task_calls, r["budget"].critic_calls) == (one.task_calls, one.critic_calls)
               for r in rounds)
    for v in VARIANTS:
        for c in ("BASE", "REFLECT.apply", "WR", "REFLECT-gate"):
            m = json.loads((out / f"cord.effect.{v}.{c}" / "manifest.json").read_text(encoding="utf-8"))
            assert m["split"] == "effect" and m["items"] == 4, (v, c)
        assert (out / f"cord.effect.{v}.REFLECT-gate" / "outputs_heldout.jsonl").is_file()
    check = json.loads((out / "effect_check.json").read_text(encoding="utf-8"))["tasks"]["cord"]
    counts = {r["cause"]: r["count"] for r in check["causes"]}
    assert counts == {"CORD-3A": 4, "CORD-3B": 4} and check["passed"] and summary["effect_check_passed"]
    assert json.loads((out / "pilot.json").read_text(encoding="utf-8"))["split"] == "effect"
    # a second run finds every step done and makes no call
    experiments.clear()
    pilot.run_pilot([task], v3, log=lambda s: None)
    assert experiments == [] and len(rounds) == 2


PILOT_TEXTS = {"e2e": "The Eagle is a pub, moderately priced (£20-25), near the river; its rating is high, not average.",
               "banking77": "Why has the top up of my card failed after two days?",
               "cord": RECEIPT}


def test_a_pilot_rerun_of_some_tasks_keeps_the_other_tasks_records(v3, monkeypatch):
    """The pilot on all three tasks, then again with only some of them (run book step 5, after a spare swap):
    effect_check.json and pilot.json still hold every task, the tasks not rerun as they were, and
    effect_check_passed is computed over all of them, so a task that failed earlier still fails the pilot. A file
    of another format or split is not taken over."""
    reals = {t: studytask.study_task(t) for t in TASKS}
    tasks = {t: Synthetic(r, {"effect": synthetic_items(r, 4, prefix=t[0], text=PILOT_TEXTS[t])})
             for t, r in reals.items()}
    planted_sys = {t: reals[t].system_text(prompts.v0(reals[t], "planted")) for t in PLANTED_TASKS}
    natural = {"e2e": {"name": "The Eagle", "priceRange": "moderate", "customerRating": "high"},
               "banking77": {"intent": "top_up_failed", "evidence": "the top up of my card failed"},
               "cord": {"subtotal": "45000", "total": "45000", "cash": "50000", "change": "5000", "items": "1"}}
    planted_values = {"e2e": {"priceRange": "£20-25", "customerRating": "average"},
                      "cord": {"tax": "10", "service": "0"}}
    effect = {"e2e": False, "cord": True}    # e2e's planted prompt changes nothing at first
    experiments: list[str] = []

    def chat(role, messages, *, model, max_tokens, temperature=None, seed=None, prompt_version="",
             experiment="", use_cache=True):
        assert role == "task" and experiment.startswith("pilot/")
        experiments.append(experiment)
        name = next(t for t, text in PILOT_TEXTS.items() if text in messages[-1]["content"])
        values = dict(natural[name])
        if messages[0]["content"] == planted_sys.get(name) and effect[name]:
            values.update(planted_values[name])
        return json.dumps({f.name: values.get(f.name, "") for f in reals[name].fields}), CallMeta(
            role=role, model=model, call_id=f"c{len(experiments)}")

    def fake_reflect(task, *, items, fold, fold_seed, variant, budget, run_id, out_dir, experiment, call_log,
                     **kw):
        system = task.system_text(prompts.v0(task, variant)) + "\nKeep answers short."
        (out_dir / "prompt_final.json").write_text(json.dumps({"system": system, "prompt_sha8": "abcd1234"}),
                                                   encoding="utf-8")
        (out_dir / "reflect.json").write_text(json.dumps({"rounds": 1}), encoding="utf-8")
        return SimpleNamespace(rounds=1, stop="rounds", spent=reflect.Budget(critic_calls=2, task_calls=10))

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(reflect, "run_reflect", fake_reflect)
    out = Path(config.RESULTS_DIR) / "pilot"

    def written() -> tuple[dict, dict]:
        return tuple(json.loads((out / name).read_text(encoding="utf-8"))
                     for name in ("effect_check.json", "pilot.json"))

    first = pilot.run_pilot([tasks[t] for t in TASKS], v3, log=lambda s: None)
    checks, summary = written()
    assert list(checks["tasks"]) == list(summary["tasks"]) == list(TASKS)
    assert {t: c["passed"] for t, c in checks["tasks"].items()} == {"e2e": False, "banking77": True, "cord": True}
    assert not first["effect_check_passed"] and not summary["effect_check_passed"]
    # banking77 has no planted variant: natural steps only, and only its natural parse failures are checked
    b = checks["tasks"]["banking77"]
    assert b["causes"] == [] and b["planted_variant"] is False and set(b["parse"]) == {"natural"}
    assert set(summary["tasks"]["banking77"]["steps"]) == {"natural"}
    assert set(summary["tasks"]["e2e"]["steps"]) == set(VARIANTS)
    assert not [p.name for p in out.iterdir() if p.name.startswith("banking77.effect.planted")]
    # cord alone again: its steps are found done, and e2e's failed check still fails the pilot
    experiments.clear()
    again = pilot.run_pilot([tasks["cord"]], v3, log=lambda s: None)
    assert experiments == []
    checks2, summary2 = written()
    assert (checks2["format"], checks2["split"]) == (pilot.EFFECT_FORMAT, "effect")
    assert (summary2["format"], summary2["split"]) == (pilot.PILOT_FORMAT, "effect")
    assert checks2["tasks"] == checks["tasks"] and summary2["tasks"] == summary["tasks"]
    assert not again["effect_check_passed"] and not summary2["effect_check_passed"]
    # e2e's causes swapped for spares that do change its values: its step folders are moved aside, e2e runs again
    for d in [p for p in out.iterdir() if p.is_dir() and p.name.startswith("e2e.")]:
        d.rename(d.with_name(d.name + ".before-swap"))
    effect["e2e"] = True
    last = pilot.run_pilot([tasks["e2e"]], v3, log=lambda s: None)
    assert experiments and all(e.startswith("pilot/e2e.") for e in experiments)
    checks3, summary3 = written()
    assert set(checks3["tasks"]) == set(summary3["tasks"]) == set(TASKS)
    assert all(checks3["tasks"][t] == checks["tasks"][t] and summary3["tasks"][t] == summary["tasks"][t]
               for t in ("banking77", "cord"))
    assert {r["cause"]: r["count"] for r in checks3["tasks"]["e2e"]["causes"]} == {"E2E-3A": 4}
    assert checks3["tasks"]["e2e"]["passed"] and last["effect_check_passed"] and summary3["effect_check_passed"]
    # records of another split or format are not kept
    doc = json.loads((out / "effect_check.json").read_text(encoding="utf-8"))
    (out / "effect_check.json").write_text(json.dumps(dict(doc, split="smoke")), encoding="utf-8")
    doc = json.loads((out / "pilot.json").read_text(encoding="utf-8"))
    (out / "pilot.json").write_text(json.dumps(dict(doc, format="checked-reasons/pilot/0")), encoding="utf-8")
    pilot.run_pilot([tasks["cord"]], v3, log=lambda s: None)
    checks4, summary4 = written()
    assert list(checks4["tasks"]) == list(summary4["tasks"]) == ["cord"]


def test_the_planted_effect_rules_count_what_the_registry_says(v3):
    e2e, b77 = studytask.study_task("e2e"), studytask.study_task("banking77")
    its = synthetic_items(e2e, 4)
    nat = {(i.id, f.name): "" for i in its for f in e2e.fields}
    pla = dict(nat)
    for i, (a, b) in zip(its, (("moderate", "£20-25"), ("moderate", "£20-25"), ("£20-25", "moderate"),
                               ("moderate", "£20-25"))):
        nat[(i.id, "priceRange")], pla[(i.id, "priceRange")] = a, b
    reg = json.loads(Path(config.TASKS_DIR, *config.PLANTED_REGISTRY.split("/")).read_text(encoding="utf-8"))
    both = [c for c in reg["causes"] if c["cause"] in ("E2E-3A", "E2E-3C-s")]      # the dropped spare's rule stays
    got = pilot.effect_check(e2e, its, nat, pla, causes=both)
    rows = {r["cause"]: r for r in got["causes"]}
    assert rows["E2E-3C-s"]["count"] == 3 and rows["E2E-3C-s"]["changed"] == 4 and rows["E2E-3C-s"]["passed"]
    assert rows["E2E-3A"]["count"] == 0 and not rows["E2E-3A"]["passed"] and not got["passed"]
    assert pilot.registry_causes("banking77") == []
    causes = [c for c in reg["causes"] if c["cause"] in ("B77-3A2-s", "B77-3B-s")]        # the dropped spares' rules
    cut = sorted(pilot.cut_lines(next(c for c in causes if c["cause"] == "B77-3A2-s")))
    assert len(cut) == 10
    its = synthetic_items(b77, 3)
    nat = {(i.id, "intent"): cut[k] for k, i in enumerate(its)}
    pla = {(i.id, "intent"): "card_delivery_estimate" for i in its}
    rows = {r["cause"]: r for r in pilot.effect_check(b77, its, nat, pla, causes=causes)["causes"]}
    with pytest.raises(pilot.PilotError, match="no planted variant"):
        pilot.effect_check(b77, its, nat, None, causes=causes)
    assert rows["B77-3A2-s"]["count"] == 3 and rows["B77-3B-s"]["count"] == 3
    assert {r["rule"] for r in rows.values()} == {"registry"}


# --------------------------------------------------------------------------- writing

def test_the_runner_files_have_no_long_dash():
    for name in ("scripts/run_night.py", "scripts/run_task_passes.py", "scripts/run_judges.py", "scripts/score_all.py",
                 "scripts/pilot_v3.py", "tests/test_run_night_v3.py"):
        text = (REPO / name).read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, name
