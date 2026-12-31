"""Witnessed Repair (checked_reasons/repair.py): the default plan, each action on synthetic items, the gated re-ask
through the task passes' own path (with the model call stubbed), REFLECT-gate, the BASE-equality invariant, the
sealed-BASE held-out run, and a replay of WR on v2's held-out BASE records.

The replay reads v2 records only (results/v2/runs, read only) and v2's opened gold of exactly the v2 held-out ids
those records hold; every re-ask is stubbed as "no change" (the BASE value comes back). No model is called and no
v3 id is read.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path

import pytest

from checked_reasons import apply, config, llm, prompts, repair, witness
from checked_reasons.repair import CLEAR, DERIVE, LEAVE, REASK, RepairError
from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, CallMeta, Error, Item, encode_value, key_str

REPO = Path(__file__).resolve().parent.parent
V2_RUNS = REPO / "results" / "v2" / "runs"


def use_study(monkeypatch: pytest.MonkeyPatch, study: str) -> None:
    base = Path(config.REFERENCE_DIR).parent
    for name, value in config.study_settings(study, base).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")


@pytest.fixture
def v3(monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v3")


_TASKS: dict[str, JsonTask] = {}


def task(tid: str) -> JsonTask:
    if tid not in _TASKS:
        _TASKS[tid] = JsonTask.load(tid, tasks_dir=REPO / "tasks", data_dir=REPO / "data")
    return _TASKS[tid]


def item(tid: str, text: str, item_id: str) -> Item:
    t = task(tid)
    return Item(id=item_id, parts={t.parts[0]: text}, evidence_parts=t.evidence_parts)


def outputs_of(tid: str, rows: dict[str, dict]) -> dict:
    """Full outputs ((item, field) -> value) from partial rows: a field a row leaves out is empty."""
    t = task(tid)
    return {(iid, f.name): row.get(f.name, "") for iid, row in rows.items() for f in t.fields}


class FakeChat:
    """llm.chat stub: the reply of each task call is looked up by the item's text; every call is recorded."""

    def __init__(self, replies: dict[str, object]) -> None:
        self.replies = replies
        self.calls: list[dict] = []

    def __call__(self, role, messages, *, model, max_tokens, temperature=None, seed=None, prompt_version="",
                 experiment="", use_cache=True):
        user = messages[-1]["content"]
        text = next(t for t in self.replies if t in user)
        reply = self.replies[text]
        self.calls.append({"role": role, "system": messages[0]["content"], "user": user,
                           "experiment": experiment, "prompt_version": prompt_version})
        meta = CallMeta(role=role, model=model, call_id=f"c{len(self.calls)}")
        if isinstance(reply, Error):
            return reply, meta
        return json.dumps(reply) if isinstance(reply, dict) else str(reply), meta


@pytest.fixture
def fake_chat(monkeypatch: pytest.MonkeyPatch):
    def make(replies: dict[str, object]) -> FakeChat:
        fc = FakeChat(replies)
        monkeypatch.setattr(llm, "chat", fc)
        return fc
    return make


def no_calls(*a, **k):
    raise AssertionError("no task call expected")


RECEIPT = "NASI GORENG 1 45,000\nSUBTOTAL 45,000\nTOTAL 45,000\nCASH 50,000\nCHANGE 5,000"
PLACE = "The Eagle is a coffee shop in the riverside area near Burger King. It serves English food."
CARD = "Where is my new card? It has not arrived yet."
TOPUP = "My top up did not go through, why?"


# --------------------------------------------------------------------------- the default plan

def test_default_actions_by_block(v3):
    b77, e2e, cord = task("banking77"), task("e2e"), task("cord")
    assert repair.default_action(b77, ("intent", "not_in_vocabulary", "")) == REASK      # may not be empty
    assert repair.default_action(b77, ("evidence", "not_in_input", "")) == REASK
    assert repair.default_action(b77, ("evidence", "bad_format", "length")) == REASK
    assert repair.default_action(e2e, ("near", "bad_format", "length")) == REASK         # the length case
    assert repair.default_action(e2e, ("near", "bad_format", "reply")) == CLEAR
    assert repair.default_action(e2e, ("priceRange", "not_in_vocabulary", "")) == CLEAR
    assert repair.default_action(e2e, ("priceRange", witness.LEXICAL_VERDICT, "")) == CLEAR
    assert repair.default_action(cord, ("tax", "not_in_input", "")) == CLEAR
    assert repair.default_action(cord, ("items", "bad_format", "number")) == CLEAR
    assert repair.default_action(cord, ("total", "cord.total_from_change", "")) == DERIVE
    keys = [("tax", "not_in_input", ""), ("total", "cord.total_from_change", "")]
    assert repair.default_plan(cord, keys) == {keys[0]: CLEAR, keys[1]: DERIVE}
    assert repair.block_key(witness.Witness("near", "code", "bad_format", "length")) == ("near", "bad_format",
                                                                                           "length")


def test_a_reask_block_prompt_is_v0_plus_one_template_line(v3):
    t = task("banking77")
    key = ("intent", "not_in_vocabulary", "")
    rule = repair.block_rule(t, key, [("w01", "card_arival", "not allowed")])
    assert rule.id == "not_in_vocabulary-label-01" and rule.verdict == "not_in_vocabulary"
    v = repair.block_prompt(t, "planted", key, rule)
    v0 = prompts.v0(t, "planted")
    assert v.parent == "v0" and v.variant == "planted" and v.rules_by_field == {"intent": [rule.id]}
    added = [ln for ln in t.system_text(v).split("\n") if ln not in t.system_text(v0).split("\n")]
    assert added == ["RULES FOR Intent:", f"- ({rule.id}) {v.instruction}"]
    assert v.instruction.startswith("Answer with exactly one of these values, copied exactly: activate_my_card;")
    assert "empty" not in v.instruction                         # intent may not be empty
    e2e = task("e2e")
    k = ("near", "bad_format", "length")
    v = repair.block_prompt(e2e, "natural", k, repair.block_rule(e2e, k, []))
    assert v.instruction == "Answer in at most 6 words." and v.rule_id == "bad_format-entity_name-01"
    with pytest.raises(ValueError):
        repair.block_rule(e2e, ("priceRange", witness.LEXICAL_VERDICT, ""), [])
    k = ("intent", "bad_format", "form")                       # no template sentence fits
    with pytest.raises(ValueError):
        repair.block_prompt(t, "natural", k, repair.block_rule(t, k, []))


# --------------------------------------------------------------------------- the actions on synthetic items

def test_clear_and_derive_change_only_witnessed_cells(v3, monkeypatch):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("cord")
    it = item("cord", RECEIPT, "r1")
    base = outputs_of("cord", {"r1": {"subtotal": "45000", "tax": "12", "total": "50000", "cash": "50000",
                                      "change": "5000", "items": "1", "service": Error("call failed")}})
    res = repair.apply_plan(t, [it], "natural", base, experiment="x/heldout")
    assert res.outputs[("r1", "tax")] == ""                                  # CLEAR (not_in_input)
    assert res.outputs[("r1", "total")] == "45000"                           # DERIVE (cash minus change)
    assert isinstance(res.outputs[("r1", "service")], Error)                 # an Error keeps BASE
    for name in ("subtotal", "cash", "change", "items"):
        assert encode_value(res.outputs[("r1", name)]) == encode_value(base[("r1", name)])
    assert {c["key"]: c["outcome"] for c in res.cells} == {"r1::tax": "cleared", "r1::total": "derived"}
    assert res.calls == 0
    assert set(res.outputs) == set(base)


def test_leave_keeps_base(v3, monkeypatch):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("cord")
    it = item("cord", RECEIPT, "r1")
    base = outputs_of("cord", {"r1": {"subtotal": "45000", "tax": "12", "total": "50000", "cash": "50000",
                                      "change": "5000", "items": "1"}})
    plan = {("tax", "not_in_input", ""): LEAVE}
    res = repair.apply_plan(t, [it], "natural", base, plan, experiment="x")
    assert res.outputs[("r1", "tax")] == "12" and res.outputs[("r1", "total")] == "45000"
    with pytest.raises(RepairError, match="unknown action"):
        repair.apply_plan(t, [it], "natural", base, {("tax", "not_in_input", ""): "R>C"}, experiment="x")


def test_reask_takes_only_the_witnessed_field_one_call_per_item_and_block(v3, fake_chat):
    t = task("banking77")
    a, b = item("banking77", CARD, "b1"), item("banking77", TOPUP, "b2")
    base = outputs_of("banking77", {"b1": {"intent": "card_arival", "evidence": "Where is my new card"},
                                    "b2": {"intent": "topup_failed", "evidence": "my money is gone"}})
    fc = fake_chat({CARD: {"intent": "card_arrival", "evidence": "a different evidence"},
                    TOPUP: {"intent": "top_up_failed", "evidence": "My top up did not go through"}})
    res = repair.apply_plan(t, [a, b], "natural", base, experiment="b77.heldout.natural.WR/heldout")
    assert res.outputs[("b1", "intent")] == "card_arrival"
    assert res.outputs[("b1", "evidence")] == "Where is my new card"          # unwitnessed: BASE, not the reply
    assert res.outputs[("b2", "intent")] == "top_up_failed"
    assert res.outputs[("b2", "evidence")] == "My top up did not go through"   # its own block's re-ask
    # blocks: intent not_in_vocabulary (b1, b2) and evidence not_in_input (b2): three calls
    assert len(fc.calls) == 3 and res.calls == 3
    assert {c["experiment"] for c in fc.calls} == {"b77.heldout.natural.WR/heldout"}
    assert sum("(not_in_vocabulary-label-01)" in c["system"] for c in fc.calls) == 2
    assert sum("(not_in_input-short_span-01)" in c["system"] for c in fc.calls) == 1
    assert all(c["role"] == "task" for c in fc.calls)
    assert sorted(c["outcome"] for c in res.cells) == ["kept", "kept", "kept"]


def test_a_reask_that_fails_code_or_is_an_error_keeps_base(v3, fake_chat):
    t = task("banking77")
    a, b = item("banking77", CARD, "b1"), item("banking77", TOPUP, "b2")
    base = outputs_of("banking77", {"b1": {"intent": "card_arival", "evidence": "Where is my new card"},
                                    "b2": {"intent": "topup_failed", "evidence": "My top up did not go through"}})
    fake_chat({CARD: {"intent": "still_not_a_label", "evidence": "x"}, TOPUP: Error("call failed: 503")})
    res = repair.apply_plan(t, [a, b], "natural", base, experiment="x")
    assert res.outputs[("b1", "intent")] == "card_arival"
    assert res.outputs[("b2", "intent")] == "topup_failed"
    assert {c["key"]: c["outcome"] for c in res.cells} == {"b1::intent": "fails_code", "b2::intent": "error"}
    repair.check_base_equal(t, base, res.outputs, res.witnessed, res.produced)


def test_the_length_case_is_reasked_and_other_fields_of_the_reply_are_ignored(v3, fake_chat):
    t = task("e2e")
    it = item("e2e", PLACE, "e1")
    long_near = BadFormat("the big Burger King in the riverside area", "8 words, over the limit of 6")
    base = outputs_of("e2e", {"e1": {"name": "The Eagle", "eatType": "coffee shop", "area": "riverside",
                                     "food": "English", "near": long_near}})
    fc = fake_chat({PLACE: {"name": "Eagle", "eatType": "pub", "food": "Chinese", "priceRange": "high",
                            "customerRating": "low", "area": "city centre", "familyFriendly": "yes",
                            "near": "Burger King"}})
    res = repair.apply_plan(t, [it], "natural", base, experiment="x")
    assert len(fc.calls) == 1 and "Answer in at most 6 words." in fc.calls[0]["system"]
    assert res.outputs[("e1", "near")] == "Burger King"
    for name in ("name", "eatType", "food", "priceRange", "customerRating", "area", "familyFriendly"):
        assert encode_value(res.outputs[("e1", name)]) == encode_value(base[("e1", name)])


def test_lexical_and_vocabulary_cells_are_cleared(v3, monkeypatch):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("e2e")
    it = item("e2e", PLACE, "e1")
    base = outputs_of("e2e", {"e1": {"name": "The Eagle", "eatType": "coffee shop", "priceRange": "cheap",
                                     "food": "Bavarian", "area": "riverside", "familyFriendly": "yes"}})
    res = repair.apply_plan(t, [it], "natural", base, experiment="x")
    kinds = {c["key"]: (c["kind"], c["outcome"]) for c in res.cells}
    assert kinds == {"e1::food": ("code", "cleared"), "e1::priceRange": ("lexical", "cleared"),
                     "e1::familyFriendly": ("lexical", "cleared")}
    assert res.outputs[("e1", "priceRange")] == "" and res.outputs[("e1", "food")] == ""
    assert res.outputs[("e1", "eatType")] == "coffee shop" and res.outputs[("e1", "area")] == "riverside"
    nolex = repair.without_lexical(t, [it], base, res.outputs)
    assert nolex[("e1", "priceRange")] == "cheap" and nolex[("e1", "familyFriendly")] == "yes"
    assert nolex[("e1", "food")] == ""


def test_under_v1_settings_nothing_is_witnessed_or_called(monkeypatch):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("cord")
    it = item("cord", RECEIPT, "r1")
    base = outputs_of("cord", {"r1": {"tax": "12", "total": "50000", "cash": "50000", "change": "5000"}})
    res = repair.apply_plan(t, [it], "natural", base, experiment="x")
    assert res.witnessed == {} and res.outputs == base and res.calls == 0


# --------------------------------------------------------------------------- REFLECT-gate

def test_reflect_gate_takes_reflect_only_on_witnessed_cells_that_pass(v3, monkeypatch):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("e2e")
    it = item("e2e", PLACE, "e1")
    base = outputs_of("e2e", {"e1": {"name": "The Eagle", "eatType": "pub", "priceRange": "cheap",
                                     "food": "Bavarian", "familyFriendly": "yes"}})
    wr = repair.apply_plan(t, [it], "natural", base, experiment="x")
    assert set(wr.witnessed) == {("e1", "eatType"), ("e1", "priceRange"), ("e1", "food"), ("e1", "familyFriendly")}
    reflect = dict(base)
    reflect.update({("e1", "name"): "Eagle",                  # unwitnessed: never taken
                    ("e1", "food"): "English",                # passes, anchored: taken
                    ("e1", "eatType"): "coffee shop",         # passes, anchored: taken
                    ("e1", "priceRange"): "high",             # passes code, still unanchored: WR's value
                    ("e1", "familyFriendly"): Error("x")})    # an Error: WR's value
    gate = repair.apply_source(t, [it], base, wr.outputs, reflect)
    assert gate.outputs[("e1", "name")] == "The Eagle"
    assert gate.outputs[("e1", "food")] == "English" and gate.outputs[("e1", "eatType")] == "coffee shop"
    assert gate.outputs[("e1", "priceRange")] == "" and gate.outputs[("e1", "familyFriendly")] == ""
    assert {c["key"]: c["outcome"] for c in gate.cells} == {
        "e1::eatType": "reflect", "e1::food": "reflect", "e1::priceRange": "fallback",
        "e1::familyFriendly": "fallback"}
    assert gate.calls == 0
    missing = {k: v for k, v in reflect.items() if k != ("e1", "food")}
    gate = repair.apply_source(t, [it], base, wr.outputs, missing)
    assert gate.outputs[("e1", "food")] == ""                 # REFLECT has no value: WR's


def test_reflect_gate_refuses_a_wr_output_that_breaks_base_equality(v3, monkeypatch):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("e2e")
    it = item("e2e", PLACE, "e1")
    base = outputs_of("e2e", {"e1": {"name": "The Eagle", "priceRange": "cheap"}})
    wr = repair.apply_plan(t, [it], "natural", base, experiment="x").outputs
    wr[("e1", "name")] = "Eagle"
    with pytest.raises(RepairError, match="unwitnessed cell e1::name changed"):
        repair.apply_source(t, [it], base, wr, dict(base))


# --------------------------------------------------------------------------- the invariant

def test_check_base_equal(v3):
    t = task("cord")
    base = outputs_of("cord", {"r1": {"tax": "12", "total": "50000"}})
    k = ("r1", "tax")
    good = base | {k: ""}
    assert repair.check_base_equal(t, base, good, {k}, {k: ""}) == {"cells": 7, "witnessed": 1, "changed": 1}
    with pytest.raises(RepairError, match="unwitnessed cell r1::total changed"):
        repair.check_base_equal(t, base, good | {("r1", "total"): "1"}, {k})
    with pytest.raises(RepairError, match="neither BASE nor"):
        repair.check_base_equal(t, base, base | {k: "9"}, {k}, {k: ""})
    with pytest.raises(RepairError, match="do not hold BASE's keys"):
        repair.check_base_equal(t, base, {kk: v for kk, v in base.items() if kk != ("r1", "items")}, set())
    with pytest.raises(RepairError, match="do not hold BASE's keys"):
        repair.check_base_equal(t, base, base | {("r2", "tax"): ""}, set())
    with pytest.raises(RepairError, match="BASE does not hold"):
        repair.apply_plan(t, [item("cord", RECEIPT, "r1"), item("cord", RECEIPT, "r2")], "natural", base,
                          experiment="x")
    # an Error and a BadFormat compare by their encoded value
    e = {**base, ("r1", "service"): Error("a")}
    assert repair.check_base_equal(t, e, dict(e), set())["changed"] == 0
    with pytest.raises(RepairError):
        repair.check_base_equal(t, e, e | {("r1", "service"): "a"}, set())


# --------------------------------------------------------------------------- the held-out run

def sealed(dirpath: Path, outputs: dict, task_obj) -> Path:
    dirpath.mkdir(parents=True)
    p = dirpath / "outputs_heldout.jsonl"
    names = [f.name for f in task_obj.fields]
    ids = list(dict.fromkeys(k[0] for k in outputs))
    rows = [{"key": key_str((i, n)), "value": encode_value(outputs[(i, n)])} for i in ids for n in names]
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    (dirpath / "seal.json").write_text(json.dumps({"run_id": dirpath.name, "files": {p.name: digest}}),
                                       encoding="utf-8")
    return p


def test_run_heldout_reads_only_the_sealed_base_and_records_it(v3, monkeypatch, tmp_path):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("cord")
    its = [item("cord", RECEIPT, "r1"), item("cord", RECEIPT, "r2")]
    base = outputs_of("cord", {"r1": {"subtotal": "45000", "tax": "12", "total": "50000", "cash": "50000",
                                      "change": "5000", "items": "1"},
                               "r2": {"subtotal": "45000", "total": "45000", "items": "1"}})
    bp = sealed(tmp_path / "runs" / "cord.heldout.natural.BASE", base, t)
    out = tmp_path / "runs" / "cord.heldout.natural.WR"
    m = repair.run_heldout(t, "natural", base_path=bp, out_dir=out, run_id="cord.heldout.natural.WR", items=its)
    assert sorted(p.name for p in out.iterdir()) == sorted(repair.RUN_FILES)
    assert m["base"]["sha256"] == hashlib.sha256(bp.read_bytes()).hexdigest()
    assert m["base"]["seal_sha256"] == hashlib.sha256((bp.parent / "seal.json").read_bytes()).hexdigest()
    assert m["base"]["run"] == "cord.heldout.natural.BASE" and m["repair"]["base_equal"] is True
    assert m["repair"]["changed"] == 2 and m["repair"]["calls"] == 0
    got = repair.read_outputs(out / "outputs_heldout.jsonl")
    assert got[("r1", "tax")] == "" and got[("r1", "total")] == "45000" and got[("r2", "total")] == "45000"
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    assert [(b["field"], b["action"]) for b in plan["blocks"]] == [("tax", CLEAR), ("total", DERIVE)]
    funnel = json.loads((out / "funnel.json").read_text(encoding="utf-8"))
    assert funnel["witnessed"] == 2 and funnel["outcomes"] == {"cleared": 1, "derived": 1}
    final = json.loads((out / "prompt_final.json").read_text(encoding="utf-8"))
    assert final["prompt_sha8"] == prompts.prompt_sha8(t, prompts.v0(t, "natural"))
    with pytest.raises(RepairError, match="never written twice"):
        repair.run_heldout(t, "natural", base_path=bp, out_dir=out, run_id="x", items=its)


def test_run_heldout_refuses_an_unsealed_or_changed_base(v3, tmp_path):
    t = task("cord")
    its = [item("cord", RECEIPT, "r1")]
    base = outputs_of("cord", {"r1": {"tax": "12"}})
    bp = sealed(tmp_path / "BASE", base, t)
    with open(bp, "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(RepairError, match="its seal records"):
        repair.run_heldout(t, "natural", base_path=bp, out_dir=tmp_path / "o1", run_id="x", items=its)
    (bp.parent / "seal.json").unlink()
    with pytest.raises(RepairError, match="not sealed"):
        repair.run_heldout(t, "natural", base_path=bp, out_dir=tmp_path / "o2", run_id="x", items=its)
    other = tmp_path / "o3" / "outputs_v0.jsonl"
    with pytest.raises(RepairError, match="reads only"):
        repair.run_heldout(t, "natural", base_path=other, out_dir=tmp_path / "o3", run_id="x", items=its)
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()


def seal_in_place(run_dir: Path) -> None:
    """A seal for a run written by run_heldout (its outputs file's sha256)."""
    p = run_dir / "outputs_heldout.jsonl"
    (run_dir / "seal.json").write_text(json.dumps({"run_id": run_dir.name, "files": {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()}}), encoding="utf-8")


def test_run_heldout_reflect_gate_from_sealed_runs(v3, monkeypatch, tmp_path):
    monkeypatch.setattr(apply, "run_version", no_calls)
    t = task("e2e")
    its = [item("e2e", PLACE, "e1")]
    base = outputs_of("e2e", {"e1": {"name": "The Eagle", "food": "Bavarian", "priceRange": "cheap"}})
    bp = sealed(tmp_path / "BASE", base, t)
    m = repair.run_heldout(t, "natural", base_path=bp, out_dir=tmp_path / "WR", run_id="WR", items=its)
    assert m["config_sha256"] == config.sha256(exclude=("RUN_ID", "GATEWAY_URL"))
    seal_in_place(tmp_path / "WR")
    wp = tmp_path / "WR" / "outputs_heldout.jsonl"
    reflect = dict(base) | {("e1", "food"): "English", ("e1", "name"): "Eagle"}
    rp = sealed(tmp_path / "REFLECT", reflect, t)
    m = repair.run_heldout(t, "natural", base_path=bp, out_dir=tmp_path / "GATE", run_id="GATE", items=its,
                           source="reflect", wr_path=wp, reflect_path=rp, condition="REFLECT-gate")
    got = repair.read_outputs(tmp_path / "GATE" / "outputs_heldout.jsonl")
    assert got[("e1", "food")] == "English" and got[("e1", "name")] == "The Eagle"
    assert got[("e1", "priceRange")] == ""
    assert m["source"]["repair_source"] == "reflect" and m["experiment"] == "" and m["repair"]["calls"] == 0
    assert m["source"]["reflect"]["run"] == "REFLECT" and m["source"]["wr"]["run"] == "WR"
    with pytest.raises(RepairError, match="needs WR's and REFLECT's"):
        repair.run_heldout(t, "natural", base_path=bp, out_dir=tmp_path / "G2", run_id="G2", items=its,
                           source="reflect")
    other = sealed(tmp_path / "BASE2", base | {("e1", "name"): "Eagle"}, t)
    with pytest.raises(RepairError, match="repaired another BASE"):
        repair.run_heldout(t, "natural", base_path=other, out_dir=tmp_path / "G3", run_id="G3", items=its,
                           source="reflect", wr_path=wp, reflect_path=rp)


# --------------------------------------------------------------------------- replay on v2's held-out BASE

_ID = re.compile(r'^\{"id": "([^"]+)"')


def v2_heldout_gold(tid: str, ids: set[str]) -> dict[str, dict]:
    """v2's opened held-out gold of exactly `ids` (all v2 held-out ids); other lines are never decoded."""
    splits = json.loads((REPO / "data" / "splits_v2.json").read_text(encoding="utf-8"))["tasks"][tid]["splits"]
    assert ids <= set(splits["heldout"])
    assert (REPO / "reference" / "v2" / "opened.json").is_file()
    out: dict[str, dict] = {}
    with open(REPO / "reference" / tid / "reference.jsonl", encoding="utf-8") as fh:
        for line in fh:
            m = _ID.match(line)
            if m and m.group(1) in ids:
                out[m.group(1)] = json.loads(line)["gold"]
    assert set(out) == ids
    return out


def replay(monkeypatch: pytest.MonkeyPatch, tid: str, variant: str):
    """WR on v2's held-out BASE outputs of (tid, variant), every re-ask answering BASE's own values."""
    path = V2_RUNS / f"{tid}.heldout.{variant}.BASE" / "outputs_heldout.jsonl"
    if not path.is_file():
        pytest.skip(f"v2 record {path} is not in this checkout")
    t = task(tid)
    base, info = repair.sealed_outputs(path)
    calls = collections.Counter()

    def no_change(task_obj, version, items, *, fields=None, experiment=""):
        calls[version.rule_id] += len(items)
        return {(i.id, f.name): base[(i.id, f.name)] for i in items for f in task_obj.fields}, {}

    monkeypatch.setattr(apply, "run_version", no_change)
    ids = list(dict.fromkeys(k[0] for k in base))
    items = [t.item(i) for i in ids]
    res = repair.apply_plan(t, items, variant, base, experiment=f"{tid}.heldout.{variant}.WR/heldout")
    return t, items, base, res, calls, info


def points(t, items, base, outputs, gold) -> tuple[float, int, int]:
    from cr_eval import score
    d, helped, hurt = 0.0, 0, 0
    for it in items:
        a = score.score_item(t, it.id, {f.name: base[(it.id, f.name)] for f in t.fields}, gold[it.id])
        b = score.score_item(t, it.id, {f.name: outputs[(it.id, f.name)] for f in t.fields}, gold[it.id])
        d += b - a
        helped += b > a + 1e-12
        hurt += b < a - 1e-12
    return 100 * d / len(items), helped, hurt


def split_by_kind(base, res, kind):
    out = dict(base)
    for k, w in res.witnessed.items():
        if w.kind == kind:
            out[k] = res.outputs[k]
    return out


@pytest.mark.parametrize("variant,total,clears,relation,helped", [
    ("natural", 8.72, 7.29, 1.43, 203), ("planted", 12.83, 10.79, 2.04, 251)])
def test_replay_cord(v3, monkeypatch, variant, total, clears, relation, helped):
    t, items, base, res, calls, info = replay(monkeypatch, "cord", variant)
    assert info["seal_sha256"] and not calls                  # cord: clears and the relation only
    gold = v2_heldout_gold("cord", {i.id for i in items})
    repair.check_base_equal(t, base, res.outputs, res.witnessed, res.produced)
    pts, h, u = points(t, items, base, res.outputs, gold)
    assert abs(pts - total) <= 0.05 and u == 0 and h == helped
    code = dict(base)
    for k, w in res.witnessed.items():
        if w.kind == "code":
            code[k] = res.outputs[k]
    assert abs(points(t, items, base, code, gold)[0] - clears) <= 0.05
    assert abs(points(t, items, base, split_by_kind(base, res, "relation"), gold)[0] - relation) <= 0.05
    for b in res.blocks:
        assert b["action"] == repair.default_action(t, (b["field"], b["verdict"], b["case"]))


# e2e with the lexical witness W6c as specified (label, name, value and definition words; stem 5; plural "s").
# These are the exploration's own numbers for code clears plus W6c (explore_witnesses, the "+W6c" arm).
@pytest.mark.parametrize("variant,total,helped,hurt,code_only,code_helped,reasked", [
    ("natural", 16.97, 304, 6, 0.84, 25, 3), ("planted", 14.94, 289, 7, 3.09, 87, 6)])
def test_replay_e2e(v3, monkeypatch, variant, total, helped, hurt, code_only, code_helped, reasked):
    t, items, base, res, calls, _ = replay(monkeypatch, "e2e", variant)
    assert dict(calls) == {"bad_format-entity_name-01": reasked}      # the near length case only
    gold = v2_heldout_gold("e2e", {i.id for i in items})
    pts, h, u = points(t, items, base, res.outputs, gold)
    assert abs(pts - total) <= 0.05 and (h, u) == (helped, hurt)
    nolex = repair.without_lexical(t, items, base, res.outputs)
    pts, h, u = points(t, items, base, nolex, gold)
    assert abs(pts - code_only) <= 0.05 and (h, u) == (code_helped, 0)
    assert all(c["outcome"] == "fails_code" for c in res.cells if c["action"] == REASK)


@pytest.mark.parametrize("variant", ["natural", "planted"])
def test_replay_banking77_is_zero_with_unchanged_reasks(v3, monkeypatch, variant):
    t, items, base, res, calls, _ = replay(monkeypatch, "banking77", variant)
    assert res.outputs == base and res.produced == {k: base[k] for k in res.witnessed}
    assert set(calls) <= {"not_in_vocabulary-label-01", "not_in_input-short_span-01", "bad_format-short_span-01"}
    assert sum(calls.values()) == res.calls == len(res.witnessed)
    assert {c["action"] for c in res.cells} == {REASK}
    gold = v2_heldout_gold("banking77", {i.id for i in items})
    assert points(t, items, base, res.outputs, gold) == (0.0, 0, 0)


@pytest.mark.parametrize("variant,total,helped", [("natural", 2.33, 14), ("planted", 18.50, 111)])
def test_replay_banking77_with_fold1_cr_reasks(v3, monkeypatch, variant, total, helped):
    """The banking77 rows of the pre-registration's section 9 (notes/results/v3-design/predict_v2.py): the intent
    re-ask under the not_in_vocabulary template answers v2's fold-1 CR held-out value (that run's final prompt is v0
    plus that template line), every other re-ask BASE's own value."""
    path = V2_RUNS / f"banking77.heldout.{variant}.BASE" / "outputs_heldout.jsonl"
    ppath = V2_RUNS / f"banking77.fold1.{variant}.CR.heldout" / "outputs_heldout.jsonl"
    if not (path.is_file() and ppath.is_file()):
        pytest.skip("v2 records not in this checkout")
    t = task("banking77")
    base, _ = repair.sealed_outputs(path)
    proxy, _ = repair.sealed_outputs(ppath)

    def reask(task_obj, version, items, *, fields=None, experiment=""):
        src = proxy if version.rule_id == "not_in_vocabulary-label-01" else base
        return {(i.id, f.name): src[(i.id, f.name)] for i in items for f in task_obj.fields}, {}

    monkeypatch.setattr(apply, "run_version", reask)
    ids = list(dict.fromkeys(k[0] for k in base))
    items = [t.item(i) for i in ids]
    res = repair.apply_plan(t, items, variant, base, experiment=f"banking77.heldout.{variant}.WR/heldout")
    repair.check_base_equal(t, base, res.outputs, res.witnessed)
    gold = v2_heldout_gold("banking77", {i.id for i in items})
    pts, h, u = points(t, items, base, res.outputs, gold)
    assert abs(pts - total) <= 0.05 and (h, u) == (helped, 0)


def test_the_funnel_counts_are_consistent(v3, monkeypatch):
    t, items, base, res, calls, _ = replay(monkeypatch, "e2e", "natural")
    f = repair.funnel(t, res)
    assert f["items"] == len(items) and f["cells"] == len(base) and f["witnessed"] == len(res.witnessed)
    assert sum(f["outcomes"].values()) == f["witnessed"] == sum(f["by_kind"].values())
    assert sum(b["cells"] for b in f["blocks"]) == f["witnessed"]
    assert f["calls"] == sum(calls.values())
    assert f["changed"] == sum(1 for k in base if encode_value(base[k]) != encode_value(res.outputs[k]))
