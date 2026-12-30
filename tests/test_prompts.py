"""Prompt versions and their history (prompts.py): reproducible rendering, stable hashes, the rules slot as the only
place a correction goes, the placebo and the planted variant, refusals, and saving and loading."""
from __future__ import annotations

import copy
import hashlib
import json

import pytest

from checked_reasons import config, instruct, prompts, verdicts
from checked_reasons.prompts import PromptHistory
from checked_reasons.task import JsonTask
from checked_reasons.types import Critique, Effect, Error, PromptVersion, Rule, archetype_of, instruction_key

from conftest import STUB_PLANTED_SYSTEM, STUB_SYSTEM, STUB_USER, StubTask, placebo_version

SHIP = [("s06", "5", "plus 5 dollars shipping"), ("s07", "4", "with 4 dollars shipping"),
        ("s08", "7", "and 7 dollars shipping"), ("s09", "6", "plus 6 dollars shipping")]


def _ship_members() -> list[Critique]:
    return [Critique(item_id=i, field="price", value=v, verdict="wrong_kind_of_thing", status="fault", quote=q,
                     found_in_window=True, found_in_input=True, note="a shipping fee", model="qwen3:8b",
                     call_id=f"c-{i}") for i, v, q in SHIP]


def _ship_rule(h: PromptHistory, round_: int = 1) -> Rule:
    return Rule(id=h.next_rule_id("wrong_kind_of_thing", "money"), verdict="wrong_kind_of_thing", archetype="money",
                members=_ship_members(), fields=["price"], round=round_, cluster_size=4)


def _mug_rule(h: PromptHistory) -> Rule:
    members = [Critique(item_id=i, field="product", value="Classic Mug", verdict="not_in_input", status="fault",
                        witness="mug", settled_by="code") for i in ("s10", "s11", "s12")]
    return Rule(id=h.next_rule_id("not_in_input", "short_span"), verdict="not_in_input", archetype="short_span",
                members=members, fields=["product"], round=1)


def _blocks(text: str) -> dict[str, str]:
    return {p.split("\n", 1)[0]: p for p in text.split("\n\n")}


# --------------------------------------------------------------------------- hashes

def test_sha8_is_stable():
    assert prompts.sha8("") == "e3b0c442"
    assert prompts.sha8("checked reasons") == hashlib.sha256(b"checked reasons").hexdigest()[:8]
    assert prompts.sha8("\u00a320") == hashlib.sha256("\u00a320".encode("utf-8")).hexdigest()[:8]


def test_v0_has_no_slot_marker_and_hashes_the_whole_prompt(stub_task):
    v = prompts.v0(stub_task)
    system = stub_task.system_text(v)
    assert "{rules:" not in system and "RULES FOR" not in system
    assert v.id == "v0" and v.parent is None and v.rules_by_field == {} and v.variant == "natural"
    assert v.prompt_sha8 == prompts.sha8(system + "\n\n" + STUB_USER)
    assert prompts.prompt_text(stub_task, v).endswith(STUB_USER)
    assert prompts.v0(StubTask()).prompt_sha8 == v.prompt_sha8          # another Task object, same prompt
    with pytest.raises(ValueError):
        prompts.v0(stub_task, "no_such_variant")


# --------------------------------------------------------------------------- the rules slot

def test_stage_writes_only_into_the_fields_slot(stub_task):
    h = PromptHistory(stub_task)
    rule = _ship_rule(h)
    staged = h.stage(rule, "price")
    assert h.head.id == "v0" and len(h.versions) == 1                     # staged, not committed
    before, after = _blocks(h.system_text()), _blocks(h.system_text(staged))
    changed = [k for k in after if after[k] != before.get(k)]
    assert changed == ["FIELD: Price (price)"]
    text = instruct.render_instruction(rule, stub_task.field("price"), stub_task)
    assert text == ("Price must be the price of one unit, in dollars. It is not a shipping fee. If the input gives "
                    "no such value, answer with an empty value.")
    block = after["FIELD: Price (price)"]
    assert block == ("FIELD: Price (price)\nDEFINITION: The price of one unit, in dollars.\n"
                     "EMPTY: Leave it empty if the listing does not show it.\nRULES FOR Price:\n"
                     f"- (wrong_kind_of_thing-money-01) {text}\nFORMAT: A number, in digits.")
    assert staged.instruction == text and rule.instructions["price"] == text
    assert staged.block_sha8_before == prompts.sha8(before["FIELD: Price (price)"])
    assert staged.block_sha8_after == prompts.sha8(block)
    assert staged.prompt_sha8 == prompts.prompt_sha8(stub_task, staged) != h.head.prompt_sha8
    assert staged.parent == "v0" and staged.rule_id == rule.id and staged.field == "price" and staged.round == 1
    assert [m.item_id for m in staged.members] == ["s06", "s07", "s08", "s09"]
    assert rule.status == "staged"
    assert h.get(staged.id) is staged


def test_rules_are_listed_in_order_of_adoption(stub_task):
    h = PromptHistory(stub_task)
    a = _ship_rule(h)
    h.commit(h.stage(a, "price"))
    b = Rule(id=h.next_rule_id("bad_format", "money"), verdict="bad_format", archetype="money",
             members=[Critique(item_id="s01", field="price", value="x", verdict="bad_format", status="fault",
                               witness="not a number")])
    v2 = h.commit(h.stage(b, "price"))
    assert [rid for rid, _ in v2.rules_for("price")] == [a.id, b.id]
    lines = h.system_text().split("\n")
    i = lines.index("RULES FOR Price:")
    assert lines[i + 1].startswith(f"- ({a.id}) ") and lines[i + 2].startswith(f"- ({b.id}) ")
    assert lines[i + 3] == "FORMAT: A number, in digits."
    assert [v.id for v in h.versions] == ["v0", "v1", "v2"] and v2.parent == "v1"


def test_commit_refuses_a_staged_version_changed_in_place(stub_task):
    """The object stage() returns is the one the history keeps, so the check must compare it with the content
    it had at staging time, not with itself."""
    h = PromptHistory(stub_task)
    a, m = _ship_rule(h), _mug_rule(h)
    sa, sm = h.stage(a, "price"), h.stage(m, "product")
    h.commit(sa)
    sm.parent = "v1"                     # would drop v1's rule from the chain: sm holds v0 + mug only
    with pytest.raises(ValueError, match="changed after staging"):
        h.commit(sm)
    s3 = h.stage(m, "product")
    s3.instruction = "Something else."
    with pytest.raises(ValueError, match="changed after staging"):
        h.commit(s3)
    s4 = h.stage(m, "product")
    s4.members = []                      # members, effect and checks are the caller's to set
    s4.effect, s4.checks = Effect(fixed=3), {"net": True}
    assert h.commit(s4) is s4 and [v.id for v in h.versions] == ["v0", "v1", "v4"]


def test_commit_needs_the_head_as_parent(stub_task):
    h = PromptHistory(stub_task)
    a, m = _ship_rule(h), _mug_rule(h)
    sa, sm = h.stage(a, "price"), h.stage(m, "product")
    assert (sa.id, sm.id) == ("v1", "v2")
    h.commit(sa)
    with pytest.raises(ValueError):
        h.commit(sm)                                    # staged on v0, the head is now v1
    with pytest.raises(ValueError):
        h.commit(sa)                                    # already committed
    stranger = copy.deepcopy(sa)
    stranger.id = "v9"
    with pytest.raises(ValueError):
        h.commit(stranger)
    s3 = h.stage(m, "product")
    tampered = copy.deepcopy(s3)
    tampered.instructions[m.id] = "Something else."
    with pytest.raises(ValueError):
        h.commit(tampered)
    s3.effect = Effect(fixed=3, flag=3)
    s3.checks = {"recurrence": True, "net": True}
    assert h.commit(s3) is s3 and h.head.effect.fixed == 3
    assert [v.id for v in h.versions] == ["v0", "v1", "v3"]        # v2 was staged and never committed
    assert a.status == "kept" and a.outcome["price"]["kept"] is True and a.outcome["price"]["version"] == "v1"
    with pytest.raises(ValueError):
        h.stage(_ship_rule(h), "price", base=sm)       # a base must be committed


def test_one_rule_in_two_fields_keeps_each_fields_text(stub_task):
    h = PromptHistory(stub_task)
    members = [Critique(item_id=f"s0{k}", field=f, value="x", verdict="not_in_input", status="fault", witness="x")
               for k, f in ((1, "product"), (2, "price"), (3, "price"))]
    rule = Rule(id=h.next_rule_id("not_in_input", "any"), verdict="not_in_input", archetype="any", members=members,
                fields=["product", "price"])
    h.commit(h.stage(rule, "product"))
    v2 = h.commit(h.stage(rule, "price"))
    assert v2.rules_for("product") == [(rule.id, rule.instructions["product"])]
    assert v2.rules_for("price") == [(rule.id, rule.instructions["price"])]
    assert "for Product." in rule.instructions["product"] and "for Price." in rule.instructions["price"]
    assert instruction_key(rule.id, "price") in v2.instructions
    system = h.system_text()
    assert f"- ({rule.id}) Give only what the input states for Product." in system
    assert f"- ({rule.id}) Give only what the input states for Price." in system
    assert rule.fields == ["product", "price"] and set(h.rules[rule.id].outcome) == {"product", "price"}


# --------------------------------------------------------------------------- reproducible rendering

def test_any_version_renders_from_its_rule_list_alone(stub_task):
    h = PromptHistory(stub_task)
    h.commit(h.stage(_ship_rule(h), "price"))
    h.commit(h.stage(_mug_rule(h), "product"))
    for v in h.versions:
        bare = PromptVersion(id="x", parent=None, round=0, rule_id=None, field=None,
                             rules_by_field=copy.deepcopy(v.rules_by_field),
                             instructions=dict(v.instructions), variant=v.variant)
        assert stub_task.system_text(bare) == h.system_text(v)
        assert prompts.prompt_sha8(StubTask(), bare) == v.prompt_sha8
    item = stub_task.item("s06")
    assert h.render(item) == stub_task.render(h.head, item)
    assert h.render(item, h.get("v0")) == stub_task.render(None, item)


def test_prompt_record_is_self_contained(stub_task):
    h = PromptHistory(stub_task)
    ship = _ship_rule(h)
    v1 = h.commit(h.stage(ship, "price"))
    rec = prompts.prompt_record(stub_task, v1)
    assert rec["version"] == "v1" and rec["prompt_sha8"] == v1.prompt_sha8 and rec["variant"] == "natural"
    assert prompts.sha8(rec["system"] + prompts.PROMPT_JOIN + rec["user_template"]) == v1.prompt_sha8
    assert rec["rules"] == [{"field": "price", "rule_id": ship.id, "text": ship.instructions["price"]}]
    assert json.loads(json.dumps(rec)) == rec
    assert prompts.prompt_record(stub_task, h.get("v0"))["rules"] == []


def test_save_and_load_reproduce_the_history(stub_task, tmp_path):
    h = PromptHistory(stub_task)
    ship = _ship_rule(h)
    s1 = h.stage(ship, "price")
    s1.effect = Effect(flag=4, fixed=4, protected=20)
    s1.checks = {name: True for name in ("recurrence", "non_vacuous", "disc_test", "fixes", "breaks")}
    s1.members[0].value = Error("timeout")
    h.commit(s1)
    mug = _mug_rule(h)
    h.refuse(mug, "product", "K6", h.stage(mug, "product"))
    path = tmp_path / "run" / "history.json"
    h.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["format"] == prompts.HISTORY_FORMAT and data["template_sha256"] == instruct.template_sha256()
    back = PromptHistory.load(path, StubTask())
    assert [v.id for v in back.versions] == ["v0", "v1"]
    assert back.head.prompt_sha8 == h.head.prompt_sha8 and back.system_text() == h.system_text()
    assert back.head.effect == s1.effect and back.head.checks == s1.checks
    assert isinstance(back.head.members[0].value, Error) and back.head.members[1].quote == SHIP[1][2]
    assert back.rules[ship.id].members[0].note == "a shipping fee"
    assert [r.id for r in back.refused] == [mug.id] and back.refusals[0]["check"] == "kind"
    assert back.was_refused(mug, "product") and back.has_instruction("price", "wrong_kind_of_thing", "")
    nxt = back.next_rule_id("wrong_kind_of_thing", "money")
    assert nxt == "wrong_kind_of_thing-money-02"
    again = Rule(id=nxt, verdict="wrong_kind_of_thing", archetype="money", round=2,
                 members=[Critique(item_id="s01", field="product", value="x", verdict="wrong_kind_of_thing",
                                   status="fault", quote="q", note="n")])
    assert back.stage(again, "product").id == "v3"                 # v2 was the refused staging
    assert back.to_dict()["versions"] == h.to_dict()["versions"]


def test_load_refuses_a_history_the_task_does_not_reproduce(stub_task, tmp_path):
    h = PromptHistory(stub_task)
    h.commit(h.stage(_ship_rule(h), "price"))
    data = h.to_dict()
    changed = StubTask()
    changed.prompts = dict(changed.prompts)
    changed.prompts["natural"] = type(changed.prompt)(system=STUB_SYSTEM.replace("in dollars", "in euros"),
                                                      user=STUB_USER)
    with pytest.raises(ValueError, match="renders to"):
        PromptHistory.from_dict(data, changed)
    broken = copy.deepcopy(data)
    broken["versions"][1]["rules_by_field"]["price"].append("extra-rule-01")
    broken["versions"][1]["instructions"]["extra-rule-01"] = "Extra."
    with pytest.raises(ValueError, match="exactly one rule"):
        PromptHistory.from_dict(broken, stub_task)
    other = copy.deepcopy(data)
    other["task"] = "e2e"
    with pytest.raises(ValueError):
        PromptHistory.from_dict(other, stub_task)
    assert PromptHistory.from_dict(json.loads(json.dumps(data)), stub_task).head.id == "v1"
    # a version that lists a rule without its text is refused with a reason, not a KeyError
    textless = copy.deepcopy(data)
    rid = textless["versions"][1]["rule_id"]
    del textless["versions"][1]["instructions"][rid]
    with pytest.raises(ValueError, match="without a text"):
        PromptHistory.from_dict(textless, stub_task)
    # a history written with other templates is not resumed (its next rules would render differently)
    retemplated = dict(copy.deepcopy(data), template_sha256="0" * 64)
    with pytest.raises(ValueError, match="templates"):
        PromptHistory.from_dict(retemplated, stub_task)
    assert PromptHistory.from_dict(retemplated, stub_task, check_templates=False).head.id == "v1"


# --------------------------------------------------------------------------- rule ids

def test_rule_ids_count_per_verdict_and_archetype(stub_task):
    h = PromptHistory(stub_task)
    assert h.next_rule_id("wrong_field", "entity_name") == "wrong_field-entity_name-01"
    assert h.next_rule_id("wrong_field", "entity_name") == "wrong_field-entity_name-02"   # reserved on each call
    assert h.next_rule_id("wrong_field", "label") == "wrong_field-label-01"
    assert h.next_rule_id("not_in_input", "entity_name") == "not_in_input-entity_name-01"
    for bad in (("bad verdict", "x"), ("ok", ""), ("a::b", "x"), ("a@b", "x")):
        with pytest.raises(ValueError):
            h.next_rule_id(*bad)


# --------------------------------------------------------------------------- refusals

def test_a_refused_candidate_is_not_staged_again_on_the_same_block(stub_task):
    h = PromptHistory(stub_task)
    ship = _ship_rule(h)
    staged = h.stage(ship, "price")
    h.refuse(ship, "price", "breaks", staged)
    assert ship.status == "refused" and ship.outcome["price"]["check"] == "breaks"
    assert h.was_refused(ship, "price")
    assert h.blocked(ship, "price") == "refused_before"
    with pytest.raises(ValueError, match="refused_before"):
        h.stage(ship, "price")
    with pytest.raises(KeyError):
        h.get(staged.id)                                     # a refused staging leaves no pending version
    # the same text under a new rule id is refused too: the text, the field and the block decide
    twin = Rule(id=h.next_rule_id("wrong_kind_of_thing", "money"), verdict="wrong_kind_of_thing", archetype="money",
                members=_ship_members())
    assert h.was_refused(twin, "price")
    # another block hash (the price block changed) makes it a new candidate
    fmt = Rule(id=h.next_rule_id("bad_format", "money"), verdict="bad_format", archetype="money",
               members=[Critique(item_id="s01", field="price", value="x", verdict="bad_format", status="fault",
                                 witness="not a number")])
    h.commit(h.stage(fmt, "price"))
    assert not h.was_refused(ship, "price") and h.blocked(ship, "price") == ""
    # a change in another field's block does not
    h2 = PromptHistory(stub_task)
    s = _ship_rule(h2)
    h2.refuse(s, "price", "fixes", h2.stage(s, "price"))
    h2.commit(h2.stage(_mug_rule(h2), "product"))
    assert h2.was_refused(s, "price")


def test_a_refusal_for_a_failed_call_is_not_final(stub_task):
    h = PromptHistory(stub_task)
    ship = _ship_rule(h)
    h.refuse(ship, "price", "K9", h.stage(ship, "price"))
    assert h.refusals[0]["check"] == "errors"
    assert not h.was_refused(ship, "price") and h.blocked(ship, "price") == ""
    assert h.stage(ship, "price").id == "v2"


def test_refuse_without_a_staging_and_a_kept_rule_stays_kept(stub_task):
    h = PromptHistory(stub_task)
    members = [Critique(item_id=f"s0{k}", field=f, value="x", verdict="not_in_input", status="fault", witness="x")
               for k, f in ((1, "product"), (2, "price"))]
    rule = Rule(id=h.next_rule_id("not_in_input", "any"), verdict="not_in_input", archetype="any", members=members)
    h.commit(h.stage(rule, "product"))
    h.refuse(rule, "price", "recurrence")
    assert rule.status == "kept" and rule.outcome["price"]["check"] == "recurrence"
    rec = h.refusals[-1]
    assert rec["base"] == "v1" and rec["staged"] == ""
    assert rec["block_sha8"] == prompts.block_sha8(stub_task, h.head, "price")
    assert h.refused[-1].status == "refused" and set(h.refused[-1].outcome) == {"price"}
    with pytest.raises(ValueError):
        h.refuse(rule, "price", "")


def test_refuse_checks_its_arguments(stub_task):
    h = PromptHistory(stub_task)
    ship, mug = _ship_rule(h), _mug_rule(h)
    staged = h.stage(ship, "price")
    with pytest.raises(ValueError, match="not a keep check"):
        h.refuse(ship, "price", "break", staged)                         # a typo would block the text forever
    with pytest.raises(ValueError, match="stages"):
        h.refuse(ship, "product", "breaks", staged)                      # another field
    with pytest.raises(ValueError, match="stages"):
        h.refuse(mug, "price", "breaks", staged)                         # another rule
    assert h.refusals == [] and h.commit(staged) is staged               # nothing was recorded or dropped
    with pytest.raises(ValueError, match="committed"):
        h.refuse(ship, "price", "breaks", staged)
    s2 = h.stage(mug, "product")
    h.refuse(mug, "product", "K2", s2)
    with pytest.raises(ValueError, match="not a pending staging"):
        h.refuse(mug, "product", "K2", s2)                               # refused already
    assert [r["check"] for r in h.refusals] == ["non_vacuous"] and h.head.id == "v1"


def test_a_deferral_is_recorded_as_deferred_and_is_not_final(stub_task):
    h = PromptHistory(stub_task)
    ship = _ship_rule(h)
    h.refuse(ship, "price", "deferred")
    assert ship.status == "deferred" and h.refused[-1].status == "deferred"
    assert h.refusals[-1]["check"] == "deferred"
    assert not h.was_refused(ship, "price") and h.blocked(ship, "price") == ""


def test_blocked_reasons(stub_task):
    h = PromptHistory(stub_task)
    ship = _ship_rule(h)
    assert h.blocked(ship, "nope") == "unknown_field"
    h.commit(h.stage(ship, "price"))
    assert h.blocked(ship, "price") == "duplicate_id"
    placebo_like = copy.deepcopy(ship)
    placebo_like.id = config.PLACEBO_RULE_ID
    assert h.blocked(placebo_like, "product") == "id_conflict"
    clash = Rule(id=ship.id, verdict="bad_format", archetype="money")
    assert h.blocked(clash, "product") == "id_conflict"
    unrenderable = Rule(id=h.next_rule_id("not_in_vocabulary", "money"), verdict="not_in_vocabulary",
                        archetype="money")
    assert h.blocked(unrenderable, "price") == "unrenderable"
    assert not h.was_refused(unrenderable, "price")


# --------------------------------------------------------------------------- placebo and planted

def test_placebo_is_a_rule_in_the_first_fields_slot(stub_task):
    p = prompts.placebo(stub_task)
    assert p.id == "placebo" and p.parent == "v0" and p.rule_id == config.PLACEBO_RULE_ID and p.field == "product"
    system = stub_task.system_text(p)
    assert system == stub_task.system_text(placebo_version(stub_task))
    assert f"RULES FOR Product:\n- ({config.PLACEBO_RULE_ID}) {stub_task.placebo}\nFORMAT:" in system
    assert system.count("RULES FOR") == 1 and "placebo" not in system.casefold()
    v0 = prompts.v0(stub_task)
    assert p.block_sha8_before == prompts.block_sha8(stub_task, v0, "product") != p.block_sha8_after
    assert p.prompt_sha8 == prompts.prompt_sha8(stub_task, p) != v0.prompt_sha8
    assert prompts.placebo(StubTask()).prompt_sha8 == p.prompt_sha8
    planted = prompts.placebo(stub_task, "planted")
    assert "The shipping cost, in dollars." in stub_task.system_text(planted)
    assert planted.prompt_sha8 != p.prompt_sha8
    h = PromptHistory(stub_task)
    assert config.PLACEBO_RULE_ID not in {h.next_rule_id("restate", "task") for _ in range(3)}


def test_the_planted_variant_has_its_own_chain(stub_task):
    natural, planted = PromptHistory(stub_task), PromptHistory(stub_task, "planted")
    assert planted.head.variant == "planted" and planted.head.prompt_sha8 != natural.head.prompt_sha8
    assert planted.system_text() == STUB_PLANTED_SYSTEM.replace("{rules:product}\n", "").replace(
        "{rules:status}\n", "").replace("{rules:price}\n", "")
    staged = planted.stage(_ship_rule(planted), "price")
    assert staged.variant == "planted"
    text = planted.system_text(staged)
    assert "DEFINITION: The shipping cost, in dollars." in text and "RULES FOR Price:" in text
    assert "Price must be the price of one unit, in dollars." in text     # the spec, not the planted prompt
    planted.commit(staged)
    with pytest.raises(ValueError):
        PromptHistory.from_dict(dict(planted.to_dict(), variant="natural"), stub_task)
    assert PromptHistory.from_dict(planted.to_dict(), stub_task).head.variant == "planted"


# --------------------------------------------------------------------------- the same with the JSON loader

def test_history_on_a_json_task(stub_task_dir, tmp_path):
    tasks_dir, data_dir = stub_task_dir
    task = JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    h = PromptHistory(task)
    ship = _ship_rule(h)
    staged = h.stage(ship, "price")
    assert staged.block_sha8_after == prompts.sha8(task.block(staged, "price"))
    h.commit(staged)
    assert f"- ({ship.id}) {ship.instructions['price']}" in h.system_text()
    p = prompts.placebo(task)
    assert f"- ({config.PLACEBO_RULE_ID}) {task.placebo}" in task.system_text(p)
    h.save(tmp_path / "h.json")
    back = PromptHistory.load(tmp_path / "h.json", JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir))
    assert back.head.prompt_sha8 == h.head.prompt_sha8
    stub = StubTask()
    assert stub.system_text(h.head) == task.system_text(h.head)     # both renderers follow one convention


# --------------------------------------------------------------------------- the four tasks

TASK_IDS = ("squad2", "e2e", "banking77", "cord")


def _members(task, spec) -> dict[str, list[Critique]]:
    """Three checked members per verdict that applies to the field (a code witness or a found quote)."""
    other = next(f for f in task.fields if f.name != spec.name) if len(task.fields) > 1 else spec
    out = {}
    for verdict in verdicts.VERDICT_KEYS[1:]:
        if not verdicts.applies(verdict, spec, empty=verdict in verdicts.EMPTY_ONLY, n_fields=len(task.fields)):
            continue
        ms = []
        for i in range(3):
            c = Critique(item_id=f"i{i}", field=spec.name, value="x", verdict=verdict, status="fault",
                         quote="q", found_in_window=True, found_in_input=True, note="a repeated note")
            if verdicts.settled_by(verdict, spec) == "code":
                c.quote, c.witness, c.settled_by = "", "reply is not JSON", "code"
            if verdict == "wrong_field":
                c.other_field = other.name
            if verdict == "contradicted" and spec.closed:
                c.value, c.should_be = spec.choice_values[1], spec.choice_values[0]
            ms.append(c)
        out[verdict] = ms
    return out


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_every_instruction_lands_in_its_own_slot_on_the_four_tasks(task_id, tmp_path):
    """Through the JSON loader (specs only, no item is read), both variants: every applicable verdict's rule is
    staged and committed in every field; each lands once, in its field's rules slot after the definition and
    before the format line, and no other block changes; the history saves and loads to the same prompts."""
    task = JsonTask.load(task_id)
    assert set(task.prompts) == {"natural", "planted"}
    for variant in task.prompts:
        h = PromptHistory(task, variant)
        committed = 0
        for spec in task.fields:
            for verdict, members in _members(task, spec).items():
                detail = members[0].other_field if verdict == "wrong_field" else (
                    "reply" if verdict == "bad_format" else "")
                rule = Rule(id=h.next_rule_id(verdict, archetype_of(spec)), verdict=verdict,
                            archetype=archetype_of(spec), detail=detail,
                            instruction_kind=verdicts.INSTRUCTION_OF[verdict], members=members, fields=[spec.name])
                reason = h.blocked(rule, spec.name)
                assert reason in ("", "same_text"), (task_id, variant, spec.name, verdict, reason)
                if reason:
                    continue                  # two verdicts with one text (not_in_input, uncorroborated; narrow)
                before = {f.name: prompts.block_text(task, h.head, f.name) for f in task.fields}
                staged = h.stage(rule, spec.name)
                h.commit(staged)
                committed += 1
                after = {f.name: prompts.block_text(task, h.head, f.name) for f in task.fields}
                assert [f for f in after if after[f] != before[f]] == [spec.name]
                lines = after[spec.name].split("\n")
                line = f"- ({rule.id}) {staged.instruction}"
                assert lines.count(line) == 1 and "\n" not in staged.instruction
                at = lines.index(line)
                head = lines.index(f"RULES FOR {spec.label}:")
                assert lines[0] == f"FIELD: {spec.label} ({spec.name})" and 0 < head < at
                assert any(x.startswith("DEFINITION:") for x in lines[:head])
                formats = [i for i, x in enumerate(lines) if x.startswith("FORMAT:")]
                assert all(i > at for i in formats)
                assert h.system_text().count(f"({rule.id}) ") == 1
        system = h.system_text()
        assert committed >= len(task.fields) * 3 and "{rules:" not in system
        assert len(prompts.prompt_record(task, h.head)["rules"]) == committed
        path = tmp_path / f"{task_id}-{variant}.json"
        h.save(path)
        back = PromptHistory.load(path, JsonTask.load(task_id))
        assert [v.prompt_sha8 for v in back.versions] == [v.prompt_sha8 for v in h.versions]
        assert back.system_text() == system


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_the_placebo_of_the_four_tasks(task_id):
    task = JsonTask.load(task_id)
    words = len(task.placebo.split())
    assert words in (28, 29), words
    for variant in task.prompts:
        p, base = prompts.placebo(task, variant), prompts.v0(task, variant)
        first = task.fields[0]
        block = prompts.block_text(task, p, first.name)
        assert f"RULES FOR {first.label}:\n- ({config.PLACEBO_RULE_ID}) {task.placebo}" in block
        assert p.block_sha8_before == prompts.block_sha8(task, base, first.name) != p.block_sha8_after
        others = [f.name for f in task.fields[1:]]
        assert all(prompts.block_text(task, p, n) == prompts.block_text(task, base, n) for n in others)
        assert task.system_text(p).count("RULES FOR") == 1 and p.prompt_sha8 != base.prompt_sha8
