"""Tests of induce.py: clusters of checked reasons, eligibility, the pattern and its shape test, the revolt guard,
confirmation, and the candidate list (round steps 5 to 9). Model calls go to the stub server or a fake critic."""
from __future__ import annotations

import dataclasses
import json
import random
import re
import time

import pytest

from checked_reasons import config, critic, induce, instruct, prompts
from checked_reasons.types import (
    WORK_KINDS,
    BadFormat,
    Critique,
    Error,
    FieldSpec,
    Rule,
    WorkItem,
    is_empty,
)

from conftest import StubServer, StubTask, StubWorld, stub_v0_outputs

# --------------------------------------------------------------------------- helpers


def crit(item: str, field: str, value, verdict: str = "ok", *, status: str | None = None, quote: str = "",
         found: bool | None = None, witness: str = "", other: str = "", should_be: str = "", note: str = "",
         claim: bool = True) -> Critique:
    """A critique as the round would hold it: a critic answer (quote found unless said otherwise) or, with a
    witness, a code verdict."""
    status = status or ("ok" if verdict == "ok" else "fault")
    found = bool(quote) if found is None else found
    return Critique(item_id=item, field=field, value=value, verdict=verdict, status=status, quote=quote,
                    found_in_window=found, found_in_input=found, witness=witness, should_be=should_be,
                    other_field=other, claim_checked=claim, note=note,
                    settled_by="code" if witness else "critic")


def keyed(*critiques: Critique) -> dict:
    return {c.key: c for c in critiques}


def outputs_of(critiques: dict) -> dict:
    return {k: c.value for k, c in critiques.items()}


def world_critiques(world: StubWorld) -> dict:
    """The round-1 critiques of the stub world's v0 outputs: price s06 to s09 is a checked wrong_kind_of_thing
    (real quotes, note "a shipping fee"), product s10 to s12 the code verdict not_in_input, the rest ok."""
    out = {}
    for (item_id, name), value in stub_v0_outputs(world).items():
        f = world.fault(item_id, name)
        if f is not None and f.verdict:
            out[(item_id, name)] = crit(item_id, name, value, f.verdict, quote=f.quote, note=f.note)
        elif f is not None:
            out[(item_id, name)] = crit(item_id, name, value, "not_in_input", witness='missing: "Classic Mug"')
        else:
            out[(item_id, name)] = crit(item_id, name, value)
    return out


def items_of(task: StubTask) -> dict:
    return {it.id: it for it in task.items()}


def with_field(task: StubTask, name: str, **changes) -> StubTask:
    task.fields = tuple(dataclasses.replace(f, **changes) if f.name == name else f for f in task.fields)
    return task


def add_maker(task: StubTask) -> StubTask:
    """A second quoted-span field, so two fields share the archetype short_span."""
    maker = FieldSpec(name="maker", label="Maker",
                      definition="The company that makes the product, copied as written.", value_type="span",
                      grounding="quoted", archetype="short_span", max_words=6,
                      empty_rule="Leave it empty if the listing does not name it.", format="A name.")
    task.fields = tuple(task.fields) + (maker,)
    return task


def price_faults(values, *, start: int = 1, note: str = "a shipping fee") -> list[Critique]:
    return [crit(f"x{start + i:02d}", "price", v, "wrong_kind_of_thing", quote=f"plus {v} dollars shipping",
                 note=note) for i, v in enumerate(values)]


def price_oks(values, *, start: int = 50) -> list[Critique]:
    return [crit(f"x{start + i:02d}", "price", v) for i, v in enumerate(values)]


def inducer_answers(server: StubServer, answer) -> None:
    server.handlers["inducer"] = lambda body, headers, world: answer


def kinds(work: list[WorkItem]) -> list[tuple[str, str]]:
    return sorted({(w.kind, w.check) for w in work})


# --------------------------------------------------------------------------- the stub world, end to end

def test_stub_world_round_one(stub_gateway: StubServer, stub_task: StubTask, stub_world: StubWorld):
    critiques = world_critiques(stub_world)
    history = prompts.PromptHistory(stub_task)
    rules, work = induce.candidates(stub_task, critiques, stub_v0_outputs(stub_world), history, round=1,
                                    items=items_of(stub_task))
    assert [(r.verdict, r.archetype, r.fields, r.cluster_size) for r in rules] == [
        ("wrong_kind_of_thing", "money", ["price"], 4),
        ("not_in_input", "short_span", ["product"], 3),
    ]
    price, product = rules
    assert price.id == "wrong_kind_of_thing-money-01" and product.id == "not_in_input-short_span-01"
    assert price.instruction_kind == "redefine" and product.instruction_kind == "require_support"
    assert price.member_keys == ["s06::price", "s07::price", "s08::price", "s09::price"]
    assert all(r.status == "proposed" and r.round == 1 and r.source == "induced" for r in rules)
    for r in rules:
        assert set(r.instructions) == set(r.fields)
        for name in r.fields:
            assert r.instructions[name] == instruct.render_instruction(r, stub_task.field(name), stub_task)
            assert history.blocked(r, name) == ""
    assert "a shipping fee" in price.instructions["price"]          # the majority note of 4 members
    # step 7: the inducer is asked for the critic-settled type verdict only; the stub finds no shape
    assert price.induction["pattern"]["status"] == "empty" and price.pattern == ""
    assert product.induction["pattern"]["status"] == "not_applicable"
    calls = stub_gateway.calls("inducer")
    assert len(calls) == 1
    assert calls[0]["body"]["model"] == config.INDUCER_MODEL
    assert calls[0]["body"]["max_tokens"] == config.INDUCER_MAX_TOKENS
    sent = "\n".join(m["content"] for m in calls[0]["body"]["messages"])     # values only: no input, no spec
    assert not any(text in sent for text in stub_world.texts.values())
    assert all(f.definition not in sent for f in stub_task.fields)
    assert "FLAGGED:\n* " in sent and "PASSED:\n* " in sent
    # step 8: 4 of the 12 parsed price critiques is 0.333, not above 0.34; the code verdict is exempt
    assert price.induction["revolt"]["shares"]["price"] == {"covered": 4, "parsed": 12, "share": 0.3333}
    assert price.induction["revolt"]["withheld"] == []
    assert product.induction["revolt"]["exempt"] == ["product"]
    # step 9: both can empty, but no member has 8 words
    assert price.induction["confirm"]["ran"] and price.induction["confirm"]["asked"] == 0
    assert stub_gateway.calls("confirm") == []
    assert work == []


def test_round_from_real_critiques(stub_gateway: StubServer, stub_task: StubTask, stub_world: StubWorld):
    """The same round with critiques from the real critic on the stub server: same candidates."""
    v0 = stub_v0_outputs(stub_world)
    peers = critic.peers_for(stub_task, v0)
    critiques = critic.critique_outputs(stub_task, stub_task.items(), v0, peers=peers)
    history = prompts.PromptHistory(stub_task)
    rules, work = induce.candidates(stub_task, critiques, v0, history, round=1, items=stub_task.items(),
                                    peers=peers)
    assert [(r.verdict, r.fields, r.cluster_size) for r in rules] == [
        ("wrong_kind_of_thing", ["price"], 4), ("not_in_input", ["product"], 3)]
    assert work == []
    staged = history.stage(rules[0], "price")
    assert "RULES FOR Price:" in history.system_text(staged)


# --------------------------------------------------------------------------- step 5: only checked reasons

def test_only_checked_reasons_cluster(stub_task: StubTask):
    good = price_faults(["5", "4", "7"])
    loose = [
        crit("y01", "price", "3", "wrong_kind_of_thing", quote="three dollars of shipping", found=False),
        crit("y02", "price", "2", "wrong_kind_of_thing", quote=""),
        crit("y03", "price", "8", "wrong_field", quote="8 dollars", other="status", claim=False),
        crit("y04", "price", "9", "", status="unparsed", note="reply is not a JSON object"),
        crit("y05", "price", "6", "", status="unparsed", note=f"{critic.CALL_FAILED}: connection refused"),
        crit("y06", "price", "1", "ok"),
    ]
    code = crit("y07", "product", "Classic Mug", "not_in_input", witness='missing: "Classic Mug"')
    groups = induce.cluster(good + loose + [code], stub_task)
    assert {k: [c.item_id for c in v] for k, v in groups.items()} == {
        ("not_in_input", "short_span", ""): ["y07"],
        ("wrong_kind_of_thing", "money", ""): ["x01", "x02", "x03"],
    }
    assert [induce.unchecked_reason(c, stub_task) for c in loose] == ["quote", "quote", "claim", "unparsed",
                                                                     "error", ""]
    failed_output = crit("y08", "price", Error("timeout"), "wrong_kind_of_thing", quote="5 dollars")
    assert not induce.acts(failed_output, stub_task) and induce.unchecked_reason(failed_output, stub_task) == "error"
    _, work = induce.candidates(stub_task, keyed(*good, *loose, code), {}, None, round=2, items={})
    unchecked = {(w.item_id, w.check) for w in work if w.kind == "unchecked"}
    assert unchecked == {("y01", "quote"), ("y02", "quote"), ("y03", "claim"), ("y04", "unparsed"),
                         ("y05", "error")}
    assert all(w.round == 2 for w in work)


def test_quote_check_off_lets_any_fault_act(stub_task: StubTask):
    faults = [crit(f"z{i}", "price", str(i), "wrong_kind_of_thing", quote="", note="a fee") for i in range(3)]
    stray = crit("z9", "price", "9", "wrong_field", quote="", other="nowhere", claim=False)
    assert induce.cluster(faults + [stray], stub_task) == {}
    with config.override({"QUOTE_CHECK": False}):
        groups = induce.cluster(faults + [stray], stub_task)
        assert list(groups) == [("wrong_kind_of_thing", "money", "")]
        assert len(groups[("wrong_kind_of_thing", "money", "")]) == 3
        # wrong_field still needs a declared other field: its instruction names it
        assert not induce.acts(stray, stub_task) and induce.unchecked_reason(stray, stub_task) == "claim"


def test_wrong_field_splits_by_other_field(stub_task: StubTask):
    """M9: wrong_field clusters split by the other field; each part is its own rule in the same field."""
    to_status = [crit(f"a{i}", "price", "5", "wrong_field", quote="5 dollars", other="status") for i in range(3)]
    to_product = [crit(f"b{i}", "price", "5", "wrong_field", quote="5 dollars", other="product") for i in range(3)]
    oks = price_oks(["1", "2", "3", "4", "6", "8", "9", "10", "11", "12", "13", "14"])
    critiques = keyed(*to_status, *to_product, *oks)
    groups = induce.cluster(critiques.values(), stub_task)
    assert sorted(groups) == [("wrong_field", "money", "product"), ("wrong_field", "money", "status")]
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(stub_task, critiques, outputs_of(critiques), prompts.PromptHistory(stub_task),
                                     round=1, items={})
    assert [(r.id, r.detail) for r in rules] == [("wrong_field-money-01", "product"),
                                                 ("wrong_field-money-02", "status")]
    assert "Do not put the Product in Price" in rules[0].instructions["price"]
    assert "Do not put the Status in Price" in rules[1].instructions["price"]


def test_contradicted_label_does_not_split_by_pair(stub_task: StubTask):
    """M9: contradicted on a label field is one cluster; its checked pairs go into the text."""
    members = [
        crit("c1", "status", "in stock", "contradicted", quote="it is sold out", should_be="sold out"),
        crit("c2", "status", "in stock", "contradicted", quote="sold out for now", should_be="sold out"),
        crit("c3", "status", "in stock", "contradicted", quote="ships next month as a preorder",
             should_be="preorder"),
    ]
    groups = induce.cluster(members, stub_task)
    assert list(groups) == [("contradicted", "label", "")]
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(stub_task, keyed(*members), {}, None, round=1, items={})
    assert len(rules) == 1 and rules[0].instruction_kind == "disambiguate"
    text = rules[0].instructions["status"]
    assert "'sold out'" in text and "'preorder'" in text


def test_bad_format_splits_by_format_case(stub_task: StubTask):
    """A field can need two format instructions (reply and number): the witness's case is the detail."""
    reply = [crit(f"r{i}", "price", BadFormat("not json", "reply is not JSON"), "bad_format",
                  witness="reply is not JSON") for i in range(3)]
    number = [crit(f"n{i}", "price", BadFormat("five", "not a number"), "bad_format",
                   witness='not a number: "five"') for i in range(3)]
    rules, work = induce.candidates(stub_task, keyed(*reply, *number), {}, prompts.PromptHistory(stub_task),
                                    round=1, items={})
    assert [(r.verdict, r.detail) for r in rules] == [("bad_format", "number"), ("bad_format", "reply")]
    assert rules[0].instructions["price"] != rules[1].instructions["price"]
    assert work == []


def test_form_case_on_a_label_field_makes_no_reply_rule(stub_task: StubTask):
    """A JSON list where a label field takes one value is the format case "form". No frozen sentence addresses it
    on a label field (the JSON reply sentence would be staged instead), so its members go to the worklist as
    withheld (unrenderable) and no rule is made; on a number field the number sentence still applies."""
    several = "several values where the field takes one"
    status = [crit(f"f{i}", "status", BadFormat('["in stock", "sold out"]', several), "bad_format", witness=several)
              for i in range(3)]
    history = prompts.PromptHistory(stub_task)
    rules, work = induce.candidates(stub_task, keyed(*status), {}, history, round=1, items={})
    assert rules == []
    assert [(w.kind, w.check, w.field, w.verdict) for w in work] == [
        ("withheld", "unrenderable", "status", "bad_format")] * 3
    price = [crit(f"p{i}", "price", BadFormat("[5, 6]", several), "bad_format", witness=several) for i in range(3)]
    rules, work = induce.candidates(stub_task, keyed(*price), {}, history, round=1, items={})
    assert [(r.detail, r.fields) for r in rules] == [("form", ["price"])] and work == []
    assert rules[0].instructions["price"] == "Answer with only the number, in digits, without words or units."


def add_money(task: StubTask, *names: str) -> StubTask:
    """More number fields of the archetype money, made from price."""
    price = task.field("price")
    task.fields = tuple(task.fields) + tuple(dataclasses.replace(price, name=n, label=n.title()) for n in names)
    return task


def test_one_unreadable_reply_is_one_incident(stub_task: StubTask):
    """An unreadable reply is bad_format on every field of its item (M10): on three money fields of one item it
    is one incident, not three members, so it is below MIN_SUPPORT; on three items it is a rule of support 3."""
    task = add_money(stub_task, "tax", "deposit")
    money = ("price", "tax", "deposit")

    def replies(*items: str) -> list[Critique]:
        return [crit(i, name, BadFormat("Sure! Here it is", "reply is not JSON"), "bad_format",
                     witness="reply is not JSON") for i in items for name in money]

    one = replies("q1")
    assert induce.support("bad_format", "reply", one) == 1 and induce.support("bad_format", "number", one) == 3
    rules, work = induce.candidates(task, keyed(*one), {}, prompts.PromptHistory(task), round=1, items={})
    assert rules == []
    assert [(w.kind, w.check) for w in work] == [("below_min_support", "recurrence")] * 3
    assert "1 items (3 checked members)" in work[0].detail
    three = replies("q1", "q2", "q3")
    rules, work = induce.candidates(task, keyed(*three), {}, prompts.PromptHistory(task), round=1, items={})
    assert [(r.verdict, r.detail, r.fields, r.cluster_size, len(r.members)) for r in rules] == [
        ("bad_format", "reply", ["price", "tax", "deposit"], 3, 9)]
    assert rules[0].induction["clustered"] == 9 and rules[0].induction["support"] == 3 and work == []
    # a field-level format case still counts each member
    numbers = [crit(f"k{i}", name, BadFormat("five", "not a number"), "bad_format", witness='not a number: "five"')
               for i, name in enumerate(money)]
    rules, _ = induce.candidates(task, keyed(*numbers), {}, prompts.PromptHistory(task), round=1, items={})
    assert [(r.detail, r.cluster_size) for r in rules] == [("number", 3)]


def test_cluster_spans_fields_of_one_archetype(stub_task: StubTask):
    task = add_maker(stub_task)
    members = [crit("m1", "product", "Steel Works", "wrong_kind_of_thing", quote="Steel Works"),
               crit("m2", "maker", "Blue Kettle", "wrong_kind_of_thing", quote="Blue Kettle"),
               crit("m3", "maker", "Pine Stool", "wrong_kind_of_thing", quote="Pine Stool")]
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(task, keyed(*members), {}, None, round=1, items={})
    assert len(rules) == 1
    assert rules[0].archetype == "short_span" and rules[0].fields == ["product", "maker"]
    assert set(rules[0].instructions) == {"product", "maker"} and rules[0].cluster_size == 3


def test_stale_member_left_out(stub_task: StubTask):
    faults = price_faults(["5", "4", "7"])
    critiques = keyed(*faults)
    outputs = outputs_of(critiques)
    outputs[faults[0].key] = "18"            # the current output is no longer the critiqued value
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(stub_task, critiques, outputs, None, round=1, items={})
    assert rules == []
    assert kinds(work) == [("below_min_support", "recurrence")]


# --------------------------------------------------------------------------- step 6: eligibility

def test_min_support(stub_task: StubTask):
    two = price_faults(["5", "4"])
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(stub_task, keyed(*two), {}, None, round=1, items={})
        assert rules == []
        assert [(w.kind, w.check, w.item_id) for w in work] == [("below_min_support", "recurrence", "x01"),
                                                               ("below_min_support", "recurrence", "x02")]
        rules, work = induce.candidates(stub_task, keyed(*price_faults(["5", "4", "7"])), {}, None, round=1,
                                        items={})
        assert len(rules) == 1 and rules[0].cluster_size == 3 and work == []
        with config.override({"MIN_SUPPORT": 1}):
            rules, _ = induce.candidates(stub_task, keyed(two[0]), {}, None, round=1, items={})
            assert len(rules) == 1 and rules[0].cluster_size == 1


def test_eligible_directly(stub_task: StubTask):
    groups = induce.cluster(price_faults(["5", "4"]) + price_faults(["1", "2", "3"], start=10, note="x"),
                            stub_task)
    ok, work = induce.eligible(groups, stub_task)
    assert list(ok) == [("wrong_kind_of_thing", "money", "")] and len(ok[("wrong_kind_of_thing", "money", "")]) == 5
    assert work == []                                      # one cluster of 5: the note does not split it
    groups = induce.cluster(price_faults(["5", "4"]), stub_task)
    ok, work = induce.eligible(groups, stub_task)
    assert ok == {} and len(work) == 2


def test_venture_field_never_gets_a_rule(stub_task: StubTask):
    task = with_field(stub_task, "price", venture=False)
    faults = price_faults(["5", "4", "7", "6"])
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(task, keyed(*faults), {}, None, round=1, items={})
        assert rules == []
        assert [(w.kind, w.check) for w in work] == [("withheld", "venture")] * 4
        with config.override({"RESPECT_VENTURE": False}):
            rules, work = induce.candidates(task, keyed(*faults), {}, None, round=1, items={})
            assert [r.fields for r in rules] == [["price"]] and work == []


def test_support_rules_are_candidates(stub_task: StubTask):
    """M5: support verdicts are not filtered out here; the keep rule's kind check decides what they may do."""
    sentences = [crit(f"s{i}", "product", "Harbor Lamp, a brass desk lamp", "sentence_not_value",
                      quote="Harbor Lamp, a brass desk lamp") for i in range(3)]
    absent = [crit(f"t{i}", "product", "Classic Mug", "not_in_input", witness='missing: "Classic Mug"')
              for i in range(3)]
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(stub_task, keyed(*sentences, *absent), {}, None, round=1, items={})
    assert sorted(r.verdict for r in rules) == ["not_in_input", "sentence_not_value"]


# --------------------------------------------------------------------------- step 7: the pattern

def test_literal_alternation_refused():
    for p in ("shipping|delivery", "^(?:5|4|7)$", r"(?i)\b(fee|cost)\b", "^(5|4)$", r"(shipping|delivery) fee",
              "a|b", r"^(?P<w>see|cf\.) "):
        assert induce.literal_alternation(p), p
    for p in ("shipping", r"^\d+$", r"^[0-9]$|fee", r"a\|b", r"^(?:table|figure) \d+", r"(?=x)a|b", "fees?"):
        assert not induce.literal_alternation(p), p
    rejected, accepted = ["5", "4", "7", "6"], ["24", "58", "120", "35"]
    assert induce.shape_test("^(?:5|4|7|6)$", rejected, accepted, ["5", "4"]) == (
        False, "a pure alternation of literals")


def test_shape_test_needs_accepted_values():
    """F11: no test against fewer than MIN_SUPPORT distinct accepted values (copies count once)."""
    rejected, seeds = ["5", "4", "7", "6"], ["5", "4"]
    ok, why = induce.shape_test("^[4-7]$", rejected, ["24", "58"], seeds)
    assert not ok and "fewer than 3" in why
    ok, why = induce.shape_test("^[4-7]$", rejected, ["24", "24", " 24 ", ""], seeds)
    assert not ok and why.startswith("1 distinct accepted")
    assert induce.shape_test("^[4-7]$", rejected, ["24", "58", "120"], seeds)[0]


def test_shape_test_is_out_of_sample():
    """F12: the hit rate is measured on rejected values that did not seed the pattern."""
    rejected, seeds, accepted = ["5", "4", "7", "6"], ["5", "4"], ["24", "58", "9", "120", "35"]
    r = induce.shape_report("^[45]$", rejected, accepted, seeds)          # fits the seeds only
    assert not r.passes and (r.hits, r.held_out) == (0, 2)
    r = induce.shape_report("^[4-7]$", rejected, accepted, seeds)
    assert r.passes and (r.hits, r.held_out, r.false_fires, r.accepted) == (2, 2, 0, 5)
    assert induce.shape_test("^[4-7]$", ["5", "4"], accepted, ["5", "4"]) == (
        False, "no rejected value outside the seeds")
    # a held-out copy of a seed is not out of sample
    assert not induce.shape_test("^[45]$", ["5", "4", "5 "], accepted, ["5", "4"])[0]


def test_shape_test_false_fire_and_hit_rate_from_config():
    """MAX_FALSE_FIRE 0.0 on accepted values; HIT_RATE comes from config (F13)."""
    rejected, seeds, accepted = ["5", "4", "7", "6"], ["5", "4"], ["24", "58", "9", "120", "35"]
    ok, why = induce.shape_test(r"^\d$", rejected, accepted, seeds)
    assert not ok and why.startswith("fires on 1 of 5")
    with config.override({"MAX_FALSE_FIRE": 0.2}):
        assert induce.shape_test(r"^\d$", rejected, accepted, seeds)[0]
    ok, why = induce.shape_test("^[47]$", rejected, accepted, seeds)       # 1 of the 2 held-out values
    assert not ok and why.startswith("hits 1 of 2")
    with config.override({"HIT_RATE": 0.5}):
        assert induce.shape_test("^[47]$", rejected, accepted, seeds)[0]


def test_shape_test_refuses_unsafe_patterns():
    rejected, seeds, accepted = ["5", "4", "7", "6"], ["5", "4"], ["24", "58", "120"]
    assert induce.shape_test("", rejected, accepted, seeds) == (False, "no pattern")
    assert induce.shape_test("([", rejected, accepted, seeds)[1].startswith("does not compile")
    assert induce.shape_test("^$|[4-7]", rejected, accepted, seeds) == (False, "matches an empty value")
    assert induce.shape_test(r"^(\d+)+$", rejected, accepted, seeds) == (
        False, "a repeat that can match the same text in more than one way")
    for p in (r"(a+)+", r"(\w+\s?)*", r"(a{2,})*"):
        assert induce.nested_quantifier(p), p
    for p in (r"(ab)+", r"(a+)?", r"[(]+", r"(a+)b+", r"\(a+\)+", r"(a{2})+", r"((ab+))+"):
        assert not induce.nested_quantifier(p), p


# Shapes the inducer is asked for (how long, how a value starts, which characters it carries): each round of the
# repeat is kept apart by a required character of another kind, so the search takes linear time.
FORCED_SPLIT_SHAPES = (r"(?:\w+\s)+\w+", r"\d+(?:\.\d+)*", r"^\w+(\s+\w+){4,}$", r"^\w+(?: \w+)*$",
                       r"^[A-Z][a-z]+(?: [A-Z][a-z]+)*$", r"^\d{1,3}(?:,\d{3})+$", r"^(?:\w+, )+\w+$",
                       r"(?:[A-Z]{2}|\d{3})+", r"(?:foo|bar)+", r"(?:a|ab)+c", r"(\w|\d)+x")
# Repeats whose text can be split in more than one way: overlapping alternations, and parts of varying length
# that take a common character with nothing required between them (counting the next round).
AMBIGUOUS_REPEATS = (r"(a|aa)*b", r"(\w|\d\d)+x", r"(?:xy|.y)+$", r"(x+|y)+z", r"(a|a?)+b",
                     r"(?:\d{3}|\d{4})+$", r"(?:[a-z]+|[A-Z]+)+!", r"(?:\w+-\w+)+$", r"(?:\w+\d)+$",
                     r"(?:a+a)+", r"((?:ab)+)+", r"(.*,)+x", r"(?:\s*\w+\s*)+$", r"(?=(a+)+b)")


def test_repeat_check_refuses_ambiguous_repeats_not_forced_splits():
    """The check refuses a repeat that can split its text in more than one way (exponential backtracking), not
    every group that holds a quantifier: the forced-split shapes pass, and overlapping alternations are refused."""
    for p in FORCED_SPLIT_SHAPES:
        assert not induce.nested_quantifier(p), p
    for p in AMBIGUOUS_REPEATS:
        assert induce.nested_quantifier(p), p
    # case is ignored when patterns run, so letters of either case overlap: "[a-z]+" and "[A-Z]+" can split "aA"
    assert induce.nested_quantifier(r"(?:[a-z]+[A-Z]+)+$") and not induce.nested_quantifier(r"(?:[a-z]+\d+)+$")
    # what passes the check searches long values that never match quickly (each is linear per start position)
    hard = ("a" * 2000 + "!", "a " * 1000 + "!", "1." * 1000 + "!", "1,000" * 400 + "!", "Ab " * 700 + "1")
    for p in FORCED_SPLIT_SHAPES:
        rx = re.compile(p, re.IGNORECASE)
        start = time.perf_counter()
        for text in hard:
            rx.search(text)
        assert time.perf_counter() - start < 5.0, p
    # a forced-split shape now reaches the hit rate and false fire tests instead of being refused unseen
    rejected = ["Blue Kettle", "Harbor Lamp", "Pine Stool", "Field Notebook"]
    r = induce.shape_report(r"^\w+(?: \w+)+$", rejected, ["Kettle", "Lamp", "Stool"], rejected[:2])
    assert r.passes and (r.hits, r.held_out, r.false_fires) == (2, 2, 0)
    r = induce.shape_report(r"^(?:\w+|\w+ \w+)+$", rejected, ["Kettle", "Lamp", "Stool"], rejected[:2])
    assert (r.passes, r.reason) == (False, "a repeat that can match the same text in more than one way")


def test_repeat_check_follows_characters_through_the_parts_between():
    """A character can pass from one part of varying length to another through fixed parts that take it (".":
    "aaccbb" is "aa", "c", "c", "b", "b" or "a", "a", "c", "c", "bb" for "a+.c.b+"), and a part whose length
    depends on where it starts ("(?:c|bc)") can take what a part before it gives up, so both make a repeat
    ambiguous (each of these searches in exponential time). A part between that cannot start on what the parts
    before it take keeps the rounds apart, as in hyphenated words or words with an apostrophe."""
    for p in (r"(?:a+.c.b+)+$", r"(?:[a-z]+.\d+)+$", r"(?:.1{1,2}-+?)+x", r"(?:(?:a|ab)(?:c|bc))+x"):
        assert induce.nested_quantifier(p), p
    for p in (r"^[a-z]+(?:-[a-z]+)*(?: [a-z]+(?:-[a-z]+)*)*$", r"^(?:\w+(?:'\w+)?\s)+\w+$"):
        assert not induce.nested_quantifier(p), p
        rx = re.compile(p, re.IGNORECASE)
        start = time.perf_counter()
        for text in ("ab-cd " * 300 + "!", "it's " * 300 + "!", "a" * 2000 + "!", "a-" * 1000 + "!"):
            rx.search(text)
        assert time.perf_counter() - start < 5.0, p


def test_repeat_check_reads_characters_outside_latin1():
    """Characters the pattern names itself are tried too, so parts made of Greek letters or dashes are seen to
    overlap (each refused one searches in exponential time), and a separator of another kind still keeps the
    rounds apart."""
    for p in ("(?:[\u03b1-\u03c9]+\\s?)+$", "(?:\u2014+)+x", "(?:.+\u2013)+x", "(?:[\u0590-\u05ff]+|\u05d0)+$"):
        assert induce.nested_quantifier(p), p
    for p in ("^(?:[\u03b1-\u03c9]+ )+[\u03b1-\u03c9]+$", "^\\d+(?:\u2013\\d+)*$", "^(?:\\w+\u2014)+\\w+$"):
        assert not induce.nested_quantifier(p), p


def test_inducer_is_told_that_case_is_ignored():
    """Patterns are compiled and searched case-insensitively (the shape test, FLAG and re-verification alike), and
    the inducer is told so: a shape that tells capitals from small letters cannot work."""
    system, _ = induce.build_inducer_prompt(["ABC"], ["abc"])
    assert "The expression is matched with case ignored, so it cannot tell capital letters from small ones." in system
    assert induce._compiled("^[A-Z]+$").flags & re.IGNORECASE
    assert induce.pattern_matches("^[A-Z]+$", "abc")
    r = induce.shape_report(r"^[A-Z]{3}$", ["ABC", "XYZ", "QRS", "TUV"], ["abc", "def", "ghi"], ["ABC", "XYZ"])
    assert not r.passes and r.false_fires == 3


def test_shape_test_searches_values_as_written():
    """The shape test searches the text verify.pattern_matches searches (FLAG and re-verification), not a copy
    with its spacing collapsed: a value written with two spaces is not matched by a one-space pattern in either."""
    rejected = ["Blue  Kettle", "Harbor  Lamp", "Pine  Stool", "Field  Notebook"]
    accepted = ["Kettle", "Lamp", "Stool"]
    seeds = rejected[:2]
    one_space = r"^\w+ \w+$"
    r = induce.shape_report(one_space, rejected, accepted, seeds)
    assert not r.passes and (r.hits, r.held_out) == (0, 2)
    assert not any(induce.pattern_matches(one_space, v) for v in rejected[2:])
    r = induce.shape_report(r"^\w+\s+\w+$", rejected, accepted, seeds)
    assert r.passes and r.hits == sum(induce.pattern_matches(r"^\w+\s+\w+$", v) for v in rejected[2:]) == 2
    # copies that differ only in spacing or case still count once
    seeds, held = induce.split_seeds(["Pine  Stool", "pine stool", "Pine Stool"], random.Random(1))
    assert len(seeds) == 1 and held == []


def test_patterns_that_do_not_compile_never_raise(stub_gateway: StubServer, stub_task: StubTask):
    """A repeat count too large for the regex engine raises OverflowError, not re.error: the shape test refuses it
    and the rule goes on shapeless, with the reason recorded, instead of the round failing."""
    rejected, seeds, accepted = ["5", "4", "7", "6"], ["5", "4"], ["24", "58", "120"]
    for p in ("a{4294967296}", "[z-a]", "(?<=a+)b"):
        ok, why = induce.shape_test(p, rejected, accepted, seeds)
        assert not ok and why.startswith("does not compile"), p
        assert not induce.pattern_matches(p, "aaaa")
    faults = price_faults(["5", "4", "7", "6"])
    oks = price_oks(["24", "58", "120", "35", "64", "41", "22", "90"])
    critiques = keyed(*faults, *oks)
    inducer_answers(stub_gateway, {"pattern": "[4-7]{4294967296}", "why": "digits"})
    rules, _ = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    assert len(rules) == 1 and rules[0].pattern == ""
    rec = rules[0].induction["pattern"]
    assert rec["status"] == "proposed" and rec["passed"] is False and rec["test"].startswith("does not compile")


def test_false_fire_counts_every_accepted_value(stub_gateway: StubServer, stub_task: StubTask):
    """The inducer is shown at most INDUCER_ACCEPTED accepted values, but the false fire rate is measured on all
    of them: a pattern that fires on one accepted value the inducer never saw is refused."""
    faults = price_faults(["5", "4", "7", "6"])
    oks = price_oks([str(100 + i) for i in range(20)])
    critiques = keyed(*faults, *oks)
    unseen: list[str] = []

    def answer(body, headers, world):
        user = body["messages"][1]["content"]
        shown = {line[2:] for line in user.split("PASSED:")[1].splitlines() if line.startswith("* ")}
        assert len(shown) == config.INDUCER_ACCEPTED
        unseen.append(sorted(set(c.value for c in oks) - shown)[0])
        return {"pattern": f"^(?:[4-7]|{unseen[-1]})$", "why": "one digit"}

    stub_gateway.handlers["inducer"] = answer
    rules, _ = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    rec = rules[0].induction["pattern"]
    assert len(unseen) == 1 and rec["status"] == "proposed"
    assert rec["passed"] is False and rec["test"].startswith("fires on 1 of 20 accepted values")
    assert rules[0].pattern == ""


def test_split_seeds_is_seeded_and_holds_values_out():
    values = [str(i) for i in range(30)]
    a = induce.split_seeds(values, random.Random("0|v"))
    b = induce.split_seeds(list(reversed(values)), random.Random("0|v"))
    assert a == b
    seeds, held = a
    assert len(seeds) == config.INDUCER_REJECTED and len(held) == 18 and not set(seeds) & set(held)
    seeds, held = induce.split_seeds(["5", "4", "7"], random.Random(1))
    assert (len(seeds), len(held)) == (2, 1)
    assert induce.split_seeds(["5", "5", "5 "], random.Random(1)) == (["5"], [])


def test_inducer_prompt_caps_values():
    long = ["word " * 80 + f"\nvalue {i}" for i in range(20)]
    system, user = induce.build_inducer_prompt(long, long[:15])
    flagged, passed = user.split("PASSED:")
    flagged_lines = [l for l in flagged.splitlines() if l.startswith("* ")]
    passed_lines = [l for l in passed.splitlines() if l.startswith("* ")]
    assert len(flagged_lines) == config.INDUCER_REJECTED and len(passed_lines) == config.INDUCER_ACCEPTED
    assert all(len(l) <= config.INDUCER_VALUE_CHARS + 2 for l in flagged_lines + passed_lines)
    assert '"pattern"' in system and '"why"' in system and "regular expression" in system
    _, user = induce.build_inducer_prompt(["5"], [])
    assert "PASSED:\n(no values)" in user


def test_propose_through_the_gateway(stub_gateway: StubServer):
    inducer_answers(stub_gateway, {"pattern": "^[4-7]$", "why": "single digits"})
    p = induce.propose(["5", "4"], ["24", "58", "120"], experiment="run/CR/f1")
    assert (p.status, p.pattern, p.why) == ("proposed", "^[4-7]$", "single digits")
    call = stub_gateway.calls("inducer")[-1]
    assert call["headers"]["x-experiment"] == "run/CR/f1"
    assert "FLAGGED:\n* 5\n* 4" in call["body"]["messages"][1]["content"]
    assert induce.propose_pattern(["5", "4"], ["24"])[0] == "^[4-7]$"
    inducer_answers(stub_gateway, "I would use a digit class.")
    p = induce.propose(["5", "3"], ["24"])
    assert (p.status, p.pattern) == ("unparsed", "")
    inducer_answers(stub_gateway, {"pattern": "", "why": "nothing separates them"})
    assert induce.propose(["5", "2"], ["24"]).status == "empty"
    stub_gateway.enqueue("inducer", status=400, error_code="bad_request")
    p = induce.propose(["5", "1"], ["24"])
    assert p.status == "error" and p.pattern == ""
    assert induce.propose([], ["24"]).status == "no_values"


def test_pattern_matches():
    assert induce.pattern_matches("^[4-7]$", "5")
    assert induce.pattern_matches("FEE", "a shipping fee")
    assert not induce.pattern_matches("^[4-7]$", "")
    assert not induce.pattern_matches("x", Error("timeout"))
    assert not induce.pattern_matches("([", "anything")
    assert not induce.pattern_matches("", "anything")
    assert induce.pattern_matches("a; b", ["a", "b"])


def _revolting_price(values=("5", "4", "7", "6", "8")) -> dict:
    """5 checked wrong_kind_of_thing faults among 12 parsed price critiques: 0.42 of the field."""
    faults = price_faults(list(values))
    oks = price_oks(["24", "58", "120", "35", "64", "41", "22"])
    return keyed(*faults, *oks)


def test_inducer_failure_is_recorded_and_the_rule_stays_shapeless(stub_gateway: StubServer, stub_task: StubTask,
                                                                   stub_world: StubWorld):
    """F14: a reply that cannot be read is recorded; the rule continues shapeless, under the revolt guard."""
    inducer_answers(stub_gateway, "no idea")
    rules, _ = induce.candidates(stub_task, world_critiques(stub_world), stub_v0_outputs(stub_world), None,
                                 round=1, items=items_of(stub_task))
    price = rules[0]
    assert price.verdict == "wrong_kind_of_thing" and price.pattern == ""
    assert price.induction["pattern"]["status"] == "unparsed"
    assert price.induction["pattern"]["passed"] is False
    assert price.induction["revolt"]["applied"] is True


def test_a_tested_pattern_exempts_the_rule_from_the_revolt_guard(stub_gateway: StubServer, stub_task: StubTask):
    critiques = _revolting_price()
    inducer_answers(stub_gateway, {"pattern": "^[4-8]$", "why": "one digit"})
    rules, work = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    assert len(rules) == 1 and rules[0].pattern == "^[4-8]$" and rules[0].induction["pattern"]["passed"]
    assert rules[0].induction["revolt"] == {"applied": False, "reason": "tested pattern"}
    assert work == []
    # the same cluster without a shape is withheld from price and, with nothing left, dropped
    inducer_answers(stub_gateway, {"pattern": "", "why": "none"})
    critiques = _revolting_price(("5", "4", "7", "6", "3"))      # another request, so not the cached answer
    rules, work = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=2, items={})
    assert rules == []
    assert [(w.kind, w.check) for w in work] == [("withheld", "revolt")] * 5


def test_failed_shape_test_leaves_the_rule_shapeless(stub_gateway: StubServer, stub_task: StubTask):
    faults = price_faults(["5", "4", "7", "6"])
    oks = price_oks(["24", "58", "120", "35", "64", "41", "22", "9"])
    critiques = keyed(*faults, *oks)
    inducer_answers(stub_gateway, {"pattern": r"^\d$", "why": "one digit"})     # fires on the accepted "9"
    rules, _ = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    assert len(rules) == 1 and rules[0].pattern == ""
    rec = rules[0].induction["pattern"]
    assert rec["status"] == "proposed" and rec["passed"] is False and rec["test"].startswith("fires on 1 of 8")
    assert rules[0].induction["revolt"]["applied"] is True


def test_no_inducer_call_when_the_test_cannot_pass(stub_gateway: StubServer, stub_task: StubTask):
    same = keyed(*price_faults(["5", "5", "5"]), *price_oks(["24", "58", "120", "35", "64", "41", "22", "9"]))
    rules, _ = induce.candidates(stub_task, same, outputs_of(same), None, round=1, items={})
    assert rules[0].induction["pattern"]["status"] == "skipped"            # one distinct value: nothing held out
    few = keyed(*price_faults(["5", "4", "7"]), *price_oks(["24", "58"]))
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(stub_task, few, outputs_of(few), None, round=1, items={})
    assert rules[0].induction["pattern"]["reason"].startswith("2 distinct accepted values")   # F11
    assert stub_gateway.calls("inducer") == []


# --------------------------------------------------------------------------- step 8: the revolt guard

def test_revolt_denominator_leaves_out_unparsed_critiques(stub_gateway: StubServer, stub_task: StubTask):
    """F08: unparsed critiques are not in the denominator (counted as ok, they would hide a revolt)."""
    faults = price_faults(["5", "4", "7"])
    oks = price_oks(["24", "58", "120", "35"])
    unparsed = [crit(f"u{i}", "price", str(30 + i), "", status="unparsed", note="reply is not a JSON object")
                for i in range(3)]
    empties = [crit(f"e{i}", "price", "") for i in range(6)]           # the verdict cannot apply to empty outputs
    critiques = keyed(*faults, *oks, *unparsed, *empties)
    rule = Rule(id="r", verdict="wrong_kind_of_thing", archetype="money", fields=["price"], members=faults)
    assert induce.revolt_shares(rule, critiques, stub_task)["price"] == {"covered": 3, "parsed": 7,
                                                                         "share": 0.4286}
    assert induce.revolt_guard(rule, critiques, stub_task) == ["price"]       # 3 of 10 would have passed
    rules, work = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    assert rules == []
    assert sorted(w.check for w in work if w.kind == "withheld") == ["revolt"] * 3
    assert sorted(w.check for w in work if w.kind == "unchecked") == ["unparsed"] * 3


def test_recovery_verdicts_are_guarded(stub_task: StubTask):
    """G5: a recovery verdict's denominator is the outputs it applies to (empty ones), not the filled ones."""
    missed = [crit(f"g{i}", "product", "", "missing_but_present", quote=name, should_be=name)
              for i, name in enumerate(["Blue Kettle", "Harbor Lamp", "Field Notebook"])]
    empty_ok = [crit("g9", "product", "")]
    filled_ok = [crit(f"h{i}", "product", f"Thing {i}") for i in range(8)]
    critiques = keyed(*missed, *empty_ok, *filled_ok)
    rule = Rule(id="r", verdict="missing_but_present", archetype="short_span", fields=["product"], members=missed)
    assert induce.revolt_shares(rule, critiques, stub_task)["product"] == {"covered": 3, "parsed": 4,
                                                                           "share": 0.75}
    assert induce.revolt_guard(rule, critiques, stub_task) == ["product"]
    rules, work = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    assert rules == [] and [(w.kind, w.check) for w in work] == [("withheld", "revolt")] * 3


def test_code_verdicts_are_not_withheld(stub_task: StubTask):
    """A code witness is a deterministic detector: an off-list label on most of a field still gets its rule."""
    off = [crit(f"v{i}", "status", "available", "not_in_vocabulary", witness='not allowed: "available"')
           for i in range(8)]
    on = [crit(f"w{i}", "status", "in stock") for i in range(4)]
    critiques = keyed(*off, *on)
    rules, work = induce.candidates(stub_task, critiques, outputs_of(critiques), prompts.PromptHistory(stub_task),
                                    round=1, items={})
    assert [(r.verdict, r.fields, r.cluster_size) for r in rules] == [("not_in_vocabulary", ["status"], 8)]
    assert rules[0].induction["revolt"]["shares"]["status"]["share"] == pytest.approx(8 / 12, abs=1e-4)
    assert rules[0].induction["revolt"]["exempt"] == ["status"] and work == []
    assert "in stock; sold out; preorder" in rules[0].instructions["status"]


def test_revolt_guard_off(stub_gateway: StubServer, stub_task: StubTask):
    critiques = _revolting_price()
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(stub_task, critiques, outputs_of(critiques), None, round=1, items={})
    assert len(rules) == 1 and rules[0].induction["revolt"]["applied"] is False and work == []


def test_revolt_withholds_one_field_and_keeps_the_other(stub_gateway: StubServer, stub_task: StubTask):
    task = add_maker(stub_task)
    product = [crit(f"p{i}", "product", f"Kettle {i}", "wrong_kind_of_thing", quote=f"Kettle {i}")
               for i in range(3)] + [crit("p9", "product", "Lamp")]
    maker = [crit(f"m{i}", "maker", f"Lamp {i}", "wrong_kind_of_thing", quote=f"Lamp {i}") for i in range(3)]
    maker += [crit(f"n{i}", "maker", f"Works {i}") for i in range(9)]
    critiques = keyed(*product, *maker)
    rules, work = induce.candidates(task, critiques, outputs_of(critiques), None, round=1, items={})
    assert [(r.fields, r.cluster_size) for r in rules] == [(["maker"], 3)]
    assert rules[0].induction["revolt"]["withheld"] == ["product"]
    assert [(w.kind, w.check, w.field) for w in work] == [("withheld", "revolt", "product")] * 3


# --------------------------------------------------------------------------- step 9: confirmation

LONG = ("The Blue Kettle is a steel kettle that holds two liters", "a brass desk lamp that is sold out for now",
        "One shelf costs 120 dollars and fits any wall")


class FakeCritic:
    """Stands in for critic.critique on confirmation calls: answers by item id and records each call."""

    def __init__(self, answers: dict) -> None:
        self.answers = answers
        self.calls: list[dict] = []

    def __call__(self, task, item, spec, value, **kw):
        self.calls.append({"item": item.id, "field": spec.name, "value": value, **kw})
        verdict, other = self.answers.get(item.id, ("ok", ""))
        if verdict == "error":
            return Critique(item_id=item.id, field=spec.name, value=value, verdict="", status="unparsed",
                            note=f"{critic.CALL_FAILED}: timeout")
        return Critique(item_id=item.id, field=spec.name, value=value, verdict=verdict,
                        status="ok" if verdict == "ok" else "fault", quote="x", found_in_window=True,
                        other_field=other)


def _long_members(task: StubTask, verdict: str = "wrong_kind_of_thing", other: str = "") -> list[Critique]:
    ids = ["s01", "s02", "s04"]
    out = [crit(i, "product", v, verdict, quote=v, other=other) for i, v in zip(ids, LONG)]
    out += [crit("s05", "product", "Granite Mortar", verdict, quote="Granite Mortar", other=other)]
    return out


def test_confirm_on_eight_words_or_more(monkeypatch, stub_task: StubTask):
    task = with_field(stub_task, "product", max_words=None)
    fake = FakeCritic({"s01": ("wrong_kind_of_thing", ""), "s02": ("ok", ""), "s04": ("wrong_kind_of_thing", "")})
    monkeypatch.setattr(critic, "critique", fake)
    members = _long_members(task)
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(task, keyed(*members), {}, None, round=1, items=items_of(task),
                                        peers={"product": ["Zebra Peer"]}, experiment="e1")
    assert [c["item"] for c in fake.calls] == ["s01", "s02", "s04"]          # s05 has 2 words: not asked
    assert all(c["role"] == "confirm" and c["with_peers"] is False for c in fake.calls)
    assert all(c["peers"] == ("Zebra Peer",) and c["experiment"] == "e1" for c in fake.calls)
    assert len(rules) == 1 and rules[0].member_keys == ["s01::product", "s04::product", "s05::product"]
    info = rules[0].induction["confirm"]
    assert info["ran"] and info["asked"] == 3 and info["kept"] == 3
    assert [d["key"] for d in info["dropped"]] == ["s02::product"]
    assert [(w.kind, w.check, w.item_id) for w in work] == [("unchecked", "confirm", "s02")]


def test_confirm_drops_a_rule_left_below_min_support(monkeypatch, stub_task: StubTask):
    task = with_field(stub_task, "product", max_words=None)
    fake = FakeCritic({"s01": ("error", ""), "s02": ("ok", ""), "s04": ("wrong_kind_of_thing", "")})
    monkeypatch.setattr(critic, "critique", fake)
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(task, keyed(*_long_members(task)), {}, None, round=1,
                                        items=items_of(task))
    assert rules == []
    assert sorted((w.kind, w.check, w.item_id) for w in work) == [
        ("below_min_support", "confirm", "s04"), ("below_min_support", "confirm", "s05"),
        ("unchecked", "confirm", "s02"), ("unchecked", "confirm_error", "s01")]


def test_confirm_only_for_rules_that_can_empty(monkeypatch, stub_task: StubTask):
    task = with_field(stub_task, "product", max_words=None)
    fake = FakeCritic({})
    monkeypatch.setattr(critic, "critique", fake)
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(task, keyed(*_long_members(task, "wrapped_value")), {}, None, round=1,
                                     items=items_of(task))
        assert rules[0].instruction_kind == "narrow" and rules[0].cluster_size == 4
        assert rules[0].induction["confirm"]["ran"] is False and fake.calls == []
        with config.override({"CONFIRM_CLEARS": False}):
            rules, _ = induce.candidates(task, keyed(*_long_members(task)), {}, None, round=1,
                                         items=items_of(task))
        assert rules[0].cluster_size == 4 and fake.calls == []


def test_confirm_keeps_code_verdicts_and_checks_the_other_field(monkeypatch, stub_task: StubTask):
    task = with_field(stub_task, "product", max_words=None)
    rule = Rule(id="r", verdict="wrong_field", archetype="short_span", detail="status", instruction_kind="separate",
                fields=["product"], members=_long_members(task, "wrong_field", other="status"))
    fake = FakeCritic({"s01": ("wrong_field", "status"), "s02": ("wrong_field", "price"),
                       "s04": ("wrong_field", "status")})
    monkeypatch.setattr(critic, "critique", fake)
    out = induce.confirm(task, rule, items_of(task))
    assert out.member_keys == ["s01::product", "s04::product", "s05::product"]
    assert rule.member_keys != out.member_keys                         # the input rule is not changed
    coded = Rule(id="c", verdict="not_in_input", archetype="short_span", instruction_kind="require_support",
                 fields=["product"],
                 members=[crit("s01", "product", "an invented name of nine words for this one product",
                               "not_in_input", witness="missing")])
    fake.calls.clear()
    assert induce.confirm(task, coded, items_of(task)).member_keys == ["s01::product"]
    assert fake.calls == []


def test_confirm_finds_items_given_as_a_list(monkeypatch, stub_task: StubTask):
    """candidates() takes the fold's items as a list too: the confirmation of a long member finds its item."""
    task = with_field(stub_task, "product", max_words=None)
    fake = FakeCritic({"s01": ("wrong_kind_of_thing", ""), "s02": ("wrong_kind_of_thing", ""),
                       "s04": ("wrong_kind_of_thing", "")})
    monkeypatch.setattr(critic, "critique", fake)
    with config.override({"REVOLT_GUARD": False}):
        rules, work = induce.candidates(task, keyed(*_long_members(task)), {}, None, round=1, items=task.items())
        assert [c["item"] for c in fake.calls] == ["s01", "s02", "s04"]
        assert len(rules) == 1 and rules[0].cluster_size == 4 and work == []
        with pytest.raises(KeyError, match="not in `items`"):      # a long member whose item is missing is loud
            induce.candidates(task, keyed(*_long_members(task)), {}, None, round=1, items=[])


def test_confirm_reads_the_kind_from_the_verdict(monkeypatch, stub_task: StubTask):
    """A rule built without instruction_kind is confirmed by its verdict's kind, not skipped."""
    task = with_field(stub_task, "product", max_words=None)
    fake = FakeCritic({"s01": ("wrong_kind_of_thing", ""), "s02": ("ok", ""), "s04": ("wrong_kind_of_thing", "")})
    monkeypatch.setattr(critic, "critique", fake)
    bare = Rule(id="r", verdict="wrong_kind_of_thing", archetype="short_span", fields=["product"],
                members=_long_members(task))
    out = induce.confirm(task, bare, items_of(task))
    assert out.induction["confirm"]["ran"] and out.member_keys == ["s01::product", "s04::product", "s05::product"]
    narrow = Rule(id="n", verdict="wrapped_value", archetype="short_span", fields=["product"],
                  members=_long_members(task, "wrapped_value"))
    assert induce.confirm(task, narrow, items_of(task)).induction["confirm"]["ran"] is False


def test_confirm_through_the_gateway(stub_gateway: StubServer, stub_task: StubTask):
    """The confirmation call is role "confirm", without the peers line, through the real critic."""
    task = with_field(stub_task, "product", max_words=None)

    def answer(body, headers, world):
        text = "\n".join(m["content"] for m in body["messages"])
        item_id = world.find_item(text)
        if item_id in ("s01", "s04"):
            return {"verdict": "wrong_kind_of_thing", "quote": world.texts[item_id].split(".")[0], "note": "a phrase"}
        return {"verdict": "ok", "quote": "", "note": ""}

    stub_gateway.handlers["confirm"] = answer
    rule = Rule(id="r", verdict="wrong_kind_of_thing", archetype="short_span", instruction_kind="redefine",
                fields=["product"], members=_long_members(task))
    out = induce.confirm(task, rule, items_of(task), peers={"product": ["Zebra Peer"]})
    assert out.member_keys == ["s01::product", "s04::product", "s05::product"]
    calls = stub_gateway.calls("confirm")
    assert len(calls) == 3 and stub_gateway.calls("critic") == []
    assert all("Zebra Peer" not in json.dumps(c["body"]) for c in calls)
    assert all(c["body"]["max_tokens"] == config.CONFIRM_MAX_TOKENS for c in calls)


# --------------------------------------------------------------------------- the candidate list

def test_staging_order(stub_task: StubTask):
    five = price_faults(["5", "4", "7", "6", "8"])
    absent = [crit(f"t{i}", "product", "Classic Mug", "not_in_input", witness="missing") for i in range(3)]
    off = [crit(f"v{i}", "status", "available", "not_in_vocabulary", witness="not allowed") for i in range(3)]
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(stub_task, keyed(*off, *absent, *five), {}, prompts.PromptHistory(stub_task),
                                     round=1, items={})
    assert [(r.cluster_size, r.verdict) for r in rules] == [(5, "wrong_kind_of_thing"), (3, "not_in_input"),
                                                           (3, "not_in_vocabulary")]
    key = induce.staging_key
    assert sorted(rules, key=lambda r: key(r, stub_task)) == rules


def test_one_instruction_per_verdict_and_detail_per_field(stub_gateway: StubServer, stub_task: StubTask,
                                                          stub_world: StubWorld):
    """A fault that persists under its own rule goes to the worklist, not into a second instruction."""
    history = prompts.PromptHistory(stub_task)
    critiques = world_critiques(stub_world)
    rules, _ = induce.candidates(stub_task, critiques, stub_v0_outputs(stub_world), history, round=1, items={},
                                 seed=1)
    history.commit(history.stage(rules[0], "price"))
    rules, work = induce.candidates(stub_task, critiques, stub_v0_outputs(stub_world), history, round=2, items={})
    assert [(r.verdict, r.id) for r in rules] == [("not_in_input", "not_in_input-short_span-02")]
    assert [(w.kind, w.check, w.item_id) for w in work] == [("persists_under_rule", "one_per_field", i)
                                                            for i in ("s06", "s07", "s08", "s09")]


def test_a_refused_text_is_not_staged_again(stub_gateway: StubServer, stub_task: StubTask, stub_world: StubWorld):
    """F19: the same text in the same field on the same block, refused before, is not a candidate again; a
    refusal for failed calls is not final."""
    history = prompts.PromptHistory(stub_task)
    critiques = world_critiques(stub_world)
    outputs = stub_v0_outputs(stub_world)
    rules, _ = induce.candidates(stub_task, critiques, outputs, history, round=1, items={})
    price = rules[0]
    history.refuse(price, "price", "fixes", history.stage(price, "price"))
    rules, work = induce.candidates(stub_task, critiques, outputs, history, round=2, items={})
    assert [r.verdict for r in rules] == ["not_in_input"]
    assert [(w.kind, w.check) for w in work] == [("refused", "refused_before")] * 4
    other = prompts.PromptHistory(stub_task)
    rules, _ = induce.candidates(stub_task, critiques, outputs, other, round=1, items={})
    other.refuse(rules[0], "price", "errors", other.stage(rules[0], "price"))
    rules, _ = induce.candidates(stub_task, critiques, outputs, other, round=2, items={})
    assert [r.verdict for r in rules] == ["wrong_kind_of_thing", "not_in_input"]


def test_unrenderable_field_is_withheld(stub_task: StubTask):
    """A vocabulary rule on a closed field without declared values cannot be rendered there."""
    task = with_field(stub_task, "status", choices=())
    off = [crit(f"v{i}", "status", "available", "not_in_vocabulary", witness="not allowed") for i in range(3)]
    rules, work = induce.candidates(task, keyed(*off), {}, None, round=1, items={})
    assert rules == []
    assert ("withheld", "unrenderable") in kinds(work) and ("below_min_support", "blocked") not in kinds(work)


def test_archetype_scope(stub_task: StubTask):
    task = add_maker(stub_task)
    members = [crit(f"p{i}", "product", f"Kettle {i}", "wrong_kind_of_thing", quote=f"Kettle {i}")
               for i in range(3)]
    with config.override({"REVOLT_GUARD": False}):
        rules, _ = induce.candidates(task, keyed(*members), {}, None, round=1, items={})
        assert rules[0].fields == ["product"] and rules[0].induction["transferred"] == []
        with config.override({"ARCHETYPE_SCOPE": True}):
            rules, _ = induce.candidates(task, keyed(*members), {}, None, round=1, items={})
    assert rules[0].fields == ["product", "maker"] and rules[0].induction["transferred"] == ["maker"]
    assert set(rules[0].instructions) == {"product", "maker"}
    assert {c.field for c in rules[0].members} == {"product"} and rules[0].cluster_size == 3


def test_seed_rules_come_first_in_round_one(stub_gateway: StubServer, stub_task: StubTask, stub_world: StubWorld):
    task = with_field(stub_task, "product", seed_rules=("Copy the name exactly as the listing prints it.",))
    history = prompts.PromptHistory(task)
    critiques = world_critiques(stub_world)
    rules, _ = induce.candidates(task, critiques, stub_v0_outputs(stub_world), history, round=1, items={})
    seed = rules[0]
    assert seed.source == "person" and seed.fields == ["product"] and seed.members == []
    assert seed.instructions == {"product": "Copy the name exactly as the listing prints it."}
    assert history.blocked(seed, "product") == ""
    assert [r.verdict for r in rules[1:]] == ["wrong_kind_of_thing", "not_in_input"]
    rules, _ = induce.candidates(task, critiques, stub_v0_outputs(stub_world), history, round=2, items={})
    assert all(r.source == "induced" for r in rules)


def test_every_candidate_is_well_formed(stub_gateway: StubServer, stub_task: StubTask, stub_world: StubWorld):
    critiques = world_critiques(stub_world)
    critiques.update(keyed(*[crit(f"v{i}", "status", "available", "not_in_vocabulary", witness="not allowed")
                             for i in range(3)]))
    critiques[("s01", "status")] = crit("s01", "status", "in stock", "", status="unparsed")
    rules, work = induce.candidates(stub_task, critiques, stub_v0_outputs(stub_world),
                                    prompts.PromptHistory(stub_task), round=1, items=items_of(stub_task))
    assert len({r.id for r in rules}) == len(rules)
    for r in rules:
        assert r.cluster_size >= config.MIN_SUPPORT
        assert r.cluster_size == induce.support(r.verdict, r.detail, r.members) == len(r.members)
        assert set(r.instructions) == set(r.fields) and {c.field for c in r.members} <= set(r.fields)
        assert all(induce.acts(c, stub_task) for c in r.members)
        json.dumps(r.induction)                            # recorded as JSON in candidates.jsonl
    assert all(w.kind in WORK_KINDS for w in work)
    assert [(w.kind, w.check) for w in work] == [("unchecked", "unparsed")]


def test_items_may_be_a_list(stub_gateway: StubServer, stub_task: StubTask, stub_world: StubWorld):
    critiques = world_critiques(stub_world)
    a, _ = induce.candidates(stub_task, critiques, {}, None, round=1, items=stub_task.items())
    assert [r.verdict for r in a] == ["wrong_kind_of_thing", "not_in_input"]
    assert not any(is_empty(c.value) for c in a[0].members)


def test_a_bounded_repeat_that_can_split_text_more_than_one_way_is_refused():
    # A bound does not make it safe: the search grows with a high power of the value's length.
    assert induce.nested_quantifier(r"^(?:\w+\s?){2,5}$")
    assert induce.nested_quantifier(r"(?:a|aa){3}")
    # Repeats whose rounds cannot trade characters stay allowed, bounded or not.
    assert not induce.nested_quantifier(r"^\d{1,3}(?:,\d{3})*$")
    assert not induce.nested_quantifier(r"^\w+(\s+\w+){4,}$")
    assert not induce.nested_quantifier(r"^[A-Z]{2,5}$")
    # Two rounds at most: the cost stays at most quadratic, so it is not refused.
    assert not induce.nested_quantifier(r"^(?:\w+\s?){1,2}$")
