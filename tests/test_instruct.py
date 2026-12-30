"""Instruction templates (instruct.py): frozen strings filled from the spec only, one empty sentence per
restrictive kind, label pairs for contradicted labels, and one instruction per (verdict, detail) per field."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from checked_reasons import config, critic, instruct, verdicts
from checked_reasons.prompts import PromptHistory
from checked_reasons.types import Choice, Critique, FieldSpec, NumberSpec, PromptSpec, Rule

from conftest import StubTask

REPO = Path(__file__).resolve().parent.parent
TASK_IDS = ("squad2", "e2e", "banking77", "cord")


# --------------------------------------------------------------------------- helpers

def _fields_from_spec(task_id: str) -> tuple[FieldSpec, ...]:
    """FieldSpecs from a frozen spec's method keys (the test's own reader, independent of task.py)."""
    spec = json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))
    out = []
    for f in spec["fields"]:
        number = f.get("number")
        settled = f.get("settled_by") or "critic"
        out.append(FieldSpec(
            name=f["name"], label=f["label"], definition=f["definition"], value_type=f["value_type"],
            grounding=f["grounding"], choices=tuple(Choice(c) if isinstance(c, str) else Choice(**c)
                                                    for c in f.get("choices", [])),
            item_type=f.get("item_type"), max_words=f.get("max_words"),
            number=NumberSpec(**number) if number else None, archetype=f.get("archetype"),
            empty_allowed=f.get("empty_allowed", True), empty_rule=f.get("empty_rule"),
            format=f.get("format", ""), settled_by="code" if settled.startswith("code") else "critic"))
    return tuple(out)


class FakeTask:
    """Just enough of a Task for render_instruction: fields, and prompts it must never read."""

    def __init__(self, name: str, fields: tuple[FieldSpec, ...], system: str = "SYSTEM TEXT NEVER READ") -> None:
        self.name = name
        self.fields = fields
        self.prompts = {"natural": PromptSpec(system=system, user="{text}"),
                        "planted": PromptSpec(system=system + " planted", user="{text}")}
        self.prompt = self.prompts["natural"]

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)


def _crit(field: str, value="v", *, verdict="wrong_kind_of_thing", item="i1", quote="", witness="", note="",
          should_be="", other_field="", claim_checked=True, status="fault") -> Critique:
    return Critique(item_id=item, field=field, value=value, verdict=verdict, status=status, quote=quote,
                    found_in_window=bool(quote), found_in_input=bool(quote), witness=witness,
                    should_be=should_be, other_field=other_field, claim_checked=claim_checked, note=note)


def _rule(verdict: str, members: list[Critique], *, archetype="a", detail="", rid=None) -> Rule:
    return Rule(id=rid or f"{verdict}-{archetype}-01", verdict=verdict, archetype=archetype, detail=detail,
                members=members, fields=sorted({m.field for m in members}))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;])\s+(?=[A-Z])", text) if s.strip()]


def _words(text: str) -> set[str]:
    return {w.casefold() for w in re.findall(r"[^\W_]+", text)}


# Which verdicts apply to which fields: the verdict table itself (an empty-only verdict in its empty state).
def _applies(verdict: str, f: FieldSpec, n_fields: int) -> bool:
    return verdicts.applies(verdict, f, empty=verdict in verdicts.EMPTY_ONLY, n_fields=n_fields)


def _members_for(verdict: str, f: FieldSpec, fields: tuple[FieldSpec, ...]) -> list[Critique]:
    """Three checked members carrying model text that must never reach an instruction (quotes, witnesses), plus
    a note all three repeat (the one model text that may)."""
    other = next(o for o in fields if o.name != f.name) if len(fields) > 1 else f
    out = []
    for i in range(3):
        if verdicts.SETTLED_BY_OF[verdict] == "code":
            out.append(_crit(f.name, "zqxvalue", verdict=verdict, item=f"i{i}", witness="zqxwitness reply is not JSON"))
        elif verdict == "contradicted" and f.closed:
            out.append(_crit(f.name, f.choice_values[1], verdict=verdict, item=f"i{i}", quote="zqxquote here",
                             should_be=f.choice_values[0], note="a repeated note"))
        else:
            out.append(_crit(f.name, "zqxvalue", verdict=verdict, item=f"i{i}", quote="zqxquote here",
                             note="a repeated note", other_field=other.name))
    return out


def _spec_words(f: FieldSpec, fields: tuple[FieldSpec, ...]) -> set[str]:
    parts = [f.label, f.definition, f.separator, str(f.max_words or "")]
    parts += [c.value + " " + c.description for c in f.choices]
    parts += [o.label for o in fields]
    if f.number is not None:
        parts += [str(int(x)) if float(x).is_integer() else str(x)
                  for x in (f.number.min, f.number.max) if x is not None]
    return _words(" ".join(parts))


TEMPLATE_WORDS = _words(" ".join(instruct.TEMPLATES.values()))


def _all_task_fields():
    tasks = {tid: _fields_from_spec(tid) for tid in TASK_IDS}
    tasks["stub"] = StubTask().fields
    return tasks


# --------------------------------------------------------------------------- frozen strings

def test_templates_are_frozen_with_a_hash(monkeypatch):
    assert instruct.template_sha256() == instruct.TEMPLATES_SHA256
    assert re.fullmatch(r"[0-9a-f]{64}", instruct.TEMPLATES_SHA256)
    changed = dict(instruct.TEMPLATES)
    changed["format.number"] = changed["format.number"].replace("digits", "numerals")
    monkeypatch.setattr(instruct, "TEMPLATES", changed)
    assert instruct.template_sha256() != instruct.TEMPLATES_SHA256
    monkeypatch.undo()
    monkeypatch.setattr(instruct, "PAIR_JOIN", "; ")
    assert instruct.template_sha256() != instruct.TEMPLATES_SHA256


def test_every_instruction_kind_has_a_template():
    kinds = {k.split(".")[0] for k in instruct.TEMPLATES}
    assert kinds == set(instruct.INSTRUCTION_KINDS)
    assert set(verdicts.INSTRUCTION_OF.values()) - {"none"} == set(instruct.INSTRUCTION_KINDS)
    assert instruct.RESTRICTIVE == set(instruct.EMPTY_SENTENCE)
    for text in instruct.TEMPLATES.values():
        assert "\u2013" not in text and "\u2014" not in text and text.isascii()


# --------------------------------------------------------------------------- filled from the spec only

@pytest.mark.parametrize("task_id", (*TASK_IDS, "stub"))
def test_every_template_fills_from_the_spec_only(task_id):
    fields = _all_task_fields()[task_id]
    task = FakeTask(task_id, fields)
    rendered = 0
    for f in fields:
        for verdict in verdicts.VERDICT_KEYS[1:]:
            if not _applies(verdict, f, len(fields)) or (verdict == "wrong_field" and len(fields) < 2):
                continue
            detail = next(o.name for o in fields if o.name != f.name) if verdict == "wrong_field" else ""
            rule = _rule(verdict, _members_for(verdict, f, fields), detail=detail)
            text = instruct.render_instruction(rule, f, task)
            rendered += 1
            assert text and text == text.strip() and "\n" not in text
            assert "{" not in text.replace(f.definition, "") and "}" not in text.replace(f.definition, "")
            assert "zqx" not in text, (verdict, f.name, text)
            allowed = TEMPLATE_WORDS | _spec_words(f, fields) | _words("a repeated note")
            assert _words(text) <= allowed, (verdict, f.name, _words(text) - allowed)
            # the repeated note is the only model text that may enter, and only a wrong-kind rule takes it
            assert ("It is not a repeated note." in text) == (verdict == "wrong_kind_of_thing"), (verdict, text)
            kind = verdicts.INSTRUCTION_OF[verdict]
            if kind in instruct.RESTRICTIVE:
                assert text.endswith(instruct.EMPTY_SENTENCE[kind]) == f.empty_allowed, (verdict, f.name, text)
            if verdict not in ("bad_format",) and not (verdict == "contradicted" and f.closed):
                if verdict != "not_in_vocabulary":
                    assert f.label in text, (verdict, f.name, text)
    assert rendered >= len(fields) * 4


class _Recording(dict):
    """A template table that records which keys a rendering reads."""

    def __init__(self, data, used: set) -> None:
        super().__init__(data)
        self.used = used

    def __getitem__(self, key):
        self.used.add(key)
        return super().__getitem__(key)


def test_every_template_is_reachable(monkeypatch):
    """No frozen sentence is dead: rendering every verdict on the four tasks' fields, the stub's, and a few fields
    of the shapes those tasks lack (no word limit, a full range, a maximum only, lists, described labels) reads
    every key of the table."""
    used: set[str] = set()
    monkeypatch.setattr(instruct, "TEMPLATES", _Recording(instruct.TEMPLATES, used))
    extra = (
        FieldSpec(name="plain", label="Plain", definition="Some words.", value_type="span", grounding="quoted"),
        FieldSpec(name="age", label="Age", definition="The age in years.", value_type="number", grounding="quoted",
                  number=NumberSpec(integer=True, min=0, max=120)),
        FieldSpec(name="rank", label="Rank", definition="The rank.", value_type="number", grounding="quoted",
                  number=NumberSpec(max=99)),
        FieldSpec(name="colors", label="Colors", definition="The colors offered.", value_type="list",
                  grounding="assigned", item_type="label", choices=(Choice("red"), Choice("blue"))),
        FieldSpec(name="tags", label="Tags", definition="Every tag.", value_type="list", grounding="quoted",
                  item_type="span", separator=" | "),
        FieldSpec(name="mood", label="Mood", definition="How the writer feels.", value_type="label",
                  grounding="assigned", choices=(Choice("glad", "A happy message."), Choice("sad", "A sad one."))),
        FieldSpec(name="note", label="Note", definition="The words that show it.", value_type="span",
                  grounding="quoted", max_words=20, empty_allowed=False),
    )
    witnesses = ("reply is not JSON", "not a number: \"about five\"", "9 words, at most 6",
                 "empty, but this field may not be empty", "entries not separated")
    for fields in (*_all_task_fields().values(), extra):
        task = FakeTask("t", fields)
        for f in fields:
            for verdict in verdicts.VERDICT_KEYS[1:]:
                if not _applies(verdict, f, len(fields)):
                    continue
                detail = next(o.name for o in fields if o.name != f.name) if verdict == "wrong_field" else ""
                if verdict == "bad_format":
                    for w in witnesses:
                        members = [_crit(f.name, "x", verdict=verdict, item=f"i{i}", witness=w) for i in range(3)]
                        instruct.render_instruction(_rule(verdict, members), f, task)
                    continue
                instruct.render_instruction(_rule(verdict, _members_for(verdict, f, fields), detail=detail), f, task)
    assert used == set(instruct.TEMPLATES), sorted(set(instruct.TEMPLATES) - used)


def test_the_prompt_is_never_read():
    """The planted e2e prompt deletes priceRange's allowed values; the instruction still lists them from the spec,
    and no prompt text changes any instruction."""
    fields = _fields_from_spec("e2e")
    price = next(f for f in fields if f.name == "priceRange")
    rule = _rule("not_in_vocabulary", [_crit("priceRange", "pricey", verdict="not_in_vocabulary",
                                             witness="not an allowed value")])
    a = instruct.render_instruction(rule, price, FakeTask("e2e", fields, system="one prompt"))
    b = instruct.render_instruction(rule, price, FakeTask("e2e", fields, system="ALLOWED VALUES: nothing here"))
    assert a == b
    assert a == ("Answer with exactly one of these values, copied exactly: cheap; moderate; high; less than "
                 "\u00a320; \u00a320-25; more than \u00a330. If none applies or the input does not state it, answer "
                 "with an empty value.")


def test_the_wrong_field_example_renders_exactly():
    fields = _fields_from_spec("e2e")
    near = next(f for f in fields if f.name == "near")
    members = [_crit("near", "riverside", verdict="wrong_field", item=f"i{i}", quote="in the riverside area",
                     other_field="area") for i in range(3)]
    rule = _rule("wrong_field", members, archetype="entity_name", detail="area")
    assert instruct.render_instruction(rule, near, FakeTask("e2e", fields)) == (
        "Do not put the Area in Near. Near is: A named place that it is close to, copied as written.")


# --------------------------------------------------------------------------- empty sentences

@pytest.mark.parametrize("verdict,kind", [("not_in_input", "require_support"), ("uncorroborated", "require_support"),
                                          ("wrong_kind_of_thing", "redefine"), ("pointer_not_value", "redefine"),
                                          ("implausible_value", "redefine"), ("not_in_vocabulary", "vocabulary")])
def test_restrictive_kinds_have_their_own_empty_sentence(verdict, kind):
    task = StubTask()
    field = {"vocabulary": "status"}.get(kind, "price")
    spec = task.field(field)
    members = [_crit(field, "5", verdict=verdict, item=f"i{i}", quote="plus 5 dollars shipping",
                     note="a shipping fee", witness="x" if verdicts.SETTLED_BY_OF[verdict] == "code" else "")
               for i in range(3)]
    text = instruct.render_instruction(_rule(verdict, members), spec, task)
    sentences = _sentences(text)
    empty = instruct.EMPTY_SENTENCE[kind]
    assert empty in sentences, (text, sentences)
    assert sentences[-1] == empty
    assert all("empty" not in s for s in sentences if s != empty)


@pytest.mark.parametrize("verdict", ["not_in_input", "not_in_vocabulary", "missing_but_present",
                                     "wrong_kind_of_thing"])
def test_a_field_that_may_not_be_empty_is_never_told_to_answer_empty(verdict):
    fields = _fields_from_spec("banking77")
    task = FakeTask("banking77", fields)
    name = {"not_in_input": "evidence", "wrong_kind_of_thing": "evidence"}.get(verdict, "intent")
    spec = task.field(name)
    assert spec.empty_allowed is False
    members = [_crit(name, "", verdict=verdict, item=f"i{i}", quote="my card", note="a reason",
                     witness="w" if verdicts.SETTLED_BY_OF[verdict] == "code" else "") for i in range(3)]
    text = instruct.render_instruction(_rule(verdict, members), spec, task)
    assert "empty" not in text.casefold(), text
    if verdict == "not_in_vocabulary":
        assert text.startswith("Answer with exactly one of these values, copied exactly: activate_my_card; ")
        assert text.endswith("wrong_exchange_rate_for_cash_withdrawal.") and text.count("; ") == 76


def test_a_recover_rule_and_a_restrictive_rule_share_no_sentence():
    task = StubTask()
    spec = task.field("product")
    restrict = instruct.render_instruction(
        _rule("not_in_input", [_crit("product", "Classic Mug", verdict="not_in_input", witness="mug")]), spec, task)
    recover = instruct.render_instruction(
        _rule("missing_but_present", [_crit("product", "", verdict="missing_but_present", quote="Blue Kettle")]),
        spec, task)
    assert restrict == ("Give only what the input states for Product. Do not infer it, guess it or complete it "
                        "from general knowledge. If the input does not state it, answer with an empty value.")
    assert recover == ("The input may state Product in other words than its name. If any part of the input states "
                       "it, copy that part. Leave it empty only if nothing in the input addresses Product.")
    assert not set(_sentences(restrict)) & set(_sentences(recover))
    status = task.field("status")
    closed = instruct.render_instruction(
        _rule("missing_but_present", [_crit("status", "", verdict="missing_but_present", quote="in stock")]),
        status, task)
    assert "answer with the allowed value it means" in closed and "copy that part" not in closed


# --------------------------------------------------------------------------- kind sentences and sub-cases

def test_require_support_adds_the_number_sentence_on_number_fields():
    task = StubTask()
    text = instruct.render_instruction(
        _rule("uncorroborated", [_crit("price", "5", verdict="uncorroborated", quote="plus 5 dollars")]),
        task.field("price"), task)
    assert text == ("Give only what the input states for Price. Do not infer it, guess it or complete it from "
                    "general knowledge. A number that counts or measures something else is not the answer. If the "
                    "input does not state it, answer with an empty value.")


def test_wrong_kind_sentence_only_with_a_majority_note():
    task = StubTask()
    spec = task.field("price")
    quotes = ["plus 5 dollars shipping", "with 4 dollars shipping", "and 7 dollars shipping"]
    three = [_crit("price", q.split()[1], item=f"s{i}", quote=q, note=n)
             for i, (q, n) in enumerate(zip(quotes, ["A shipping fee.", "a shipping fee", "this is a  Shipping fee"]))]
    assert instruct.render_instruction(_rule("wrong_kind_of_thing", three), spec, task) == (
        "Price must be the price of one unit, in dollars. It is not a shipping fee. If the input gives no such value, "
        "answer with an empty value.")
    two = three[:2] + [_crit("price", "7", item="s9", quote=quotes[2], note="the delivery charge")]
    assert instruct.render_instruction(_rule("wrong_kind_of_thing", two), spec, task) == (
        "Price must be the price of one unit, in dollars. If the input gives no such value, answer with an empty "
        "value.")
    with config.override({"MIN_SUPPORT": 2}):
        assert "It is not a shipping fee." in instruct.render_instruction(_rule("wrong_kind_of_thing", two), spec, task)
    negated = [_crit("price", "5", item=f"s{i}", quote=q, note="Not the unit price") for i, q in enumerate(quotes)]
    assert instruct.majority_note(negated) == "not the unit price"
    assert "It is not" not in instruct.render_instruction(_rule("wrong_kind_of_thing", negated), spec, task)


def test_majority_note():
    m = [_crit("price", note=n, item=f"i{k}") for k, n in enumerate(
        ["a fee", "A fee.", "'a fee'", "a tax", "a tax", "a tax", ""])]
    assert instruct.majority_note(m) == "a fee"          # tie at 3: text order decides
    assert instruct.majority_note(m[1:5]) == ""           # two of each
    assert instruct.majority_note([]) == ""
    assert instruct.majority_note(m + [_crit("price", note="it is a tax", item="i9")]) == "a tax"


def test_notes_of_other_fields_do_not_count():
    task = StubTask()
    members = [_crit("price", "5", item="s1", quote="plus 5 dollars shipping", note="a fee"),
               _crit("product", "x", item="s2", quote="The Linen Apron", note="a fee"),
               _crit("product", "y", item="s3", quote="Copper Ladle", note="a fee")]
    text = instruct.render_instruction(_rule("wrong_kind_of_thing", members), task.field("price"), task)
    assert "It is not" not in text


def test_pointer_and_implausible_sentences():
    task = StubTask()
    price = task.field("price")
    pointer = instruct.render_instruction(
        _rule("pointer_not_value", [_crit("price", "see note 2", verdict="pointer_not_value", quote="x")]), price, task)
    assert pointer == ("Price must be the price of one unit, in dollars. Give the value itself, not a reference to "
                       "where it is stated. If the input gives no such value, answer with an empty value.")
    rule = _rule("implausible_value", [_crit("price", "-3", verdict="implausible_value", witness="below 0")])
    assert "It must be a plausible value of at least 0." in instruct.render_instruction(rule, price, task)
    both = FieldSpec(name="age", label="Age", definition="The age in years.", value_type="number",
                     grounding="quoted", number=NumberSpec(integer=True, min=0, max=120.5))
    t2 = FakeTask("t", (both,))
    assert "It must be a plausible value between 0 and 120.5." in instruct.render_instruction(rule, both, t2)
    top = FieldSpec(name="age", label="Age", definition="The age in years.", value_type="number",
                    grounding="quoted", number=NumberSpec(max=99))
    at_most = instruct.render_instruction(rule, top, FakeTask("t", (top,)))
    assert "It must be a plausible value of at most 99." in at_most
    none = FieldSpec(name="age", label="Age", definition="UK age band.", value_type="span", grounding="quoted")
    text = instruct.render_instruction(rule, none, FakeTask("t", (none,)))
    assert text.startswith("Age must be UK age band. It must be a plausible value. ")


def test_narrow_level_complete_and_format():
    task = StubTask()
    product, price = task.field("product"), task.field("price")
    narrow = instruct.render_instruction(_rule("sentence_not_value", [
        _crit("product", "The Blue Kettle is a steel kettle", verdict="sentence_not_value", quote="q")]), product, task)
    assert narrow == ("Answer with only the Product itself, copied as written, without the title, heading or "
                      "sentence around it, in at most 6 words.")
    level = instruct.render_instruction(_rule("wrong_granularity", [
        _crit("price", "48", verdict="wrong_granularity", quote="q")]), price, task)
    assert level == ("Give Price at the level this field asks for: The price of one unit, in dollars. Do not give a "
                     "part of it, one entry of several, or a larger total instead.")
    assert instruct.render_instruction(_rule("partially_extracted", [
        _crit("product", "Kettle", verdict="partially_extracted", quote="q")]), product, task) == (
        "Give the whole Product, not part of it.")
    tags = FieldSpec(name="tags", label="Tags", definition="Every tag.", value_type="list", grounding="quoted",
                     item_type="span", separator=" | ")
    t2 = FakeTask("t", (tags,))
    assert instruct.render_instruction(_rule("partially_extracted", [_crit("tags", ["a"], verdict="partially_extracted",
                                                                           quote="q")]), tags, t2) == (
        "Give every entry the input states for Tags, not only the first.")

    def fmt(spec, witness, task_=task, detail=""):
        members = [_crit(spec.name, "x", verdict="bad_format", item=f"i{i}", witness=witness) for i in range(3)]
        return instruct.render_instruction(_rule("bad_format", members, detail=detail), spec, task_)

    assert fmt(price, "not a number: about five") == "Answer with only the number, in digits, without words or units."
    assert fmt(price, "reply is not JSON") == "Return only the JSON object, on one line, with the keys given."
    assert fmt(product, "9 words, at most 6") == "Answer in at most 6 words."
    assert fmt(tags, "entries not separated", t2) == "Give the entries separated by ' | '."
    assert fmt(product, "9 words, at most 6", detail="reply") == (
        "Return only the JSON object, on one line, with the keys given.")
    assert fmt(product, "9 words, at most 6", detail="number") == "Answer in at most 6 words."   # unusable detail
    with pytest.raises(ValueError, match="no format sentence"):       # no sentence fits "form" on a span field
        fmt(product, "the value does not have the field's form")
    assert fmt(price, "the value does not have the field's form") == (
        "Answer with only the number, in digits, without words or units.")
    evidence = FieldSpec(name="evidence", label="Evidence", definition="The words that show it.", value_type="span",
                         grounding="quoted", max_words=20, empty_allowed=False, settled_by="code")
    assert fmt(evidence, "empty, but this field may not be empty", FakeTask("t", (evidence,))) == (
        "Give a value for Evidence on every input; this field may not be empty.")
    assert fmt(evidence, "21 words, at most 20", FakeTask("t", (evidence,)), detail="length") == (
        "Answer in at most 20 words.")
    # "required" never enters a field whose own EMPTY line allows an empty answer
    assert fmt(price, "empty, but this field may not be empty", detail="required") == (
        "Answer with only the number, in digits, without words or units.")
    assert fmt(product, "empty, but this field may not be empty") == (
        "Return only the JSON object, on one line, with the keys given.")


def test_form_case_on_a_one_value_field_has_no_sentence():
    """The task parser's witnesses "several values where the field takes one" and "an object where the field takes
    a value" are the format case "form". On a label or span field the JSON reply sentence does not address them,
    so the rule cannot be rendered there (the history reads it as unrenderable); on a number field the number
    sentence, and on a list field the list sentence, still ask for the form the field takes."""
    fields = _fields_from_spec("e2e") + _fields_from_spec("banking77")
    task = FakeTask("t", fields)
    tags = FieldSpec(name="tags", label="Tags", definition="Every tag.", value_type="list", grounding="quoted",
                     item_type="span", separator=" | ")
    total = next(f for f in _fields_from_spec("cord") if f.name == "total")

    def rule_for(spec, witness, detail="form"):
        members = [_crit(spec.name, "x", verdict="bad_format", item=f"i{i}", witness=witness) for i in range(3)]
        return _rule("bad_format", members, archetype="label", detail=detail)

    for name in ("food", "name", "familyFriendly", "intent", "evidence"):
        spec = task.field(name)
        for witness in ("several values where the field takes one", "an object where the field takes a value"):
            assert critic.format_case(witness) == "form"
            for detail in ("form", ""):
                with pytest.raises(ValueError, match="no format sentence"):
                    instruct.render_instruction(rule_for(spec, witness, detail), spec, task)
    # a real reply fault in the same field still renders the reply sentence
    food = task.field("food")
    assert instruct.render_instruction(rule_for(food, "reply is not JSON", "reply"), food, task) == (
        "Return only the JSON object, on one line, with the keys given.")
    assert instruct.render_instruction(rule_for(total, "several values where the field takes one"), total,
                                       FakeTask("t", (total,))) == (
        "Answer with only the number, in digits, without words or units.")
    assert instruct.render_instruction(rule_for(tags, "an object where the field takes a value"), tags,
                                       FakeTask("t", (tags,))) == "Give the entries separated by ' | '."
    stub = StubTask()
    history = PromptHistory(stub)
    rule = rule_for(stub.field("status"), "several values where the field takes one")
    rule.id = history.next_rule_id("bad_format", "label")
    assert history.blocked(rule, "status") == "unrenderable"
    assert instruct.template_sha256() == instruct.TEMPLATES_SHA256          # no frozen sentence changed


def test_vocabulary_on_a_list_of_labels():
    spec = FieldSpec(name="colors", label="Colors", definition="The colors offered.", value_type="list",
                     grounding="assigned", item_type="label", choices=(Choice("red"), Choice("blue")))
    rule = _rule("not_in_vocabulary", [_crit("colors", ["teal"], verdict="not_in_vocabulary", witness="teal")])
    text = instruct.render_instruction(rule, spec, FakeTask("t", (spec,)))
    assert text == ("Give only entries from these values, copied exactly: red; blue. If none applies or the input does "
                    "not state it, answer with an empty value.")


# --------------------------------------------------------------------------- label pairs (M9)

def test_contradicted_labels_list_every_checked_pair_in_one_rule():
    fields = _fields_from_spec("banking77")
    task = FakeTask("banking77", fields)
    intent = task.field("intent")

    def c(answered, claimed, item, checked=True, verdict="contradicted"):
        return _crit("intent", answered, verdict=verdict, item=item, quote="q", should_be=claimed,
                     claim_checked=checked)

    members = [
        c("transfer_timing", "pending_transfer", "a1"),
        c("transfer_timing", "pending_transfer", "a2"),
        c("transfer_fee_charged", "card_payment_fee_charged", "a3"),
        c("transfer_into_account", "top_up_by_bank_transfer_charge", "a4"),
        c("transfer_timing", "pending transfer", "a5"),                  # snaps to the same pair
        c("transfer_timing", "not a label at all", "a6"),                # claim not a declared choice
        c("transfer_timing", "pending_transfer", "a7", checked=False),   # unchecked claim
        c("pending_transfer", "pending_transfer", "a8"),                 # no contradiction
        c("transfer_timing", "pending_transfer", "a9", verdict="wrong_kind_of_thing"),
        _crit("evidence", "x", verdict="contradicted", item="a10", should_be="card_arrival", quote="q"),
    ]
    lines = instruct.pair_lines([m for m in members if m.field == "intent"], intent)
    assert lines == [
        "When the input is about what 'pending_transfer' names, answer 'pending_transfer', not 'transfer_timing'.",
        "When the input is about what 'card_payment_fee_charged' names, answer 'card_payment_fee_charged', not "
        "'transfer_fee_charged'.",
        "When the input is about what 'top_up_by_bank_transfer_charge' names, answer 'top_up_by_bank_transfer_charge', "
        "not 'transfer_into_account'.",
    ]
    rule = _rule("contradicted", members, archetype="label")
    text = instruct.render_instruction(rule, intent, task)
    assert text == instruct.PAIR_JOIN.join(lines)
    assert "\n" not in text and "card_arrival" not in text


def test_pair_lines_use_choice_descriptions():
    spec = FieldSpec(name="mood", label="Mood", definition="How the writer feels.", value_type="label",
                     grounding="assigned", choices=(Choice("glad", "A happy message."), Choice("sad"),
                                                    Choice("calm", "A message with no strong feeling.")))
    members = [_crit("mood", "sad", verdict="contradicted", item="i1", should_be="glad", quote="q"),
               _crit("mood", "calm", verdict="contradicted", item="i2", should_be="sad", quote="q")]
    assert instruct.pair_lines(members, spec) == [
        "When the input is about a happy message, answer 'glad', not 'sad'.",
        "When the input is about what 'sad' names, answer 'sad', not 'calm'. Answer 'calm' only when the input is "
        "about a message with no strong feeling.",
    ]


def test_contradicted_without_checked_pairs_and_on_other_types():
    task = StubTask()
    status = task.field("status")
    unchecked = [_crit("status", "sold out", verdict="contradicted", should_be="in stock", quote="q",
                       claim_checked=False)]
    generic = ("Read the whole input before answering Status; give the value the input states for Status, not a "
               "nearby value of the same kind.")
    assert instruct.render_instruction(_rule("contradicted", unchecked), status, task) == generic
    rule = _rule("contradicted", [_crit("price", "5", verdict="contradicted", should_be="18",
                                        quote="costs 18 dollars")])
    price = instruct.render_instruction(rule, task.field("price"), task)
    assert price == generic.replace("Status", "Price")


# --------------------------------------------------------------------------- other fields, errors, people

def test_separate_takes_the_other_field_from_the_detail_or_the_members():
    task = StubTask()
    product = task.field("product")
    members = [_crit("product", "in stock", verdict="wrong_field", item=f"i{i}", quote="q", other_field=o)
               for i, o in enumerate(["status", "Status", "price"])]
    by_members = instruct.render_instruction(_rule("wrong_field", members), product, task)
    assert by_members.startswith("Do not put the Status in Product. Product is: The name of the product")
    by_detail = instruct.render_instruction(_rule("wrong_field", members, detail="price"), product, task)
    assert by_detail.startswith("Do not put the Price in Product.")
    with pytest.raises(ValueError):
        instruct.render_instruction(_rule("wrong_field", [_crit("product", verdict="wrong_field", other_field="nope")]),
                                    product, task)
    with pytest.raises(ValueError):
        instruct.render_instruction(_rule("wrong_field", members, detail="product"), product, task)
    # a detail that names no declared field is refused, not replaced by the members' field (the detail is the
    # key of one instruction per (verdict, detail) per field, so the text must name it)
    with pytest.raises(ValueError, match="names no declared field"):
        instruct.render_instruction(_rule("wrong_field", members, detail="nope"), product, task)
    assert instruct.render_instruction(_rule("wrong_field", members, detail="Price"), product, task).startswith(
        "Do not put the Price in Product.")                              # a label names the field too


def test_rules_that_cannot_render():
    task = StubTask()
    with pytest.raises(ValueError):
        instruct.render_instruction(_rule("ok", []), task.field("price"), task)
    with pytest.raises(ValueError):
        instruct.render_instruction(_rule("no_such_verdict", []), task.field("price"), task)
    with pytest.raises(ValueError):
        instruct.render_instruction(_rule("not_in_vocabulary", []), task.field("price"), task)
    wrong_kind = _rule("wrong_kind_of_thing", [])
    wrong_kind.instruction_kind = "recover"
    with pytest.raises(ValueError):
        instruct.render_instruction(wrong_kind, task.field("price"), task)
    wrong_kind.instruction_kind = "redefine"
    assert instruct.render_instruction(wrong_kind, task.field("price"), task).startswith("Price must be")


def test_a_rule_written_by_a_person_keeps_its_text():
    task = StubTask()
    rule = Rule(id="seed-money-01", verdict="", archetype="money", source="person",
                instructions={"price": "  Give the price of one unit,\n not the total.  "})
    assert instruct.render_instruction(rule, task.field("price"), task) == "Give the price of one unit, not the total."
    with pytest.raises(ValueError):
        instruct.render_instruction(Rule(id="seed-x-01", verdict="", archetype="x", source="person"),
                                    task.field("price"), task)


def test_labels_and_definitions_keep_their_case_where_needed():
    spec = FieldSpec(name="sku", label="SKU", definition="SKU code printed on the tag.", value_type="span",
                     grounding="quoted")
    rule = _rule("wrong_kind_of_thing", [_crit("sku", quote="q")])
    assert instruct.render_instruction(rule, spec, FakeTask("t", (spec,))).startswith(
        "SKU must be SKU code printed on the tag. ")
    spec2 = FieldSpec(name="who", label="Who", definition="A person named in the note", value_type="span",
                      grounding="quoted")
    assert instruct.render_instruction(rule, spec2, FakeTask("t", (spec2,))).startswith(
        "Who must be a person named in the note. ")


# --------------------------------------------------------------------------- one per (verdict, detail) per field

def test_one_instruction_per_verdict_and_detail_per_field():
    task = StubTask()
    h = PromptHistory(task)
    quotes = ["plus 5 dollars shipping", "with 4 dollars shipping", "and 7 dollars shipping"]
    members = [_crit("price", "5", item=f"s0{i + 6}", quote=q, note="a shipping fee") for i, q in enumerate(quotes)]
    first = _rule("wrong_kind_of_thing", members, rid=h.next_rule_id("wrong_kind_of_thing", "money"))
    h.commit(h.stage(first, "price"))
    again = _rule("wrong_kind_of_thing", [_crit("price", "7", item="s08", quote=quotes[2], note="a fee")],
                  rid=h.next_rule_id("wrong_kind_of_thing", "money"))
    assert h.has_instruction("price", "wrong_kind_of_thing", "")
    assert h.blocked(again, "price") == "same_verdict_detail"
    with pytest.raises(ValueError):
        h.stage(again, "price")
    # another field, or another detail, may hold its own instruction
    assert not h.has_instruction("product", "wrong_kind_of_thing", "")
    other = _rule("wrong_kind_of_thing", [_crit("product", "x", quote="q")], rid=h.next_rule_id("wrong_kind_of_thing",
                                                                                                "short_span"))
    assert h.blocked(other, "product") == ""
    sep_a = _rule("wrong_field", [_crit("product", "in stock", verdict="wrong_field", quote="q", other_field="status")],
                  detail="status", rid=h.next_rule_id("wrong_field", "short_span"))
    sep_b = _rule("wrong_field", [_crit("product", "24", verdict="wrong_field", quote="q", other_field="price")],
                  detail="price", rid=h.next_rule_id("wrong_field", "short_span"))
    h.commit(h.stage(sep_a, "product"))
    assert h.has_instruction("product", "wrong_field", "status")
    assert not h.has_instruction("product", "wrong_field", "price")
    h.commit(h.stage(sep_b, "product"))
    assert [rid for rid, _ in h.head.rules_for("product")] == [sep_a.id, sep_b.id]
    # two verdicts with one instruction kind would write the same text twice: refused as same_text
    a = _rule("not_in_input", [_crit("price", "9", verdict="not_in_input", witness="9")],
              rid=h.next_rule_id("not_in_input", "money"))
    b = _rule("uncorroborated", [_crit("price", "5", verdict="uncorroborated", quote="q")],
              rid=h.next_rule_id("uncorroborated", "money"))
    h.commit(h.stage(a, "price"))
    assert h.blocked(b, "price") == "same_text"
