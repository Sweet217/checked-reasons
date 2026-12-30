"""The second read (built from the spec, joint, checked, cached) and the agreement classes (M4, F23)."""
from __future__ import annotations

import dataclasses
import json

import pytest

from checked_reasons import config, llm, retrieve, second
from checked_reasons.task import JsonTask
from checked_reasons.types import AGREEMENT_CLASSES, BadFormat, Error, FieldSpec, PromptSpec

from conftest import STUB_PLANTED_SYSTEM, STUB_SYSTEM, STUB_USER, StubServer, StubTask, StubWorld


def _ids(task: StubTask) -> list[str]:
    return [i.id for i in task.items("dev")]


# --------------------------------------------------------------------------- the prompt

def test_prompt_is_built_from_the_spec_only(stub_task: StubTask):
    item = stub_task.item("s06")
    system, user = second.build_prompt(stub_task, item)
    for f in stub_task.fields:
        assert f"FIELD: {f.label} ({f.name})\nDEFINITION: {f.definition}" in system
        assert f"EMPTY: {f.empty_rule}" in system and f"FORMAT: {f.format}" in system
    assert "ALLOWED VALUES: in stock; sold out; preorder" in system
    assert "keys product, status, price" in system
    assert stub_task.evidence_rule in system
    # nothing of the system prompt under correction: its own wording, its slots, its rules, a planted definition
    assert "Read a short product listing" not in system
    assert "{rules:" not in system and "RULES FOR" not in system
    assert "shipping cost" not in system + user
    assert user == "LISTING:\n" + stub_task.evidence(item)
    # the same system message for every item, so the cached prefix is reused
    assert {second.build_prompt(stub_task, i)[0] for i in stub_task.items("dev")} == {system}


def test_prompt_does_not_change_with_the_prompt_under_correction(stub_task: StubTask):
    item = stub_task.item("s01")
    before = second.build_prompt(stub_task, item)
    stub_task.prompts = {"natural": PromptSpec(system=STUB_PLANTED_SYSTEM + "\nRULES FOR Price:\n- (x-01) Be brief.",
                                               user=STUB_USER),
                         "planted": PromptSpec(system=STUB_SYSTEM, user=STUB_USER)}
    stub_task.prompt = stub_task.prompts["natural"]
    assert second.build_prompt(stub_task, item) == before


def test_prompt_shows_the_query_and_list_and_never_empty_lines(stub_task: StubTask):
    spec = FieldSpec(name="colors", label="Colors", definition="Every color the listing names.",
                     value_type="list", grounding="quoted", item_type="span", separator="; ",
                     empty_allowed=False)
    note = second.field_note(spec)
    assert 'LIST: Give the entries separated by "; ".' in note and "EMPTY: Never empty" in note
    item = dataclasses.replace(stub_task.item("s01"), query="Which kettle is it?")
    _, user = second.build_prompt(stub_task, item)
    assert user.endswith("\n\nQUERY: Which kettle is it?")


def test_field_note_states_the_word_limit_and_follows_empty_allowed(stub_task: StubTask):
    note = second.field_note(stub_task.field("product"))
    assert "LENGTH: At most 6 words." in note                  # the parse refuses longer values, so say so
    assert "LENGTH" not in second.field_note(stub_task.field("status"))
    required = dataclasses.replace(stub_task.field("product"), empty_allowed=False)
    note = second.field_note(required)
    assert "EMPTY: Never empty" in note and "Leave it empty" not in note


def test_query_is_shown_even_when_the_input_holds_its_words(stub_task: StubTask):
    # the listing holds the words of this query; it must still be asked, since the template has no slot for it
    item = dataclasses.replace(stub_task.item("s01"), query="Blue Kettle")
    _, user = second.build_prompt(stub_task, item)
    assert user.endswith("\n\nQUERY: Blue Kettle")


def test_query_part_in_the_template_is_not_repeated(stub_task: StubTask):
    stub_task.query_part = "question"
    stub_task.prompt = PromptSpec(system=STUB_SYSTEM, user="LISTING:\n{text}\n\nQUESTION: {question}")
    item = dataclasses.replace(stub_task.item("s01"), query="Is it in stock?")
    _, user = second.build_prompt(stub_task, item)
    assert user == "LISTING:\n" + stub_task.evidence(item) + "\n\nQUESTION: Is it in stock?"


def test_a_template_slot_without_a_part_is_an_error(stub_task: StubTask):
    stub_task.prompt = PromptSpec(system=STUB_SYSTEM, user="LISTING:\n{text}\n\nSELLER: {seller}")
    with pytest.raises(KeyError, match="seller"):
        second.build_prompt(stub_task, stub_task.item("s01"))


# --------------------------------------------------------------------------- the read

def test_joint_read_is_one_call_per_item(stub_gateway: StubServer, stub_task: StubTask, stub_second):
    reads: list[second.SecondRead] = []
    out = second.second_read_fold(stub_task, stub_task.items("dev"), experiment="run1/second/1", reads=reads)
    assert out == stub_second
    calls = stub_gateway.calls("second")
    assert len(calls) == len(stub_task.items("dev")) == len(reads)
    system = second.build_prompt(stub_task, stub_task.item("s01"))[0]
    for call in calls:
        body, headers = call["body"], call["headers"]
        assert body["model"] == config.SECOND_MODEL and body["max_tokens"] == stub_task.max_tokens
        assert body["temperature"] == 0 and body["messages"][0]["content"] == system
        assert headers["x-prompt-version"] == llm.sha8(system)
        assert headers["x-experiment"] == "run1/second/1"
    assert all(len(r.metas) == 1 and r.call_ids for r in reads)


def test_joint_read_of_the_json_loaded_task(stub_gateway: StubServer, stub_task_dir, stub_second):
    tasks_dir, data_dir = stub_task_dir
    task = JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    out = second.second_read_fold(task, task.items("dev"))
    assert out == stub_second
    classes = second.agreement(task, out, stub_second)
    assert set(classes.values()) == {"agree", "both_empty"}


def test_second_read_returns_values_and_meta(stub_gateway: StubServer, stub_task: StubTask):
    values, meta = second.second_read(stub_task, stub_task.item("s03"))
    assert values == {"product": "Field Notebook", "status": "preorder", "price": "9"}
    assert meta.role == "second" and meta.model == config.SECOND_MODEL and meta.call_id and not meta.error


def test_per_field_layout_reads_each_field_alone(stub_gateway: StubServer, stub_task: StubTask):
    stub_task.layout = "per_field"
    read = second.read_item(stub_task, stub_task.item("s02"))
    calls = stub_gateway.calls("second")
    assert len(calls) == 3 and len(read.metas) == 3
    for call, f in zip(calls, stub_task.fields):
        system = call["body"]["messages"][0]["content"]
        assert f"({f.name})" in system and system.count("FIELD: ") == 1
    assert read.values == {"product": "Harbor Lamp", "status": "sold out", "price": "58"}


def test_values_are_checked_like_outputs(stub_gateway: StubServer, stub_task: StubTask):
    stub_gateway.enqueue("second", content=json.dumps({"product": "Classic Mug", "status": "back soon",
                                                       "price": "99"}))
    read = second.read_item(stub_task, stub_task.item("s01"))
    assert read.parsed == {"product": "Classic Mug", "status": "back soon", "price": "99"}
    assert read.values == {"product": "", "status": "", "price": ""}
    assert read.dropped == {"product": "not_in_input", "status": "not_in_vocabulary", "price": "not_in_input"}


def test_an_invented_value_is_never_corroborated(stub_gateway: StubServer, stub_task: StubTask):
    # the task model and the second read invent the same value: it is not in the input, so the second value is
    # empty and the output is only_output, never agree (no protection, no veto)
    stub_gateway.enqueue("second", content=json.dumps({"product": "Classic Mug", "status": "in stock",
                                                       "price": "99"}))
    values, _ = second.second_read(stub_task, stub_task.item("s01"))
    second_values = {("s01", name): v for name, v in values.items()}
    outputs = {("s01", "product"): "Classic Mug", ("s01", "status"): "in stock", ("s01", "price"): "99"}
    classes = second.agreement(stub_task, outputs, second_values)
    assert classes == {("s01", "product"): "only_output", ("s01", "status"): "agree",
                       ("s01", "price"): "only_output"}
    assert second.protected(classes) == {("s01", "status")}


def test_a_reply_without_a_key_is_recorded(stub_gateway: StubServer, stub_task: StubTask):
    class NoPriceParse(StubTask):
        def parse(self, raw, fields=None):
            out = super().parse(raw, fields)
            out.pop("price", None)
            return out

    task = NoPriceParse(stub_task.world)
    read = second.read_item(task, task.item("s01"))
    assert read.values == {"product": "Blue Kettle", "status": "in stock", "price": ""}
    assert read.dropped == {"price": "bad_format"} and isinstance(read.parsed["price"], BadFormat)


def test_unparsed_reply_counts_as_empty(stub_gateway: StubServer, stub_task: StubTask):
    stub_gateway.enqueue("second", content="The kettle is blue.")
    read = second.read_item(stub_task, stub_task.item("s01"))
    assert read.values == {"product": "", "status": "", "price": ""}
    assert set(read.dropped.values()) == {"bad_format"}
    assert all(isinstance(v, BadFormat) for v in read.parsed.values())


def test_a_failed_call_stays_an_error(stub_gateway: StubServer, stub_task: StubTask, stub_v0):
    stub_gateway.enqueue("second", status=400, error_code="invalid_request")
    reads: list[second.SecondRead] = []
    out = second.second_read_fold(stub_task, [stub_task.item("s01")], reads=reads)
    assert all(isinstance(v, Error) for v in out.values()) and len(out) == 3
    assert reads[0].errors == ["product", "status", "price"] and reads[0].meta.error
    classes = second.agreement(stub_task, stub_v0, out)
    assert classes == {}                                   # unknown, not empty
    assert second.read_summary(reads)["error_items"] == 1


def test_check_value_on_list_entries():
    spans = FieldSpec(name="parts", label="Parts", definition="Parts named.", value_type="list",
                      grounding="quoted", item_type="span", separator="; ")
    text = "The Blue Kettle comes with a Steel Lid."
    assert second.check_value(spans, ["Blue Kettle", "Classic Mug"], text) == (["Blue Kettle"], "not_in_input")
    assert second.check_value(spans, ["Blue Kettle", "Steel Lid"], text) == (["Blue Kettle", "Steel Lid"], "")
    labels = FieldSpec(name="tags", label="Tags", definition="Tags.", value_type="list", grounding="assigned",
                       item_type="label", choices=StubTask().field("status").choices)
    assert second.check_value(labels, ["in stock", "maybe", "IN STOCK"], text) == (["in stock"], "not_in_vocabulary")
    assert second.check_value(spans, Error("timeout"), text) == (Error("timeout"), "")
    assert second.check_value(spans, [], text) == ([], "")


def test_venture_false_fields_are_not_asked(stub_gateway: StubServer, stub_task: StubTask):
    stub_task.fields = tuple(dataclasses.replace(f, venture=False) if f.name == "price" else f
                             for f in stub_task.fields)
    system, _ = second.build_prompt(stub_task, stub_task.item("s01"))
    assert "(price)" not in system and "keys product, status." in system
    values, _ = second.second_read(stub_task, stub_task.item("s01"))
    assert values == {"product": "Blue Kettle", "status": "in stock", "price": ""}
    with config.override({"RESPECT_VENTURE": False}):
        assert "(price)" in second.build_prompt(stub_task, stub_task.item("s01"))[0]


# --------------------------------------------------------------------------- the cache (F23) and sharing (M4)

def test_second_read_is_cached_by_the_full_request(stub_gateway: StubServer, stub_task: StubTask):
    items = stub_task.items("dev")
    first = second.second_read_fold(stub_task, items, experiment="runA/CR/1")
    n = len(stub_gateway.calls("second"))
    reads: list[second.SecondRead] = []
    again = second.second_read_fold(stub_task, items, experiment="runB/CR-nodisc/1", reads=reads)
    assert again == first and len(stub_gateway.calls("second")) == n            # shared by every condition
    assert all(m.cached for r in reads for m in r.metas)
    summary = second.read_summary(reads)
    assert summary["calls"] == summary["cached"] == len(items)
    with config.override({"SECOND_MODEL": "qwen3:32b"}):                       # the model is part of the key
        second.second_read_fold(stub_task, items)
    assert len(stub_gateway.calls("second")) == 2 * n


def test_no_second_read_when_switched_off(stub_gateway: StubServer, stub_task: StubTask, stub_v0, stub_second):
    with config.override({"SECOND_ANSWER": False}):
        assert second.second_read_fold(stub_task, stub_task.items("dev")) == {}
        assert second.agreement(stub_task, stub_v0, stub_second) == {}
        assert second.protected({("s01", "product"): "agree"}) == set()
    assert stub_gateway.calls("second") == []


# --------------------------------------------------------------------------- long inputs

def test_long_input_shows_each_fields_passage_without_peers(stub_gateway: StubServer):
    filler = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore "
              "dolore magna aliqua ") * 60
    world = StubWorld()
    world.texts["s01"] = filler + world.texts["s01"] + " " + filler + " A Copper Ladle ships later."
    task = StubTask(world)
    item = task.item("s01")
    text = item.parts["text"]
    assert len(text) > config.WHOLE_INPUT_MAX_CHARS
    seen: list[str] = []

    def handler(body, headers, w):
        user = body["messages"][1]["content"]
        seen.append(user)
        return dict(world.gold["s01"], product="Copper Ladle") if "Blue Kettle" in user else {}

    stub_gateway.handlers["second"] = handler
    read = second.read_item(task, item)
    expected = retrieve.union_passage(text, [retrieve.query_terms(f) for f in task.fields])   # spec terms only
    assert seen == ["LISTING:\n" + expected] and read.passages
    assert len(expected) < len(text) and "costs 24 dollars" in expected
    # presence is checked against the whole input, not the passage: a value written outside the passage is kept
    assert "Copper Ladle" not in expected
    assert read.values == dict(world.gold["s01"], product="Copper Ladle") and read.dropped == {}
    assert second.read_summary([read])["passage_items"] == 1


# --------------------------------------------------------------------------- agreement

def test_agreement_classes(stub_task: StubTask):
    outputs = {
        ("s01", "product"): "Blue Kettle",
        ("s02", "product"): "Harbor Lamp",
        ("s01", "status"): "in stock",
        ("s01", "price"): "24",
        ("s10", "product"): "",
        ("s11", "product"): "",
        ("s02", "price"): BadFormat("fifty eight", "not a number"),
        ("s02", "status"): "sold out",
        ("s03", "price"): Error("timeout"),
        ("s04", "price"): "120",
        ("s05", "price"): "35",
        ("s06", "price"): "18",
    }
    second_values = {
        ("s01", "product"): "Blue Kettle",
        ("s02", "product"): "the Harbor Lamp",       # a difference of completeness agrees
        ("s01", "status"): "sold out",
        ("s01", "price"): "",
        ("s10", "product"): "Classic Mug",
        ("s11", "product"): "",
        ("s02", "price"): "58",
        ("s02", "status"): "",
        ("s03", "price"): "9",
        ("s04", "price"): Error("timeout"),
        ("s06", "price"): "18.0",                    # numbers by value
    }
    classes = second.agreement(stub_task, outputs, second_values)
    assert classes == {
        ("s01", "product"): "agree",
        ("s02", "product"): "agree",
        ("s01", "status"): "contested",
        ("s01", "price"): "only_output",
        ("s10", "product"): "only_second",
        ("s11", "product"): "both_empty",
        ("s02", "price"): "contested",               # an output with the wrong form never agrees
        ("s02", "status"): "only_output",
        ("s06", "price"): "agree",
    }                                                # Errors and the key without a second value are left out
    assert second.protected(classes) == {("s01", "product"), ("s02", "product"), ("s06", "price")}


def test_agreement_on_the_stub_fold(stub_task: StubTask, stub_v0, stub_second):
    classes = second.agreement(stub_task, stub_v0, stub_second)
    assert len(classes) == len(stub_v0) == 36
    counts = second.summary(classes)
    assert list(counts) == list(AGREEMENT_CLASSES)
    assert counts == {"agree": 29, "contested": 4, "only_output": 3, "only_second": 0, "both_empty": 0}
    faulty = {(i, "price") for i in ("s06", "s07", "s08", "s09")} | {(i, "product") for i in ("s10", "s11", "s12")}
    assert second.protected(classes) == set(stub_v0) - faulty


def test_a_second_read_of_bad_form_counts_as_empty(stub_task: StubTask):
    spec = stub_task.field("price")
    assert second.agreement_class(spec, "24", BadFormat("about 24", "not a number")) == "only_output"
    assert second.agreement_class(spec, "", BadFormat("x", "reply is not JSON")) == "both_empty"


def test_summary_counts_every_class():
    counts = second.summary({("a", "x"): "agree", ("b", "x"): "agree", ("c", "x"): "both_empty"})
    assert counts == {"agree": 2, "contested": 0, "only_output": 0, "only_second": 0, "both_empty": 1}
    assert second.summary({}) == dict.fromkeys(AGREEMENT_CLASSES, 0)


def test_long_input_passage_follows_the_items_query(stub_gateway: StubServer):
    filler = ("lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore "
              "dolore magna aliqua ") * 40
    world = StubWorld()
    text = filler + "The harbor ferry leaves from pier nine every morning. " + filler + filler
    world.texts = {"q1": text}
    world.gold = {"q1": {"product": "", "status": "", "price": ""}}
    task = StubTask(world)
    item = dataclasses.replace(task.item("q1"), query="Which pier does the harbor ferry leave from?")
    terms = second.passage_terms(task, item, "product")
    assert terms[: len(retrieve.query_terms(task.field("product")))] == retrieve.query_terms(task.field("product"))
    assert {"pier", "harbor", "ferry"} <= set(terms) and terms.count("pier") == 1
    _, user = second.build_prompt(task, item, ["product"])
    assert "pier nine" in user and len(user) < len(text)
