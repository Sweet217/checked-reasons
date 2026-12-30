"""The closed verdict list and its menus (old F34 on: menus by type, grounding and state)."""
from __future__ import annotations

import dataclasses
import itertools
import re

import pytest

from checked_reasons import config, instruct, verdicts
from checked_reasons.types import Choice, FieldSpec, NumberSpec

CODE_KEYS = {"not_in_input", "not_in_vocabulary", "bad_format"}
ALL_KEYS = set(verdicts.VERDICT_KEYS)


def _spec(value_type: str, grounding: str, **kw) -> FieldSpec:
    if value_type in ("label", "boolean") or kw.get("item_type") == "label":
        kw.setdefault("choices", (Choice("yes"), Choice("no")) if value_type == "boolean"
                      else (Choice("red"), Choice("green"), Choice("blue")))
    return FieldSpec(name=kw.pop("name", "f"), label=kw.pop("label", "F"), definition="A test field.",
                     value_type=value_type, grounding=grounding, **kw)


SHAPES = {
    "span_quoted": _spec("span", "quoted", max_words=6),
    "span_derived": _spec("span", "derived"),
    "text_derived": _spec("text", "derived"),
    "text_quoted": _spec("text", "quoted"),
    "label": _spec("label", "assigned"),
    "boolean": _spec("boolean", "assigned"),
    "number_range": _spec("number", "quoted", number=NumberSpec(integer=False, min=0)),
    "number_free": _spec("number", "quoted"),
    "number_derived": _spec("number", "derived", number=NumberSpec(integer=True)),
    "list_spans": _spec("list", "quoted", item_type="span"),
    "list_labels": _spec("list", "assigned", item_type="label"),
}


def _keys(spec: FieldSpec, *, empty: bool, n_fields: int = 3) -> list[str]:
    return [v.key for v in verdicts.menu(spec, empty=empty, n_fields=n_fields)]


# --------------------------------------------------------------------------- the list

def test_fifteen_verdicts_in_key_order_with_the_contract_tables():
    assert [v.key for v in verdicts.VERDICTS] == list(verdicts.VERDICT_KEYS)
    assert len(verdicts.VERDICTS) == 15
    for v in verdicts.VERDICTS:
        assert verdicts.get(v.key) is v
        assert v.kind == verdicts.KIND_OF[v.key] == verdicts.kind_of(v.key)
        assert v.settled_by == verdicts.SETTLED_BY_OF[v.key]
        assert v.instruction == verdicts.INSTRUCTION_OF[v.key]
        assert v.empty_only == (v.key in verdicts.EMPTY_ONLY)
        assert v.question and v.question == v.question.strip() and "\n" not in v.question
        assert v.applies_to and v.applies_to <= {
            "span", "text", "label", "number", "list", "boolean", "span:quoted", "text:quoted", "number:quoted",
            "list:span:quoted", "list:label"}
    assert set(verdicts.INSTRUCTION_OF.values()) - {"none"} == set(instruct.INSTRUCTION_KINDS)
    with pytest.raises(KeyError):
        verdicts.get("no_such_verdict")


def test_question_lines_are_plain_ascii_without_dashes():
    for v in verdicts.VERDICTS:
        assert v.question.isascii()
        assert "\u2013" not in v.question and "\u2014" not in v.question


def test_question_sha256_is_stable_and_covers_the_lines(monkeypatch: pytest.MonkeyPatch):
    h = verdicts.question_sha256()
    assert re.fullmatch(r"[0-9a-f]{64}", h) and h == verdicts.question_sha256()
    changed = tuple(dataclasses.replace(v, question=v.question + " here") if v.key == "ok" else v
                    for v in verdicts.VERDICTS)
    monkeypatch.setattr(verdicts, "VERDICTS", changed)
    assert verdicts.question_sha256() != h
    monkeypatch.setattr(verdicts, "VERDICTS", tuple(
        dataclasses.replace(v, kind="type") if v.key == "contradicted" else v for v in verdicts.VERDICTS))
    assert verdicts.question_sha256() != h


def test_render_menu_lines():
    text = verdicts.render_menu(verdicts.menu(SHAPES["label"], empty=True, n_fields=2))
    assert text.splitlines() == [f"- ok: {verdicts.QUESTIONS['ok']}",
                                 f"- missing_but_present: {verdicts.QUESTIONS['missing_but_present']}"]


# --------------------------------------------------------------------------- code verdicts are never offered

@pytest.mark.parametrize("by_type,no_recovery", list(itertools.product([True, False], [False, True])))
def test_code_verdicts_never_offered(by_type: bool, no_recovery: bool):
    with config.override({"MENU_BY_TYPE": by_type, "NO_RECOVERY": no_recovery}):
        for name, spec in SHAPES.items():
            for empty in (False, True):
                for n_fields in (1, 3):
                    keys = set(_keys(spec, empty=empty, n_fields=n_fields))
                    assert not keys & CODE_KEYS, (name, empty)
                    assert all(verdicts.settled_by(k, spec) == "critic" for k in keys), (name, empty)
                    assert "ok" in keys


def test_implausible_value_is_code_settled_only_with_a_declared_range():
    assert verdicts.settled_by("implausible_value", SHAPES["number_range"]) == "code"
    assert "implausible_value" not in _keys(SHAPES["number_range"], empty=False)
    assert verdicts.settled_by("implausible_value", SHAPES["number_free"]) == "critic"
    assert "implausible_value" in _keys(SHAPES["number_free"], empty=False)
    assert "implausible_value" in _keys(SHAPES["span_quoted"], empty=False)
    max_only = _spec("number", "quoted", number=NumberSpec(max=100))
    assert verdicts.has_range(max_only) and "implausible_value" not in _keys(max_only, empty=False)
    assert not verdicts.has_range(SHAPES["number_derived"])      # integer only: no range


# --------------------------------------------------------------------------- empty and filled outputs

@pytest.mark.parametrize("name", sorted(SHAPES))
def test_empty_output_menu_is_ok_and_missing_but_present(name: str):
    spec = SHAPES[name]
    assert _keys(spec, empty=True) == ["ok", "missing_but_present"]
    with config.override({"MENU_BY_TYPE": False}):
        assert _keys(spec, empty=True) == ["ok", "missing_but_present"]
    with config.override({"NO_RECOVERY": True}):
        assert _keys(spec, empty=True) == ["ok"]


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_filled_output_never_gets_missing_but_present(name: str):
    spec = SHAPES[name]
    assert "missing_but_present" not in _keys(spec, empty=False)
    with config.override({"MENU_BY_TYPE": False}):
        assert "missing_but_present" not in _keys(spec, empty=False)
    with config.override({"NO_RECOVERY": True}):
        assert not set(_keys(spec, empty=False)) & verdicts.RECOVERY


def test_menus_by_type_and_grounding():
    assert _keys(SHAPES["label"], empty=False) == ["ok", "wrong_field", "wrong_granularity", "contradicted"]
    assert _keys(SHAPES["boolean"], empty=False) == ["ok", "wrong_field", "contradicted"]
    assert _keys(SHAPES["number_range"], empty=False) == [
        "ok", "pointer_not_value", "wrong_kind_of_thing", "wrong_field", "wrong_granularity", "uncorroborated",
        "contradicted"]
    assert _keys(SHAPES["span_quoted"], empty=False) == [
        "ok", "wrapped_value", "sentence_not_value", "pointer_not_value", "wrong_kind_of_thing", "wrong_field",
        "implausible_value", "wrong_granularity", "uncorroborated", "contradicted", "partially_extracted"]
    # uncorroborated needs a quoted value (the input contains it): never on derived or assigned fields
    for name in ("span_derived", "text_derived", "number_derived", "label", "boolean", "list_labels"):
        assert "uncorroborated" not in _keys(SHAPES[name], empty=False), name
    assert "uncorroborated" in _keys(SHAPES["list_spans"], empty=False)
    assert "uncorroborated" in _keys(SHAPES["text_quoted"], empty=False)
    # partially_extracted only for list, span and text
    assert "partially_extracted" not in _keys(SHAPES["number_free"], empty=False)
    assert "partially_extracted" in _keys(SHAPES["list_labels"], empty=False)


def test_menu_by_type_off_offers_every_critic_verdict():
    with config.override({"MENU_BY_TYPE": False}):
        keys = _keys(SHAPES["label"], empty=False)
    assert set(keys) == ALL_KEYS - CODE_KEYS - {"missing_but_present"}
    assert "wrapped_value" in keys and "partially_extracted" in keys
    assert len(keys) > len(_keys(SHAPES["label"], empty=False))


def test_wrong_field_needs_a_second_field():
    for by_type in (True, False):
        with config.override({"MENU_BY_TYPE": by_type}):
            assert "wrong_field" not in _keys(SHAPES["span_quoted"], empty=False, n_fields=1)
            assert "wrong_field" in _keys(SHAPES["span_quoted"], empty=False, n_fields=2)


# --------------------------------------------------------------------------- applies()

def test_applies_follows_type_grounding_and_state():
    q = SHAPES["span_quoted"]
    assert verdicts.applies("not_in_input", q, empty=False, n_fields=1)
    assert not verdicts.applies("not_in_input", q, empty=True, n_fields=1)
    assert verdicts.applies("not_in_input", SHAPES["number_range"], empty=False, n_fields=1)
    assert verdicts.applies("not_in_input", SHAPES["list_spans"], empty=False, n_fields=1)
    for name in ("label", "boolean", "span_derived", "number_derived", "list_labels"):
        assert not verdicts.applies("not_in_input", SHAPES[name], empty=False, n_fields=1), name
    assert verdicts.applies("not_in_vocabulary", SHAPES["label"], empty=False, n_fields=1)
    assert verdicts.applies("not_in_vocabulary", SHAPES["list_labels"], empty=False, n_fields=1)
    assert not verdicts.applies("not_in_vocabulary", SHAPES["list_spans"], empty=False, n_fields=1)
    assert verdicts.applies("missing_but_present", q, empty=True, n_fields=1)
    assert not verdicts.applies("missing_but_present", q, empty=False, n_fields=1)
    assert verdicts.applies("bad_format", q, empty=False, n_fields=1)
    assert not verdicts.applies("bad_format", q, empty=True, n_fields=1)
    assert not verdicts.applies("wrong_field", q, empty=False, n_fields=1)


def test_applies_to_an_empty_output_of_a_field_that_may_not_be_empty():
    closed = dataclasses.replace(SHAPES["label"], empty_allowed=False)
    spans = dataclasses.replace(SHAPES["span_quoted"], empty_allowed=False)
    assert verdicts.applies("not_in_vocabulary", closed, empty=True, n_fields=2)
    assert not verdicts.applies("bad_format", closed, empty=True, n_fields=2)
    assert verdicts.applies("bad_format", spans, empty=True, n_fields=2)
    assert not verdicts.applies("not_in_vocabulary", spans, empty=True, n_fields=2)
    # the menu is the same as for any empty output: the code check catches the empty value first
    assert _keys(closed, empty=True) == ["ok", "missing_but_present"]


def test_shape_tokens():
    assert verdicts.shape_tokens(SHAPES["span_quoted"]) == {"span", "span:quoted"}
    assert verdicts.shape_tokens(SHAPES["list_labels"]) == {"list", "list:assigned", "list:label",
                                                            "list:label:assigned"}
    no_item = _spec("list", "quoted")
    assert "list:span:quoted" in verdicts.shape_tokens(no_item)


# --------------------------------------------------------------------------- the four tasks

@pytest.mark.parametrize("task_id", ["squad2", "e2e", "banking77", "cord"])
def test_menus_of_the_four_tasks(task_id: str):
    from checked_reasons.task import JsonTask
    task = JsonTask.load(task_id)
    n = len(task.fields)
    for spec in task.fields:
        filled = _keys(spec, empty=False, n_fields=n)
        assert filled[0] == "ok" and not set(filled) & CODE_KEYS
        assert _keys(spec, empty=True, n_fields=n) == ["ok", "missing_but_present"]
        if spec.closed:
            assert "not_in_vocabulary" not in filled and "uncorroborated" not in filled
        if spec.value_type == "number":
            assert "implausible_value" not in filled           # every number field declares min 0
        if n == 1:
            assert "wrong_field" not in filled
    if task_id == "squad2":
        assert "uncorroborated" in _keys(task.field("answer"), empty=False, n_fields=n)
    if task_id == "banking77":
        intent = task.field("intent")
        assert not intent.empty_allowed and verdicts.applies("not_in_vocabulary", intent, empty=True, n_fields=n)
