"""The task layer: JsonTask loading (method keys only), rendering into the rules slots, and the parser."""
from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from checked_reasons import config, prompts
from checked_reasons import task as T
from checked_reasons.types import BadFormat, Choice, Error, Item, PromptVersion, Task

from conftest import STUB_PROFILE, STUB_SPEC, StubTask, placebo_version

REPO = Path(__file__).resolve().parent.parent
TASK_IDS = ("squad2", "e2e", "banking77", "cord")


def _spec(task_id: str) -> dict:
    return json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))


def _has_items(task_id: str) -> bool:
    return (REPO / "data" / task_id / "items.jsonl").exists()


def _version(rules: dict[str, list[tuple[str, str]]], variant: str = "natural") -> PromptVersion:
    return PromptVersion(id="vx", parent="v0", round=1, rule_id=None, field=None,
                         rules_by_field={f: [rid for rid, _ in rs] for f, rs in rules.items()},
                         instructions={rid: txt for rs in rules.values() for rid, txt in rs}, variant=variant)


@pytest.fixture
def stub_json(stub_task_dir) -> T.JsonTask:
    tasks_dir, data_dir = stub_task_dir
    return T.JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)


@pytest.fixture(scope="module")
def real() -> dict[str, T.JsonTask]:
    # A module fixture is built before the autouse v1 settings of conftest._isolated, so it loads the tasks under
    # v1's settings itself: a suite started with CR_STUDY=v3 would otherwise read v3's splits file, which has no
    # squad2 entry.
    with pytest.MonkeyPatch.context() as mp:
        for name, value in config.study_settings("v1").items():
            mp.setattr(config, name, value)
        return {t: T.JsonTask.load(t) for t in TASK_IDS}


# --------------------------------------------------------------------------- loading


def test_real_tasks_are_tasks(real):
    for t in real.values():
        assert isinstance(t, Task)
        assert [f.name for f in t.fields] == [f["name"] for f in _spec(t.name)["fields"]]
        assert set(t.prompts) == {"natural", "planted"}
        assert t.task_model == config.TASK_MODEL
        assert t.max_tokens == config.task_max_tokens(t.name)
        assert t.evidence_rule == T.DEFAULT_EVIDENCE_RULE


def test_settings_are_read_at_call_time(real):
    t = real["squad2"]
    with config.override({"TASK_MODEL": "other-model", "TASK_MAX_TOKENS": {"squad2": 64}}):
        assert t.task_model == "other-model" and t.max_tokens == 64
    assert t.task_model == config.TASK_MODEL


def test_field_specs_from_spec_and_profile(real):
    b77 = real["banking77"]
    assert b77.field("evidence").settled_by == "code"           # "code only" in the spec
    assert b77.field("intent").settled_by == "critic"
    assert b77.field("intent").null_words == ()                  # the task's list is empty, and it is copied
    assert not b77.field("intent").empty_allowed
    labels = b77.field("intent").choice_values
    assert len(labels) == 77 and "Refund_not_showing_up" in labels and "reverted_card_payment?" in labels
    assert all(isinstance(c, Choice) for c in b77.field("intent").choices)
    e2e = real["e2e"]
    assert e2e.field("area").aliases == {"city centre": ("city center",)}
    assert e2e.field("eatType").aliases == {"coffee shop": ("coffeeshop",)}
    assert e2e.field("near").archetype == "entity_name"
    assert e2e.field("name").null_words == tuple(_spec("e2e")["null_words"])
    cord = real["cord"]
    total = cord.field("total")
    assert total.number_format == cord.profile.number and "Rp" in total.number_format.currency_tokens
    assert total.number is not None and total.number.min == 0 and not total.number.integer
    assert cord.field("items").number.integer
    assert real["squad2"].query_part == "question" and real["squad2"].evidence_parts == ("context",)


def test_unknown_field_and_profile_mismatch(real, stub_task_dir):
    with pytest.raises(KeyError):
        real["e2e"].field("rating")
    with pytest.raises(ValueError):
        T.JsonTask(STUB_SPEC, T.ParseProfile.from_dict(dict(STUB_PROFILE, task="other")))


# --------------------------------------------------------------------------- method keys only

def _strings(obj: Any, seen: set[int] | None = None) -> list[Any]:
    """Every string, list and tuple reachable from an object's attributes (not through modules or classes)."""
    seen = seen if seen is not None else set()
    if id(obj) in seen:
        return []
    seen.add(id(obj))
    out: list[Any] = []
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, (list, tuple)):
        out.append(list(obj))
        for v in obj:
            out += _strings(v, seen)
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out += _strings(k, seen) + _strings(v, seen)
        return out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            out += _strings(getattr(obj, f.name), seen)
        return out
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        for v in vars(obj).values():
            out += _strings(v, seen)
    return out


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_no_evaluation_key_reaches_the_task(task_id: str):
    spec = _spec(task_id)
    t = T.JsonTask.load(task_id)
    reached = _strings(t)
    texts = [s for s in reached if isinstance(s, str)]
    lists = [s for s in reached if isinstance(s, list)]
    forbidden_texts = {spec["score"]} | {p["expected_verdict"] for p in spec["planted"]}
    forbidden_texts |= {f["gold"] for f in spec["fields"] if "gold" in f}
    forbidden_texts |= {spec[k] for k in T.SPEC_NOTE_KEYS if k in spec}
    for s in texts:
        assert s not in forbidden_texts, s
    for p in spec["planted"]:
        assert p["cue_words"] not in lists
    assert not set(T.SPEC_EVALUATION_KEYS) & set(t.spec)
    assert all(not set(T.FIELD_EVALUATION_KEYS) & set(f) for f in t.spec["fields"])
    for f in t.fields:
        assert not hasattr(f, "gold")


class _Tripwire(dict):
    """A spec whose evaluation keys raise when read."""

    def __init__(self, data: dict, forbidden: tuple[str, ...]):
        super().__init__(data)
        self.forbidden = forbidden

    def _check(self, key):
        if key in self.forbidden:
            raise AssertionError(f"evaluation key {key!r} was read")

    def __getitem__(self, key):
        self._check(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._check(key)
        return super().get(key, default)

    def items(self):
        return [(k, v) for k, v in super().items() if k not in self.forbidden] + [
            (k, _Boom()) for k in self.forbidden if k in self]

    def values(self):
        return [v for _, v in self.items()]


class _Boom:
    def __getattr__(self, name):
        raise AssertionError("an evaluation value was used")

    def __iter__(self):
        raise AssertionError("an evaluation value was used")


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_loader_never_reads_evaluation_keys(task_id: str):
    spec = _spec(task_id)
    fields = [_Tripwire(f, T.FIELD_EVALUATION_KEYS) for f in spec["fields"]]
    trap = _Tripwire(dict(spec, fields=fields), T.SPEC_EVALUATION_KEYS + T.SPEC_NOTE_KEYS)
    t = T.JsonTask(trap, T.load_profile(task_id))
    assert t.name == task_id


# --------------------------------------------------------------------------- the reference firewall

def test_reference_paths_are_refused(tmp_path, stub_task_dir):
    tasks_dir, data_dir = stub_task_dir
    with pytest.raises(PermissionError):
        T.JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=Path(config.REFERENCE_DIR))
    with pytest.raises(PermissionError):
        T.JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=config.REPO_ROOT / "reference")
    with pytest.raises(PermissionError):
        T.JsonTask(STUB_SPEC, T.ParseProfile.from_dict(STUB_PROFILE),
                   items_path=Path(config.REFERENCE_DIR) / "stub" / "reference.jsonl")
    with pytest.raises(PermissionError):
        T.write_jsonl(Path(config.REFERENCE_DIR) / "stub" / "x.jsonl", [{"id": "a"}])
    assert T.refuse_reference(tmp_path / "data" / "x.jsonl") == tmp_path / "data" / "x.jsonl"


def _row(**kw) -> dict:
    row = {"id": "a1", "split": "dev", "parts": {"text": "Some listing text."}}
    row.update(kw)
    return row


@pytest.mark.parametrize("bad", [
    _row(gold={"product": "x"}),                           # a key outside (id, split, parts, meta)
    _row(answers=["x"]),
    _row(meta={"label": "in stock"}),                      # gold-looking keys in the metadata, any depth
    _row(meta={"article": "t", "extra": {"answers": []}}),
    _row(meta={"Gold": 1}),
    _row(id="a::b"),                                       # ids free of "::"
    _row(id=""),
    _row(parts={"text": ""}),                              # every part a non-empty string
    _row(parts={"text": 5}),
    _row(parts={"other": "x"}),
])
def test_item_rows_refused(bad):
    with pytest.raises(ValueError):
        T.check_item_row(bad, ("text",))


def test_item_rows_accepted_and_duplicates_refused():
    assert T.check_item_rows([_row(), _row(id="a2", meta={"article": "t", "paragraph": 3})], ("text",)) == 2
    with pytest.raises(ValueError):
        T.check_item_rows([_row(), _row()], ("text",))


def test_items_file_with_a_gold_key_is_refused(stub_task_dir):
    tasks_dir, data_dir = stub_task_dir
    path = data_dir / "stub" / "items.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[3]["meta"] = {"expected": "Cedar Shelf"}
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    t = T.JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    with pytest.raises(ValueError):
        t.items("dev")


# --------------------------------------------------------------------------- items and splits

def test_items_and_splits(stub_json, stub_task_dir):
    assert [i.id for i in stub_json.items("dev")] == [f"s{k:02d}" for k in range(1, 13)]
    assert len(stub_json.items("all")) == 12
    with pytest.raises(KeyError):
        stub_json.items("fold9")
    tasks_dir, data_dir = stub_task_dir
    (data_dir / "splits.json").write_text(json.dumps({"tasks": {"stub": {"splits": {
        "smoke": ["s03", "s01"], "fold1": ["s05", "s04", "s06"]}}}}), encoding="utf-8")
    t = T.JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    assert [i.id for i in t.items("smoke")] == ["s01", "s03"]          # file order
    assert [i.id for i in t.items("fold1")] == ["s04", "s05", "s06"]
    assert "smoke" in t.splits() and "dev" in t.splits() and "all" in t.splits()
    item = t.item("s06")
    assert isinstance(item, Item) and item.evidence_parts == ("text",) and item.query == ""
    with pytest.raises(KeyError):
        t.item("s99")


def test_query_part_is_never_evidence(real):
    if not _has_items("squad2"):
        pytest.skip("data/squad2 not built")
    item = real["squad2"].items("smoke")[0]
    assert item.query == item.parts["question"]
    assert real["squad2"].evidence(item) == item.parts["context"]


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_evidence_invariant_on_every_item(task_id: str, real):
    """The rendered task prompt holds evidence(item) verbatim after whitespace normalization, for every item and
    every prompt variant, v0 and the placebo version."""
    if not _has_items(task_id):
        pytest.skip(f"data/{task_id} not built")
    t = real[task_id]
    n = T.check_evidence_invariant(t)
    assert n == len(t.items("all")) > 0
    pv = prompts.placebo(t, "planted")
    for item in t.items("smoke"):
        user = t.render(pv, item)[1]["content"]
        assert " ".join(t.evidence(item).split()) in " ".join(user.split())


def test_evidence_invariant_on_the_stub(stub_json):
    assert T.check_evidence_invariant(stub_json) == 12


def test_user_text_copies_braces(stub_json):
    item = Item(id="b1", parts={"text": "A {price} tag and {text} braces."}, evidence_parts=("text",))
    assert stub_json.user_text(item) == "LISTING:\nA {price} tag and {text} braces."


# --------------------------------------------------------------------------- rendering

@pytest.mark.parametrize("task_id", TASK_IDS)
def test_v0_removes_every_slot_line(task_id: str, real):
    t = real[task_id]
    for variant in ("natural", "planted"):
        v = prompts.v0(t, variant)
        text = t.system_text(v)
        assert "{rules:" not in text and "RULES FOR" not in text
        raw = t.prompts[variant].system
        assert text == "\n".join(line for line in raw.split("\n") if not line.startswith("{rules:"))
    assert t.system_text(None) == t.system_text(prompts.v0(t))


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_rules_go_into_the_slot_only(task_id: str, real):
    """Rules sit after the definition and empty rule and before the format line of their own field; every other
    line of the prompt is unchanged."""
    t = real[task_id]
    for f in t.fields:
        v = _version({f.name: [("r-1", "First rule text."), ("r-2", "Second rule text.")]})
        text = t.system_text(v)
        block = t.block(v, f.name)
        assert f"RULES FOR {f.label}:\n- (r-1) First rule text.\n- (r-2) Second rule text." in block
        lines = block.split("\n")
        at = lines.index(f"RULES FOR {f.label}:")
        before = [line.split(":")[0] for line in lines[:at]]
        assert before[0] == "FIELD" and "DEFINITION" in before
        if f.empty_rule:
            assert lines[at - 1] == f"EMPTY: {f.empty_rule}"
        if f.format:
            assert lines[at + 3] == f"FORMAT: {f.format}"
        assert text.count("RULES FOR") == 1
        assert t.system_text(None) == "\n".join(
            line for line in text.split("\n") if not line.startswith(("RULES FOR", "- (r-")))
        for other in t.fields:
            if other.name != f.name:
                assert t.block(v, other.name) == t.block(None, other.name)


@pytest.mark.parametrize("task_id", TASK_IDS)
@pytest.mark.parametrize("variant", ("natural", "planted"))
def test_rules_take_the_place_of_the_slot_in_every_variant(task_id: str, variant: str, real):
    """In both prompt variants (the planted copies edit definitions, empty rules, allowed values and format lines),
    a field's rules replace exactly its slot line, the slot sits after the field's DEFINITION and EMPTY lines and
    before its FORMAT line, and every other line is the variant's own text with the other slots removed."""
    t = real[task_id]
    raw = t.prompts[variant].system.split("\n")
    for f in t.fields:
        v = _version({f.name: [("r-1", "One rule.")]}, variant=variant)
        k = raw.index("{rules:%s}" % f.name)
        expected = [line for line in raw[:k] if not line.startswith("{rules:")] + [
            f"RULES FOR {f.label}:", "- (r-1) One rule."] + [line for line in raw[k + 1:]
                                                             if not line.startswith("{rules:")]
        assert t.system_text(v).split("\n") == expected
        start = max(i for i in range(k) if raw[i].startswith("FIELD: "))
        assert raw[start] == f"FIELD: {f.label} ({f.name})"
        end = next((i for i in range(k + 1, len(raw)) if raw[i] == ""), len(raw))
        block = raw[start:end]
        heads = [line.split(":")[0] for line in block]
        at = k - start
        assert "DEFINITION" in heads[:at]
        assert all(h not in ("DEFINITION", "EMPTY") for h in heads[at + 1:])
        assert all(h != "FORMAT" for h in heads[:at])


def test_rules_in_order_of_adoption_in_two_fields(real):
    t = real["e2e"]
    v = _version({"near": [("b-2", "Near rule."), ("a-1", "Another near rule.")], "name": [("c-1", "Name rule.")]})
    text = t.system_text(v)
    assert text.index("- (b-2) Near rule.") < text.index("- (a-1) Another near rule.")
    assert t.block(v, "name").count("- (") == 1


def test_placebo_is_a_rule_in_the_first_field(real):
    for t in real.values():
        for variant in ("natural", "planted"):
            pv = prompts.placebo(t, variant)
            first = t.fields[0]
            assert f"RULES FOR {first.label}:\n- ({config.PLACEBO_RULE_ID}) {t.placebo}" in t.block(pv, first.name)
            assert t.system_text(pv).count("RULES FOR") == 1
            assert "placebo" not in t.system_text(pv).casefold()


def test_planted_variant_renders_the_planted_copy(real):
    assert "complete sentence that contains the answer" in real["squad2"].system_text(
        prompts.v0(real["squad2"], "planted"))
    assert "complete sentence" not in real["squad2"].system_text(None)
    e = real["e2e"]
    assert "ALLOWED VALUES" not in e.block(prompts.v0(e, "planted"), "priceRange")
    assert "ALLOWED VALUES" in e.block(None, "priceRange")
    b = real["banking77"]
    assert "FORMAT" not in b.block(prompts.v0(b, "planted"), "intent")


def test_bad_versions_are_refused(real):
    t = real["cord"]
    with pytest.raises(KeyError):
        t.system_text(_version({"discount": [("r-1", "x")]}))
    with pytest.raises(ValueError):
        t.system_text(_version({"total": [("r-1", "two\nlines")]}))
    spec = copy.deepcopy(_spec("cord"))
    spec["prompt_base"]["system"] = spec["prompt_base"]["system"].replace("{rules:tax}\n", "")
    with pytest.raises(ValueError):
        T.JsonTask(spec, T.load_profile("cord"))
    spec = copy.deepcopy(_spec("cord"))
    spec["prompt_base"]["system"] = spec["prompt_base"]["system"].replace("{rules:tax}", "x {rules:tax}")
    with pytest.raises(ValueError):
        T.JsonTask(spec, T.load_profile("cord"))


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_default_system_reproduces_the_frozen_base_prompt(task_id: str):
    """A spec without prompt_base gets the same starting prompt the frozen specs were rendered with."""
    spec = _spec(task_id)
    assert T.default_system(spec["task_sentence"], spec["fields"]) == spec["prompt_base"]["system"]
    no_prompt = {k: v for k, v in spec.items() if k not in ("prompt_base", "prompt_planted")}
    t = T.JsonTask(no_prompt, T.load_profile(task_id))
    assert t.prompt.system == spec["prompt_base"]["system"] and set(t.prompts) == {"natural"}


def test_stub_json_renders_like_the_stub_convention(stub_json, stub_task: StubTask):
    item = stub_json.item("s06")
    ruled = _version({"price": [("wrong_kind_of_thing-money-01", "Give the unit price, not the shipping fee.")]})
    for v in (None, ruled, placebo_version(stub_task), dataclasses.replace(ruled, variant="planted")):
        assert stub_json.render(v, item) == stub_task.render(v, stub_task.item("s06"))


def test_per_field_layout(stub_task_dir):
    spec = dict(STUB_SPEC, layout="per_field")
    t = T.JsonTask(spec, T.ParseProfile.from_dict(STUB_PROFILE))
    item = Item(id="x1", parts={"text": "The Blue Kettle costs 24 dollars."}, evidence_parts=("text",))
    system = t.render(None, item, ["price"])[0]["content"]
    assert "FIELD: Price (price)" in system and "FIELD: Product" not in system
    assert system.endswith('Return only JSON on one line with the key price. Use "" for an empty field.')
    assert system.startswith(STUB_SPEC["task_sentence"])
    assert t.render(None, item)[0]["content"] == t.system_text(None)


# --------------------------------------------------------------------------- parsing

def test_parse_keys_by_name_or_label_folded(real):
    """M10: "customer rating" (and other spellings of a key) reach customerRating."""
    e = real["e2e"]
    for key in ("customer rating", "customerRating", "Customer rating", "CUSTOMER_RATING", "customer-rating"):
        assert e.parse(json.dumps({key: "high"}))["customerRating"] == "high"
    out = e.parse('{"Type of place": "pub", "Family friendly": "no", "NEAR": "Café Rouge"}')
    assert out["eatType"] == "pub" and out["familyFriendly"] == "no" and out["near"] == "Café Rouge"
    assert e.parse('{"customerRating": "low", "customer rating": "high"}')["customerRating"] == "low"


def test_parse_not_json_and_errors(real):
    for t in real.values():
        names = [f.name for f in t.fields]
        # a one-field call reads a reply without an object as its value; only "" and "{broken" are no value there
        raws = ("I could not find it.", "", "{broken", "[1, 2]", '"just a string"') if len(names) > 1 else ("",
                                                                                                         "{broken")
        for raw in raws:
            out = t.parse(raw)
            assert list(out) == names
            assert all(isinstance(v, BadFormat) and v.witness == "reply is not JSON" for v in out.values())
            assert all(str(v) == raw for v in out.values())
        out = t.parse(Error("timeout"))
        assert all(isinstance(v, Error) and str(v) == "timeout" for v in out.values())


def test_parse_an_object_without_its_braces(real):
    """'"answer": "x"' (often inside a fence) is an object whose braces were left out."""
    s, b = real["squad2"], real["banking77"]
    assert s.parse('```json\n"answer": "seizures"\n```') == {"answer": "seizures"}
    assert s.parse('"answer" : "Denmark, Sweden",') == {"answer": "Denmark, Sweden"}
    out = b.parse('```json\n"intent": "cancel_transfer",\n"evidence": "can I cancel a transfer?"\n```')
    assert out == {"intent": "cancel_transfer", "evidence": "can I cancel a transfer?"}
    for raw in ('"intent" "cancel_transfer"', '"intent", "cancel_transfer"'):
        out = b.parse(raw)
        assert all(isinstance(v, BadFormat) and v.witness == "reply is not JSON" for v in out.values()), raw


def test_parse_key_lines(real):
    """One 'key: value' line per field, keys by name or label folded; every non-empty line must name a field."""
    b, e, s, c = real["banking77"], real["e2e"], real["squad2"], real["cord"]
    out = b.parse("intent: dispute_direct_debit  \nevidence: I need to dispute a direct debit.")
    assert out == {"intent": "dispute_direct_debit", "evidence": "I need to dispute a direct debit."}
    out = b.parse('- **Intent**: "cancel_transfer"\n- Evidence: Note: can I cancel it?\n')
    assert out == {"intent": "cancel_transfer", "evidence": "Note: can I cancel it?"}
    out = b.parse("intent: cancel_transfer\nintent: top_up_limits\nevidence: cancel it")
    assert out["intent"] == "cancel_transfer"                          # a repeated key: the first line wins
    assert isinstance(b.parse("intent: cancel_transfer")["evidence"], BadFormat)   # a missing key stays BadFormat
    assert s.parse('answer:"complex"') == {"answer": "complex"}
    assert s.parse("Answer: green spaces") == {"answer": "green spaces"}
    out = e.parse("Customer rating: high\nfamily friendly: yes\nname: The Eagle")
    assert out["customerRating"] == "high" and out["familyFriendly"] == "yes" and out["name"] == "The Eagle"
    assert c.parse("total: 50.000\ncash: null")["total"] == "50000" and c.parse("cash: null")["cash"] == ""
    for raw in ("intent: cancel_transfer\nI hope this helps.", "reason: cancel\nevidence: cancel it",
                "verify_my_identity\nI am not able to prove my identity"):
        out = b.parse(raw)
        assert all(isinstance(v, BadFormat) and v.witness == "reply is not JSON" for v in out.values()), raw


def test_parse_a_one_field_reply_is_its_value(real):
    """A call that asks for one field reads a reply that holds no object as that field's value, cleaned like any
    value; a call for several fields never does."""
    s, e = real["squad2"], real["e2e"]
    assert s.parse("John Pell, Lord of Pelham Manor") == {"answer": "John Pell, Lord of Pelham Manor"}
    assert s.parse("1916") == {"answer": "1916"}
    assert s.parse('["green spaces"]') == {"answer": "green spaces"}
    assert s.parse('```json\n"the P versus NP problem"\n```') == {"answer": "the P versus NP problem"}
    assert s.parse('"just a string"') == {"answer": "just a string"}
    assert s.parse("answer") == {"answer": ""}                       # an echo of the field: nothing extracted
    assert s.parse("Unanswerable") == {"answer": ""}                 # a null word
    assert s.parse("null") == {"answer": ""}
    long = " ".join(["word"] * 40)
    out = s.parse(long)["answer"]
    assert isinstance(out, BadFormat) and "over the limit" in out.witness
    out = s.parse("[1, 2]")["answer"]
    assert isinstance(out, BadFormat) and out.witness == "several values where the field takes one"
    for raw in ("", "   ", "{broken", '{"answer": ', "[1, 2"):
        out = s.parse(raw)["answer"]
        assert isinstance(out, BadFormat) and out.witness == "reply is not JSON", raw
    assert e.parse("coffee shop", fields=["eatType"]) == {"eatType": "coffee shop"}
    out = e.parse("coffee shop")
    assert all(isinstance(v, BadFormat) and v.witness == "reply is not JSON" for v in out.values())


def test_parse_fences_and_prose(real):
    s = real["squad2"]
    assert s.parse('```json\n{"answer": "France"}\n```') == {"answer": "France"}
    assert s.parse('The answer is: {"answer": "France"} (copied).') == {"answer": "France"}
    assert s.parse('[{"answer": "France"}]') == {"answer": "France"}
    assert s.parse('{"answer": "`France`"}') == {"answer": "France"}
    assert s.parse('{"answer": "\\"France\\""}') == {"answer": "France"}


def test_parse_keeps_the_first_object_when_prose_or_a_second_object_follows(real):
    """A reply whose object is followed by text with braces, or by a second object, is read from its first
    object (the outermost-braces candidate alone would fail on both)."""
    s = real["squad2"]
    assert s.parse('{"answer": "France"} Note: the passage says {France}.') == {"answer": "France"}
    assert s.parse('{"answer": "France"}\n{"answer": "Spain"}') == {"answer": "France"}
    assert s.parse('Here it is:\n```json\n{"answer": "France"}\n```\nI copied {it}.') == {"answer": "France"}
    assert s.parse('{"note": {"answer": "Spain"}, "answer": "France"} {x}') == {"answer": "France"}
    for raw in ("{x} and {y}", "[1] {", '{"answer": }'):
        out = s.parse(raw)["answer"]
        assert isinstance(out, BadFormat) and out.witness == "reply is not JSON", raw


def test_parse_json_constants_stay_text(real):
    c = real["cord"]
    out = c.parse('{"total": NaN, "cash": Infinity, "change": 5}')
    assert isinstance(out["total"], BadFormat) and str(out["total"]) == "NaN"
    assert isinstance(out["cash"], BadFormat) and out["change"] == "5"


def test_parse_empty_values(real):
    s = real["squad2"]
    for v in ('""', "null", '"none"', '"N/A"', '"Unanswerable"', '"-"', '"no answer"', '"  "'):
        assert s.parse('{"answer": %s}' % v) == {"answer": ""}, v
    assert s.parse('{"answer": "Answer"}') == {"answer": ""}            # an echo of the label
    assert s.parse('{"answer": []}') == {"answer": ""}
    out = s.parse("{}")["answer"]                                       # a missing key is never a silent empty
    assert isinstance(out, BadFormat) and "no key" in out.witness
    b = real["banking77"]                                               # this task's null-word list is empty
    assert b.parse('{"intent": "none", "evidence": "my card"}')["intent"] == "none"


def test_parse_labels(real):
    e = real["e2e"]
    out = e.parse('{"eatType": "Coffee Shop", "area": "city center", "food": "Mexican", "priceRange": "cheap",'
                  ' "familyFriendly": true, "customerRating": 5}')
    assert out["eatType"] == "coffee shop"
    assert out["area"] == "city centre"                                 # the profile's alias
    assert out["food"] == "Mexican"                                     # kept as written for the code check
    assert out["priceRange"] == "cheap"
    assert out["familyFriendly"] == "yes"
    assert out["customerRating"] == "5"
    assert e.parse('{"familyFriendly": "False"}')["familyFriendly"] == "no"
    assert e.parse('{"eatType": "Coffeeshop"}')["eatType"] == "coffee shop"
    b = real["banking77"]
    assert b.parse('{"intent": "card_arrival", "evidence": "x"}')["intent"] == "card_arrival"
    assert b.parse('{"intent": "REVERTED_CARD_PAYMENT?", "evidence": "x"}')["intent"] == "reverted_card_payment?"
    out = b.parse('{"intent": ["card_arrival", "card_linking"], "evidence": "x"}')["intent"]
    assert isinstance(out, BadFormat) and "several" in out.witness
    assert b.parse('{"intent": ["card_arrival"], "evidence": "x"}')["intent"] == "card_arrival"


def test_parse_numbers_follow_the_profile(real):
    c = real["cord"]
    out = c.parse('{"subtotal": "50.000", "service": "50,000", "tax": "Rp 50.000,-", "total": 50.000,'
                  ' "cash": "IDR 100.000", "change": "12.5", "items": 3}')
    assert out == {"subtotal": "50000", "service": "50000", "tax": "50000", "total": "50000",
                   "cash": "100000", "change": "12.5", "items": "3"}
    out = c.parse('{"subtotal": "about fifty", "total": true, "items": "2.5", "cash": {"a": 1},'
                  ' "service": "", "tax": null, "change": "0"}')
    assert isinstance(out["subtotal"], BadFormat) and out["subtotal"].witness == "not a number"
    assert str(out["subtotal"]) == "about fifty"
    assert isinstance(out["total"], BadFormat)
    assert isinstance(out["items"], BadFormat) and out["items"].witness == "not a whole number"
    assert isinstance(out["cash"], BadFormat)
    assert out["service"] == "" and out["tax"] == "" and out["change"] == "0"


def test_parse_numbers_default_profile(stub_json):
    """With the default profile "3.125" stays 3.125 and "1,234" is 1234."""
    assert stub_json.parse('{"price": "3.125"}')["price"] == "3.125"
    assert stub_json.parse('{"price": 3.125}')["price"] == "3.125"
    assert stub_json.parse('{"price": "1,234"}')["price"] == "1234"
    assert stub_json.parse('{"price": "-3.5"}')["price"] == "-3.5"
    assert isinstance(stub_json.parse('{"price": "24 dollars or 25"}')["price"], BadFormat)


def test_parse_word_limit(real):
    b = real["banking77"]
    long = " ".join(["word"] * 21)
    out = b.parse(json.dumps({"intent": "card_arrival", "evidence": long}))["evidence"]
    assert isinstance(out, BadFormat) and "21 words" in out.witness and str(out) == long
    ok = " ".join(["word"] * 20)
    assert b.parse(json.dumps({"intent": "card_arrival", "evidence": ok}))["evidence"] == ok


def test_parse_subset_of_fields_and_extra_keys(real):
    e = real["e2e"]
    out = e.parse('{"name": "Aromi", "note": "ignored", "area": "riverside"}', fields=["name", "area"])
    assert out == {"name": "Aromi", "area": "riverside"}
    with pytest.raises(KeyError):
        e.parse("{}", fields=["rating"])


def test_parse_list_fields():
    spec = copy.deepcopy(STUB_SPEC)
    spec["fields"].append({"name": "colors", "label": "Colors", "value_type": "list", "grounding": "quoted",
                           "item_type": "span", "separator": "; ", "definition": "Colors it comes in.",
                           "format": "Colors separated by '; '."})
    spec["fields"].append({"name": "tags", "label": "Tags", "value_type": "list", "grounding": "assigned",
                           "item_type": "label", "choices": ["new", "sale"], "definition": "Tags.",
                           "format": "Tags."})
    for key in ("prompt_base", "prompt_planted"):
        spec[key] = dict(spec[key], system=spec[key]["system"].replace(
            "\n\nReturn only", "\n\nFIELD: Colors (colors)\nDEFINITION: Colors it comes in.\n{rules:colors}\n\n"
            "FIELD: Tags (tags)\nDEFINITION: Tags.\n{rules:tags}\n\nReturn only"))
    t = T.JsonTask(spec, T.ParseProfile.from_dict(STUB_PROFILE))
    out = t.parse('{"colors": "red; blue ;none", "tags": ["NEW", "Sale", ""]}', fields=["colors", "tags"])
    assert out == {"colors": ["red", "blue"], "tags": ["new", "sale"]}
    assert t.parse('{"colors": ["red", "green"]}', fields=["colors"]) == {"colors": ["red", "green"]}
    assert t.parse('{"colors": ""}', fields=["colors"]) == {"colors": []}
    assert isinstance(t.parse('{"colors": [{"a": 1}]}', fields=["colors"])["colors"], BadFormat)


def test_parse_matches_the_stub_contract(stub_json, stub_task: StubTask):
    for raw in ('{"product": "Blue Kettle", "status": "In Stock", "price": "24"}', "no json here",
                '{"price": "about five"}', '{"product": "none", "status": "", "price": ""}'):
        mine, theirs = stub_json.parse(raw), stub_task.parse(raw)
        for name in ("product", "status", "price"):
            if isinstance(theirs[name], BadFormat):
                assert isinstance(mine[name], BadFormat)
            elif name in json.loads(raw if raw.startswith("{") else "{}"):
                assert mine[name] == theirs[name]


def test_column_sorted_by_item_id():
    outputs = {("s02", "price"): "58", ("s01", "price"): "24", ("s01", "status"): "in stock"}
    assert T.column(outputs, "price") == [("s01", "24"), ("s02", "58")]
    assert T.outputs_of("s03", {"price": "9"}) == {("s03", "price"): "9"}
