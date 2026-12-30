"""The code checks and the typed critic: witnesses, the quote check (F08, F09, F10), claim checks, the shown
window (F05 to F07, G11), peers from this run's v0 outputs (M6), the confirm re-ask (F25) and the full-request
cache (F24)."""
from __future__ import annotations

import dataclasses
import json
import re

import pytest

from checked_reasons import config, critic, evidence, retrieve, verdicts
from checked_reasons.types import BadFormat, Error, Item

from conftest import (
    REPO_ROOT,
    STUB_PLACEBO,
    STUB_PLANTED_SYSTEM,
    STUB_SYSTEM,
    StubServer,
    StubTask,
    StubWorld,
)

FILLER = ("The shop keeps a quiet reading room at the back of the hall, and visitors may sit there for as long "
          "as they like. ")
HEAD = "The Blue Kettle costs 24 dollars and is in stock. "
TAIL = "A second kettle, the Red Kettle, costs 31 dollars."
LONG = HEAD + FILLER * 40 + TAIL


def _reply(verdict: str = "ok", quote: str = "", note: str = "", should_be: str = "", other_field: str = "") -> str:
    return json.dumps({"verdict": verdict, "quote": quote, "note": note, "should_be": should_be,
                       "other_field": other_field})


def _judge(task: StubTask, item_id: str, field: str, value, **kw):
    return critic.critique(task, task.item(item_id), task.field(field), value, **kw)


def _user(call: dict) -> str:
    return next(m["content"] for m in call["body"]["messages"] if m["role"] == "user")


def _system(call: dict) -> str:
    return next(m["content"] for m in call["body"]["messages"] if m["role"] == "system")


@pytest.fixture
def long_task() -> StubTask:
    world = StubWorld()
    world.texts["s01"] = LONG
    return StubTask(world)


# --------------------------------------------------------------------------- code checks and witnesses

def test_value_not_in_input_is_settled_by_code_with_a_witness(stub_task, stub_gateway):
    c = _judge(stub_task, "s10", "product", "Classic Mug")
    assert (c.status, c.verdict, c.settled_by) == ("fault", "not_in_input", "code")
    assert c.witness.startswith("not in the input:") and "mug" in c.witness.casefold()
    assert c.checked and critic.actionable(c) and critic.unchecked_reason(c) == ""
    assert stub_gateway.calls("critic") == []


def test_label_off_the_list_is_not_in_vocabulary(stub_task, stub_gateway):
    c = _judge(stub_task, "s01", "status", "backorder")
    assert (c.verdict, c.settled_by) == ("not_in_vocabulary", "code")
    assert '"backorder"' in c.witness and "in stock; sold out; preorder" in c.witness
    snapped = _judge(stub_task, "s01", "status", "In Stock")       # snaps onto a choice: the critic judges it
    assert snapped.settled_by == "critic" and snapped.verdict == "ok"
    assert len(stub_gateway.calls("critic")) == 1


def test_a_vocabulary_witness_with_many_choices_gives_the_count(stub_task):
    spec = dataclasses.replace(stub_task.field("status"),
                               choices=tuple(dataclasses.replace(stub_task.field("status").choices[0], value=f"v{i}")
                                             for i in range(30)))
    c = critic.code_checks(stub_task, stub_task.item("s01"), spec, "in stock")
    assert c.verdict == "not_in_vocabulary" and "30 allowed values" in c.witness


def test_bad_format_witnesses_and_their_sub_cases(stub_task, stub_gateway):
    c = _judge(stub_task, "s01", "price", BadFormat("24 or 25", "not one number"))
    assert (c.verdict, c.witness, c.settled_by) == ("bad_format", "not one number", "code")
    assert critic.format_case(c.witness) == "number"
    c = _judge(stub_task, "s01", "price", "about twenty")
    assert c.verdict == "bad_format" and c.witness.startswith("not a number")
    c = _judge(stub_task, "s01", "product", "the Blue Kettle is a steel kettle that holds")
    assert c.verdict == "bad_format" and c.witness == "9 words, at most 6"
    assert critic.format_case(c.witness) == "length"
    assert critic.format_case("reply is not JSON") == "reply"
    assert critic.format_case(critic.WITNESS["empty_required"]) == "required"
    assert critic.format_case(critic.WITNESS["form"]) == "form"
    assert stub_gateway.calls("critic") == []


def test_format_case_reads_the_task_parsers_witnesses():
    # the witnesses task.parse writes, read back the way the format instruction needs them
    from checked_reasons.task import JsonTask
    task = JsonTask.load("e2e")
    missing = task.parse('{"name": "The Mill"}')["food"]
    assert isinstance(missing, BadFormat) and critic.format_case(missing.witness) == "reply"
    assert critic.format_case(task.parse("no json here")["name"].witness) == "reply"
    cord = JsonTask.load("cord")
    assert critic.format_case(cord.parse('{"total": "a lot"}')["total"].witness) == "number"
    assert critic.format_case(cord.parse('{"items": "2.5"}')["items"].witness) == "number"
    long_name = task.parse(json.dumps({"name": "one two three four five six seven eight"}))["name"]
    assert isinstance(long_name, BadFormat) and critic.format_case(long_name.witness) == "length"
    assert critic.format_case("a list entry is not a value") == "list"


def test_boolean_without_declared_choices_is_checked_against_yes_and_no(stub_task, stub_gateway):
    flag = dataclasses.replace(stub_task.field("status"), name="flag", label="Flag", value_type="boolean",
                               choices=())
    assert critic.allowed_values(flag) == ("yes", "no")
    c = critic.critique(stub_task, stub_task.item("s01"), flag, "maybe")
    assert (c.verdict, c.settled_by) == ("not_in_vocabulary", "code") and "allowed: yes; no" in c.witness
    assert critic.code_checks(stub_task, stub_task.item("s01"), flag, "Yes") is None
    _, user = critic.build_prompt(stub_task, stub_task.item("s01"), flag, "yes")
    assert "ALLOWED VALUES: yes; no" in user.splitlines()
    assert stub_gateway.calls("critic") == []
    assert critic.allowed_values(stub_task.field("product")) == ()


def test_integer_field_rejects_a_fraction(stub_task):
    spec = dataclasses.replace(stub_task.field("price"),
                               number=dataclasses.replace(stub_task.field("price").number, integer=True))
    c = critic.code_checks(stub_task, stub_task.item("s01"), spec, "24.5")
    assert c.verdict == "bad_format" and c.witness.startswith("not a whole number")


def test_declared_range_settles_implausible_value(stub_task, stub_gateway):
    derived = dataclasses.replace(stub_task.field("price"), grounding="derived")
    c = critic.code_checks(stub_task, stub_task.item("s01"), derived, "-3")
    assert (c.verdict, c.settled_by) == ("implausible_value", "code")
    assert c.witness == "-3 is outside the declared range (at least 0)"
    world = StubWorld()
    world.texts["s01"] = "The Blue Kettle is marked down by -3 dollars this week."
    task = StubTask(world)
    c = _judge(task, "s01", "price", "-3")                          # present in the input, outside the range
    assert c.verdict == "implausible_value" and c.settled_by == "code"
    assert stub_gateway.calls("critic") == []


def test_empty_value_on_a_field_that_may_not_be_empty(stub_task, stub_gateway):
    closed = dataclasses.replace(stub_task.field("status"), empty_allowed=False)
    c = critic.critique(stub_task, stub_task.item("s01"), closed, "")
    assert (c.verdict, c.witness) == ("not_in_vocabulary", critic.WITNESS["empty_closed"])
    span = dataclasses.replace(stub_task.field("product"), empty_allowed=False)
    c = critic.critique(stub_task, stub_task.item("s01"), span, "")
    assert (c.verdict, c.witness) == ("bad_format", critic.WITNESS["empty_required"])
    assert stub_gateway.calls("critic") == []


def test_error_values_are_never_judged(stub_task, stub_v0, stub_gateway):
    with pytest.raises(ValueError):
        _judge(stub_task, "s01", "price", Error("timeout"))
    outputs = dict(stub_v0)
    outputs[("s01", "price")] = Error("timeout")
    cs = critic.critique_outputs(stub_task, stub_task.items(), outputs, peers=critic.peers_for(stub_task, stub_v0))
    assert ("s01", "price") not in cs and len(cs) == len(outputs) - 1


def test_code_only_field_and_ok_only_menu_need_no_call(stub_task, stub_gateway):
    code_field = dataclasses.replace(stub_task.field("product"), settled_by="code")
    c = critic.critique(stub_task, stub_task.item("s01"), code_field, "Blue Kettle")
    assert (c.status, c.verdict, c.settled_by) == ("ok", "ok", "code")
    c = critic.critique(stub_task, stub_task.item("s10"), code_field, "Classic Mug")
    assert c.verdict == "not_in_input"                               # code checks still run on such a field
    with config.override({"NO_RECOVERY": True}):
        c = _judge(stub_task, "s10", "product", "")
    assert (c.verdict, c.settled_by) == ("ok", "code")
    assert stub_gateway.calls("critic") == []


# --------------------------------------------------------------------------- the critic's reply (F08)

@pytest.mark.parametrize("content,note", [
    ("The value looks fine to me.", "reply is not a JSON object"),
    ('["ok", "fine"]', "reply is not a JSON object"),
    (_reply("looks_good"), "unknown verdict: looks_good"),
    (_reply(""), "unknown verdict: "),
    (_reply("wrapped_value"), "verdict not on the menu: wrapped_value"),          # not offered for a label
    (_reply("not_in_vocabulary"), "verdict not on the menu: not_in_vocabulary"),  # code verdicts never offered
    (_reply("missing_but_present", quote="is in stock", should_be="in stock"),
     "verdict not on the menu: missing_but_present"),                             # filled output
])
def test_no_json_or_an_unknown_verdict_is_unparsed_never_ok(stub_task, stub_gateway, content, note):
    stub_gateway.enqueue("critic", content=content)
    c = _judge(stub_task, "s01", "status", "in stock")
    assert c.status == "unparsed" and c.verdict == "" and c.note == note
    assert not c.checked and not critic.actionable(c)
    assert critic.unchecked_reason(c) == "unparsed"


def test_verdict_keys_are_normalized_and_fenced_or_listed_json_is_read(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", content='```json\n{"verdict": "Wrong Kind-Of Thing", '
                                           '"quote": "plus 5 dollars shipping", "note": "a fee"}\n```')
    c = _judge(stub_task, "s06", "price", "5")
    assert (c.status, c.verdict, c.checked) == ("fault", "wrong_kind_of_thing", True)
    stub_gateway.enqueue("critic", content="[" + _reply("ok") + "]")
    assert _judge(stub_task, "s01", "price", "24").status == "ok"


def test_a_failed_call_is_unparsed_and_says_so(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", status=400, error_code="bad_request", headers={"x-should-retry": "false"})
    c = _judge(stub_task, "s01", "price", "24")
    assert c.status == "unparsed" and critic.call_failed(c) and c.note.startswith("call failed")
    assert critic.unchecked_reason(c) == "error"


def test_note_is_one_line_and_cut(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", content=_reply("wrong_kind_of_thing", "plus 5 dollars shipping",
                                                  note="a fee\n" + "x" * 400))
    c = _judge(stub_task, "s06", "price", "5")
    assert "\n" not in c.note and len(c.note) == critic.NOTE_MAX_CHARS


# --------------------------------------------------------------------------- the quote check (F09, F10)

def test_fault_without_a_quote_is_unchecked(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", content=_reply("wrong_kind_of_thing", ""))
    c = _judge(stub_task, "s06", "price", "5")
    assert c.status == "fault" and not c.found_in_window and not c.found_in_input
    assert not c.checked and not critic.actionable(c) and critic.unchecked_reason(c) == "quote"
    with config.override({"QUOTE_CHECK": False}):
        assert critic.actionable(c)


@pytest.mark.parametrize("quote,found", [
    ("plus 5 dollars shipping", True),
    ('"plus 5 dollars shipping"', True),             # surrounding quote marks are not part of the quote
    ("PLUS 5  dollars\nshipping", True),             # case and spacing are folded
    ("plus 5 dollars shipping fee", False),          # an invented tail
    ("ollars plus 5", False),                        # not word bounded
    ("the shipping costs 5 dollars", False),         # a paraphrase
])
def test_quote_must_be_whole_and_word_bounded(stub_task, stub_gateway, quote, found):
    stub_gateway.enqueue("critic", content=_reply("wrong_kind_of_thing", quote))
    c = _judge(stub_task, "s06", "price", "5")
    assert c.found_in_window is found and c.found_in_input is found and c.checked is found
    assert critic.unchecked_reason(c) == ("" if found else "quote")


def test_a_quote_with_a_true_head_and_an_invented_tail_is_not_found(long_task, stub_gateway):
    # F10: a check of the first 60 characters would pass this quote; the whole quote is not in the input
    head = " ".join(FILLER.split()[:14])
    assert len(evidence.N(head)) > 60 and evidence.contains(LONG, head)
    quote = head + " and a purple elephant"
    stub_gateway.enqueue("critic", content=_reply("wrong_kind_of_thing", quote))
    c = _judge(long_task, "s01", "price", "24")
    assert evidence.word_count(quote) <= config.QUOTE_MAX_WORDS
    assert not c.found_in_input and not c.found_in_window and critic.unchecked_reason(c) == "quote"


def test_ok_with_a_found_quote_is_recorded_with_its_evidence(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", content=_reply("ok", "costs 24 dollars"))
    c = _judge(stub_task, "s01", "price", "24")
    assert (c.status, c.quote, c.found_in_window, c.found_in_input) == ("ok", "costs 24 dollars", True, True)
    assert not c.checked and critic.unchecked_reason(c) == ""


def test_a_part_of_a_word_is_not_a_quote():
    assert not critic._quote_ok("ish", "The menu is in English.")
    assert critic._quote_ok("English", "The menu is in English.")


def test_quote_over_the_word_limit_is_not_found(long_task, stub_gateway):
    words = (FILLER * 2).split()
    for n, found in ((config.QUOTE_MAX_WORDS, True), (config.QUOTE_MAX_WORDS + 1, False)):
        stub_gateway.enqueue("critic", content=_reply("wrong_kind_of_thing", " ".join(words[:n])))
        c = _judge(long_task, "s01", "price", "24", use_cache=False)    # the same request twice
        assert c.found_in_window is found and c.found_in_input is found


def test_quote_in_the_input_but_outside_the_shown_window(long_task, stub_gateway):
    stub_gateway.enqueue("critic", content=_reply("contradicted", "the Red Kettle, costs 31 dollars",
                                                  should_be="31"))
    c = _judge(long_task, "s01", "price", "24")
    assert c.found_in_input and not c.found_in_window
    assert not c.checked and critic.unchecked_reason(c) == "quote"


# --------------------------------------------------------------------------- claim checks

@pytest.mark.parametrize("should_be,checked,canonical", [
    ("18", True, "18"),
    ("18.00", True, "18"),          # canonical number
    ("20", False, "20"),            # not a number of the quote
    ("5", False, "5"),              # the value itself: not a contradiction
    ("", False, ""),                # a claim is required
    ("eighteen", False, "eighteen"),
])
def test_contradicted_number_claim(stub_task, stub_gateway, should_be, checked, canonical):
    stub_gateway.enqueue("critic", content=_reply("contradicted", "costs 18 dollars plus 5 dollars",
                                                  should_be=should_be))
    c = _judge(stub_task, "s06", "price", "5")
    assert c.found_in_window and c.claim_checked is checked and c.checked is checked
    assert c.should_be == canonical
    assert critic.unchecked_reason(c) == ("" if checked else "claim")


@pytest.mark.parametrize("should_be,checked,canonical", [
    ("In Stock", True, "in stock"),
    ("available", False, "available"),
    ("sold out", False, "sold out"),   # the value itself
])
def test_contradicted_label_claim_snaps_onto_a_choice(stub_task, stub_gateway, should_be, checked, canonical):
    stub_gateway.enqueue("critic", content=_reply("contradicted", "is in stock", should_be=should_be))
    c = _judge(stub_task, "s06", "status", "sold out")
    assert c.claim_checked is checked and c.should_be == canonical


@pytest.mark.parametrize("should_be,checked", [("Linen Apron", True), ("Cotton Apron", False)])
def test_contradicted_span_claim_must_be_in_the_quote(stub_task, stub_gateway, should_be, checked):
    stub_gateway.enqueue("critic", content=_reply("contradicted", "The Linen Apron costs 18 dollars",
                                                  should_be=should_be))
    c = _judge(stub_task, "s06", "product", "Linen")
    assert c.claim_checked is checked


def test_missing_but_present_on_an_empty_output(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", content=_reply("missing_but_present", "costs 18 dollars", should_be="18"))
    c = _judge(stub_task, "s06", "price", "")
    assert (c.verdict, c.checked, c.should_be) == ("missing_but_present", True, "18")
    menu = re.findall(r"^- (\w+):", _user(stub_gateway.calls("critic")[-1]), flags=re.M)
    assert menu == ["ok", "missing_but_present"]


@pytest.mark.parametrize("given,resolved,checked", [
    ("Product", "product", True),
    ("status", "status", True),
    ("price", "price", False),           # the field itself
    ("color", "color", False),           # not a declared field
    ("", "", False),
])
def test_wrong_field_claim_names_another_declared_field(stub_task, stub_gateway, given, resolved, checked):
    stub_gateway.enqueue("critic", content=_reply("wrong_field", "plus 5 dollars shipping", other_field=given))
    c = _judge(stub_task, "s06", "price", "5")
    assert c.other_field == resolved and c.claim_checked is checked


def test_claims_of_other_verdicts_are_dropped(stub_task, stub_gateway):
    stub_gateway.enqueue("critic", content=_reply("wrong_kind_of_thing", "plus 5 dollars shipping",
                                                  should_be="18", other_field="product"))
    c = _judge(stub_task, "s06", "price", "5")
    assert c.should_be == "" and c.other_field == "" and c.checked


# --------------------------------------------------------------------------- the critic prompt

def test_prompt_lines_and_order(stub_task, stub_v0):
    peers = critic.peers_for(stub_task, stub_v0)
    system, user = critic.build_prompt(stub_task, stub_task.item("s06"), stub_task.field("price"), "5",
                                       peers=peers["price"])
    assert system.startswith(critic.SYSTEM.format(quote_words=config.QUOTE_MAX_WORDS))
    assert "THE TASK'S EVIDENCE RULE: " + stub_task.evidence_rule in system
    lines = user.splitlines()
    assert lines[0] == "FIELD: Price (price)"
    assert 'VALUE: "5"' in lines
    order = [user.index(s) for s in ("FIELD:", "DEFINITION:", "EMPTY:", "LIMITS: at least 0", "FORM:",
                                     "OTHER FIELDS OF THE OUTPUT: Product (product); Status (status)",
                                     "VERDICTS you may choose from:", "SAMPLE VALUES", 'VALUE: "5"', "INPUT:",
                                     stub_task.world.texts["s06"], "Return ONLY the JSON.")]
    assert order == sorted(order)
    _, empty_user = critic.build_prompt(stub_task, stub_task.item("s06"), stub_task.field("price"), "")
    assert "VALUE: (empty)" in empty_user.splitlines()
    assert "OTHER FIELDS" not in empty_user                     # wrong_field is not offered on an empty output


def test_label_prompt_lists_choices_and_how_it_is_filled(stub_task):
    _, user = critic.build_prompt(stub_task, stub_task.item("s01"), stub_task.field("status"), "in stock")
    assert "ALLOWED VALUES: in stock; sold out; preorder" in user
    assert critic.LINES["filled_assigned"] in user
    assert "TYPE: one of the allowed values" in user
    choices = tuple(dataclasses.replace(c, description=f"meaning {i}")
                    for i, c in enumerate(stub_task.field("status").choices))
    described = dataclasses.replace(stub_task.field("status"), choices=choices)
    _, user = critic.build_prompt(stub_task, stub_task.item("s01"), described, "in stock")
    assert "ALLOWED VALUES:\n- in stock: meaning 0\n- sold out: meaning 1" in user


def test_critic_never_sees_the_prompt_under_correction(stub_task, stub_v0, stub_gateway):
    critic.critique_outputs(stub_task, stub_task.items(), stub_v0, peers=critic.peers_for(stub_task, stub_v0))
    calls = stub_gateway.calls("critic")
    assert calls
    planted_definition = "The shipping cost, in dollars."
    assert planted_definition in STUB_PLANTED_SYSTEM
    for call in calls:
        text = _system(call) + "\n" + _user(call)
        for banned in (planted_definition, STUB_PLACEBO, "{rules:", "RULES FOR", "unit price", "not the shipping",
                       STUB_SYSTEM.splitlines()[0], "Return only JSON on one line"):
            assert banned not in text


def test_prefix_before_the_value_is_shared_by_every_item_of_a_field_state(stub_task, stub_v0):
    peers = critic.peers_for(stub_task, stub_v0)
    spec = stub_task.field("price")
    prefixes = set()
    for item_id in ("s01", "s02", "s06"):
        system, user = critic.build_prompt(stub_task, stub_task.item(item_id), spec, stub_v0[(item_id, "price")],
                                           peers=peers["price"])
        prefixes.add((system, user[:user.index("\nVALUE:")]))
    assert len(prefixes) == 1


def test_query_line_follows_the_value(stub_task):
    item = Item(id="q1", parts={"text": "The Blue Kettle costs 24 dollars."}, evidence_parts=("text",),
                query="What does   the kettle cost?")
    _, user = critic.build_prompt(stub_task, item, stub_task.field("price"), "24")
    assert '\nVALUE: "24"\nQUERY: What does the kettle cost?\nINPUT:\n' in user


def test_request_settings(stub_task, stub_gateway):
    _judge(stub_task, "s01", "price", "24", experiment="t/1")
    call = stub_gateway.calls("critic")[0]
    body = call["body"]
    assert body["model"] == config.CRITIC_MODEL and body["max_tokens"] == config.CRITIC_MAX_TOKENS
    assert body["temperature"] == 0 and body["think"] is False and body["seed"] == config.SEED
    assert call["headers"]["x-prompt-id"] == "critic"


def test_prompt_sha256_is_stable(monkeypatch: pytest.MonkeyPatch):
    h = critic.prompt_sha256()
    assert re.fullmatch(r"[0-9a-f]{64}", h) and critic.prompt_sha256() == h
    monkeypatch.setitem(critic.LINES, "end", "Return the JSON.")
    assert critic.prompt_sha256() != h


# --------------------------------------------------------------------------- the shown input (F05 to F07, G11)

def test_short_input_is_shown_whole(stub_task):
    text = critic.shown_evidence(stub_task, stub_task.item("s01"), stub_task.field("price"), "24")
    assert text == stub_task.world.texts["s01"]


def test_long_input_gets_a_window_around_the_value_located_in_the_raw_text(long_task):
    assert len(LONG) > config.WHOLE_INPUT_MAX_CHARS
    item, spec = long_task.item("s01"), long_task.field("product")
    shown = critic.shown_evidence(long_task, item, spec, "Red Kettle")
    assert shown in LONG and "Red Kettle" in shown and not shown.startswith("The Blue Kettle")
    lo = LONG.index(shown)
    pos = LONG.index("Red Kettle")
    assert pos - config.WINDOW_BEFORE - critic.WIDEN_MAX_CHARS <= lo <= pos - config.WINDOW_BEFORE
    _, user = critic.build_prompt(long_task, item, spec, "Red Kettle")
    assert re.search(r"^INPUT \(part of a longer input, around the value: characters \d+ to \d+ of \d+\):$",
                     user, flags=re.M)


def test_value_at_offset_zero_is_located():
    assert critic.locate(LONG, "The Blue Kettle") == 0
    lo, hi = critic.window_bounds(LONG, 0)
    assert lo == 0 and config.WINDOW_AFTER <= hi <= config.WINDOW_AFTER + critic.WIDEN_MAX_CHARS


def test_locate_folds_case_spacing_and_typography_and_reads_numbers_by_value(stub_task):
    raw = "Its \u201cRed\u00a0Kettle\u201d costs 1,200 dollars; the English menu is short."
    assert critic.locate(raw, '"red kettle"') == raw.index("\u201cRed")
    assert critic.locate(raw, "RED   KETTLE") == raw.index("Red")
    assert critic.locate(raw, "ish") == -1
    assert critic.locate(raw, "1200") == -1
    assert critic.locate(raw, "1200", stub_task.field("price")) == raw.index("1,200")
    assert critic.locate(raw, "1200.00", stub_task.field("price")) == raw.index("1,200")


def test_window_edges_move_to_word_boundaries():
    raw = "abcdefg " * 900
    lo, hi = critic.window_bounds(raw, 3000)
    assert lo == 0 or raw[lo - 1].isspace()
    assert hi == len(raw) or raw[hi].isspace()
    lo, hi = critic.window_bounds("x" * 5000, 2000)                    # no boundary: at most WIDEN_MAX_CHARS
    assert (lo, hi) == (2000 - config.WINDOW_BEFORE - critic.WIDEN_MAX_CHARS,
                        2000 + config.WINDOW_AFTER + critic.WIDEN_MAX_CHARS)


def test_empty_or_unlocated_value_on_a_long_input_gets_the_ranked_passage(long_task, stub_v0):
    item = long_task.item("s01")
    peers = critic.peers_for(long_task, stub_v0)
    for field, value in (("price", ""), ("status", "sold out")):
        spec = long_task.field(field)
        shown = critic.shown_evidence(long_task, item, spec, value, peers=peers[field])
        terms = retrieve.query_terms(spec, peers[field][:config.QUERY_PEERS])
        assert shown == retrieve.ranked_passage(LONG, terms)
        assert len(shown) < len(LONG)
        _, user = critic.build_prompt(long_task, item, spec, value, peers=peers[field])
        assert critic.LINES["input_passage"] in user.splitlines()


def test_quote_found_in_window_needs_the_input_too(stub_task):
    # a quote that spans the join of two passages is in the shown text but not in the input
    item, spec = stub_task.item("s06"), stub_task.field("price")
    shown = "costs 18 dollars\n[...]\nplus 5 dollars shipping"
    c = critic.parse_critique(_reply("wrong_kind_of_thing", "dollars [...] plus 5"), task=stub_task, item=item,
                              spec=spec, value="5", shown=shown)
    assert not c.found_in_input and not c.found_in_window


# --------------------------------------------------------------------------- peers (M6)

def test_peers_come_from_the_runs_v0_outputs(stub_task, stub_v0):
    peers = critic.peers_from(stub_v0, "price")
    assert peers == ["24", "58", "9", "120", "35", "5", "4", "7", "6", "12", "15", "30"]
    assert len(peers) == max(config.PEERS, config.QUERY_PEERS)
    product = critic.peers_from(stub_v0, "product")
    assert product.count("Classic Mug") == 1                     # distinct values
    outputs = {("a", "f"): "", ("b", "f"): Error("x"), ("c", "f"): BadFormat("y", "z"),
               ("d", "f"): "w" * 60, ("e", "f"): ["one", "two"], ("f", "f"): "W" * 60, ("g", "other"): "no"}
    assert critic.peers_from(outputs, "f") == ["w" * config.PEER_CHARS, "one; two"]
    assert critic.peers_from(stub_v0, "price", exclude_item="s01")[0] == "58"
    assert critic.peers_from(stub_v0, "price", limit=3) == ["24", "58", "9"]


def test_prompt_shows_at_most_eight_peers_cut_to_forty_characters(stub_task, stub_v0):
    peers = ["x" * 50] + critic.peers_from(stub_v0, "price")
    _, user = critic.build_prompt(stub_task, stub_task.item("s01"), stub_task.field("price"), "24", peers=peers)
    line = next(l for l in user.splitlines() if l.startswith("SAMPLE VALUES"))
    shown = line.split(": ", 1)[1].split(" | ")
    assert len(shown) == config.PEERS and shown[0] == "x" * config.PEER_CHARS
    _, user = critic.build_prompt(stub_task, stub_task.item("s01"), stub_task.field("price"), "24", peers=peers,
                                  with_peers=False)
    assert "SAMPLE VALUES" not in user
    _, user = critic.build_prompt(stub_task, stub_task.item("s01"), stub_task.field("price"), "24")
    assert "SAMPLE VALUES" not in user


def test_critique_outputs_uses_the_peers_it_is_given(stub_task, stub_v0, stub_gateway):
    changed = dict(stub_v0)
    changed[("s01", "price")] = "25"            # a later version's output is judged with v0's peers
    v0_peers = critic.peers_for(stub_task, stub_v0)
    world_text = stub_task.world.texts["s01"]
    stub_task.world.texts["s01"] = world_text.replace("24 dollars", "24 or 25 dollars")
    stub_task._items[0] = Item(id="s01", parts={"text": stub_task.world.texts["s01"]}, evidence_parts=("text",))
    critic.critique_outputs(stub_task, stub_task.items(), changed, peers=v0_peers, keys=[("s01", "price")])
    user = _user(stub_gateway.calls("critic")[0])
    assert "SAMPLE VALUES OF THIS FIELD IN THIS RUN'S OUTPUTS: 24 | 58 | 9" in user and 'VALUE: "25"' in user


# --------------------------------------------------------------------------- the confirm re-ask (F25)

def test_confirm_role_drops_the_peers_line_and_keeps_the_shown_text(long_task, stub_v0, stub_gateway):
    peers = critic.peers_for(long_task, stub_v0)["price"]
    item = long_task.item("s01")
    critic.critique(long_task, item, long_task.field("price"), "", peers=peers)
    c = critic.critique(long_task, item, long_task.field("price"), "", peers=peers, with_peers=False,
                        role=critic.CONFIRM_ROLE)
    first, again = stub_gateway.calls("critic")[0], stub_gateway.calls("confirm")[0]
    assert again["body"]["model"] == config.CONFIRM_MODEL
    assert again["body"]["max_tokens"] == config.CONFIRM_MAX_TOKENS
    assert "SAMPLE VALUES" in _user(first) and "SAMPLE VALUES" not in _user(again)
    assert _user(first).split(critic.LINES["input_passage"])[1] == _user(again).split(critic.LINES["input_passage"])[1]
    assert c.with_peers is False


# --------------------------------------------------------------------------- the cache (F24)

def test_same_request_is_a_cache_hit(stub_task, stub_v0, stub_gateway):
    peers = critic.peers_for(stub_task, stub_v0)["price"]
    a = _judge(stub_task, "s06", "price", "5", peers=peers)
    b = _judge(stub_task, "s06", "price", "5", peers=peers, experiment="another run")
    assert len(stub_gateway.calls("critic")) == 1
    assert (a.verdict, a.quote, a.checked) == (b.verdict, b.quote, b.checked) == (
        "wrong_kind_of_thing", "plus 5 dollars shipping", True)
    _judge(stub_task, "s06", "price", "5", peers=peers[:3])         # another request: a new call
    assert len(stub_gateway.calls("critic")) == 2
    _judge(stub_task, "s06", "price", "5", peers=peers, use_cache=False)
    assert len(stub_gateway.calls("critic")) == 3
    cs = critic.critique_outputs(stub_task, stub_task.items(), stub_v0, peers=critic.peers_for(stub_task, stub_v0))
    n = len(stub_gateway.calls("critic"))
    again = critic.critique_outputs(stub_task, stub_task.items(), stub_v0,
                                    peers=critic.peers_for(stub_task, stub_v0))
    assert len(stub_gateway.calls("critic")) == n
    assert [(k, c.verdict) for k, c in cs.items()] == [(k, c.verdict) for k, c in again.items()]


# --------------------------------------------------------------------------- a whole pass

def test_pass_over_the_stub_v0_outputs(stub_task, stub_v0, stub_gateway):
    cs = critic.critique_outputs(stub_task, stub_task.items(), stub_v0, peers=critic.peers_for(stub_task, stub_v0))
    assert list(cs) == list(stub_v0)
    faults = {k: c.verdict for k, c in cs.items() if c.status == "fault"}
    assert faults == {("s06", "price"): "wrong_kind_of_thing", ("s07", "price"): "wrong_kind_of_thing",
                      ("s08", "price"): "wrong_kind_of_thing", ("s09", "price"): "wrong_kind_of_thing",
                      ("s10", "product"): "not_in_input", ("s11", "product"): "not_in_input",
                      ("s12", "product"): "not_in_input"}
    assert all(cs[k].checked for k in faults)
    assert len(stub_gateway.calls("critic")) == len(stub_v0) - 3


def test_calls_are_grouped_by_field_then_state_then_item(stub_task, stub_v0, stub_gateway):
    outputs = dict(stub_v0)
    outputs[("s02", "price")] = ""
    outputs[("s01", "status")] = ""
    seen = []
    critic.critique_outputs(stub_task, stub_task.items(), outputs, peers=critic.peers_for(stub_task, stub_v0),
                            progress=lambda n, total, c: seen.append((c.field, c.item_id)))
    order = []
    for call in stub_gateway.calls("critic"):
        user = _user(call)
        field = re.search(r"^FIELD: .*\((\w+)\)$", user, flags=re.M).group(1)
        empty = "VALUE: (empty)" in user
        item = stub_task.world.find_item(user)
        order.append((field, empty, item))
    fields = [o[0] for o in order]
    assert fields == sorted(fields, key=["product", "status", "price"].index)
    status = [o for o in order if o[0] == "status"]
    assert status[-1] == ("status", True, "s01") and [o[2] for o in status[:-1]] == sorted(o[2] for o in status[:-1])
    price = [o for o in order if o[0] == "price"]
    assert price[-1] == ("price", True, "s02")
    assert len(seen) == len(outputs)


def test_keys_restrict_the_pass(stub_task, stub_v0, stub_gateway):
    keys = [("s09", "price"), ("s01", "product"), ("zz", "price"), ("s01", "nope")]
    cs = critic.critique_outputs(stub_task, stub_task.items(), stub_v0, peers={}, keys=keys)
    assert list(cs) == [("s09", "price"), ("s01", "product")]


# --------------------------------------------------------------------------- the four tasks

@pytest.mark.parametrize("task_id", ["squad2", "e2e", "banking77", "cord"])
def test_prompts_and_code_checks_on_the_four_tasks(task_id, stub_gateway):
    if not (REPO_ROOT / "data" / task_id / "items.jsonl").exists():
        pytest.skip(f"data/{task_id} not built")
    from checked_reasons.task import JsonTask
    task = JsonTask.load(task_id)
    items = task.items("smoke")[:3]
    for item in items:
        raw = task.evidence(item)
        for spec in task.fields:
            system, user = critic.build_prompt(task, item, spec, "")
            assert user.splitlines()[0] == f"FIELD: {spec.label} ({spec.name})"
            assert "VALUE: (empty)" in user
            shown = critic.shown_evidence(task, item, spec, "")
            assert shown in raw or all(part in raw for part in shown.split("\n[...]\n"))
            c = critic.critique(task, item, spec, "")
            if not spec.empty_allowed:
                assert c.settled_by == "code" and c.verdict in ("bad_format", "not_in_vocabulary")
            elif spec.settled_by == "code":
                assert (c.settled_by, c.verdict) == ("code", "ok")
            else:
                assert c.settled_by == "critic" and c.status == "ok"
            assert critic.code_checks(task, item, spec, BadFormat("x", "reply is not JSON")).verdict == "bad_format"
    if task_id == "banking77":
        item, spec = items[0], task.field("evidence")
        words = task.evidence(item).split()[:3]
        c = critic.critique(task, item, spec, " ".join(words))
        assert c.settled_by == "code" and c.verdict == "ok"               # an evidence span is never judged
        assert critic.critique(task, item, spec, "zebra crossing quantum").verdict == "not_in_input"
        intent = task.field("intent")
        c = critic.critique(task, item, intent, "no_such_intent")
        assert c.verdict == "not_in_vocabulary" and "77 allowed values" in c.witness


@pytest.mark.parametrize("task_id", ["squad2", "e2e", "banking77", "cord"])
def test_critic_prompts_of_the_four_tasks_never_hold_the_planted_or_placebo_text(task_id):
    if not (REPO_ROOT / "data" / task_id / "items.jsonl").exists():
        pytest.skip(f"data/{task_id} not built")
    from checked_reasons.task import JsonTask
    task = JsonTask.load(task_id)
    natural = {line.strip() for line in task.prompts["natural"].system.splitlines()}
    planted = [line.strip() for line in task.prompts["planted"].system.splitlines()
               if line.strip() and line.strip() not in natural and not line.strip().startswith("{rules:")]
    assert planted                                     # every task's planted copy adds or changes a line
    item = task.items("smoke")[0]
    for spec in task.fields:
        sample = spec.choice_values[0] if spec.choices else ("12" if spec.value_type == "number" else "a value")
        for value in ("", sample):
            system, user = critic.build_prompt(task, item, spec, value, peers=["peer one", "peer two"])
            text = system + "\n" + user
            assert task.placebo not in text
            for line in planted:
                assert line not in text, (spec.name, line)
