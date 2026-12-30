"""REFLECT and ORACLE (checked_reasons.reflect, cr_eval.oracle) on the stub Task and the stub model server.

Covered: seeded minibatches and the fold seed and temperature on every feedback and edit call; the excerpt cap; no
verdict, quote, note, cue word list or expected verdict in any REFLECT prompt, and prompts that do not change when
the spec's evaluation keys do; allowed-values blocks of more than the carry limit put back from the current prompt
(never from the spec, never the edit's copy), whatever form the edit hands the marker back in, and a candidate that
lost the list never run; gold-free selection that keeps only a better prompt; the rest of the fold run again under a
kept prompt, so the next round's failures are its own; the budget never exceeded above the one-round floor, and one
round under it with the excess reported; CR's budget read from a call log, as the night runner reads it; ORACLE's
gold failures with their own right values, gold selection, total budget and refusal before the dev opening.
"""
from __future__ import annotations

import ast
import gzip
import json
import re
from pathlib import Path

import pytest

from checked_reasons import config, critic, prompts, verdicts
from checked_reasons import reflect as R
from checked_reasons.task import JsonTask
from checked_reasons.types import Critique, Error, Item
from conftest import (
    STUB_GOLD,
    STUB_TEXTS,
    STUB_USER,
    StubTask,
    StubWorld,
    handle_task,
    stub_v0_outputs,
)
from cr_eval import oracle as O
from cr_eval import reference as reference_mod
from cr_eval import score as score_mod

REPO = Path(__file__).resolve().parent.parent
TASK_IDS = ("squad2", "e2e", "banking77", "cord")
PRICE_RULE = "RULES FOR Price:\n- Give the price of one unit, never a shipping fee."
PRODUCT_RULE = "RULES FOR Product:\n- Leave it empty unless the listing names the product."
NEUTRAL = "Read the whole listing before you answer."
WORSE = "When a listing names no product, write Classic Mug."


# --------------------------------------------------------------------------- helpers

def _current_prompt(body: dict) -> str:
    text = "\n".join(str(m.get("content", "")) for m in body["messages"])
    m = re.search(r"<prompt>\n?(.*?)\n?</prompt>", text, flags=re.S)
    assert m, "the edit call shows the current prompt in prompt tags"
    return m.group(1)


def _with_rule(system: str, label: str, rule: str) -> str:
    head = f"FIELD: {label} ({label.lower()})"
    return system.replace(head, head + "\n" + rule, 1)


def _improving(body: dict, headers: dict, world) -> str:
    """An edit that adds one rule per call (Price first, then Product), so every round has a better candidate."""
    cur = _current_prompt(body)
    if "RULES FOR Price:" not in cur:
        cur = _with_rule(cur, "Price", PRICE_RULE)
    elif "RULES FOR Product:" not in cur:
        cur = _with_rule(cur, "Product", PRODUCT_RULE)
    return "<prompt>\n" + cur + "\n</prompt>"


def _appending(sentence: str):
    def handler(body: dict, headers: dict, world) -> str:
        cur = _current_prompt(body)
        if sentence in cur:
            return "<prompt>\n" + cur + "\n</prompt>"
        return "<prompt>\n" + cur.replace("\n\nReturn only JSON", "\n\n" + sentence + "\n\nReturn only JSON") + "\n</prompt>"
    return handler


def _sequence(*handlers):
    state = {"n": 0}

    def handler(body: dict, headers: dict, world) -> str:
        h = handlers[min(state["n"], len(handlers) - 1)]
        state["n"] += 1
        return h(body, headers, world)
    return handler


def _distinct_feedback(body: dict, headers: dict, world) -> str:
    """Feedback that differs per minibatch (so no two edit requests are the same and none comes from the cache)."""
    user = body["messages"][-1]["content"]
    shown = re.findall(r"^VALUE: (.*)$", user, flags=re.M)
    inputs = re.findall(r"^INPUT(?: \(excerpt\))?:\n(.{0,24})", user, flags=re.M)
    return ("1. The instruction does not say which amount is the price of one unit (" + ", ".join(shown) + "; "
            + " | ".join(inputs) + ").")


def _worse_task(body: dict, headers: dict, world) -> str:
    """The stub task model, which writes Classic Mug for every product once the WORSE sentence is in the prompt."""
    out = handle_task(body, headers, world)
    if WORSE in str(body["messages"][0]["content"]):
        row = json.loads(out)
        row["product"] = "Classic Mug"
        return json.dumps(row)
    return out


def _run(task, tmp_path: Path, *, budget: R.Budget | None = None, fold_seed: int = 1, name: str = "run", **kw):
    return R.run_reflect(task, items=task.items("dev"), fold="fold1", fold_seed=fold_seed, variant="natural",
                         budget=budget or R.Budget(critic_calls=10_000, task_calls=10_000), run_id=name,
                         out_dir=tmp_path / name, **kw)


def _calls(server, *roles: str) -> int:
    return sum(len(server.calls(r)) for r in roles)


def _fake_failures(n: int) -> list[dict]:
    return [{"item_id": f"i{k:02d}", "field": "price"} for k in range(n)]


def _failure(task, item: Item, field_name: str, value) -> dict:
    out = R.failures(task, {(item.id, field_name): Critique(item_id=item.id, field=field_name, value=value,
                                                            status="fault", settled_by="critic",
                                                            verdict="wrong_kind_of_thing", quote="QUOTE TEXT",
                                                            note="NOTE TEXT")},
                     {item.id: item}, {(item.id, field_name): value})
    assert len(out) == 1
    return out[0]


# --------------------------------------------------------------------------- seeded sampling

def test_minibatches_are_seeded_disjoint_and_capped():
    fails = _fake_failures(20)
    a = R.minibatches(fails, fold_seed=1, round=1)
    assert a == R.minibatches(fails, fold_seed=1, round=1)
    assert a != R.minibatches(fails, fold_seed=2, round=1)
    assert a != R.minibatches(fails, fold_seed=1, round=2)
    assert len(a) == config.REFLECT_MINIBATCHES
    assert all(len(b) == config.REFLECT_MINIBATCH_SIZE for b in a)
    flat = [i for b in a for i in b]
    assert len(flat) == len(set(flat))                         # no failure in two minibatches
    assert all(b == sorted(b) for b in a)
    small = R.minibatches(_fake_failures(7), fold_seed=3, round=1)
    assert sorted(len(b) for b in small) == [3, 4]
    assert R.minibatches(_fake_failures(1), fold_seed=3, round=1) == [[0]]
    assert R.minibatches([], fold_seed=3, round=1) == []


def test_feedback_and_edit_calls_carry_the_fold_seed_and_temperature(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _improving
    res = _run(stub_task, tmp_path, fold_seed=2)
    feedback = stub_gateway.calls("reflect_feedback")
    edits = stub_gateway.calls("reflect_edit")
    assert feedback and edits
    for call, max_tokens in [(c, config.REFLECT_FEEDBACK_MAX_TOKENS) for c in feedback] + \
                            [(c, config.REFLECT_EDIT_MAX_TOKENS) for c in edits]:
        body = call["body"]
        assert body["temperature"] == config.EDIT_TEMPERATURE == 0.7
        assert body["seed"] == 2
        assert body["model"] == config.REFLECT_MODEL
        assert body["max_tokens"] == max_tokens
        assert call["headers"]["x-experiment"] == "run/REFLECT/fold1"
    for call in stub_gateway.calls("task"):
        assert call["headers"]["x-experiment"] == "run/REFLECT/fold1"
    assert res.rounds >= 1


def test_the_fold_seed_picks_the_minibatches(stub_gateway, stub_task, tmp_path):
    shown = {}
    for seed in (1, 2, 3, 4, 5, 6):
        res = _run(stub_task, tmp_path, fold_seed=seed, name=f"seed{seed}")
        shown[seed] = res.round_records[0]["minibatches"]
        again = _run(stub_task, tmp_path, fold_seed=seed, name=f"again{seed}")
        assert again.round_records[0]["minibatches"] == shown[seed]
    assert len({json.dumps(v) for v in shown.values()}) > 1


# --------------------------------------------------------------------------- what the reflector is shown

def test_excerpt_is_capped_and_holds_the_value(stub_task):
    spec = stub_task.field("product")
    text = ("filler words here " * 120) + "The Golden Teapot is in stock. " + ("more filler text " * 120)
    cut = R.excerpt(text, "Golden Teapot", spec)
    assert len(cut) <= config.REFLECT_EXCERPT_CHARS
    assert "Golden Teapot" in cut
    assert cut.startswith(R.ELLIPSIS) and cut.endswith(R.ELLIPSIS)
    assert cut.strip(".") in text or cut[3:-3] in text
    short = "The Blue Kettle costs 24 dollars."
    assert R.excerpt(short, "Blue Kettle", spec) == short
    head = R.excerpt(text, "not there at all", spec)
    assert head.startswith("filler") and len(head) <= config.REFLECT_EXCERPT_CHARS
    assert len(R.excerpt(text, "", spec, cap=100)) <= 100
    assert len(R.excerpt(text, "Golden Teapot", spec, cap=50)) <= 50


def test_failures_use_the_cap_and_show_no_verdict_quote_or_note(stub_task, monkeypatch):
    monkeypatch.setattr(config, "REFLECT_EXCERPT_CHARS", 40)
    item = stub_task.item("s06")
    f = _failure(stub_task, item, "price", "5")
    assert len(f["excerpt"]) <= 40
    assert f["whole"] is False
    assert f["shown"] == 'VALUE: "5"'
    assert "5 dollars" in f["excerpt"]
    _, user = R.feedback_prompt(stub_task, stub_task.system_text(prompts.v0(stub_task, "natural")), [f])
    for hidden in ("QUOTE TEXT", "NOTE TEXT", "wrong_kind_of_thing"):
        assert hidden not in user
    assert R.LINES["input_excerpt"] in user
    long_value = "word " * 200
    g = _failure(stub_task, stub_task.item("s01"), "product", long_value.strip())
    assert len(g["shown"]) <= len("VALUE: ") + R.VALUE_CHARS + 2


def test_error_outputs_and_ok_critiques_are_not_failures(stub_task):
    item = stub_task.item("s06")
    crit = {(item.id, "price"): Critique(item_id=item.id, field="price", value="5", status="fault",
                                         settled_by="critic", verdict="wrong_kind_of_thing"),
            (item.id, "status"): Critique(item_id=item.id, field="status", value="in stock", status="ok",
                                          settled_by="critic", verdict="ok")}
    assert R.failures(stub_task, crit, {item.id: item}, {(item.id, "price"): Error("x"),
                                                         (item.id, "status"): "in stock"}) == []
    assert [f["field"] for f in R.failures(stub_task, crit, {item.id: item},
                                           {(item.id, "price"): "5", (item.id, "status"): "in stock"})] == ["price"]


def _all_verdict_keys() -> set[str]:
    return {k for k in verdicts.VERDICT_KEYS if k != "ok"}


def _prompts_for(task, variant: str) -> list[str]:
    system = task.system_text(prompts.v0(task, variant))
    item = task.items("dev")[0] if hasattr(task, "items") else None
    batch = []
    for spec in task.fields:
        value = spec.choice_values[0] if spec.choices else "a value"
        batch.append(_failure(task, item, spec.name, value))
    texts = list(R.feedback_prompt(task, system, batch)) + list(R.edit_prompt(task, system, "1. A reason."))
    return texts


def _forbidden(spec: dict) -> tuple[set[str], list[str]]:
    texts = {spec["score"]} | {p["expected_verdict"] for p in spec["planted"]}
    texts |= {"cue_words", "expected_verdict", "planted"}
    lists = []
    for p in spec["planted"]:
        cues = [str(c) for c in p["cue_words"]]
        lists += [json.dumps(cues), ", ".join(cues), "; ".join(cues), "\n".join(cues)]
    return texts, lists


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_no_reflect_prompt_holds_a_cue_word_list_or_an_expected_verdict(task_id, tmp_path):
    spec = json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))
    task = JsonTask.load(task_id)
    texts, lists = _forbidden(spec)
    for variant in task.prompts:
        system = task.system_text(prompts.v0(task, variant))
        batch = []
        for f in task.fields:
            value = f.choice_values[0] if f.choices else "a value"
            item = Item(id="x1", parts={p: "an input that mentions a value" for p in spec["parts"]},
                        evidence_parts=tuple(spec["evidence_parts"]),
                        query="a question" if spec.get("query_part") else None)
            batch.append(_failure(task, item, f.name, value))
        shown = list(R.feedback_prompt(task, system, batch)) + list(R.edit_prompt(task, system, "1. A reason."))
        shown += list(R.feedback_prompt(task, system, batch, with_gold=True))
        for text in shown:
            for t in texts:
                assert t not in text, (variant, t)
            for cue_list in lists:
                assert cue_list not in text, (variant, cue_list)
            for key in _all_verdict_keys():
                assert key not in text, (variant, key)


def test_stub_reflect_prompts_hide_verdicts_and_notes(stub_gateway, stub_task, tmp_path):
    _run(stub_task, tmp_path)
    shown = [m["content"] for role in ("reflect_feedback", "reflect_edit")
             for c in stub_gateway.calls(role) for m in c["body"]["messages"]]
    assert shown
    for text in shown:
        assert "a shipping fee" not in text                    # the critic's note
        assert "unit price" not in text and "not the shipping" not in text   # the planted cue words
        for key in _all_verdict_keys() | {"STUB-D1", "expected_verdict", "cue_words"}:
            assert key not in text, key
    for c in stub_gateway.calls("reflect_feedback") + stub_gateway.calls("reflect_edit"):
        assert "<prompt>" not in c["body"]["messages"][0]["content"]


class _Tripwire(dict):
    def __getitem__(self, key):
        raise AssertionError(f"REFLECT read the spec key {key!r}")

    def get(self, key, default=None):
        raise AssertionError(f"REFLECT read the spec key {key!r}")

    def __iter__(self):
        raise AssertionError("REFLECT iterated over the spec")

    def __contains__(self, key):
        raise AssertionError(f"REFLECT looked for the spec key {key!r}")

    def items(self):
        raise AssertionError("REFLECT read the spec's items")

    def keys(self):
        raise AssertionError("REFLECT read the spec's keys")

    def values(self):
        raise AssertionError("REFLECT read the spec's values")


def test_reflect_never_reads_the_spec_and_ignores_its_evaluation_keys(stub_gateway, tmp_path):
    plain = StubTask(StubWorld())
    changed = StubTask(StubWorld())
    changed.spec["planted"] = [{"cause": "OTHER-D9", "field": "status", "expected_verdict": "contradicted",
                                "cue_words": ["buy now", "available"]}]
    a = _prompts_for(plain, "natural")
    b = _prompts_for(changed, "natural")
    assert a == b
    wired = StubTask(StubWorld())
    wired.spec = _Tripwire(wired.spec)
    stub_gateway.handlers["reflect_edit"] = _improving          # every path runs: rounds, selection, acceptance
    res = _run(wired, tmp_path)
    assert res.accepted >= 1 and res.rounds >= 2


def test_reflect_module_never_imports_the_evaluation_package():
    tree = ast.parse((REPO / "checked_reasons" / "reflect.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    assert not any(n.startswith("cr_eval") for n in names)


# --------------------------------------------------------------------------- allowed values, carried by code

def _banking(variant: str) -> tuple[JsonTask, str]:
    task = JsonTask.load("banking77")
    return task, task.system_text(prompts.v0(task, variant))


def test_the_long_label_list_is_found_and_elided():
    task, natural = _banking("natural")
    blocks = R.long_blocks(natural)
    assert len(blocks) == 1 and blocks[0].count == 77 and blocks[0].field == "intent"
    assert set(blocks[0].values) == set(task.field("intent").choice_values)
    elided = R.elide_allowed_values(natural)
    assert "activate_my_card" not in elided
    assert R.MARKER.format(n=1) in elided
    assert R.carry_allowed_values(natural, elided) == natural
    _, planted = _banking("planted")
    pb = R.long_blocks(planted)
    assert len(pb) == 1 and pb[0].count == 77 and pb[0].start == pb[0].end - 1     # the inline comma list
    assert "activate my card" in pb[0].values and "activate_my_card" not in pb[0].text
    assert R.carry_allowed_values(planted, R.elide_allowed_values(planted)) == planted


def test_the_edit_call_sees_the_marker_not_the_list():
    task, natural = _banking("natural")
    _, user = R.edit_prompt(task, natural, "1. A reason.")
    prompt_part = user.split("CURRENT PROMPT:", 1)[1].split("FEEDBACK:", 1)[0]
    assert R.MARKER.format(n=1) in prompt_part
    assert "Refund_not_showing_up" not in prompt_part
    _, fuser = R.feedback_prompt(task, natural, [])
    assert "Refund_not_showing_up" in fuser.split("CURRENT PROMPT:", 1)[1]     # the feedback call sees it whole


def test_the_planted_list_is_carried_from_the_current_prompt_never_from_the_spec():
    task, planted = _banking("planted")
    spec_labels = task.field("intent").choice_values
    # The edit replaced the marker with the spec's labels (as the spec view shows them) and added a sentence.
    elided = R.elide_allowed_values(planted)
    marker_line = next(line for line in elided.split("\n") if R.MARKER.format(n=1) in line)
    edited = elided.replace(marker_line, "ALLOWED VALUES:\n" + "\n".join(spec_labels))
    edited = edited.replace("\nFIELD: Intent", "\nCopy the label exactly.\n\nFIELD: Intent", 1) \
        if "\nFIELD: Intent" in edited else edited + "\n\nCopy the label exactly."
    out = R.carry_allowed_values(planted, edited)
    assert "activate_my_card" not in out
    assert out.count(R.long_blocks(planted)[0].text) == 1
    assert "Copy the label exactly." in out
    assert [b.count for b in R.allowed_blocks(out)] == [77]


def test_a_dropped_marker_is_put_back_in_the_field_section():
    task, natural = _banking("natural")
    elided = R.elide_allowed_values(natural)
    dropped = "\n".join(line for line in elided.split("\n") if R.MARKER.format(n=1) not in line)
    out = R.carry_allowed_values(natural, dropped)
    block = R.long_blocks(natural)[0]
    assert out.count(block.text) == 1
    lines = out.split("\n")
    at = lines.index(block.lines[0])
    assert lines[at - 1].upper().startswith("DEFINITION") or lines[at - 1].upper().startswith("FIELD")
    no_section = "Pick the one label that fits the message."
    out2 = R.carry_allowed_values(natural, no_section)
    assert out2.startswith(no_section)
    assert block.text in out2 and block.heading in out2


def _edit_forms(elided: str) -> dict[str, str]:
    """Ways an edit may hand back the marker line of the first long block (or drop it)."""
    marker_line = next(line for line in elided.split("\n") if R.MARKER.format(n=1) in line)
    marker = R.MARKER.format(n=1)
    return {
        "as shown": elided,
        "bare marker": elided.replace(marker_line, marker),
        "inline after a heading": elided.replace(marker_line, "ALLOWED VALUES: " + marker),
        "under the heading of a list": elided.replace(marker_line, "ALLOWED VALUES (one per line):\n" + marker_line),
        "under a plain heading": elided.replace(marker_line, "ALLOWED VALUES:\n" + marker_line),
        "as a bullet": elided.replace(marker_line, "- " + marker_line),
        "twice": elided.replace(marker_line, marker_line + "\n" + marker_line),
        "with an own list after it": elided.replace(marker_line, marker_line + "\nALLOWED VALUES: a, b, c"),
        "with an instruction on its line": elided.replace(marker_line, "Pick one label from this list: " + marker),
        "dropped": elided.replace(marker_line + "\n", ""),
    }


@pytest.mark.parametrize("variant", ["natural", "planted"])
def test_every_edit_form_gets_the_current_list_back_once(variant):
    task, current = _banking(variant)
    block = R.long_blocks(current)[0]
    for name, edited in _edit_forms(R.elide_allowed_values(current)).items():
        out = R.carry_allowed_values(current, edited)
        assert R.carried(current, out), name
        assert [b.count for b in R.allowed_blocks(out) if b.field == "intent"] == [77], name
        assert R.MARKER.format(n=1) not in out, name
        assert "a, b, c" not in out, name
        if name == "with an instruction on its line":
            assert "Pick one label from this list:" in out.split("\n")
    assert not R.carried(current, R.elide_allowed_values(current))
    assert not R.carried(current, current + "\n" + block.text)
    assert R.carried(current, current)


def test_a_candidate_whose_list_was_lost_is_never_run(stub_gateway, stub_task, tmp_path, monkeypatch):
    # The stub's status list (3 values) counts as long here, so the edit call sees a marker for it.
    monkeypatch.setattr(config, "REFLECT_CARRY_VALUES_OVER", 2)
    stub_gateway.handlers["reflect_edit"] = _improving
    good = _run(stub_task, tmp_path, name="carried")
    assert good.accepted >= 1
    for call in stub_gateway.calls("reflect_edit"):
        assert "in stock; sold out; preorder" not in call["body"]["messages"][-1]["content"].split("CURRENT PROMPT:")[1]
    for call in stub_gateway.calls("task"):
        system = call["body"]["messages"][0]["content"]
        assert "<<KEEP" not in system and system.count("ALLOWED VALUES: in stock; sold out; preorder") == 1
    monkeypatch.setattr(R, "carry_allowed_values", lambda current, edited: edited)   # a carry that loses the list
    before = len(stub_gateway.calls("task"))
    lost = _run(stub_task, tmp_path, name="lost", v0_outputs=stub_v0_outputs(StubWorld()))
    assert {c["status"] for c in lost.round_records[0]["candidates"]} <= {"carry_failed", "duplicate"}
    assert lost.round_records[0]["candidates"][0]["status"] == "carry_failed"
    assert lost.stop == "no_candidate" and lost.accepted == 0
    assert len(stub_gateway.calls("task")) == before


def test_carry_limit_is_more_than_twenty_values():
    def prompt(n: int, form: str) -> str:
        values = [f"value{k}" for k in range(n)]
        lst = ("ALLOWED VALUES: " + ", ".join(values)) if form == "inline" else \
            ("ALLOWED VALUES (one per line):\n" + "\n".join(values))
        return f"Pick a value.\n\nFIELD: Kind (kind)\nDEFINITION: The kind.\n{lst}\nFORMAT: One value.\n\nReturn JSON."
    for form in ("inline", "header"):
        twenty, twenty_one = prompt(20, form), prompt(21, form)
        assert R.allowed_blocks(twenty)[0].count == 20
        assert R.long_blocks(twenty) == []
        assert R.elide_allowed_values(twenty) == twenty
        assert R.carry_allowed_values(twenty, "Pick a value.") == "Pick a value."
        assert R.allowed_blocks(twenty_one)[0].count == 21
        assert len(R.long_blocks(twenty_one)) == 1
        rewritten = "Pick a value.\n\nFIELD: Kind (kind)\nDEFINITION: The kind.\nALLOWED VALUES: a, b\nFORMAT: x"
        out = R.carry_allowed_values(twenty_one, rewritten)
        assert R.long_blocks(twenty_one)[0].text in out
        assert "ALLOWED VALUES: a, b" not in out
        assert [b.count for b in R.allowed_blocks(out)] == [21]


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_short_lists_are_left_to_the_edit(task_id):
    task = JsonTask.load(task_id)
    for variant in task.prompts:
        system = task.system_text(prompts.v0(task, variant))
        longs = R.long_blocks(system)
        if task_id != "banking77":
            assert longs == []
            assert R.elide_allowed_values(system) == system
        for b in R.allowed_blocks(system):
            assert b.count > 0


def test_e2e_inline_lists_are_split_on_semicolons():
    task = JsonTask.load("e2e")
    system = task.system_text(prompts.v0(task, "natural"))
    blocks = R.allowed_blocks(system)
    assert blocks and all(b.count <= R.config.REFLECT_CARRY_VALUES_OVER for b in blocks)
    assert all(b.field is not None for b in blocks)


def test_parse_edit():
    assert R.parse_edit("Here:\n<prompt>\nA\nB\n</prompt>\nDone") == ("A\nB", True)
    assert R.parse_edit("```text\nA\nB\n```") == ("A\nB", False)
    assert R.parse_edit("A plain answer.  ") == ("A plain answer.", False)
    assert R.parse_edit("<prompt>\n\n</prompt>") == (None, True)
    assert R.parse_edit("") == (None, False)


def test_prompt_diff_and_hash():
    d = R.prompt_diff("a\nb\nc", "a\nc\nd")
    assert d == {"added": ["d"], "removed": ["b"]}
    assert re.fullmatch(r"[0-9a-f]{64}", R.prompt_sha256())
    assert R.prompt_sha256() == R.prompt_sha256()


# --------------------------------------------------------------------------- selection, gold-free

def test_a_better_prompt_is_kept(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _improving
    res = _run(stub_task, tmp_path)
    first = res.round_records[0]
    assert first["decision"] == "accepted"
    best = first["candidates"][first["chosen"]]
    assert best["score"] > best["base"]
    assert "RULES FOR Price:" in res.system_final
    assert res.accepted >= 1 and len(res.systems) == res.accepted + 1
    assert res.stop in ("no_failures", "rounds", "not_better", "no_candidate")
    final = json.loads((tmp_path / "run" / "prompt_final.json").read_text())
    assert final["system"] == res.system_final and final["prompt_sha8"] == res.prompt_sha8_final
    v0 = json.loads((tmp_path / "run" / "prompt_v0.json").read_text())
    assert v0["prompt_sha8"] == prompts.v0(stub_task, "natural").prompt_sha8
    summary = json.loads((tmp_path / "run" / "reflect.json").read_text())
    assert summary["needs_call_mismatches"] == 0
    assert summary["prompt_sha256"] == R.prompt_sha256()
    rows = (tmp_path / "run" / "reflect_rounds.jsonl").read_text().splitlines()
    assert len(rows) == res.rounds


def test_a_neutral_prompt_is_not_kept(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _appending(NEUTRAL)
    res = _run(stub_task, tmp_path)
    assert res.rounds == 1 and res.stop == "not_better" and res.accepted == 0
    assert res.system_final == stub_task.system_text(prompts.v0(stub_task, "natural"))
    scored = [c for c in res.round_records[0]["candidates"] if c["status"] == "scored"]
    assert scored and all(c["score"] == c["base"] for c in scored)


def test_a_worse_prompt_is_not_kept(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _appending(WORSE)
    stub_gateway.handlers["task"] = _worse_task
    res = _run(stub_task, tmp_path)
    assert res.stop == "not_better" and res.accepted == 0
    scored = [c for c in res.round_records[0]["candidates"] if c["status"] == "scored"]
    assert scored and all(c["score"] < c["base"] for c in scored)


def test_of_two_candidates_the_better_one_is_kept(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _sequence(_appending(NEUTRAL), _improving, _improving, _improving)
    res = _run(stub_task, tmp_path)
    first = res.round_records[0]
    assert [c["status"] for c in first["candidates"]] == ["scored", "scored"]
    assert first["chosen"] == 1
    assert first["candidates"][1]["score"] > first["candidates"][0]["score"]
    assert NEUTRAL not in res.systems[1] and "RULES FOR Price:" in res.systems[1]


def test_an_unchanged_rewrite_ends_the_run_without_task_calls(stub_gateway, stub_task, tmp_path):
    res = _run(stub_task, tmp_path)                            # the default stub edit returns the prompt as it is
    assert res.stop == "no_candidate" and res.rounds == 1
    assert {c["status"] for c in res.round_records[0]["candidates"]} <= {"unchanged", "duplicate"}
    assert res.spent.task_calls == 0


def test_a_candidate_with_a_failed_call_is_not_selectable(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _improving
    v0 = stub_v0_outputs(StubWorld())
    stub_gateway.enqueue("task", status=400, error_code="bad_request")
    res = _run(stub_task, tmp_path, v0_outputs=v0, minibatches=1)
    first = res.round_records[0]
    assert first["candidates"][0]["status"] == "errors"
    assert first["decision"] == "not_better" and res.accepted == 0


def test_without_selection_every_rewrite_is_accepted(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _appending(NEUTRAL)
    res = _run(stub_task, tmp_path, selection=False)
    assert res.condition == "REFLECT-raw"
    assert {c["headers"]["x-experiment"] for c in stub_gateway.calls("reflect_edit")} == {"run/REFLECT-raw/fold1"}
    assert all(len(r["candidates"]) == 1 for r in res.round_records)
    assert res.round_records[0]["decision"] == "accepted"
    assert res.round_records[0]["candidates"][0]["status"] == "accepted_unscored"
    assert NEUTRAL in res.system_final
    assert res.floor == R.Budget(critic_calls=2, task_calls=0)


def test_handed_over_first_pass_is_used(stub_gateway, stub_task, tmp_path):
    v0 = stub_v0_outputs(StubWorld())
    res = _run(stub_task, tmp_path, v0_outputs=v0)
    assert res.shared.task_calls == 0
    assert len(stub_gateway.calls("task")) == 0


def test_handed_over_critiques_are_used(stub_gateway, stub_task, tmp_path):
    v0 = stub_v0_outputs(StubWorld())
    peers = critic.peers_for(stub_task, v0)
    crits = critic.critique_outputs(stub_task, stub_task.items("dev"), v0, peers=peers)
    before = len(stub_gateway.calls("critic"))
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    res = _run(stub_task, tmp_path, v0_outputs=v0, v0_critiques=crits, peers=peers, name="handed")
    assert res.shared == R.Budget()
    assert len(stub_gateway.calls("critic")) - before == res.spent.critic_calls - _calls(
        stub_gateway, "reflect_feedback", "reflect_edit")
    fresh = _run(stub_task, tmp_path, name="fresh")
    assert fresh.round_records[0]["failures"] == res.round_records[0]["failures"]


def test_a_candidate_that_cannot_be_judged_in_budget_stops_the_run(stub_gateway, stub_task, tmp_path, monkeypatch):
    stub_gateway.handlers["reflect_edit"] = _improving
    reflector = R.Reflector(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                            budget=R.Budget(critic_calls=10_000, task_calls=10_000), run_id="tight",
                            out_dir=tmp_path / "tight", minibatches=1)
    real = reflector.judge

    def judge(outputs, keys, *, charge=True, reserve=0):
        if charge and keys is not None and keys:
            return None                                       # as when the re-judge need passes what is left
        return real(outputs, keys, charge=charge, reserve=reserve)
    monkeypatch.setattr(reflector, "judge", judge)
    res = reflector.run()
    assert res.round_records[0]["candidates"][0]["status"] == "over_budget"
    assert res.stop == "budget" and res.accepted == 0


# --------------------------------------------------------------------------- the rest of the fold after a kept rewrite

def _small_rounds(monkeypatch) -> int:
    """One failure per minibatch and evaluation minibatches of 4 items, so a round leaves most of the stub fold
    outside its evaluation minibatch. Returns a fold seed whose round-1 minibatches show a price failure (the
    failures come in item then field order: s06 to s09 price, then s10 to s12 product)."""
    monkeypatch.setattr(config, "REFLECT_MINIBATCH_SIZE", 1)
    monkeypatch.setattr(config, "REFLECT_EVAL_MIN_ITEMS", 4)
    for seed in range(1, 50):
        if any(i < 4 for b in R.minibatches(_fake_failures(7), fold_seed=seed, round=1) for i in b):
            return seed
    raise AssertionError("no seed shows a price failure")


def _sha8(system: str) -> str:
    return prompts.sha8(system + prompts.PROMPT_JOIN + STUB_USER)


def _task_items(server, sha: str) -> list[str]:
    world = StubWorld()
    return [world.find_item(c["body"]["messages"][-1]["content"]) for c in server.calls("task")
            if c["headers"].get("x-prompt-version") == sha]


def test_after_a_kept_rewrite_the_rest_of_the_fold_is_run_again(stub_gateway, stub_task, tmp_path, monkeypatch):
    seed = _small_rounds(monkeypatch)
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    res = _run(stub_task, tmp_path, fold_seed=seed, v0_outputs=stub_v0_outputs(StubWorld()))
    first = res.round_records[0]
    assert first["decision"] == "accepted" and len(first["eval_items"]) == 4
    assert "RULES FOR Price:" in res.systems[1]
    fold = [it.id for it in stub_task.items("dev")]
    stale = [i for i in fold if i not in first["eval_items"]]
    ran = _task_items(stub_gateway, _sha8(res.systems[1]))
    # Round 1 ran the evaluation minibatch; round 2 began by running every other item under the kept prompt.
    assert sorted(ran) == sorted(fold) and len(ran) == len(fold)
    assert sorted(i for i in ran if i in stale) == sorted(stale)
    # So round 2's failures are the kept prompt's on the whole fold: no shipping fee is left anywhere.
    second = res.round_records[1]
    assert second["failures"] and not any(f["field"] == "price" for f in second["failures"])
    assert {f["field"] for f in second["failures"]} == {"product"}
    # Every request after the shared first pass was charged (no cache hit: the starting outputs were handed
    # over, their critiques are the only shared calls, and every later request differs).
    assert res.shared.task_calls == 0 and res.shared.critic_calls > 0
    assert len(stub_gateway.calls("task")) == res.spent.task_calls
    assert len(stub_gateway.calls("critic")) - res.shared.critic_calls == res.spent.critic_calls - _calls(
        stub_gateway, "reflect_feedback", "reflect_edit")
    assert json.loads((tmp_path / "run" / "reflect.json").read_text())["needs_call_mismatches"] == 0


@pytest.mark.parametrize("critic_calls,task_calls", [(28, 8), (29, 12), (33, 14), (40, 16), (45, 24), (60, 30),
                                                     (100, 60)])
def test_with_rest_of_fold_runs_the_budget_is_never_exceeded(stub_gateway, stub_task, tmp_path, monkeypatch,
                                                             critic_calls, task_calls):
    seed = _small_rounds(monkeypatch)
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    budget = R.Budget(critic_calls=critic_calls, task_calls=task_calls)
    assert not R.floor_applied(budget, R.floor_budget(stub_task, 12))
    res = _run(stub_task, tmp_path, fold_seed=seed, budget=budget, v0_outputs=stub_v0_outputs(StubWorld()))
    assert res.spent.critic_calls <= critic_calls and res.spent.task_calls <= task_calls
    assert res.excess == R.Budget() and res.limit == budget
    assert len(stub_gateway.calls("task")) == res.spent.task_calls
    assert _calls(stub_gateway, "critic", "reflect_feedback", "reflect_edit") - res.shared.critic_calls == \
        res.spent.critic_calls
    for rec in res.round_records:
        assert rec["spent"]["critic_calls"] <= critic_calls and rec["spent"]["task_calls"] <= task_calls
    assert json.loads((tmp_path / "run" / "reflect.json").read_text())["needs_call_mismatches"] == 0


def test_a_rest_of_fold_run_that_does_not_fit_stops_the_run(stub_gateway, stub_task, tmp_path, monkeypatch):
    seed = _small_rounds(monkeypatch)
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    floor = R.floor_budget(stub_task, 12)
    assert floor == R.Budget(critic_calls=2 * 2 + 2 * 4 * 3, task_calls=2 * 4)
    res = _run(stub_task, tmp_path, fold_seed=seed, budget=floor, v0_outputs=stub_v0_outputs(StubWorld()))
    assert res.round_records[0]["decision"] == "accepted"
    assert res.rounds == 1 and res.stop == "budget"
    assert res.spent.task_calls <= floor.task_calls and res.spent.critic_calls <= floor.critic_calls
    stale = [i for i in (it.id for it in stub_task.items("dev")) if i not in res.round_records[0]["eval_items"]]
    assert not [i for i in _task_items(stub_gateway, _sha8(res.systems[1])) if i in stale]   # refused before a call


# --------------------------------------------------------------------------- budget

def test_floor_budget_is_one_round(stub_task):
    n = min(config.REFLECT_EVAL_MIN_ITEMS, 12)
    mb = config.REFLECT_MINIBATCHES
    assert R.floor_budget(stub_task, 12) == R.Budget(critic_calls=2 * mb + mb * n * 3, task_calls=mb * n)
    assert R.floor_budget(stub_task, 4) == R.Budget(critic_calls=2 * mb + mb * 4 * 3, task_calls=mb * 4)
    assert R.floor_budget(stub_task, 12, selection=False) == R.Budget(critic_calls=2 * mb, task_calls=0)


BUDGETS = [(64, 20), (64, 30), (70, 22), (80, 40), (90, 60), (120, 24), (200, 200), (65, 100), (500, 21)]


@pytest.mark.parametrize("critic_calls,task_calls", BUDGETS)
def test_the_budget_is_never_exceeded_above_the_floor(stub_gateway, stub_task, tmp_path, critic_calls, task_calls):
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _sequence(_appending(NEUTRAL), _improving, _improving, _improving,
                                                      _improving, _improving)
    budget = R.Budget(critic_calls=critic_calls, task_calls=task_calls)
    floor = R.floor_budget(stub_task, 12)
    assert critic_calls >= floor.critic_calls and task_calls >= floor.task_calls
    res = _run(stub_task, tmp_path, budget=budget)
    assert res.spent.critic_calls <= critic_calls
    assert res.spent.task_calls <= task_calls
    assert res.excess == R.Budget(critic_calls=0, task_calls=0)
    assert not res.floor_applied and res.limit == budget
    # What the server saw after the shared first pass is what was charged (no request repeats, so no cache hit).
    seen_task = len(stub_gateway.calls("task")) - res.shared.task_calls
    seen_judge = _calls(stub_gateway, "critic", "reflect_feedback", "reflect_edit") - res.shared.critic_calls
    assert (seen_task, seen_judge) == (res.spent.task_calls, res.spent.critic_calls)
    for rec in res.round_records:
        assert rec["spent"]["critic_calls"] <= critic_calls and rec["spent"]["task_calls"] <= task_calls


def test_the_evaluation_minibatch_is_not_cut_for_rejudging_that_may_not_happen(stub_gateway, stub_task, tmp_path):
    # A critic budget of one worst-case round on 10 items (2 x 2 feedback and edit calls, 2 x 10 x 3 outputs
    # judged again) used to cut the 12 items asked for down to 10; only the changed outputs are judged, and the
    # exact need is checked before that, so the whole minibatch runs and the limit still holds.
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    floor = R.floor_budget(stub_task, 12)
    budget = R.Budget(critic_calls=floor.critic_calls, task_calls=1_000)
    res = _run(stub_task, tmp_path, budget=budget)
    first = res.round_records[0]
    assert len(first["eval_items"]) == 12 and first["decision"] == "accepted"
    assert res.spent.critic_calls <= budget.critic_calls and res.spent.task_calls <= budget.task_calls
    assert {c["status"] for c in first["candidates"]} <= {"scored", "duplicate", "over_budget"}


def test_a_refresh_holds_back_only_the_next_rounds_feedback_and_edit_calls(stub_gateway, stub_task, tmp_path):
    from checked_reasons import evidence

    def kept(name: str) -> R.Reflector:
        r = R.Reflector(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                        budget=R.Budget(critic_calls=10_000, task_calls=10_000), run_id=name,
                        out_dir=tmp_path / name)
        r.start()
        r.system = _with_rule(r.system, "Price", PRICE_RULE)            # as after a kept rewrite
        r.stale = {it.id for it in r.items}
        return r

    probe = kept("probe")
    v0 = dict(probe.outputs)
    assert probe.refresh()
    need = sum(1 for k, v in probe.outputs.items()
               if not evidence.same(stub_task.field(k[1]), v0[k], v) and probe.needs_call(k, v))
    assert need > 0
    assert probe.min_round() == R.Budget(critic_calls=2, task_calls=min(config.REFLECT_EVAL_MIN_ITEMS, 12))
    tight = kept("tight")
    tight.meter.spent.critic_calls = tight.limit.critic_calls - need - 2   # the re-judging and one round's 2 calls
    assert tight.refresh() and not tight.stale
    assert tight.meter.spent.critic_calls <= tight.limit.critic_calls


def test_under_the_floor_one_round_runs_and_the_excess_is_reported(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _improving
    res = _run(stub_task, tmp_path, budget=R.Budget(critic_calls=3, task_calls=0))
    floor = R.floor_budget(stub_task, 12)
    assert res.floor_applied and res.limit == floor
    assert res.rounds == 1 and res.stop == "budget"
    assert res.spent.critic_calls <= floor.critic_calls and res.spent.task_calls <= floor.task_calls
    assert res.excess == R.Budget(critic_calls=res.spent.critic_calls - 3, task_calls=res.spent.task_calls)
    assert res.excess.critic_calls > 0 and res.excess.task_calls > 0
    summary = json.loads((tmp_path / "run" / "reflect.json").read_text())
    assert summary["floor_applied"] is True and summary["excess"]["task_calls"] == res.excess.task_calls


def test_answers_another_run_paid_for_are_free_as_for_cr(stub_gateway, stub_task, tmp_path):
    # CR's budget counts only the calls that reached the gateway, so its cache hits cost it nothing; a REFLECT
    # run answered from another run's calls is charged nothing either, and records them as cached.
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    first = _run(stub_task, tmp_path, name="first")
    assert first.spent.task_calls > 0 and first.spent.critic_calls > 0
    before = len(stub_gateway.requests)
    second = _run(stub_task, tmp_path, name="second")
    assert len(stub_gateway.requests) == before               # every answer came from the first run's calls
    assert second.spent == R.Budget() and second.system_final == first.system_final
    assert second.cached == R.Budget(critic_calls=first.spent.critic_calls + first.cached.critic_calls,
                                     task_calls=first.spent.task_calls + first.cached.task_calls)
    assert json.loads((tmp_path / "second" / "reflect.json").read_text())["cached"]["task_calls"] == \
        second.cached.task_calls


def test_a_request_repeated_within_the_run_costs_one_call(stub_gateway, stub_task, tmp_path):
    # The default stub feedback is one fixed sentence, so the two edit requests of a round are the same request:
    # the gateway answers it once, and the run is charged once, as CR's call log would show it.
    stub_gateway.handlers["reflect_edit"] = _improving
    res = _run(stub_task, tmp_path)
    assert res.cached.critic_calls >= 1
    seen_task = len(stub_gateway.calls("task")) - res.shared.task_calls
    seen_judge = _calls(stub_gateway, "critic", "reflect_feedback", "reflect_edit") - res.shared.critic_calls
    assert (seen_task, seen_judge) == (res.spent.task_calls, res.spent.critic_calls)


def test_a_replayed_attempt_of_the_same_run_is_charged_as_the_first(stub_gateway, stub_task, tmp_path):
    # An earlier attempt's calls are read from the call log under the run's X-Experiment, so the run replayed from
    # the cache (a night resumed after an interruption) is charged the same and takes the same decisions.
    from checked_reasons import cache
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    first = _run(stub_task, tmp_path, name="night-run")
    store = cache.default_cache()
    lines = [json.dumps({"experiment": "night-run/REFLECT/fold1", "status": 200, "requested": e["body"]["model"],
                         "call_id": e["response"]["gateway"]["call_id"]})
             for e in (store.entry(k) for k in store.keys())]
    Path(config.CALL_LOG).parent.mkdir(parents=True, exist_ok=True)
    Path(config.CALL_LOG).write_text("\n".join(lines) + "\n", encoding="utf-8")
    before = len(stub_gateway.requests)
    again = R.run_reflect(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                          budget=R.Budget(critic_calls=10_000, task_calls=10_000), run_id="night-run",
                          out_dir=tmp_path / "night-run-again")
    assert len(stub_gateway.requests) == before
    assert again.spent == first.spent and again.cached == first.cached
    assert again.system_final == first.system_final
    assert [r["decision"] for r in again.round_records] == [r["decision"] for r in first.round_records]
    assert [r["eval_items"] for r in again.round_records] == [r["eval_items"] for r in first.round_records]


def test_a_refused_answer_costs_nothing_whatever_the_call_log_already_holds(stub_gateway, stub_task, tmp_path):
    # A refused answer (another model served it) is never cached and costs the run nothing. The gateway logs its
    # line (status 200) under the run's own X-Experiment as it answers, so the call log may already hold it when
    # the run first reads the log for an earlier attempt's calls; only answers taken from the cache are looked up
    # there, so the charge does not depend on when that read happens, and a replay is charged the same.
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    model = config.REFLECT_MODEL
    stub_gateway.enqueue("reflect_feedback", status=200, body={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "1. Say which amount."},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        "gateway": {"call_id": "refused-call", "requested": model, "served_model": "other:model",
                    "fallback": False, "attempts": []}})
    Path(config.CALL_LOG).parent.mkdir(parents=True, exist_ok=True)
    Path(config.CALL_LOG).write_text(json.dumps({"experiment": "refused/REFLECT/fold1", "status": 200,
                                                 "requested": model, "served": "other:model",
                                                 "call_id": "refused-call"}) + "\n", encoding="utf-8")
    res = _run(stub_task, tmp_path, name="refused")
    assert res.round_records[0]["candidates"][0]["status"] == "feedback_failed"
    seen_task = len(stub_gateway.calls("task")) - res.shared.task_calls
    seen_judge = _calls(stub_gateway, "critic", "reflect_feedback", "reflect_edit") - res.shared.critic_calls
    assert (res.spent.task_calls, res.spent.critic_calls) == (seen_task, seen_judge - 1)


def _log_line(experiment, model, status=200):
    return json.dumps({"ts": "2026-12-28T00:00:00Z", "call_id": "c", "experiment": experiment, "status": status,
                       "requested": model, "served": model})


def _cut_line(experiment, model, max_tokens, finish, sha="m1", role="task"):
    return json.dumps({"experiment": experiment, "status": 200, "requested": model, "served": model,
                       "prompt_id": role, "finish_reason": finish, "messages_sha256": sha,
                       "params": {"max_tokens": max_tokens}})


def test_a_cut_task_answer_and_its_retry_are_one_call(tmp_path):
    # llm.chat retries a cut task answer once at twice the budget: two gateway lines, one request, as REFLECT
    # counts it. A critic answer cut at max_tokens has no retry and stays one call.
    t, c = config.TASK_MODEL, config.CRITIC_MODEL
    retry = int(128 * config.LENGTH_RETRY_FACTOR)
    lines = [
        _cut_line("cr9/CR/fold1", t, 128, "length", sha="a"), _cut_line("cr9/CR/fold1", t, retry, "stop", sha="a"),
        _cut_line("cr9/CR/fold1", t, 128, "length", sha="b"), _cut_line("cr9/CR/fold1", t, retry, "length", sha="b"),
        _cut_line("cr9/CR/fold1", t, 128, "length", sha="c"),                  # its retry failed: one answered line
        _cut_line("cr9/CR/fold1", t, 128, "stop", sha="d"),
        _cut_line("cr9/CR/fold1", c, 300, "length", sha="e", role="critic"),
        _cut_line("other/CR/fold1", t, retry, "stop", sha="c"),               # another run's line
    ]
    log = tmp_path / "night.jsonl"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert R.budget_from_call_log("cr9", log) == R.Budget(task_calls=4, critic_calls=1)
    night = _night_script().run_calls("cr9", task_model=t, call_log=log)
    assert (night["task_calls"], night["critic_calls"], night["log_lines"]) == (4, 1, 7)


def test_budget_from_call_log(tmp_path):
    lines = [
        _log_line("r1/CR-natural/fold1", config.TASK_MODEL),
        _log_line("r1/CR-natural/fold1/dev", config.TASK_MODEL),
        _log_line("r1/CR-natural/fold1/round2", config.CRITIC_MODEL),
        _log_line("r1/CR-natural/fold1", config.CRITIC_MODEL),
        _log_line("r1/CR-natural/fold1", config.CRITIC_MODEL, status=502),
        _log_line("r1/CR-natural/fold10", config.TASK_MODEL),
        _log_line("r1/CR-planted/fold1", config.CRITIC_MODEL),
        _log_line(None, config.CRITIC_MODEL),
        '{"torn": ',
    ]
    log = tmp_path / "calls.jsonl"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    want = R.Budget(critic_calls=2, task_calls=2)
    assert R.budget_from_call_log("r1/CR-natural/fold1", log) == want
    gz = tmp_path / "old.jsonl.gz"
    with gzip.open(gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    assert R.budget_from_call_log("r1/CR-natural/fold1", gz) == want
    assert R.budget_from_call_log("r1/CR-natural/fold1", tmp_path / "old.jsonl") == want   # falls back to .gz
    assert R.budget_from_call_log("r1/CR-natural/fold1", log, task_model="other") == R.Budget(critic_calls=4)
    with pytest.raises(FileNotFoundError):
        R.budget_from_call_log("r1", tmp_path / "missing.jsonl")
    with pytest.raises(ValueError):
        R.budget_from_call_log("", log)


def _night_script():
    import importlib.util
    import sys
    name = "cr_script_run_night"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / "run_night.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def test_budget_from_call_log_agrees_with_the_night_runner(tmp_path):
    """The night reads CR's budget with run_night.run_calls; both readings of one log must give the same counts."""
    lines = [_log_line(f"cr1{suffix}", model, status)
             for suffix in ("", "/CR/fold1", "/CR/fold1/heldout", "x", "/CR/fold2")
             for model, status in ((config.TASK_MODEL, 200), (config.CRITIC_MODEL, 200), (config.CRITIC_MODEL, 429),
                                   (config.TASK_MODEL, 504))]
    log = tmp_path / "night.jsonl"
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ours = R.budget_from_call_log("cr1", log)
    night = _night_script().run_calls("cr1", task_model=config.TASK_MODEL, call_log=log)
    assert (ours.critic_calls, ours.task_calls) == (night["critic_calls"], night["task_calls"]) == (4, 4)


def test_budget_from_the_configured_call_log(tmp_path, monkeypatch):
    log = tmp_path / "gateway.jsonl"
    log.write_text(_log_line("x/CR-natural/f", config.TASK_MODEL) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "CALL_LOG", log)
    assert R.budget_from_call_log("x/CR-natural/f") == R.Budget(task_calls=1)


# --------------------------------------------------------------------------- ORACLE

def _gold(world: StubWorld | None = None) -> dict:
    return {k: dict(v) for k, v in (world.gold if world else STUB_GOLD).items()}


def _oracle(task, tmp_path, *, total: int = 10_000, gold=None, name: str = "oracle", **kw):
    if gold is None and "score_item" not in kw:
        gold = _gold()
    return O.run_oracle(task, items=task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                        total_calls=total, run_id=name, out_dir=tmp_path / name, gold=gold,
                        score_item=kw.pop("score_item", score_mod.score_item),
                        score_cells=kw.pop("score_cells", score_mod.score_cells), **kw)


def test_oracle_shows_gold_failures_with_the_right_value(stub_gateway, stub_task, tmp_path):
    res = _oracle(stub_task, tmp_path)
    feedback = [c["body"]["messages"][-1]["content"] for c in stub_gateway.calls("reflect_feedback")]
    assert feedback
    text = "\n".join(feedback)
    assert R.LINES["failures_gold"] in text and R.LINES["failures"] not in text
    # Every output shown carries the right value of its own item and field, and nothing else does.
    gold = _gold()
    blocks = 0
    for user in feedback:
        for block in re.split(r"\n\nOUTPUT \d+\n", "\n\n" + user.split(R.LINES["failures_gold"], 1)[1])[1:]:
            item_id = next(i for i, t in STUB_TEXTS.items() if t in block)
            name = re.search(r"^FIELD: .* \((\w+)\)$", block, flags=re.M).group(1)
            assert re.findall(r"^RIGHT VALUE: (.*)$", block, flags=re.M) == [O.gold_text(stub_task, name,
                                                                                          gold[item_id])]
            blocks += 1
    assert blocks == sum(len(b) for rec in res.round_records for b in rec["minibatches"])
    assert text.count("RIGHT VALUE:") == blocks
    keys = {k for rec in res.round_records for k in (x["item_id"] + "::" + x["field"] for x in rec["failures"])}
    assert keys == {"s06::price", "s07::price", "s08::price", "s09::price",
                    "s10::product", "s11::product", "s12::product"}
    assert len(stub_gateway.calls("critic")) == 0              # ORACLE never asks the critic
    assert res.condition == "ORACLE"


def test_oracle_selects_by_gold(stub_gateway, stub_task, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _improving
    good = _oracle(stub_task, tmp_path, name="good")
    assert good.accepted >= 1 and "RULES FOR Price:" in good.system_final
    first = good.round_records[0]
    assert first["candidates"][first["chosen"]]["score"] > first["candidates"][first["chosen"]]["base"]
    # Gold that calls the shipping fee right: the Price rule the critic would welcome now scores worse.
    gold = _gold()
    for item_id, fee in (("s06", "5"), ("s07", "4"), ("s08", "7"), ("s09", "6")):
        gold[item_id]["price"] = fee
    stub_gateway.handlers["reflect_edit"] = _sequence(_improving)
    bad = _oracle(stub_task, tmp_path, gold=gold, name="bad", minibatches=1)
    first = bad.round_records[0]
    assert first["decision"] == "not_better" and bad.accepted == 0
    assert first["candidates"][0]["score"] < first["candidates"][0]["base"]
    # REFLECT, gold-free, takes the same rewrite.
    reflect = _run(stub_task, tmp_path, name="reflect", minibatches=1)
    assert reflect.accepted >= 1


@pytest.mark.parametrize("total", [0, 10, 27, 28, 32, 40, 57, 80, 200])
def test_oracle_keeps_to_the_total_budget(stub_gateway, stub_task, tmp_path, total):
    stub_gateway.handlers["reflect_feedback"] = _distinct_feedback
    stub_gateway.handlers["reflect_edit"] = _improving
    floor = R.Budget(total_calls=2 * config.REFLECT_MINIBATCHES + config.REFLECT_MINIBATCHES * 12)
    res = _oracle(stub_task, tmp_path, total=total)
    assert res.floor == floor
    if total >= floor.total_calls:
        assert res.spent.total <= total and not res.floor_applied
        assert res.excess == R.Budget(total_calls=0)
    else:
        assert res.floor_applied and res.rounds == 1 and res.stop == "budget"
        assert res.spent.total <= floor.total_calls
        assert res.excess == R.Budget(total_calls=max(0, res.spent.total - total))
        assert (res.excess.total_calls > 0) == (res.spent.total > total)


def test_oracle_reads_dev_gold_and_scores_through_cr_eval(stub_gateway, stub_task, tmp_path, monkeypatch):
    asked = {}

    def fake_load(task_id, ids, *, kind):
        asked.update(task=task_id, ids=list(ids), kind=kind)
        return _gold()
    monkeypatch.setattr(reference_mod, "load_reference", fake_load)
    stub_gateway.handlers["reflect_edit"] = _improving
    res = O.run_oracle(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                       total_calls=500, run_id="wired", out_dir=tmp_path / "wired")
    assert asked == {"task": "stub", "ids": [it.id for it in stub_task.items("dev")], "kind": "dev"}
    assert res.accepted >= 1


def test_oracle_before_the_dev_opening_refuses_without_a_call(stub_gateway, stub_task, tmp_path):
    with pytest.raises(reference_mod.NotOpened):
        O.run_oracle(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                     total_calls=500, run_id="early", out_dir=tmp_path / "early")
    assert stub_gateway.requests == []
    assert not (tmp_path / "early").exists()


def test_gold_text_shapes(stub_task):
    squad = JsonTask.load("squad2")
    name = squad.fields[0].name
    assert O.gold_text(squad, name, {"answers": ["the river", "river"], "answer_starts": [1, 5]}) == \
        '"the river" or "river"'
    assert O.gold_text(squad, name, {"answers": [], "answer_starts": [], "is_impossible": True}) == "(empty)"
    assert O.gold_text(stub_task, "price", {"price": ["18"]}) == '"18"'
    assert O.gold_text(stub_task, "price", {"price": []}) == "(empty)"
    assert O.gold_text(stub_task, "status", {"status": "sold out"}) == '"sold out"'
    assert O.gold_text(stub_task, "status", {"price": "1"}) == "(not given)"
