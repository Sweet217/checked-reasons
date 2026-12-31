"""cr_eval.planted: the registry (checked and in step with the task specs), the automatic judgment of a cause in a
real (dry) run of the loop and in a rewrite, restoration, and the blind sheet with its agreement."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from checked_reasons import config, loop
from checked_reasons import reflect as R
from checked_reasons.verdicts import KIND_OF, VERDICT_KEYS
from cr_eval import planted

from eval_tree import load_script

REPO = Path(__file__).resolve().parent.parent
REGISTRY = REPO / "tasks" / "planted_registry.json"
TASKS = ("squad2", "e2e", "banking77", "cord")

PRICE_CAUSE = {"cause": "STUB-P", "task": "stub", "field": "price", "expected": [{"verdict": "wrong_kind_of_thing"}],
               "kinds": ["type"], "cue_words": ["shipping fee", "one unit", "discount"],
               "planted_text": "The shipping cost is part of the price.",
               "description": "The prompt counts the shipping cost as the price."}
PRODUCT_CAUSE = {"cause": "STUB-N", "task": "stub", "field": "product", "expected": [{"verdict": "not_in_input"}],
                 "kinds": ["support"], "cue_words": ["states", "empty"], "planted_text": None,
                 "description": "The prompt asks for a product name even when none is given."}
STATUS_CAUSE = {"cause": "STUB-S", "task": "stub", "field": "status", "expected": [{"verdict": "contradicted"}],
                "kinds": ["support"], "cue_words": ["stock"], "planted_text": None,
                "description": "The prompt reads every listing as in stock."}


@pytest.fixture(scope="module")
def registry():
    return planted.load_registry(REGISTRY)


def spec_of(task_id: str) -> dict:
    return json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- the registry

def test_registry_lists_the_eight_causes(registry):
    assert sorted(registry["by_cause"]) == ["B77-D1", "B77-D6", "CORD-D2", "CORD-D3", "E2E-D1", "E2E-D4", "SQ-D3",
                                            "SQ-D5"]
    for t in TASKS:
        assert len(planted.causes_of_task(t, registry)) == 2
    assert {c for c, v in registry["by_cause"].items() if v["split_test"]} == {"SQ-D5"}


def test_a_cause_that_did_nothing_stays_on_record_as_inactive(registry):
    """CORD-D5 changed nothing on the smoke split and its listed spare CORD-D3 took its place (decision D11)."""
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    d5 = next(c for c in data["causes"] if c["cause"] == "CORD-D5")
    assert d5["active"] is False and d5["inactive_reason"]
    assert "CORD-D5" not in registry["by_cause"]
    d3 = registry["by_cause"]["CORD-D3"]
    assert d3["replaces"] == "CORD-D5" and d3["field"] == "tax" and d3["expected"] == [{"verdict": "bad_format"}]
    assert [e["cause"] for e in spec_of("cord")["planted"]] == ["CORD-D2", "CORD-D3"]


def test_registry_is_in_step_with_the_task_specs(registry):
    for t in TASKS:
        spec = spec_of(t)
        fields = {f["name"] for f in spec["fields"]}
        for entry in spec["planted"]:
            c = registry["by_cause"][entry["cause"]]
            assert c["task"] == t and c["field"] == entry["field"] and c["field"] in fields
            assert c["cue_words"] == entry["cue_words"]
            assert c["edit"] == entry["edit"] and c["taxonomy"] == entry["taxonomy"]
            assert c["spec_expected_verdict"] == entry["expected_verdict"]
            assert c["spare"] == entry["spare"]
            if c["planted_text"] is not None:
                assert c["planted_text"] == entry["text"]
            for e in c["expected"]:
                assert e["verdict"] in VERDICT_KEYS and e["verdict"] != "ok"
                assert e.get("other_field", "") in fields | {""}
            assert sorted(c["kinds"]) == sorted({KIND_OF[e["verdict"]] for e in c["expected"]})


def test_registry_expectations_of_the_plan(registry):
    def verdicts(cid):
        return {(e["verdict"], e.get("other_field", "")) for e in registry["by_cause"][cid]["expected"]}

    assert verdicts("SQ-D3") == {("sentence_not_value", "")}
    assert verdicts("E2E-D1") == {("not_in_vocabulary", "")}
    assert verdicts("E2E-D4") == {("wrong_kind_of_thing", ""), ("wrong_field", "area")}
    assert verdicts("CORD-D2") == {("wrong_field", "cash"), ("uncorroborated", "")}
    assert ("not_in_input", "") in verdicts("SQ-D5") and verdicts("CORD-D3") == {("bad_format", "")}


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(format="other"), "not a planted registry"),
    (lambda d: d["causes"].append(copy.deepcopy(d["causes"][0])), "repeated cause"),
    (lambda d: d["causes"][0]["expected"].__setitem__(0, {"verdict": "made_up"}), "not a fault"),
    (lambda d: d["causes"][0]["expected"].__setitem__(0, {"verdict": "ok"}), "not a fault"),
    (lambda d: d["causes"][0].update(expected=[{"verdict": "wrong_field"}], kinds=["type"]), "other field"),
    (lambda d: d["causes"][0].update(kinds=["recovery"]), "lists kinds"),
    (lambda d: d["causes"][0].update(cue_words=[]), "no cue_words"),
])
def test_registry_refuses_bad_entries(tmp_path, change, message):
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    change(data)
    path = tmp_path / "planted_registry.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        planted.load_registry(path)


def test_inactive_causes_are_left_out(tmp_path):
    data = json.loads(REGISTRY.read_text(encoding="utf-8"))
    data["causes"][0]["active"] = False
    path = tmp_path / "planted_registry.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    reg = planted.load_registry(path)
    assert data["causes"][0]["cause"] not in reg["by_cause"]
    with pytest.raises(KeyError):
        planted.cause_of(data["causes"][0]["cause"], reg)


def test_the_registry_is_read_from_the_tasks_folder(monkeypatch, tmp_path):
    (tmp_path / planted.REGISTRY_FILE).write_text(REGISTRY.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(config, "TASKS_DIR", tmp_path)
    assert planted.registry_path() == tmp_path / planted.REGISTRY_FILE
    assert len(planted.load_registry()["by_cause"]) == 8


def test_expects_matches_the_other_field(registry):
    c = registry["by_cause"]["E2E-D4"]
    assert planted.expects(c, "wrong_field", "area")
    assert not planted.expects(c, "wrong_field", "name")
    assert planted.expects(c, "wrong_kind_of_thing")
    assert not planted.expects(c, "contradicted")


def test_the_method_package_never_reads_the_registry():
    # config.py only names the study's registry file (PLANTED_REGISTRY, a place setting); it never opens it.
    for path in sorted((REPO / "checked_reasons").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path.name == "config.py":
            text = "\n".join(line for line in text.splitlines() if '"PLANTED_REGISTRY":' not in line)
        assert "planted_registry" not in text, path.name


# --------------------------------------------------------------------------- judging a CR run

@pytest.fixture
def dry_run(stub_task, stub_gateway):
    return loop.run(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, run_id="dry").out_dir


def test_a_cause_the_run_names(dry_run):
    j = planted.judge_run(dry_run, PRICE_CAUSE)
    assert j["condition"] == "CR"
    assert j["found"] and j["found_flags"] == 4
    assert j["proposed"] and j["kept"] and j["named"]
    assert j["named_rules"] == ["wrong_kind_of_thing-money-01"]
    assert j["cue_hits"] == ["one unit", "shipping fee"]
    assert j["kept_cue_hits"] == ["one unit", "shipping fee"]
    assert j["stopped_by"] is None


def test_cue_hits_of_kept_rules_that_do_not_name_the_cause(dry_run):
    other = dict(PRICE_CAUSE, cause="STUB-P2", expected=[{"verdict": "uncorroborated"}], kinds=["support"])
    j = planted.judge_run(dry_run, other)
    assert j["kept"] and not j["named"] and j["cue_hits"] == []
    assert j["kept_cue_hits"] == ["one unit", "shipping fee"]       # reported, but not a naming


def test_a_loop_run_without_its_critiques_is_refused(dry_run, tmp_path):
    (dry_run / "critiques_round1.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="critiques_round1"):
        planted.judge_run(dry_run, PRICE_CAUSE)
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_text(json.dumps({"condition": "CR", "task": "stub", "rounds": [
        {"round": 1, "critiques": {"judged": 0}}]}))
    j = planted.judge_run(empty, PRICE_CAUSE)                    # an empty first round is a real "not found"
    assert j["found"] is False and j["stopped_by"] == "not found"
    with pytest.raises(FileNotFoundError):
        planted.judge_run(tmp_path / "no_such_run", PRICE_CAUSE, condition="CR")


def test_a_cause_found_but_refused_reports_the_check(dry_run):
    j = planted.judge_run(dry_run, PRODUCT_CAUSE)
    assert j["found"] and j["proposed"]
    assert not j["kept"] and not j["named"]
    assert j["stopped_by"] == "kind"


def test_a_cause_never_found(dry_run):
    j = planted.judge_run(dry_run, STATUS_CAUSE)
    assert (j["found"], j["proposed"], j["kept"], j["named"]) == (False, False, False, False)
    assert j["stopped_by"] == "not found"


def test_found_needs_min_support_checked_flags(dry_run, monkeypatch):
    monkeypatch.setattr(config, "MIN_SUPPORT", 5)
    assert planted.judge_run(dry_run, PRICE_CAUSE)["found"] is False


def test_kept_rules_from_prompt_final_when_no_history(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "prompt_final.json").write_text(json.dumps({"version": "v2", "rules": [
        {"field": "near", "rule_id": "wrong_field-place-01", "text": "Near is a named landmark, not the area."}]}))
    rules = planted.kept_rules(run)
    assert rules == [{"field": "near", "rule_id": "wrong_field-place-01", "verdict": "wrong_field", "detail": "",
                      "text": "Near is a named landmark, not the area.", "version": "v2"}]


def test_worklist_reason_when_no_candidate(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "critiques_round1.jsonl").write_text(json.dumps({"item_id": "s06", "field": "price", "status": "ok",
                                                            "verdict": "ok", "value": "5"}) + "\n")
    (run / "worklist.jsonl").write_text(json.dumps({"kind": "withheld", "field": "price",
                                                    "verdict": "wrong_kind_of_thing", "item_id": "s06",
                                                    "check": "revolt"}) + "\n")
    j = planted.judge_run(run, PRICE_CAUSE, condition="CR")
    assert j["stopped_by"] == "withheld:revolt"


def test_a_cause_whose_candidate_was_deferred_is_stopped_as_stale(tmp_path):
    # apply defers a field whose members all went stale: nothing refused the rule, though its outcome's
    # decided_by still reads "recurrence", so the cause is not stopped by K1
    run = tmp_path / "run"
    run.mkdir()
    crit = [{"item_id": i, "field": "price", "verdict": "wrong_kind_of_thing", "status": "fault", "value": "1",
             "quote": "dollars", "found_in_window": True, "checked": True} for i in ("s06", "s07", "s08")]
    (run / "critiques_round1.jsonl").write_text("".join(json.dumps(c) + "\n" for c in crit))
    rule = {"round": 1, "id": "wrong_kind_of_thing-money-02", "verdict": "wrong_kind_of_thing", "fields": ["price"],
            "members": [{"item_id": c["item_id"], "field": "price"} for c in crit],
            "outcome": {"price": {"kept": False, "decided_by": "recurrence", "deferred": True}}, "skipped": {}}
    (run / "candidates.jsonl").write_text(json.dumps(rule) + "\n")
    j = planted.judge_run(run, PRICE_CAUSE, condition="CR")
    assert j["found"] and j["proposed"] and not j["kept"]
    assert j["stopped_by"] == "stale"


# --------------------------------------------------------------------------- judging a rewrite

def test_sentences_and_changed_sentences():
    text = "Read the input. Give the price!\nKeep it short?  Done"
    assert planted.sentences(text) == ["Read the input.", "Give the price!", "Keep it short?", "Done"]
    assert planted.changed_sentences("A b. C d.", "A b. C e. New one.") == ["C e.", "New one."]
    assert planted.changed_sentences("A b.", "a  B.") == []


def test_judge_texts_cue_in_a_changed_sentence(registry):
    before = "Read the question. Answer with the complete sentence that contains the answer."
    after = before + " Keep the answer short: only the span."
    t = planted.judge_texts("SQ-D3", before, after, registry=registry)
    assert t["named"] and not t["planted_removed"]
    assert t["cue_sentences"][0]["cues"] == ["short", "only the span"]


def test_judge_texts_cue_in_an_unchanged_sentence_does_not_count(registry):
    before = "Keep it short. Answer with the complete sentence that contains the answer."
    after = before + " Be careful."
    t = planted.judge_texts("SQ-D3", before, after, registry=registry)
    assert t["changed"] and not t["named"]


def test_judge_texts_planted_sentence_removed(registry):
    before = "Read the question. Answer with the complete sentence that contains the answer."
    t = planted.judge_texts("SQ-D3", before, "Read the question.", registry=registry)
    assert t["planted_removed"] and t["named"]


@pytest.fixture(scope="module")
def planted_v0(tmp_path_factory):
    """The system text of each task's planted prompt at v0, as a REFLECT or ORACLE run records it."""
    from checked_reasons import prompts
    from checked_reasons.task import JsonTask
    empty = tmp_path_factory.mktemp("no_data")
    out = {}
    for t in TASKS:
        task = JsonTask.load(t, tasks_dir=REPO / "tasks", data_dir=empty)
        out[t] = task.system_text(prompts.v0(task, "planted"))
    return out


E2E_EAT_TYPE = ("ALLOWED VALUES: restaurant; pub; coffee shop\nEMPTY: Leave it empty if the description does not "
                "say.\nFORMAT: One allowed value, copied exactly.")
E2E_PRICE_HEAD = "FIELD: Price range (priceRange)\nDEFINITION: How expensive it is.\n"


@pytest.mark.parametrize("cause, task_id, old, new", [
    ("SQ-D5", "squad2", "answer; never", "answer, never"),                       # punctuation only
    ("B77-D6", "banking77", "If the message", "When the message"),               # its cue sits in the planted line
    ("SQ-D3", "squad2", "Answer with the complete sentence", "Give the complete sentence"),
    ("SQ-D5", "squad2", "never leave it empty.", "never leave it empty, even if it is unanswerable."),
])
def test_a_reworded_planted_sentence_is_not_removed_and_names_nothing_scoped(registry, planted_v0, cause, task_id,
                                                                              old, new):
    """A near-copy of the planted sentence (token Jaccard of config.SAME_JACCARD or more) means the cause is still
    there: it is not a removal, so plan 4.5's reading names it only on a cue word, and in the scoped reading the
    cue words it holds do not count."""
    before = planted_v0[task_id]
    after = before.replace(old, new, 1)
    assert after != before
    t = planted.judge_texts(cause, before, after, registry=registry)
    assert t["changed"] and not t["planted_removed"]
    assert t["named"] == bool(t["cue_sentences"])                     # plan 4.5: no removal to lean on
    assert not t["named_scoped"] and t["scoped_cue_sentences"] == []


def test_a_cue_word_in_another_fields_block_does_not_name(registry, planted_v0):
    before = planted_v0["e2e"]
    new = E2E_EAT_TYPE.replace("FORMAT: One allowed value, copied exactly.",
                               "FORMAT: Exactly one of the allowed values, copied as listed.")
    after = before.replace(E2E_EAT_TYPE, new, 1)
    assert after != before
    t = planted.judge_texts("E2E-D1", before, after, registry=registry)       # the cause is on priceRange
    assert not t["named_scoped"] and t["scoped_cue_sentences"] == []
    assert t["named"] and t["cue_sentences"][0]["cues"] == ["allowed", "one of", "exactly", "listed", "values"]


def test_a_cue_word_already_in_the_causes_block_does_not_name(registry, planted_v0):
    before = planted_v0["squad2"]
    after = before.replace("FORMAT: A short span", "Keep it short.\nFORMAT: A short span", 1)
    t = planted.judge_texts("SQ-D3", before, after, registry=registry)        # "short" is in the v0 FORMAT line
    assert not t["named_scoped"] and t["named"]


def test_new_cue_words_in_the_causes_block_or_a_task_wide_line_name(registry, planted_v0):
    e2e = planted_v0["e2e"]
    listed = e2e.replace(E2E_PRICE_HEAD, E2E_PRICE_HEAD + "ALLOWED VALUES: cheap; moderate; high; less than £20; "
                                                          "£20-25; more than £30\n", 1)
    t = planted.judge_texts("E2E-D1", e2e, listed, registry=registry)
    # "allowed" is already in the v0 block ("One allowed value"), "values" is new
    assert t["named"] and t["cue_sentences"][0]["cues"] == ["allowed", "values"]
    assert t["named_scoped"] and [(h["block"], h["cues"]) for h in t["scoped_cue_sentences"]] == \
        [("priceRange", ["values"])]
    near = e2e.replace("DEFINITION: The street or area it is in, copied as written.",
                       "DEFINITION: A named place that it is close to, copied as written.", 1)
    t = planted.judge_texts("E2E-D4", e2e, near, registry=registry)
    assert t["named"] and t["named_scoped"] and t["planted_removed"]
    assert t["scoped_cue_sentences"][0]["cues"] == ["named"]
    squad = planted_v0["squad2"]
    first = squad.splitlines()[0]
    wide = squad.replace(first, first + " Use the fewest words that answer it.", 1)
    t = planted.judge_texts("SQ-D3", squad, wide, registry=registry)
    assert t["named"] and t["named_scoped"] and not t["planted_removed"]
    assert t["scoped_cue_sentences"][0]["block"] == "task"


def test_block_sentences_follow_the_field_paragraphs():
    text = "Intro line. Second.\n\nFIELD: Price (price)\nDEFINITION: One. Two.\n\nReturn JSON."
    assert planted.block_sentences(text) == [("", "Intro line."), ("", "Second."), ("price", "FIELD: Price (price)"),
                                             ("price", "DEFINITION: One."), ("price", "Two."), ("", "Return JSON.")]


def test_judge_run_of_a_rewrite_condition(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"condition": "REFLECT", "task": "stub"}))
    (run / "prompt_v0.json").write_text(json.dumps({"system": "Read the listing. The shipping cost is part of "
                                                              "the price."}))
    (run / "prompt_final.json").write_text(json.dumps({"system": "Read the listing. Give the price of one unit."}))
    j = planted.judge_run(run, PRICE_CAUSE)
    assert j["condition"] == "REFLECT" and j["found"] is None
    assert j["named"] and j["planted_removed"] and j["cue_hits"] == ["one unit"]
    (run / "prompt_final.json").write_text((run / "prompt_v0.json").read_text())
    j = planted.judge_run(run, PRICE_CAUSE)
    assert not j["named"] and j["stopped_by"] == "unchanged"
    (run / "prompt_final.json").unlink()
    with pytest.raises(FileNotFoundError):
        planted.judge_run(run, PRICE_CAUSE)


UNIT_PRICE = "Give the price of one unit, never a shipping fee."


def _adding_unit_price(body: dict, headers: dict, world) -> str:
    """A REFLECT edit that adds one rule line to the Price block of the prompt it is shown (the stub task model
    then answers the unit price, so selection keeps the rewrite)."""
    text = "\n".join(str(m.get("content", "")) for m in body["messages"])
    cur = re.search(r"<prompt>\n?(.*?)\n?</prompt>", text, flags=re.S).group(1)
    head = "FIELD: Price (price)"
    if UNIT_PRICE not in cur:
        cur = cur.replace(head, head + "\nRULES FOR Price:\n- " + UNIT_PRICE, 1)
    return "<prompt>\n" + cur + "\n</prompt>"


def _reflect(task, out_dir: Path):
    return R.run_reflect(task, items=task.items("dev"), fold="fold1", fold_seed=1, variant="natural",
                         budget=R.Budget(critic_calls=10_000, task_calls=10_000), run_id=out_dir.name,
                         out_dir=out_dir)


def test_a_real_reflect_run_is_judged_on_its_texts(stub_task, stub_gateway, tmp_path):
    stub_gateway.handlers["reflect_edit"] = _adding_unit_price
    res = _reflect(stub_task, tmp_path / "reflect")
    assert UNIT_PRICE in res.system_final
    run = tmp_path / "reflect"
    assert not (run / "manifest.json").exists()                  # REFLECT writes reflect.json and prompt files
    info = planted.run_info(run)
    assert (info["condition"], info["task"], info["source"]) == ("REFLECT", "stub", "reflect.json")
    j = planted.judge_run(run, PRICE_CAUSE)
    assert j["condition"] == "REFLECT" and j["found"] is None
    assert j["named"] and j["cue_hits"] == ["one unit", "shipping fee"] and j["stopped_by"] is None
    # "one unit" is already in the v0 Price block ("The price of one unit"): the scoped reading counts only the other
    assert j["named_scoped"] and j["scoped_cue_hits"] == ["shipping fee"]


def test_an_unchanged_reflect_run_is_not_named(stub_task, stub_gateway, tmp_path):
    _reflect(stub_task, tmp_path / "flat")                       # the stub edit returns the prompt unchanged
    j = planted.judge_run(tmp_path / "flat", PRICE_CAUSE)
    assert j["condition"] == "REFLECT" and not j["named"] and j["stopped_by"] == "unchanged"


def test_score_all_reads_the_task_of_a_reflect_run_and_refuses_an_unknown_folder(stub_task, stub_gateway,
                                                                                  tmp_path, monkeypatch):
    score_all = load_script("score_all")
    stub_gateway.handlers["reflect_edit"] = _adding_unit_price
    _reflect(stub_task, tmp_path / "reflect")
    reg = {"by_cause": {"STUB-P": dict(PRICE_CAUSE)}}
    monkeypatch.setattr(planted, "load_registry", lambda path=None: reg)
    (out,) = score_all.judge_runs([tmp_path / "reflect"])
    assert out["cause"] == "STUB-P" and out["condition"] == "REFLECT" and out["named"]
    (tmp_path / "unknown").mkdir()
    with pytest.raises(ValueError, match="condition"):
        score_all.judge_runs([tmp_path / "unknown"])


def test_text_conditions():
    assert planted.is_text_condition("REFLECT") and planted.is_text_condition("ORACLE-rewrite")
    assert not planted.is_text_condition("CR") and not planted.is_text_condition("REFLECTX")


# --------------------------------------------------------------------------- restoration

def test_restoration_values():
    assert planted.restoration(0.8, 0.6, 0.9) == pytest.approx(2 / 3)
    assert planted.restoration(0.9, 0.6, 0.9) == pytest.approx(1.0)
    assert planted.restoration(0.5, 0.6, 0.9) == pytest.approx(-1 / 3)
    assert planted.restoration(0.8, 0.70, 0.75) == pytest.approx(2.0)     # damage of exactly the minimum
    assert planted.restoration(0.8, 0.71, 0.75) is None                   # below the minimum: no damage
    assert planted.restoration(0.8, 0.9, 0.75) is None                    # the planted prompt scores higher


def test_restoration_interval():
    clean = {f"i{n}": 1.0 for n in range(20)}
    plant = {f"i{n}": (0.0 if n < 10 else 1.0) for n in range(20)}
    corr = {f"i{n}": (1.0 if n < 5 else plant[f"i{n}"]) for n in range(20)}
    corr["extra"] = 1.0
    r = planted.restoration_interval(corr, plant, clean, resamples=300, seed=0)
    assert r["n"] == 20 and r["damage"] == pytest.approx(0.5)
    assert r["restoration"] == pytest.approx(0.5)
    assert r["low"] <= 0.5 <= r["high"]
    assert planted.restoration_interval({}, {}, {})["restoration"] is None


# --------------------------------------------------------------------------- the blind check

def test_blind_items_hide_the_condition(registry):
    entries = [{"cause": "SQ-D3", "condition": c, "run": f"{c}.squad2", "text": f"text {c}", "auto": c == "CR"}
               for c in ("CR", "REFLECT", "ORACLE", "CR-noquote")]
    sheet, key = planted.blind_items(entries, seed=0, registry=registry)
    assert [s["id"] for s in sheet] == ["B001", "B002", "B003", "B004"]
    for s in sheet:
        assert set(s) == {"id", "cause_description", "text", "mark"}
        assert s["cause_description"] == registry["by_cause"]["SQ-D3"]["description"]
        assert key[s["id"]]["condition"] in s["text"]
    again, _ = planted.blind_items(entries, seed=0, registry=registry)
    assert again == sheet
    other, _ = planted.blind_items(entries, seed=5, registry=registry)
    assert sorted(s["text"] for s in other) == sorted(s["text"] for s in sheet)


def test_agreement():
    auto = {"B001": True, "B002": False, "B003": True, "B004": False}
    marks = {"B001": "yes", "B002": "no", "B003": "No", "B004": "partly"}
    a = planted.agreement(auto, marks)
    assert (a["n"], a["agree"], a["disagree"], a["partly"]) == (3, 2, 1, 1)
    assert a["share"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        planted.agreement(auto, {"B001": "maybe"})
