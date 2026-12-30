"""The whole correction loop on the stub Task with the stub model server (no real model is reached).

The stub world has two faults (tests/conftest.py): a type fault on price (s06 to s09, the shipping fee instead of
the unit price, wrong_kind_of_thing with real quotes) that a rule fixes, and a support fault on product (s10 to
s12, an invented name, the code verdict not_in_input) whose only fix is an empty output, which a support rule may
not make while ACT_ON_SUPPORT is off.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from checked_reasons import conditions, config, critique_only, induce, llm, loop, prompts, records
from checked_reasons.task import JsonTask
from checked_reasons.types import Error, decode_value, parse_key

PRICE_FAULTS = ["s06", "s07", "s08", "s09"]
PRODUCT_FAULTS = ["s10", "s11", "s12"]
ARTIFACTS = ["manifest.json", "prompt_v0.json", "prompt_final.json", "history.json", "candidates.jsonl",
             "critiques_round1.jsonl", "decisions_round1.jsonl", "outputs_v0.jsonl", "worklist.jsonl"]


def _rows(path: Path) -> list[dict]:
    return records.read_jsonl(path)


def _run(task, run_id: str = "dry", **kw):
    kw.setdefault("items", task.items("dev"))
    kw.setdefault("fold", "fold1")
    kw.setdefault("fold_seed", 1)
    return loop.run(task, run_id=run_id, **kw)


# --------------------------------------------------------------------------- the planted fault, end to end

def test_planted_fault_found_rule_kept_version_committed(stub_task, stub_gateway):
    res = _run(stub_task)
    out = res.out_dir
    for name in ARTIFACTS + ["critiques_round2.jsonl", "outputs_v1.jsonl"]:
        assert (out / name).exists(), name

    # found: round 1 judged the fee wrong with a checked quote, and code flagged the invented product name
    r1 = {r["key"]: r for r in _rows(out / "critiques_round1.jsonl")}
    for item in PRICE_FAULTS:
        c = r1[f"{item}::price"]
        assert c["verdict"] == "wrong_kind_of_thing" and c["status"] == "fault" and c["checked"] is True
        assert c["found_in_window"] is True and "shipping" in c["quote"]
    for item in PRODUCT_FAULTS:
        c = r1[f"{item}::product"]
        assert c["verdict"] == "not_in_input" and c["settled_by"] == "code" and c["witness"]

    # kept: one version, one rule in the price slot
    versions = res.history.versions
    assert [v.id for v in versions] == ["v0", "v1"]
    v1 = versions[1]
    assert v1.field == "price" and v1.rule_id.startswith("wrong_kind_of_thing-money-")
    assert list(v1.rules_by_field) == ["price"]
    final = json.loads((out / "prompt_final.json").read_text())
    assert "RULES FOR Price:" in final["system"] and final["version"] == "v1"
    assert final["prompt_sha8"] == v1.prompt_sha8 != json.loads((out / "prompt_v0.json").read_text())["prompt_sha8"]
    assert "RULES FOR" not in json.loads((out / "prompt_v0.json").read_text())["system"]

    # the fix: the committed outputs are the unit prices, and outputs_v1 holds only those changed rows
    for item in PRICE_FAULTS:
        assert res.outputs[(item, "price")] == stub_task.world.gold[item]["price"]
    changed = _rows(out / "outputs_v1.jsonl")
    assert sorted(r["key"] for r in changed) == sorted(f"{i}::price" for i in PRICE_FAULTS)
    assert {r["parent"] for r in changed} == {"v0"} and {r["version"] for r in changed} == {"v1"}
    assert loop.final_outputs(out) == res.outputs

    # decision records: each targeted output fixed, kept by the whole keep rule
    decisions = records.read_decisions(out / "decisions_round1.jsonl")
    price = [d for d in decisions if d.staged_field == "price" and d.field == "price"]
    assert sorted(d.item_id for d in price) == PRICE_FAULTS
    assert all(d.transition == "fixed" and d.kept and d.decided_by == "kept" for d in price)
    assert all(d.pre_class == "FLAG" and d.target_quote and d.target_found_in_window for d in price)
    assert all(d.call_ids for d in price)

    # the stop rule: round 2 has nothing left to stage (the product correction was refused on the same block)
    assert res.rounds == 2 and res.committed == 1 and res.stop_reason == loop.STOP_NO_CANDIDATES
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["status"] == "finished" and manifest["stop_reason"] == "no_candidates"
    assert manifest["versions"] == ["v0", "v1"] and manifest["committed"] == 1
    assert [r["committed"] for r in manifest["rounds"]] == [["v1"], []]
    assert manifest["config_sha256"] == conditions.config_sha256()
    assert manifest["config_sha256_excludes"] == ["RUN_ID", "GATEWAY_URL"]
    assert manifest["calls"]["new_cache_entries"] > 0
    assert [r["refreshed"] for r in manifest["rounds"]] == [0, 0]


def test_support_fault_needing_emptying_goes_to_the_worklist(stub_task, stub_gateway):
    res = _run(stub_task)
    out = res.out_dir
    wl = [records.work_item_from_dict(r) for r in _rows(out / "worklist.jsonl")]
    needs = sorted(w.item_id for w in wl if w.kind == "needs_emptying")
    assert needs == PRODUCT_FAULTS
    assert all(w.field == "product" and w.verdict == "not_in_input" and w.check == "kind"
               for w in wl if w.kind == "needs_emptying")
    refused = [w for w in wl if w.kind == "refused" and w.field == "product"]
    assert {w.check for w in refused} >= {"kind", "refused_before"}     # round 1 by K6, round 2 not re-staged
    # the prompt never got the product rule and the invented names stay as they were
    assert "product" not in res.history.head.rules_by_field
    for item in PRODUCT_FAULTS:
        assert res.outputs[(item, "product")] == "Classic Mug"
    refusals = res.history.refusals
    assert [(r["field"], r["check"]) for r in refusals] == [("product", "kind")]
    cands = _rows(out / "candidates.jsonl")
    product = [c for c in cands if c["verdict"] == "not_in_input"]
    assert len(product) == 1 and product[0]["status"] == "refused" and product[0]["round"] == 1


def test_history_reloads_and_renders_the_same_prompts(stub_task, stub_gateway):
    res = _run(stub_task)
    loaded = prompts.PromptHistory.load(res.out_dir / "history.json", stub_task)
    assert [v.prompt_sha8 for v in loaded.versions] == [v.prompt_sha8 for v in res.history.versions]
    assert loaded.system_text() == res.history.system_text()


def test_a_second_run_is_answered_from_the_cache(stub_task, stub_gateway):
    _run(stub_task, run_id="first")
    n = len(stub_gateway.calls())
    res = _run(stub_task, run_id="again")
    assert len(stub_gateway.calls()) == n            # every request of the run was cached
    assert res.committed == 1 and res.manifest["calls"]["new_cache_entries"] == 0


def test_round_budget_stops_the_run(stub_task, stub_gateway):
    res = _run(stub_task, overrides={"ROUNDS": 1})
    assert res.rounds == 1 and res.stop_reason == loop.STOP_ROUNDS and res.committed == 1
    assert config.ROUNDS == 3                       # the override ended with the run
    assert not (res.out_dir / "critiques_round2.jsonl").exists()


def test_a_round_that_commits_nothing_stops_the_run(stub_task, stub_gateway):
    # with the price fault withdrawn by a flag filter only the product rule is left, and K6 refuses it
    res = _run(stub_task, flag_filter=lambda c: c.field != "price")
    assert res.committed == 0 and res.rounds == 1 and res.stop_reason == loop.STOP_NO_COMMIT
    assert [v.id for v in res.history.versions] == ["v0"]
    manifest = json.loads((res.out_dir / "manifest.json").read_text())
    assert manifest["flag_filter"] is True and manifest["prompt_final_sha8"] == manifest["prompt_v0_sha8"]


# --------------------------------------------------------------------------- conditions change what is kept

def test_act_on_support_lets_the_support_rule_empty(stub_task, stub_gateway):
    res = _run(stub_task, condition="CR-nosplit", overrides={"ACT_ON_SUPPORT": True})
    assert res.committed == 2
    assert set(res.history.head.rules_by_field) == {"price", "product"}
    for item in PRODUCT_FAULTS:
        assert res.outputs[(item, "product")] == ""
    manifest = json.loads((res.out_dir / "manifest.json").read_text())
    assert manifest["overrides"] == {"ACT_ON_SUPPORT": True} and manifest["condition"] == "CR-nosplit"
    assert config.ACT_ON_SUPPORT is False


def test_zero_allowance_reads_every_staging_strictly(stub_task, stub_gateway):
    res = _run(stub_task, condition="CR-zerobreak", overrides={"BREAK_ALLOWANCE": "zero"})
    assert res.allowance.mode == "zero"
    assert res.committed == 1                        # the price rule changes no protected output
    stagings = [s for r in res.manifest["rounds"] for s in r["stagings"] if not s.get("skipped")]
    assert stagings and all(s["decided_by"] == s["strict_decided_by"] for s in stagings)


def test_planted_variant_uses_its_own_prompt_and_peers(stub_task, stub_gateway):
    nat = _run(stub_task, run_id="nat")
    pl = _run(stub_task, run_id="pl", variant="planted")
    assert pl.history.variant == "planted"
    assert pl.history.versions[0].prompt_sha8 != nat.history.versions[0].prompt_sha8
    assert "The shipping cost" in json.loads((pl.out_dir / "prompt_v0.json").read_text())["system"]
    assert pl.committed == 1 and pl.history.head.field == "price"


def test_given_second_read_and_allowance_are_used(stub_task, stub_gateway, stub_second):
    from checked_reasons.types import Allowance
    allowance = Allowance(task="stub", fold="fold1", variant="natural", protected_v0=30, breaks_v0=3,
                          filled_v0=36, emptied_v0=0)
    res = _run(stub_task, second=stub_second, allowance=allowance)
    assert res.allowance == allowance
    assert len(stub_gateway.calls("second")) == 0
    assert res.committed == 1


def test_no_second_read_when_switched_off(stub_task, stub_gateway):
    res = _run(stub_task, overrides={"SECOND_ANSWER": False})
    assert len(stub_gateway.calls("second")) == 0
    assert res.manifest["second_read"]["on"] is False
    assert res.committed == 1


# --------------------------------------------------------------------------- errors never change outputs

def test_a_failed_staging_call_refuses_for_errors_and_is_staged_again(stub_task, stub_gateway, monkeypatch):
    real = llm.chat
    state = {"failed": 0}

    def flaky(role, messages, **kw):
        system = str(messages[0].get("content", "")) if messages else ""
        if role == "task" and "RULES FOR Price:" in system and state["failed"] == 0:
            state["failed"] += 1
            return Error("connection refused"), llm.CallMeta(role=role, error="connection refused")
        return real(role, messages, **kw)

    monkeypatch.setattr(llm, "chat", flaky)
    res = _run(stub_task)
    assert state["failed"] == 1
    manifest = res.manifest
    first = [s for s in manifest["rounds"][0]["stagings"] if s["field"] == "price"]
    assert first and first[0]["decided_by"] == "errors" and not first[0]["kept"]
    assert manifest["rounds"][0]["committed"] == [] and "retry" in manifest["rounds"][0]
    # round 2 stages the same correction again (an errors refusal is not final) and keeps it
    assert manifest["rounds"][1]["committed"] and res.history.head.field == "price"
    assert res.committed == 1
    assert all(r["check"] != "errors" or r["field"] == "price" for r in res.history.refusals)
    for item in PRICE_FAULTS:
        assert res.outputs[(item, "price")] == stub_task.world.gold[item]["price"]


def test_an_output_answered_in_a_later_round_is_recorded(stub_task, stub_gateway, monkeypatch):
    # every first task call of item s01 under a new prompt fails: v0 and v1 leave it an Error, round 2 answers it.
    # (Without s01 the price fault covers 4 of 11 parsed critiques, over the revolt share, so the guard is off.)
    real = llm.chat
    seen: set[str] = set()

    def flaky(role, messages, **kw):
        if role == "task" and "Blue Kettle" in str(messages[-1].get("content", "")):
            system = str(messages[0].get("content", ""))
            if system not in seen:
                seen.add(system)
                return Error("connection refused"), llm.CallMeta(role=role, error="connection refused")
        return real(role, messages, **kw)

    monkeypatch.setattr(llm, "chat", flaky)
    res = _run(stub_task, overrides={"REVOLT_GUARD": False})
    assert isinstance(res.v0_outputs[("s01", "price")], Error)
    assert res.committed == 1 and res.history.head.id == "v1"
    assert res.outputs[("s01", "price")] == stub_task.world.gold["s01"]["price"]
    assert [r["refreshed"] for r in res.manifest["rounds"]] == [0, 3]
    rows = [r for r in _rows(res.out_dir / "outputs_v1.jsonl") if r.get("refreshed")]
    assert sorted(r["key"] for r in rows) == ["s01::price", "s01::product", "s01::status"]
    assert {(r["version"], r["parent"], r["refreshed"]) for r in rows} == {("v1", "v0", 2)}
    # the files add up to the run's outputs, the refreshed answers included
    assert loop.final_outputs(res.out_dir) == res.outputs


def test_a_stale_candidate_is_deferred_and_a_blocked_one_skipped(stub_task, stub_gateway, monkeypatch):
    # round 1's candidates come twice: the copy of the kept price rule has only stale members once v1 is
    # committed, and the copy of the product rule repeats a text refused on the same block
    real = induce.candidates

    def twice(*args, **kw):
        rules, work = real(*args, **kw)
        if kw.get("round") == 1:
            rules = rules + [copy.deepcopy(r) for r in rules]
        return rules, work

    monkeypatch.setattr(induce, "candidates", twice)
    res = _run(stub_task)
    stagings = res.manifest["rounds"][0]["stagings"]
    assert [(s["field"], s["kept"]) for s in stagings] == [("price", True), ("product", False),
                                                           ("price", False), ("product", False)]
    assert stagings[1]["decided_by"] == "kind"
    assert stagings[2]["deferred"] is True and stagings[2]["decided_by"] == "recurrence"
    assert stagings[3]["skipped"] == "refused_before" and "effect" not in stagings[3]
    assert res.committed == 1
    assert [(r["field"], r["check"]) for r in res.history.refusals] == [("product", "kind")]
    wl = [records.work_item_from_dict(r) for r in _rows(res.out_dir / "worklist.jsonl")]
    skipped = [w for w in wl if w.round == 1 and w.kind == "refused" and w.check == "refused_before"]
    assert sorted(w.item_id for w in skipped) == PRODUCT_FAULTS


def test_a_cut_judgment_does_not_keep_the_run_going(stub_task, stub_gateway, monkeypatch):
    # the first critic call of the price staging is cut at max_tokens; a cut answer is cached as the answer to its
    # request, so staging the same correction again would fail the same way: the round commits nothing and stops
    from checked_reasons import apply
    real = apply.stage
    armed = {"done": False}

    def stage(task, history, rule, name, **kw):
        if name == "price" and not armed["done"]:
            armed["done"] = True
            stub_gateway.enqueue("critic", content='{"verdict": "ok", "quo', finish_reason="length")
        return real(task, history, rule, name, **kw)

    monkeypatch.setattr(apply, "stage", stage)
    res = _run(stub_task)
    first = [s for s in res.manifest["rounds"][0]["stagings"] if s["field"] == "price"]
    assert first and first[0]["decided_by"] == "errors"
    cut = [d for d in records.read_decisions(res.out_dir / "decisions_round1.jsonl") if d.new_status == "error"]
    assert [(d.item_id, d.field) for d in cut] == [("s06", "price")]
    assert res.committed == 0 and res.rounds == 1 and res.stop_reason == loop.STOP_NO_COMMIT
    assert "retry" not in res.manifest["rounds"][0]


def test_after_a_commit_an_output_with_new_text_stays_judged(stub_task, stub_gateway):
    # the price rule also rewrites s01's product as "The Blue Kettle", which evidence.same calls unchanged: after
    # the commit the product staging of the same round still counts it as accepted (ACC), not as unjudged (WEAK)
    stub_task.world.side_effects["price"] = {("s01", "product"): "The Blue Kettle"}
    res = _run(stub_task)
    stagings = res.manifest["rounds"][0]["stagings"]
    assert [(s["field"], s["kept"]) for s in stagings] == [("price", True), ("product", False)]
    assert stagings[1]["base"] == "v1" and stagings[1]["decided_by"] == "kind"
    assert stagings[1]["effect"]["accepted"] == 9 and stagings[1]["effect"]["protected"] == 33
    assert res.outputs[("s01", "product")] == "The Blue Kettle"


def test_critique_rows_record_what_acted_under_the_condition(stub_task, stub_gateway):
    # s01's status gets a fault with no quote: never checked, and it acts only with the quote check off
    from conftest import _all_text, _read_field, _read_value, handle_critic

    def critic(body, headers, world):
        text = _all_text(body)
        if world.find_item(text) == "s01" and _read_field(text, world) == "status" and _read_value(text) == "in stock":
            return json.dumps({"verdict": "wrong_granularity", "quote": "", "note": "too broad",
                               "should_be": "", "other_field": ""})
        return handle_critic(body, headers, world)

    stub_gateway.handlers["critic"] = critic
    cr = _run(stub_task, run_id="cr")
    rows = {r["key"]: r for r in _rows(cr.out_dir / "critiques_round1.jsonl")}
    assert rows["s01::status"]["checked"] is False and rows["s01::status"]["acts"] is False
    assert rows["s06::price"]["acts"] is True and rows["s10::product"]["acts"] is True
    assert cr.manifest["rounds"][0]["critiques"]["unchecked"] == {"quote": 1}

    nq = _run(stub_task, run_id="noquote", condition="CR-noquote", overrides={"QUOTE_CHECK": False})
    rows = {r["key"]: r for r in _rows(nq.out_dir / "critiques_round1.jsonl")}
    assert rows["s01::status"]["checked"] is False and rows["s01::status"]["acts"] is True
    summary = nq.manifest["rounds"][0]["critiques"]
    assert summary["unchecked"] == {} and summary["acting"]["wrong_granularity"] == 1

    # a fault the flag filter withdraws is shown to induction as ok: it did not act
    ff = _run(stub_task, run_id="filtered", flag_filter=lambda c: c.field != "price")
    rows = {r["key"]: r for r in _rows(ff.out_dir / "critiques_round1.jsonl")}
    assert rows["s06::price"]["checked"] is True and rows["s06::price"]["acts"] is False
    assert rows["s10::product"]["acts"] is True


def test_the_critique_summary_counts_what_the_rows_say_acts(stub_task, stub_gateway):
    # with the quote check off a wrong_field fault still needs a declared other field to act: s01's status names
    # none, so its row does not act, and the manifest counts it as unchecked ("claim"), never as acting
    from conftest import _all_text, _read_field, _read_value, handle_critic

    def critic(body, headers, world):
        text = _all_text(body)
        if world.find_item(text) == "s01" and _read_field(text, world) == "status" and _read_value(text) == "in stock":
            return json.dumps({"verdict": "wrong_field", "quote": "", "note": "another field",
                               "should_be": "", "other_field": ""})
        return handle_critic(body, headers, world)

    stub_gateway.handlers["critic"] = critic
    nq = _run(stub_task, run_id="noquote", condition="CR-noquote", overrides={"QUOTE_CHECK": False})
    rows = {r["key"]: r for r in _rows(nq.out_dir / "critiques_round1.jsonl")}
    assert rows["s01::status"]["verdict"] == "wrong_field" and rows["s01::status"]["acts"] is False
    summary = nq.manifest["rounds"][0]["critiques"]
    assert summary["faults"]["wrong_field"] == 1 and "wrong_field" not in summary["acting"]
    assert summary["unchecked"] == {"claim": 1}
    assert summary["acting"] == {v: n for v, n in summary["faults"].items() if v != "wrong_field"}


def test_an_unexpected_staging_error_is_raised_not_skipped(stub_task, stub_gateway, monkeypatch):
    from checked_reasons import apply

    def broken(*args, **kw):
        raise ValueError("a fault inside the staging")

    monkeypatch.setattr(apply, "stage", broken)
    with pytest.raises(ValueError, match="inside the staging"):
        _run(stub_task)


# --------------------------------------------------------------------------- folders

def test_a_sealed_folder_is_never_written(stub_task, stub_gateway):
    out = Path(config.RUNS_DIR) / "sealed"
    out.mkdir(parents=True)
    (out / "seal.json").write_text("{}")
    with pytest.raises(loop.RunError):
        _run(stub_task, run_id="sealed")


def test_an_interrupted_folder_is_moved_aside(stub_task, stub_gateway):
    out = Path(config.RUNS_DIR) / "again"
    out.mkdir(parents=True)
    (out / "critiques_round1.jsonl").write_text('{"key": "s01::product"}\n')
    res = _run(stub_task, run_id="again")
    aside = out.with_name("again.interrupted-1")
    assert aside.is_dir() and (aside / "critiques_round1.jsonl").exists()
    assert res.manifest["moved_aside"] == "again.interrupted-1"
    assert len(_rows(out / "critiques_round1.jsonl")) == 36


def test_duplicate_items_are_refused(stub_task):
    items = stub_task.items("dev")
    with pytest.raises(loop.RunError):
        _run(stub_task, items=items + items[:1])


# --------------------------------------------------------------------------- the JSON task loader, same loop

def test_the_loop_runs_on_a_json_task(stub_task_dir, stub_gateway):
    tasks_dir, data_dir = stub_task_dir
    task = JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    res = _run(task, items=task.items("dev"))
    assert res.committed == 1 and res.history.head.field == "price"
    wl = [records.work_item_from_dict(r) for r in _rows(res.out_dir / "worklist.jsonl")]
    assert sorted(w.item_id for w in wl if w.kind == "needs_emptying") == PRODUCT_FAULTS


# --------------------------------------------------------------------------- critique only

def test_critique_only_judges_v0_and_acts_on_nothing(stub_task, stub_gateway):
    res = _run(stub_task)
    n_task = len(stub_gateway.calls("task"))
    crits = critique_only.critique_only(stub_task, res.out_dir, items=stub_task.items("dev"),
                                        critic_model="qwen2.5:1.5b", experiment="J/critique_only/fold1")
    assert len(stub_gateway.calls("task")) == n_task                 # no task call, no staging
    bodies = [c["body"] for c in stub_gateway.calls("critic")]
    assert any(b["model"] == "qwen2.5:1.5b" for b in bodies)
    assert crits[("s06", "price")].verdict == "wrong_kind_of_thing"
    assert crits[("s06", "price")].model == "qwen2.5:1.5b"
    rows = _rows(res.out_dir / "critiques_only.jsonl")
    assert len(rows) == 36 and {r["critic_model"] for r in rows} == {"qwen2.5:1.5b"}
    assert {parse_key(r["key"]) for r in rows} == set(crits)
    assert decode_value(rows[0]["value"]) == res.v0_outputs[parse_key(rows[0]["key"])]


def test_critique_only_refuses_a_sealed_run_unless_told_where_to_write(stub_task, stub_gateway, tmp_path):
    res = _run(stub_task)
    (res.out_dir / "seal.json").write_text("{}")
    with pytest.raises(ValueError):
        critique_only.critique_only(stub_task, res.out_dir, items=stub_task.items("dev"), critic_model="qwen3:8b")
    target = tmp_path / "elsewhere" / "crit.jsonl"
    crits = critique_only.critique_only(stub_task, res.out_dir, items=stub_task.items("dev"),
                                        critic_model="qwen3:8b", out_path=target, only_filled=True)
    assert target.exists() and all(not (v == "") for k, v in res.v0_outputs.items() if k in crits)


def test_critique_only_judges_what_round_one_judged(stub_task, stub_gateway, tmp_path):
    # s01 failed under v0 and a later round answered it: that row is appended with "refreshed" set, but round 1
    # judged the Error, so critique_only reads the first row (the outputs and peers of round 1)
    v0 = {(i.id, f.name): stub_task.world.answer(i.id, set())[f.name] for i in stub_task.items("dev")
          for f in stub_task.fields}
    v0[("s01", "price")] = Error("connection refused")
    keys = [(i.id, f.name) for i in stub_task.items("dev") for f in stub_task.fields]
    run_dir = tmp_path / "run"
    records.append_jsonl(run_dir / "outputs_v0.jsonl", loop._output_rows(v0, keys, version="v0", parent=None))
    later = dict(v0)
    later[("s01", "price")] = "24"
    records.append_jsonl(run_dir / "outputs_v0.jsonl",
                         loop._output_rows(later, [("s01", "price")], version="v0", parent=None, refreshed=2))
    read = critique_only.read_v0_outputs(run_dir)
    assert isinstance(read[("s01", "price")], Error) and read == v0
    crits = critique_only.critique_only(stub_task, run_dir, items=stub_task.items("dev"), critic_model="qwen3:8b")
    assert ("s01", "price") not in crits and len(crits) == 35


def test_floor_counts_leave_bad_format_out():
    # K7 counts parsed values only: a missing key (BadFormat "") made empty is no coverage lost
    from checked_reasons.types import BadFormat
    v0 = {("a", "f"): BadFormat("", "the reply has no key for f"), ("b", "f"): "x", ("c", "f"): "y",
          ("d", "f"): BadFormat("about ten", "not a number")}
    now = {("a", "f"): "", ("b", "f"): "", ("c", "f"): "y", ("d", "f"): ""}
    assert loop.floor_counts(v0, now, "f") == (1, 2)


def test_a_given_allowance_is_read_strictly_under_zero(stub_task, stub_gateway):
    from checked_reasons.types import Allowance
    given = Allowance(task="stub", fold="fold1", variant="natural", protected_v0=29, breaks_v0=2, filled_v0=36,
                      emptied_v0=3)
    res = _run(stub_task, allowance=given, overrides={"BREAK_ALLOWANCE": "zero"})
    assert res.allowance.mode == "zero" and res.allowance.breaks_allowed(29) == 0
    assert res.manifest["allowance"]["mode"] == "zero"
