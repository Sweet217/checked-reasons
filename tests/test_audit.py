"""cr_eval.audit on the artifacts of a real (dry) run of the loop on the stub task, scored against the stub's gold:
flag precision against chance, the funnel, and the dev accounting of the kept rule."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from checked_reasons import loop, verdicts
from cr_eval import audit

from conftest import STUB_GOLD

PRICE_FAULTS = ["s06", "s07", "s08", "s09"]
PRODUCT_FAULTS = ["s10", "s11", "s12"]


@pytest.fixture
def dry_run(stub_task, stub_gateway):
    res = loop.run(stub_task, items=stub_task.items("dev"), fold="fold1", fold_seed=1, run_id="dry")
    return res.out_dir


def write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_flag_precision_against_chance(stub_task, dry_run):
    res = audit.flag_precision(dry_run, STUB_GOLD, task=stub_task, resamples=200)
    assert res["outputs"] == 36 and res["items"] == 12 and res["left_out_no_gold"] == 0
    # every output is filled under v0; 7 of the 36 are wrong (4 shipping fees, 3 invented names)
    assert res["chance_filled"] == pytest.approx(7 / 36) and res["chance_empty"] is None
    assert set(res["verdicts"]) == {"wrong_kind_of_thing", "not_in_input"}

    w = res["verdicts"]["wrong_kind_of_thing"]
    assert w["kind"] == "type"
    a = w["all"]
    assert (a["flagged"], a["flagged_wrong"], a["precision"]) == (4, 4, 1.0)
    pop = [(i, f.name) for i in STUB_GOLD for f in stub_task.fields
           if verdicts.applies("wrong_kind_of_thing", f, empty=False, n_fields=3)]
    assert a["population"] == len(pop)
    wrong_in_pop = sum(1 for i, f in pop if (i in PRICE_FAULTS and f == "price")
                       or (i in PRODUCT_FAULTS and f == "product"))
    assert a["population_wrong"] == wrong_in_pop
    assert a["chance"] == pytest.approx(wrong_in_pop / len(pop))
    assert a["lift"] == pytest.approx(1.0 / a["chance"])
    assert a["recall"] == pytest.approx(4 / wrong_in_pop)
    assert a["precision_wilson"][0] > 0.4 and a["precision_wilson"][1] == 1.0
    assert a["lift_low"] is not None and a["lift_low"] <= a["lift"] <= a["lift_high"]
    assert w["checked"]["flagged"] == 4                 # every shipping-fee flag has a found quote

    n = res["verdicts"]["not_in_input"]
    assert n["kind"] == "support" and n["all"]["flagged"] == 3 and n["all"]["precision"] == 1.0
    assert set(res["kinds"]) == {"type", "support"}
    assert res["kinds"]["type"]["all"]["flagged"] == 4


def test_flag_precision_is_seeded(stub_task, dry_run):
    a = audit.flag_precision(dry_run, STUB_GOLD, task=stub_task, resamples=100, seed=3)
    b = audit.flag_precision(dry_run, STUB_GOLD, task=stub_task, resamples=100, seed=3)
    assert a == b


def test_wrong_flags_lower_precision(stub_task, dry_run):
    gold = {k: dict(v) for k, v in STUB_GOLD.items()}
    gold["s06"]["price"] = "5"                          # pretend the fee was the right answer on s06
    res = audit.flag_precision(dry_run, gold, task=stub_task, resamples=50)
    a = res["verdicts"]["wrong_kind_of_thing"]["all"]
    assert (a["flagged"], a["flagged_wrong"]) == (4, 3)
    assert a["precision"] == pytest.approx(0.75)


def test_outputs_without_gold_are_left_out_and_counted(stub_task, dry_run):
    gold = {k: v for k, v in STUB_GOLD.items() if k != "s12"}
    res = audit.flag_precision(dry_run, gold, task=stub_task, resamples=20)
    assert res["left_out_no_gold"] == 3 and res["outputs"] == 33
    assert res["verdicts"]["not_in_input"]["all"]["flagged"] == 2


def test_funnel_tags_every_round_one_flag(stub_task, dry_run):
    res = audit.funnel(dry_run, STUB_GOLD, task=stub_task)
    assert res["flags"] == 7
    tags = {(t["item_id"], t["field"]): t["bucket"] for t in res["tagged"]}
    for i in PRICE_FAULTS:
        assert tags[(i, "price")] == "kept"
    for i in PRODUCT_FAULTS:
        assert tags[(i, "product")] == "kind"          # the support rule may not empty (K6)
    assert res["order"] == ["kind", "kept"]
    assert res["buckets"]["kept"]["n"] == 4 and res["buckets"]["kept"]["share_wrong"] == 1.0
    assert res["buckets"]["kind"]["wrong"] == 3
    assert res["buckets"]["kept"]["chance"] == pytest.approx(7 / 36)


def test_funnel_buckets_from_the_worklist_and_own_state(stub_task, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"task": "stub"}))
    base = {"value": "x", "quote": "", "found_in_window": False, "witness": "", "claim_checked": True}
    crit = [
        {**base, "item_id": "s01", "field": "product", "verdict": "", "status": "unparsed", "value": "Blue Kettle"},
        {**base, "item_id": "s02", "field": "product", "verdict": "uncorroborated", "status": "fault",
         "value": "Harbor Lamp"},                                              # no quote
        {**base, "item_id": "s03", "field": "price", "verdict": "wrong_kind_of_thing", "status": "fault",
         "value": "9", "quote": "9 dollars", "found_in_window": True, "claim_checked": False},   # claim failed
        {**base, "item_id": "s04", "field": "price", "verdict": "wrong_kind_of_thing", "status": "fault",
         "value": "1", "quote": "120 dollars", "found_in_window": True},       # checked, cluster too small
        {**base, "item_id": "s05", "field": "status", "verdict": "contradicted", "status": "fault",
         "value": "sold out", "quote": "in stock", "found_in_window": True},   # withheld by the revolt guard
        {**base, "item_id": "s06", "field": "status", "verdict": "ok", "status": "ok", "value": "in stock"},
    ]
    write_jsonl(run / "critiques_round1.jsonl", crit)
    write_jsonl(run / "worklist.jsonl", [
        {"kind": "unchecked", "field": "product", "verdict": "uncorroborated", "item_id": "s02", "check": "quote",
         "round": 1},
        {"kind": "withheld", "field": "status", "verdict": "contradicted", "item_id": "s05", "check": "revolt",
         "round": 1},
    ])
    res = audit.funnel(run, STUB_GOLD, task=stub_task)
    tags = {t["item_id"]: (t["bucket"], t["wrong"]) for t in res["tagged"]}
    assert tags == {"s01": ("unparsed", False), "s02": ("quote", False), "s03": ("claim", False),
                    "s04": ("recurrence", True), "s05": ("revolt", True)}
    assert res["order"] == ["unparsed", "quote", "claim", "recurrence", "revolt"]
    assert res["flags"] == 5


def test_funnel_follows_a_candidate_through_stale_skip_and_refusal(stub_task, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"task": "stub"}))
    crit = [{"item_id": i, "field": "price", "verdict": "wrong_kind_of_thing", "status": "fault", "value": "1",
             "quote": "dollars", "found_in_window": True, "checked": True} for i in ("s01", "s02", "s03", "s04")]
    write_jsonl(run / "critiques_round1.jsonl", crit)
    members = [{"item_id": c["item_id"], "field": "price"} for c in crit]
    write_jsonl(run / "candidates.jsonl", [
        {"round": 1, "id": "wrong_kind_of_thing-money-01", "verdict": "wrong_kind_of_thing", "fields": ["price"],
         "members": members[:3], "outcome": {"price": {"kept": False, "decided_by": "breaks", "check": "breaks"}},
         "skipped": {}},
        {"round": 1, "id": "wrong_kind_of_thing-money-02", "verdict": "wrong_kind_of_thing", "fields": ["price"],
         "members": members[3:], "outcome": {}, "skipped": {"price": "same_text"}},
    ])
    write_jsonl(run / "decisions_round1.jsonl", [
        {"rule_id": "wrong_kind_of_thing-money-01", "item_id": "s01", "field": "price", "transition": "stale"}])
    res = audit.funnel(run, STUB_GOLD, task=stub_task)
    tags = {t["item_id"]: t["bucket"] for t in res["tagged"]}
    assert tags == {"s01": "stale", "s02": "breaks", "s03": "breaks", "s04": "persists"}


def test_funnel_tags_the_members_of_a_deferred_candidate_stale(stub_task, tmp_path):
    # every member went stale after an earlier commit, so apply deferred the field: no check refused it and no
    # decision record was written, though the outcome's decided_by still reads "recurrence"
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"task": "stub"}))
    crit = [{"item_id": i, "field": "price", "verdict": "wrong_kind_of_thing", "status": "fault", "value": "1",
             "quote": "dollars", "found_in_window": True, "checked": True} for i in ("s06", "s07", "s08")]
    write_jsonl(run / "critiques_round1.jsonl", crit)
    write_jsonl(run / "candidates.jsonl", [
        {"round": 1, "id": "wrong_kind_of_thing-money-02", "verdict": "wrong_kind_of_thing", "fields": ["price"],
         "members": [{"item_id": c["item_id"], "field": "price"} for c in crit],
         "outcome": {"price": {"kept": False, "decided_by": "recurrence", "deferred": True}}, "skipped": {}}])
    res = audit.funnel(run, STUB_GOLD, task=stub_task)
    tags = {t["item_id"]: t["bucket"] for t in res["tagged"]}
    assert tags == {"s06": "stale", "s07": "stale", "s08": "stale"}


def test_dev_accounting_of_the_kept_rule(stub_task, dry_run):
    res = audit.dev_accounting(dry_run, STUB_GOLD, task=stub_task)
    assert len(res["rules"]) == 1
    (rid, acc), = res["rules"].items()
    assert rid.startswith("wrong_kind_of_thing-money-") and acc["field"] == "price"
    assert (acc["won"], acc["lost"]) == (4, 0)
    assert res["totals"]["won"] == 4 and res["totals"]["lost"] == 0


def test_dev_accounting_counts_lost_and_neutral(stub_task, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"task": "stub"}))
    write_jsonl(run / "decisions_round1.jsonl", [
        {"rule_id": "r1", "item_id": "s01", "field": "price", "staged_field": "price", "old_value": "24",
         "new_value": "2", "kept": True},                                      # right to wrong
        {"rule_id": "r1", "item_id": "s02", "field": "status", "staged_field": "price", "old_value": "in stock",
         "new_value": "sold out", "kept": True},                               # wrong to right, a side effect
        {"rule_id": "r1", "item_id": "s03", "field": "price", "staged_field": "price", "old_value": "1",
         "new_value": "2", "kept": True},                                      # wrong to wrong
        {"rule_id": "r1", "item_id": "s99", "field": "price", "staged_field": "price", "old_value": "1",
         "new_value": "2", "kept": True},                                      # no gold
        {"rule_id": "r2", "item_id": "s01", "field": "price", "staged_field": "price", "old_value": "24",
         "new_value": "2", "kept": False},                                     # refused: not counted
    ])
    res = audit.dev_accounting(run, STUB_GOLD, task=stub_task)
    assert list(res["rules"]) == ["r1"]
    acc = res["rules"]["r1"]
    assert (acc["won"], acc["lost"], acc["neutral"], acc["no_gold"], acc["decisions"]) == (1, 1, 1, 1, 4)


def test_dev_accounting_counts_unchanged_records_apart(stub_task, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"task": "stub"}))
    write_jsonl(run / "decisions_round1.jsonl", [
        {"rule_id": "r1", "item_id": "s06", "field": "price", "staged_field": "price", "old_value": "5",
         "new_value": "5", "transition": "unfixed", "kept": True},       # a target the staging left as it was
        {"rule_id": "r1", "item_id": "s07", "field": "price", "staged_field": "price", "old_value": "4",
         "new_value": "9", "transition": "stale", "kept": True},          # refreshed before staging
        {"rule_id": "r1", "item_id": "s06", "field": "price", "staged_field": "price", "old_value": "5",
         "new_value": "18", "transition": "fixed", "kept": True},
    ])
    acc = audit.dev_accounting(run, STUB_GOLD, task=stub_task)["rules"]["r1"]
    assert (acc["won"], acc["lost"], acc["neutral"], acc["unchanged"], acc["decisions"]) == (1, 0, 0, 2, 3)


def test_a_run_without_its_critiques_is_refused(stub_task, dry_run, tmp_path):
    (dry_run / "critiques_round1.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="critiques_round1"):
        audit.flag_precision(dry_run, STUB_GOLD, task=stub_task, resamples=10)
    with pytest.raises(FileNotFoundError):
        audit.funnel(dry_run, STUB_GOLD, task=stub_task)
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_text(json.dumps({"task": "stub", "rounds": [
        {"round": 1, "critiques": {"judged": 0}}]}))
    res = audit.flag_precision(empty, STUB_GOLD, task=stub_task, resamples=10)
    assert res["outputs"] == 0 and res["verdicts"] == {}


def test_critic_call_failures_and_error_outputs_are_counted_apart(stub_task, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"task": "stub"}))
    write_jsonl(run / "critiques_round1.jsonl", [
        {"item_id": "s01", "field": "product", "verdict": "", "status": "unparsed", "value": "Blue Kettle",
         "note": "call failed: timeout"},
        {"item_id": "s02", "field": "product", "verdict": "", "status": "unparsed", "value": "Harbor Lamp",
         "note": "two verdicts"},
        {"item_id": "s03", "field": "price", "verdict": "ok", "status": "ok", "value": {"error": "timeout"}},
    ])
    write_jsonl(run / "worklist.jsonl", [
        {"kind": "unchecked", "field": "product", "verdict": "", "item_id": "s01", "check": "error", "round": 1}])
    res = audit.funnel(run, STUB_GOLD, task=stub_task)
    tags = {t["item_id"]: t["bucket"] for t in res["tagged"]}
    assert tags == {"s01": "critic_error", "s02": "unparsed"}
    assert res["order"] == ["critic_error", "unparsed"]
    assert res["left_out_errors"] == 1 and res["left_out_no_gold"] == 0
    fp = audit.flag_precision(run, STUB_GOLD, task=stub_task, resamples=10)
    assert fp["left_out_errors"] == 1 and fp["outputs"] == 2


def test_task_from_the_manifest_needs_a_name(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    with pytest.raises(ValueError):
        audit.task_of(run)
