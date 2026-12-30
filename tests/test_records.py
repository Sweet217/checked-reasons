"""Decision records and the worklist (records.py): the schema on disk, typed values, call ids, append-only files."""
from __future__ import annotations

import dataclasses
import json

import pytest

from checked_reasons import apply, critic, prompts, records, second
from checked_reasons.types import (
    TRANSITIONS,
    WORK_KINDS,
    Allowance,
    BadFormat,
    Decision,
    Error,
    Rule,
    WorkItem,
)
from conftest import stub_second_outputs, stub_v0_outputs


def decision(**kw) -> Decision:
    base = dict(run_id="run-1", round=1, rule_id="wrong_kind_of_thing-price-01", base_version="v0",
                staged_version="v1", field="price", item_id="s06", pre_class="FLAG", old_value="5",
                new_value="18", transition="fixed", staged_field="price", call_ids=["a" * 32, "b" * 32])
    base.update(kw)
    return Decision(**base)


def test_every_field_is_written(tmp_path):
    path = tmp_path / "decisions_round1.jsonl"
    d = decision(agree_before=True, agree_after=False, kept=False, decided_by="breaks", strict_break=True)
    assert records.write_decisions(path, [d]) == 1
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert set(row) == {f.name for f in dataclasses.fields(Decision)}
    assert row["call_ids"] == ["a" * 32, "b" * 32] and row["agree_after"] is False and row["kept"] is False


def test_typed_values_round_trip(tmp_path):
    path = tmp_path / "d.jsonl"
    rows = [decision(new_value=Error("timeout"), transition="error"),
            decision(old_value=BadFormat("five", "not a number"), transition="changed", pre_class="ERROR"),
            decision(field="tags", old_value=["a", "b"], new_value=[], transition="emptied", pre_class="ACC"),
            decision(old_value="", new_value="Linen Apron", transition="filled", pre_class="WEAK")]
    records.write_decisions(path, rows)
    back = records.read_decisions(path)
    assert back == rows
    assert isinstance(back[0].new_value, Error) and str(back[0].new_value) == "timeout"
    assert isinstance(back[1].old_value, BadFormat) and back[1].old_value.witness == "not a number"
    assert back[2].old_value == ["a", "b"] and back[2].new_value == []


def test_files_are_appended(tmp_path):
    path = tmp_path / "sub" / "d.jsonl"
    records.write_decisions(path, [decision(item_id="s06")])
    records.write_decisions(path, [decision(item_id="s07"), decision(item_id="s08")])
    assert [d.item_id for d in records.read_decisions(path)] == ["s06", "s07", "s08"]
    assert records.write_decisions(path, []) == 0


def test_only_decisions_are_written(tmp_path):
    with pytest.raises(TypeError):
        records.write_decisions(tmp_path / "d.jsonl", [{"item_id": "s06"}])


def test_reading_skips_a_torn_last_line_only(tmp_path):
    path = tmp_path / "d.jsonl"
    records.write_decisions(path, [decision()])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"run_id": "run-1", "rou')
    assert len(records.read_decisions(path)) == 1
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\nnot json\n{"a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        records.read_jsonl(bad)
    assert records.read_jsonl(tmp_path / "missing.jsonl") == []


def test_appending_after_a_torn_last_line(tmp_path):
    """A resumed run appends after an interrupted write: the cut line is dropped, never joined to the next."""
    path = tmp_path / "d.jsonl"
    records.write_decisions(path, [decision(item_id="s06")])
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"run_id": "run-1", "rou')
    records.write_decisions(path, [decision(item_id="s07")])
    assert [d.item_id for d in records.read_decisions(path)] == ["s06", "s07"]
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_appending_after_a_whole_last_line_without_its_newline(tmp_path):
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps({"a": 1}), encoding="utf-8")
    records.append_jsonl(path, [{"a": 2}])
    assert records.read_jsonl(path) == [{"a": 1}, {"a": 2}]


def test_strict_decision_and_contradiction_state_round_trip(tmp_path):
    path = tmp_path / "d.jsonl"
    d = decision(kept=True, decided_by="kept", strict_kept=False, strict_decided_by="breaks",
                 contradiction="skipped", transition="filled", old_value="", pre_class="WEAK")
    records.write_decisions(path, [d])
    back = records.read_decisions(path)[0]
    assert (back.strict_kept, back.strict_decided_by, back.contradiction) == (False, "breaks", "skipped")
    old_row = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items()
               if k not in ("strict_kept", "strict_decided_by", "contradiction")}
    assert records.decision_from_dict(old_row).strict_kept is None       # records written before these fields


def test_unknown_keys_are_ignored():
    row = json.loads(json.dumps(dataclasses.asdict(decision())))
    row["added_later"] = 1
    assert records.decision_from_dict(row) == decision()


def test_worklist_kinds_and_incremental_writes(tmp_path):
    path = tmp_path / "worklist.jsonl"
    wl = records.Worklist()
    with pytest.raises(ValueError):
        wl.add(WorkItem(kind="something_else", field="price"))
    with pytest.raises(TypeError):
        wl.add({"kind": "refused"})
    wl.add(WorkItem(kind="refused", field="price", rule_id="r-1", check="breaks", round=1))
    assert wl.write(path) == 1
    wl.extend([WorkItem(kind="needs_emptying", field="product", item_id="s10", round=2),
               WorkItem(kind="persists_under_rule", field="price", item_id="s09", round=2)])
    assert wl.write(path) == 2 and wl.write(path) == 0
    assert len(records.read_jsonl(path)) == 3
    counts = wl.counts()
    assert set(counts) == set(WORK_KINDS) and counts["refused"] == 1 and counts["unchecked"] == 0
    again = records.Worklist.load(path)
    assert again.entries == wl.entries and again.write(path) == 0
    again.add(WorkItem(kind="unchecked", field="status", item_id="s01", round=3))
    assert again.write(path) == 1 and len(records.read_jsonl(path)) == 4


def test_staging_records_carry_gateway_call_ids(stub_gateway, stub_task, tmp_path):
    """Every record names the calls behind it: the staged task call of its item and the critic call that
    re-verified it, as the gateway numbered them."""
    task = stub_task
    items = task.items()
    v0 = stub_v0_outputs(task.world)
    peers = critic.peers_for(task, v0)
    crits = critic.critique_outputs(task, items, v0, peers=peers)
    sec = stub_second_outputs(task.world)
    history = prompts.PromptHistory(task)
    members = [crits[(i, "price")] for i in ("s06", "s07", "s08", "s09")]
    rule = Rule(id="wrong_kind_of_thing-money-01", verdict="wrong_kind_of_thing", archetype="money",
                detail="a shipping fee", fields=["price"], members=members, cluster_size=4, round=1)
    allow = Allowance(task="stub", fold="dev", variant="natural", protected_v0=29, breaks_v0=0, filled_v0=32,
                      emptied_v0=0)
    r = apply.stage(task, history, rule, "price", items=items, outputs=v0, critiques=crits,
                    agreement=second.agreement(task, v0, sec), second=sec, peers=peers, allowance=allow,
                    fold_seed=5, run_id="run-2", round=1, emptied_since_v0=0, filled_in_v0=12)
    assert r.kept and len(r.decisions) == 4
    for d in r.decisions:
        assert d.transition in TRANSITIONS
        assert d.strict_kept is True and d.strict_decided_by == "kept" and d.new_status == "ok"
        assert len(d.call_ids) == 2 and len(set(d.call_ids)) == 2       # one task call, one critic call
        assert d.call_ids[1] == r.critiques[(d.item_id, d.field)].call_id
    assert set(r.call_ids) >= {c for d in r.decisions for c in d.call_ids}
    path = tmp_path / "decisions_round1.jsonl"
    records.write_decisions(path, r.decisions)
    assert [d.call_ids for d in records.read_decisions(path)] == [d.call_ids for d in r.decisions]
