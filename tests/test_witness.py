"""Witnesses of study v3 (checked_reasons/witness.py): code witnesses, the lexical witness (unanchored_label), the
cord relation, their priority, and the census of the three kinds on v2's opened records.

Synthetic items run on the real task specs (no gold). The census tests read v2 records only (results/v2/runs, read
only) and, where a count needs gold, v2's opened gold of exactly the ids those records hold (the v2 held-out and
dev folds, opened in reference/v2). No v3 id is read, and no model is called.
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import pytest

from checked_reasons import config, loop, witness
from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, Error, Item
from checked_reasons.witness import Relation, Witness

REPO = Path(__file__).resolve().parent.parent
V2_RUNS = REPO / "results" / "v2" / "runs"
TASKS = ("e2e", "banking77", "cord")
VARIANTS = ("natural", "planted")
FOLDS = ("fold1", "fold2")


def use_study(monkeypatch: pytest.MonkeyPatch, study: str) -> None:
    """Every study setting of `study`, its folders under this test's isolated root."""
    base = Path(config.REFERENCE_DIR).parent
    for name, value in config.study_settings(study, base).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")


@pytest.fixture
def v3(monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v3")


_TASKS: dict[str, JsonTask] = {}


def task(tid: str) -> JsonTask:
    if tid not in _TASKS:
        _TASKS[tid] = JsonTask.load(tid, tasks_dir=REPO / "tasks", data_dir=REPO / "data")
    return _TASKS[tid]


def item(tid: str, text: str, item_id: str = "w01") -> Item:
    t = task(tid)
    return Item(id=item_id, parts={t.parts[0]: text}, evidence_parts=t.evidence_parts)


RECEIPT = "NASI GORENG 1 45,000\nSUBTOTAL 45,000\nTOTAL 45,000\nCASH 50,000\nCHANGE 5,000"
PLACE = "The Eagle is a coffee shop in the riverside area near Burger King. Children are welcome."


# --------------------------------------------------------------------------- settings

@pytest.mark.parametrize("study", ["v1", "v2"])
def test_v1_and_v2_settings_give_no_witness(monkeypatch, study):
    use_study(monkeypatch, study)
    assert config.REPAIR_VERDICTS == () and config.REPAIR_LEXICAL is False and config.REPAIR_RELATIONS == ""
    cord = item("cord", RECEIPT)
    row = {"subtotal": "999", "service": "", "tax": "12", "total": "50000", "cash": "50000", "change": "5000",
           "items": "x"}
    assert witness.witnesses(task("cord"), cord, row) == {}
    e2e = item("e2e", PLACE)
    assert witness.witnesses(task("e2e"), e2e, {"priceRange": "cheapish", "food": "Italian"}) == {}
    assert witness.load_relations() == ()


def test_the_v3_settings_name_the_three_proof_verdicts(v3):
    assert config.REPAIR_VERDICTS == ("not_in_input", "not_in_vocabulary", "bad_format")
    assert config.REPAIR_LEXICAL is True
    assert config.REPAIR_RELATIONS == "v3/relations.json"


# --------------------------------------------------------------------------- code witnesses

def test_code_witnesses_carry_the_verdict_and_the_format_case(v3):
    cord = item("cord", RECEIPT)
    w = witness.code_witness(task("cord"), cord, "tax", "12")
    assert w == Witness(field="tax", kind="code", verdict="not_in_input", case="", note=w.note) and w.note
    w = witness.code_witness(task("cord"), cord, "tax", BadFormat("ten", 'not a number: "ten"'))
    assert (w.verdict, w.case) == ("bad_format", "number")
    assert witness.code_witness(task("cord"), cord, "total", "45000") is None
    e2e = item("e2e", PLACE)
    w = witness.code_witness(task("e2e"), e2e, "priceRange", "affordable")
    assert (w.kind, w.verdict, w.case) == ("code", "not_in_vocabulary", "")
    w = witness.code_witness(task("e2e"), e2e, "near", BadFormat("near the old Burger King by the river bank",
                                                                    "9 words, over the limit of 6"))
    assert (w.verdict, w.case) == ("bad_format", "length")
    b77 = item("banking77", "Where is my new card? It has not arrived yet.")
    w = witness.code_witness(task("banking77"), b77, "intent", "")
    assert w.verdict == "not_in_vocabulary"          # empty on a closed field that may not be empty
    w = witness.code_witness(task("banking77"), b77, "evidence", "")
    assert (w.verdict, w.case) == ("bad_format", "required")
    w = witness.code_witness(task("banking77"), b77, "evidence", "my card is lost")
    assert w.verdict == "not_in_input"


def test_an_error_is_never_witnessed(v3):
    cord = item("cord", RECEIPT)
    assert witness.code_witness(task("cord"), cord, "tax", Error("call failed")) is None
    row = {f.name: Error("call failed") for f in task("cord").fields}
    assert witness.witnesses(task("cord"), cord, row) == {}
    assert witness.passes(task("cord"), cord, "tax", Error("call failed")) is False


def test_implausible_value_never_yields_a_witness(monkeypatch, v3):
    receipt = RECEIPT + "\nKEMBALI -5,000"
    cord = item("cord", receipt)
    from checked_reasons import critic
    assert critic.code_checks(task("cord"), cord, task("cord").field("change"), "-5000").verdict == \
        "implausible_value"
    assert witness.code_witness(task("cord"), cord, "change", "-5000") is None
    monkeypatch.setattr(config, "REPAIR_VERDICTS", config.REPAIR_VERDICTS + ("implausible_value",))
    assert witness.code_witness(task("cord"), cord, "change", "-5000") is None
    row = {"subtotal": "45000", "service": "", "tax": "", "total": "45000", "cash": "50000", "change": "-5000",
           "items": "1"}
    assert witness.witnesses(task("cord"), cord, row) == {}


# --------------------------------------------------------------------------- the lexical witness

def test_unanchored_label_fires_only_without_any_anchor_word(v3):
    t = task("e2e")
    it = item("e2e", PLACE)
    w = witness.unanchored_label(t, it, "priceRange", "cheap")
    assert (w.kind, w.verdict) == ("lexical", witness.LEXICAL_VERDICT)
    assert witness.unanchored_label(t, it, "food", "Italian") is not None
    assert witness.unanchored_label(t, it, "area", "riverside") is None              # the value is printed
    assert witness.unanchored_label(t, it, "eatType", "coffee shop") is None
    assert witness.unanchored_label(t, it, "eatType", "pub") is not None             # no word of it is printed
    assert witness.unanchored_label(t, it, "familyFriendly", "no") is None           # "children" (definition)


def test_unanchored_label_matching_rules(v3):
    t = task("e2e")
    # exact, plural on either side, and the 5-character stem
    assert witness.unanchored_label(t, item("e2e", "Prices are low."), "priceRange", "cheap") is None
    assert witness.unanchored_label(t, item("e2e", "It is quite expensively done."), "priceRange", "high") is None
    assert witness.unanchored_label(t, item("e2e", "A place for the family."), "familyFriendly", "yes") is None
    assert witness.unanchored_label(t, item("e2e", "It is a nice spot."), "familyFriendly", "yes") is not None
    # a short word of the definition (under 4 letters) does not anchor; the field must be filled
    assert witness.unanchored_label(t, item("e2e", "It is good."), "familyFriendly", "") is None
    assert witness.unanchored_label(t, item("e2e", "It is good."), "familyFriendly", Error("x")) is None


def test_unanchored_label_reads_only_closed_assigned_empty_allowed_fields(v3):
    assert [f.name for f in task("e2e").fields if witness.lexical_applies(f)] == [
        "eatType", "food", "priceRange", "customerRating", "area", "familyFriendly"]
    assert not any(witness.lexical_applies(f) for f in task("banking77").fields)
    assert not any(witness.lexical_applies(f) for f in task("cord").fields)
    it = item("e2e", "Nothing here.")
    assert witness.unanchored_label(task("e2e"), it, "near", "Burger King") is None


def test_the_lexical_switch_and_the_priority_of_code(monkeypatch, v3):
    t = task("e2e")
    it = item("e2e", PLACE)
    row = {"priceRange": "cheap", "food": "Bavarian"}
    ws = witness.witnesses(t, it, row)
    assert ws["priceRange"].kind == "lexical"
    assert ws["food"].kind == "code" and ws["food"].verdict == "not_in_vocabulary"   # code first
    monkeypatch.setattr(config, "REPAIR_LEXICAL", False)
    ws = witness.witnesses(t, it, row)
    assert "priceRange" not in ws and ws["food"].kind == "code"


# --------------------------------------------------------------------------- the relation

def cord_row(**kw: str) -> dict[str, str]:
    row = {"subtotal": "45000", "service": "", "tax": "", "total": "50000", "cash": "50000", "change": "5000",
           "items": "1"}
    row.update(kw)
    return row


def test_the_repository_declares_one_cord_relation(v3):
    rels = witness.load_relations()
    assert rels == (Relation(id="cord.total_from_change", task="cord", kind="difference", target="total",
                             left="cash", right="change", tolerance=0.5, note=rels[0].note),)
    assert witness.relations_path() == REPO / "tasks" / "v3" / "relations.json"


def test_total_copied_from_cash_is_derived_as_cash_minus_change(v3):
    t = task("cord")
    it = item("cord", RECEIPT)
    ws = witness.witnesses(t, it, cord_row())
    assert ws == {"total": Witness(field="total", kind="relation", verdict="cord.total_from_change", case="",
                                   derived="45000", note=ws["total"].note)}


def test_the_relation_needs_its_conditions(v3):
    t = task("cord")
    it = item("cord", RECEIPT)
    assert witness.witnesses(t, it, cord_row(total="45000")) == {}                  # the identity holds
    assert "total" not in witness.witnesses(t, it, cord_row(change=""))             # change empty
    ws = witness.witnesses(t, it, cord_row(change="4000"))                          # change fails code
    assert ws["change"].kind == "code" and "total" not in ws
    no_derived = item("cord", "TOTAL 50,000\nCASH 50,000\nCHANGE 5,000")           # 45,000 is not printed
    assert "total" not in witness.witnesses(t, no_derived, cord_row())
    other = item("cord", RECEIPT + "\nTOTAL DUE 52,000")
    assert "total" not in witness.witnesses(t, other, cord_row(total="52000"))      # total is not cash


def test_relations_files_are_checked(tmp_path, v3):
    bad = tmp_path / "r.json"
    for body, msg in ((["x"], "not a relations file"),
                      ({"format": witness.RELATIONS_FORMAT, "relations": [{"id": "a", "task": "cord"}]}, "needs"),
                      ({"format": witness.RELATIONS_FORMAT, "relations": [
                          {"id": "a", "task": "cord", "kind": "sum", "target": "total", "left": "cash",
                           "right": "change"}]}, "unknown relation kind"),
                      ({"format": witness.RELATIONS_FORMAT, "relations": [
                          {"id": "not_in_input", "task": "cord", "kind": "difference", "target": "total",
                           "left": "cash", "right": "change"}]}, "may not be a verdict")):
        bad.write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(ValueError, match=msg):
            witness.load_relations(bad)


# --------------------------------------------------------------------------- passes and still_fires

def test_passes_and_still_fires(v3):
    t = task("e2e")
    it = item("e2e", PLACE)
    row = {"priceRange": "cheap", "food": "Bavarian"}
    lex = witness.witnesses(t, it, row)["priceRange"]
    assert witness.passes(t, it, "priceRange", "high")
    assert witness.still_fires(t, it, "priceRange", "high", row, lex)                # still unanchored
    assert not witness.still_fires(t, it, "priceRange", "", row, lex)                # empty: nothing fires
    code = witness.witnesses(t, it, row)["food"]
    assert not witness.passes(t, it, "food", "Bavarian")
    assert witness.still_fires(t, it, "food", "Bavarian", row, code)
    cord = task("cord")
    rit = item("cord", RECEIPT)
    crow = cord_row()
    rel = witness.witnesses(cord, rit, crow)["total"]
    assert not witness.still_fires(cord, rit, "total", "45000", crow, rel)
    assert witness.still_fires(cord, rit, "total", "50000", crow, rel)


def test_kind_of_verdict():
    assert witness.kind_of_verdict("not_in_input") == "code"
    assert witness.kind_of_verdict(witness.LEXICAL_VERDICT) == "lexical"
    assert witness.kind_of_verdict("cord.total_from_change") == "relation"


# --------------------------------------------------------------------------- census on v2 records

def v2_records(tid: str, which: str) -> list[tuple[str, Path]]:
    if which == "heldout":
        return [(f"heldout.{v}", V2_RUNS / f"{tid}.heldout.{v}.BASE" / "outputs_heldout.jsonl") for v in VARIANTS]
    return [(f"{f}.{v}", V2_RUNS / f"{tid}.{f}.{v}.CR" / "outputs_v0.jsonl") for v in VARIANTS for f in FOLDS]


def rows_of(path: Path) -> dict[str, dict]:
    if not path.is_file():
        pytest.skip(f"v2 record {path} is not in this checkout")
    by: dict[str, dict] = collections.defaultdict(dict)
    for (iid, name), v in loop.load_outputs(path).items():
        by[iid][name] = v
    return dict(by)


_ID = re.compile(r'^\{"id": "([^"]+)"')


def v2_opened_gold(tid: str, ids: set[str]) -> dict[str, dict]:
    """v2's opened gold of exactly `ids`, which must all be v2 held-out or v2 dev ids (both opened). Lines of any
    other id are never decoded."""
    splits = json.loads((REPO / "data" / "splits_v2.json").read_text(encoding="utf-8"))["tasks"][tid]["splits"]
    opened = set(splits["heldout"]) | set(splits["fold1"]) | set(splits["fold2"])
    assert ids <= opened
    assert (REPO / "reference" / "v2" / "opened.json").is_file()
    assert (REPO / "reference" / "v2" / "dev_opened.json").is_file()
    out: dict[str, dict] = {}
    with open(REPO / "reference" / tid / "reference.jsonl", encoding="utf-8") as fh:
        for line in fh:
            m = _ID.match(line)
            if m and m.group(1) in ids:
                out[m.group(1)] = json.loads(line)["gold"]
    assert set(out) == ids
    return out


# The census of code witnesses on v2's records, both variants pooled: (field, verdict, case) -> cells.
CENSUS = {
    ("cord", "heldout"): {("cash", "not_in_input", ""): 35, ("change", "bad_format", "number"): 1,
                          ("change", "not_in_input", ""): 42, ("items", "bad_format", "number"): 2,
                          ("items", "bad_format", "reply"): 17, ("items", "not_in_input", ""): 323,
                          ("service", "bad_format", "number"): 5, ("service", "not_in_input", ""): 8,
                          ("subtotal", "not_in_input", ""): 44, ("tax", "bad_format", "number"): 6,
                          ("tax", "not_in_input", ""): 157, ("total", "bad_format", "number"): 1,
                          ("total", "not_in_input", ""): 120},
    ("cord", "dev"): {("cash", "not_in_input", ""): 4, ("change", "not_in_input", ""): 11,
                      ("items", "bad_format", "reply"): 10, ("items", "not_in_input", ""): 120,
                      ("service", "bad_format", "number"): 1, ("service", "not_in_input", ""): 2,
                      ("subtotal", "bad_format", "number"): 1, ("subtotal", "not_in_input", ""): 4,
                      ("tax", "not_in_input", ""): 52, ("total", "bad_format", "number"): 1,
                      ("total", "not_in_input", ""): 35},
    ("e2e", "heldout"): {("area", "not_in_vocabulary", ""): 11, ("customerRating", "not_in_vocabulary", ""): 1,
                         ("eatType", "not_in_vocabulary", ""): 12, ("food", "not_in_vocabulary", ""): 42,
                         ("near", "bad_format", "length"): 9, ("near", "bad_format", "reply"): 12,
                         ("priceRange", "not_in_vocabulary", ""): 132},
    ("e2e", "dev"): {("area", "not_in_vocabulary", ""): 7, ("eatType", "not_in_vocabulary", ""): 5,
                     ("food", "not_in_vocabulary", ""): 7, ("near", "bad_format", "reply"): 12,
                     ("near", "not_in_input", ""): 4, ("priceRange", "not_in_vocabulary", ""): 59},
    ("banking77", "heldout"): {("evidence", "bad_format", "length"): 12, ("evidence", "not_in_input", ""): 206,
                               ("intent", "not_in_vocabulary", ""): 446},
    ("banking77", "dev"): {("evidence", "bad_format", "length"): 15, ("evidence", "not_in_input", ""): 102,
                           ("intent", "not_in_vocabulary", ""): 168},
}


@pytest.mark.parametrize("tid,which", sorted(CENSUS))
def test_the_code_witness_census_of_v2_records(v3, tid, which):
    t = task(tid)
    counts: collections.Counter = collections.Counter()
    for _label, path in v2_records(tid, which):
        for iid, vals in rows_of(path).items():
            it = t.item(iid)
            for name, w in witness.witnesses(t, it, vals).items():
                if w.kind == "code":
                    counts[(name, w.verdict, w.case)] += 1
    assert dict(counts) == CENSUS[(tid, which)]


def test_the_relation_acts_on_the_six_cord_record_sets(v3):
    t = task("cord")
    got = {}
    for which in ("dev", "heldout"):
        for label, path in v2_records("cord", which):
            n = 0
            for iid, vals in rows_of(path).items():
                ws = witness.witnesses(t, t.item(iid), vals)
                n += sum(1 for w in ws.values() if w.kind == "relation")
            got[label] = n
    assert got == {"fold1.natural": 5, "fold2.natural": 3, "fold1.planted": 11, "fold2.planted": 14,
                   "heldout.natural": 40, "heldout.planted": 57}


@pytest.mark.parametrize("which,flags,right", [("heldout", 1007, 20), ("dev", 429, 16)])
def test_the_lexical_witness_on_v2_e2e_records(v3, which, flags, right):
    from cr_eval import score
    t = task("e2e")
    n = r = 0
    for _label, path in v2_records("e2e", which):
        rows = rows_of(path)
        gold = v2_opened_gold("e2e", set(rows))
        for iid, vals in rows.items():
            it = t.item(iid)
            for name, v in vals.items():
                if witness.unanchored_label(t, it, name, v) is None:
                    continue
                ok = score.cell_right(t, name, v, gold[iid])
                assert ok is not None
                n += 1
                r += int(ok)
    assert (n, r) == (flags, right)


def test_no_code_witness_on_v2_heldout_is_a_right_cell(v3):
    """Code witnesses are proofs: every scored one on v2's held-out BASE outputs is wrong by the gold."""
    from cr_eval import score
    for tid in TASKS:
        t = task(tid)
        for _label, path in v2_records(tid, "heldout"):
            rows = rows_of(path)
            gold = v2_opened_gold(tid, set(rows))
            for iid, vals in rows.items():
                for name, w in witness.witnesses(t, t.item(iid), vals).items():
                    if w.kind == "code":
                        assert score.cell_right(t, name, vals[name], gold[iid]) is not True
