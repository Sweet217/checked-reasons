"""cr_eval.room_gate and `score_all.py room-gate`: the pre-registered gates, exact at their thresholds, Error
units left out, and the end-to-end path from the room opening to results/room_gate.json."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from checked_reasons import config
from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, Error
from cr_eval import reference, room_gate

from eval_tree import REPO, ROOM, load_script, tree  # noqa: F401  (tree is a fixture)

opening = load_script("open_reference")
score_all = load_script("score_all")


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    empty = tmp_path_factory.mktemp("no_data")
    return {t: JsonTask.load(t, tasks_dir=REPO / "tasks", data_dir=empty)
            for t in ("squad2", "e2e", "banking77", "cord")}


def test_pre_registered_gates_are_the_plans():
    assert config.ROOM_GATE == {"squad2": ("items", 0.10), "banking77": ("items", 0.10), "e2e": ("cells", 0.03),
                                "cord": ("cells", 0.035)}
    assert config.ROOM_SAMPLE == 40
    with pytest.raises(KeyError):
        room_gate.gate_of("unknown")


def squad_case(n_wrong: int, n: int = 40):
    gold = {f"q{i:02d}": {"answers": ["Paris"], "answer_starts": [0], "is_impossible": False} for i in range(n)}
    outputs = {(f"q{i:02d}", "answer"): ("Lyon" if i < n_wrong else "Paris") for i in range(n)}
    return outputs, gold


@pytest.mark.parametrize("wrong, passes", [(4, True), (3, False), (40, True), (0, False)])
def test_squad2_gate_on_items_is_exact_at_the_threshold(tasks, wrong, passes):
    outputs, gold = squad_case(wrong)
    r = room_gate.room_gate(tasks["squad2"], outputs, gold)
    assert (r["unit"], r["errors"], r["n"], r["passes"]) == ("items", wrong, 40, passes)
    assert r["threshold"] == 0.10


def test_squad2_partial_answer_is_an_item_error(tasks):
    outputs, gold = squad_case(0)
    outputs[("q00", "answer")] = "in Paris"           # F1 0.67, not an exact match
    r = room_gate.room_gate(tasks["squad2"], outputs, gold)
    assert r["errors"] == 1 and r["mean_f1"] < 1.0


def test_banking77_gate_counts_intent_only(tasks):
    gold = {f"m{i:02d}": {"intent": "card_arrival"} for i in range(40)}
    outputs = {}
    for i in range(40):
        outputs[(f"m{i:02d}", "intent")] = "card_arrival" if i >= 4 else "card_linking"
        outputs[(f"m{i:02d}", "evidence")] = BadFormat("", "the reply has no key for evidence")   # no gold
    r = room_gate.room_gate(tasks["banking77"], outputs, gold)
    assert (r["errors"], r["n"], r["passes"]) == (4, 40, True)


E2E_GOLD = {"name": ["The Eagle"], "eatType": ["pub"], "food": [], "priceRange": ["cheap"], "customerRating": [],
            "area": ["riverside"], "familyFriendly": ["no"], "near": []}
E2E_RIGHT = {"name": "The Eagle", "eatType": "pub", "food": "", "priceRange": "cheap", "customerRating": "",
             "area": "riverside", "familyFriendly": "no", "near": ""}


def e2e_case(n_wrong: int):
    gold = {f"d{i:02d}": E2E_GOLD for i in range(40)}
    outputs = {(f"d{i:02d}", f): v for i in range(40) for f, v in E2E_RIGHT.items()}
    for i in range(n_wrong):
        outputs[(f"d{i:02d}", "food")] = "English"     # filled where the record sets nothing
    return outputs, gold


@pytest.mark.parametrize("wrong, passes", [(10, True), (9, False)])   # 320 cells, gate 0.03: 9.6 cells
def test_e2e_gate_on_cells(tasks, wrong, passes):
    outputs, gold = e2e_case(wrong)
    r = room_gate.room_gate(tasks["e2e"], outputs, gold)
    assert (r["unit"], r["n"], r["errors"], r["passes"]) == ("cells", 320, wrong, passes)
    assert r["per_field"]["food"] == {"n": 40, "errors": wrong}


CORD_GOLD = {"subtotal": [], "service": [], "tax": [], "total": ["50.000"], "cash": [], "change": [], "items": ["2"]}
CORD_RIGHT = {"subtotal": "", "service": "", "tax": "", "total": "50000", "cash": "", "change": "", "items": "2"}


@pytest.mark.parametrize("wrong, passes", [(10, True), (9, False)])   # 280 cells, gate 0.035: 9.8 cells
def test_cord_gate_on_cells(tasks, wrong, passes):
    gold = {f"r{i:02d}": CORD_GOLD for i in range(40)}
    outputs = {(f"r{i:02d}", f): v for i in range(40) for f, v in CORD_RIGHT.items()}
    for i in range(wrong):
        outputs[(f"r{i:02d}", "total")] = "100000"
    r = room_gate.room_gate(tasks["cord"], outputs, gold)
    assert (r["n"], r["errors"], r["passes"]) == (280, wrong, passes)


def test_call_errors_are_left_out_and_bad_format_counts(tasks):
    outputs, gold = squad_case(3)
    outputs[("q39", "answer")] = Error("timeout")
    outputs[("q38", "answer")] = BadFormat("{", "reply is not JSON")
    r = room_gate.room_gate(tasks["squad2"], outputs, gold)
    assert r["n"] == 39 and r["call_errors_left_out"] == 1
    assert r["errors"] == 4 and r["bad_format"] == 1
    assert r["passes"]                                  # 4 of 39 >= 0.10


def test_outputs_without_gold_are_refused(tasks):
    outputs, gold = squad_case(1)
    del gold["q05"]
    with pytest.raises(KeyError):
        room_gate.room_gate(tasks["squad2"], outputs, gold)


def test_no_scored_unit_does_not_pass(tasks):
    outputs = {("q00", "answer"): Error("timeout")}
    gold = {"q00": {"answers": ["Paris"], "answer_starts": [0], "is_impossible": False}}
    r = room_gate.room_gate(tasks["squad2"], outputs, gold)
    assert r["n"] == 0 and r["share"] is None and not r["passes"]


# --------------------------------------------------------------------------- end to end on the stub tree

def test_room_gate_end_to_end_writes_once(tree):
    tree.freeze_f1()
    tree.write_pass()
    with pytest.raises(reference.NotOpened):
        room_gate.run_room_gate()
    opening.open_kind("room")
    doc = room_gate.run_room_gate()
    r = doc["tasks"]["stub"]
    # the room sample is s01 to s06; under v0 the stub model answers the shipping fee on s06 only
    assert (r["unit"], r["n"], r["errors"]) == ("cells", 18, 1)
    assert r["passes"] is False                          # 1 of 18 < 0.10
    assert doc["natural_arm"] == {"stub": False} and doc["below_gate"] == ["stub"]
    path = room_gate.result_path()
    assert json.loads(path.read_text(encoding="utf-8"))["tasks"]["stub"]["errors"] == 1
    assert room_gate.natural_arm("stub") is False
    with pytest.raises(FileExistsError):
        room_gate.run_room_gate()


def test_room_gate_refuses_a_pass_changed_after_the_opening(tree):
    tree.freeze_f1()
    path = tree.write_pass()
    opening.open_kind("room")
    text = path.read_text(encoding="utf-8")
    assert '"24"' in text
    path.write_text(text.replace('"24"', '"25"'), encoding="utf-8")
    with pytest.raises(reference.NotOpened, match="not the one the room opening hashed"):
        room_gate.run_room_gate(write=False)


def test_room_gate_command(tree, capsys):
    tree.freeze_f1()
    tree.write_pass()
    assert score_all.main(["room-gate"]) == 1                # refused before the opening
    assert "refused" in capsys.readouterr().err
    opening.open_kind("room")
    assert score_all.main(["room-gate", "--print-only"]) == 0
    assert not room_gate.result_path().exists()
    assert score_all.main(["room-gate"]) == 0
    out = capsys.readouterr().out
    assert "stub: 1 of 18 cells wrong" in out and "no room at this model size" in out
    assert room_gate.result_path().exists()
    assert score_all.main(["room-gate"]) == 1                # written once


def test_score_and_compare_commands_after_an_opening(tree, monkeypatch):
    tree.freeze_f1()
    base = tree.write_pass()
    opening.open_kind("room")
    from conftest import STUB_GOLD
    fixed = {i: dict(STUB_GOLD[i]) for i in ROOM}
    other = tree.write_pass(run="CR", values=fixed)
    same = dict(fixed, s06=dict(fixed["s06"], price="5"))           # the second fold keeps the s06 fee
    other2 = tree.write_pass(run="CR2", values=same)
    assert other.name == other2.name                                 # one pass file name per run folder
    assert score_all.main(["score", str(base), "--task", "stub", "--kind", "room", "--label", "base"]) == 0
    res = json.loads((Path(config.RESULTS_DIR) / "scores" / "base.json").read_text(encoding="utf-8"))
    assert res["n"] == 6 and res["mean"] == pytest.approx(17 / 18)
    cmp = score_all.compare_files("stub", "room", base, [other, other2], resamples=200)
    assert sorted(cmp["folds"]) == [f"CR/passes/{other.name}", f"CR2/passes/{other.name}"]
    fold = cmp["folds"][f"CR/passes/{other.name}"]
    assert (fold["helped"], fold["hurt"], fold["unchanged"]) == (1, 0, 5)
    assert cmp["folds"][f"CR2/passes/{other.name}"]["helped"] == 0
    assert cmp["pooled"]["n"] == 6 and cmp["pooled"]["mean_diff"] == pytest.approx(1 / 36)   # both folds pooled
    assert cmp["pooled"]["helps"] is False                           # the second fold does not point the same way
    with pytest.raises(ValueError, match="twice"):
        score_all.compare_files("stub", "room", base, [other, other], resamples=50)
    assert score_all.main(["score", str(base), "--task", "stub", "--kind", "dev"]) == 1    # dev still closed


def test_fold_labels_are_file_names_when_unique(tmp_path):
    a, b = tmp_path / "x" / "f1.jsonl", tmp_path / "y" / "f2.jsonl"
    assert [score_all.fold_label(p, [a, b]) for p in (a, b)] == ["f1.jsonl", "f2.jsonl"]


# --------------------------------------------------------------------------- guards on what the gate reports

def test_items_without_a_scored_cell_are_counted_apart(tasks):
    r = room_gate.room_gate(tasks["e2e"], {("d00", "name"): "The Eagle"}, {"d00": {}})   # a gold row with no field
    assert r["items_without_scored_cell"] == 1 and r["call_errors_left_out"] == 0 and r["n"] == 0
    assert not r["decided"]


def test_gold_no_output_can_match_is_counted(tasks):
    outputs, gold = e2e_case(0)
    gold = {k: dict(v) for k, v in gold.items()}
    gold["d00"]["priceRange"] = ["pricey"]                             # off the choice list
    r = room_gate.room_gate(tasks["e2e"], outputs, gold)
    assert r["gold_unreadable"] == 1 and r["errors"] == 1
    cord_gold = {"r00": dict(CORD_GOLD, total=["fifty"])}
    cord_out = {("r00", f): v for f, v in CORD_RIGHT.items()}
    assert room_gate.room_gate(tasks["cord"], cord_out, cord_gold)["gold_unreadable"] == 1


def test_an_undecided_gate_is_never_written(tree):
    tree.freeze_f1()
    from conftest import STUB_GOLD
    tree.write_pass(values={i: {n: Error("timeout") for n in STUB_GOLD[i]} for i in ROOM})
    opening.open_kind("room")
    doc = room_gate.run_room_gate(write=False)
    r = doc["tasks"]["stub"]
    assert (r["n"], r["decided"], r["passes"], r["call_errors_left_out"]) == (0, False, False, 18)
    assert doc["undecided"] == ["stub"] and doc["below_gate"] == []   # not reported as "no room"
    with pytest.raises(ValueError, match="undecided"):
        room_gate.run_room_gate()
    assert not room_gate.result_path().exists()


def test_the_written_gate_covers_every_released_task(tree, monkeypatch):
    tree.freeze_f1()
    tree.write_pass()
    opening.open_kind("room")
    marker = reference.read_marker("room")
    marker["tasks"]["other"] = dict(marker["tasks"]["stub"])
    reference.marker_path("room").write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(ValueError, match="every released task"):
        room_gate.run_room_gate(["stub"])
    assert room_gate.run_room_gate(["stub"], write=False)["tasks"]["stub"]["n"] == 18
    assert not room_gate.result_path().exists()
