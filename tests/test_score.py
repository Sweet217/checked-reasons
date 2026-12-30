"""cr_eval.score: SQuAD normalization and EM/F1 on worked examples, e2e cells, cord numbers, banking77 labels."""
from __future__ import annotations

from pathlib import Path

import pytest

from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, Error
from cr_eval import score

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tasks(tmp_path_factory):
    empty = tmp_path_factory.mktemp("no_data")           # the specs only: no item is read
    return {t: JsonTask.load(t, tasks_dir=REPO / "tasks", data_dir=empty)
            for t in ("squad2", "e2e", "banking77", "cord")}


# --------------------------------------------------------------------------- SQuAD 2.0

@pytest.mark.parametrize("text, expect", [
    ("The  Quick, brown fox!", "quick brown fox"),
    ("An apple a day", "apple day"),
    ("theater and the anthem", "theater and anthem"),
    ("  in\tthe 10th\ncentury. ", "in 10th century"),
    ("U.S.A.", "usa"),
    ("", ""),
])
def test_normalize_answer(text, expect):
    assert score.normalize_answer(text) == expect


def test_squad_exact_match_and_f1_worked_examples():
    assert score.squad_em_f1("the Normans", ["Normans", "The Norman people"]) == (1.0, 1.0)
    # "in the 10th century" against "10th century": P 2/3, R 1, F1 0.8
    em, f1 = score.squad_em_f1("in the 10th century", ["10th century"])
    assert em == 0.0 and f1 == pytest.approx(0.8)
    # best over gold answers: the second gold gives P 2/3, R 2/5, F1 0.5; the max stays 0.8
    em, f1 = score.squad_em_f1("in the 10th century", ["10th century", "in the 10th and 11th centuries"])
    assert em == 0.0 and f1 == pytest.approx(0.8)
    assert score.squad_em_f1("Paris", ["London"]) == (0.0, 0.0)
    # repeated tokens count once per occurrence
    em, f1 = score.squad_em_f1("rome rome", ["rome"])
    assert f1 == pytest.approx(2 * 0.5 * 1 / 1.5)


def test_squad_unanswerable_is_right_only_when_empty():
    assert score.squad_em_f1("", []) == (1.0, 1.0)
    assert score.squad_em_f1("Paris", []) == (0.0, 0.0)
    # gold answers that normalize to nothing leave the question unanswerable
    assert score.squad_em_f1("", ["the", "."]) == (1.0, 1.0)
    # an empty answer to an answerable question is wrong
    assert score.squad_em_f1("", ["Paris"]) == (0.0, 0.0)


def test_squad_item_scores(tasks):
    t = tasks["squad2"]
    has = {"answers": ["10th century", "the 10th century"], "answer_starts": [0, 0], "is_impossible": False}
    none = {"answers": [], "answer_starts": [], "is_impossible": True}
    assert score.score_item(t, "q1", {"answer": "in the 10th century"}, has) == pytest.approx(0.8)
    assert score.score_cells(t, "q1", {"answer": "in the 10th century"}, has) == {"answer": False}
    assert score.score_cells(t, "q1", {"answer": "The 10th century."}, has) == {"answer": True}
    assert score.score_item(t, "q2", {"answer": ""}, none) == 1.0
    assert score.score_item(t, "q2", {"answer": "Paris"}, none) == 0.0
    assert score.score_item(t, "q1", {"answer": Error("timeout")}, has) == 0.0
    assert score.score_item(t, "q1", {"answer": BadFormat("x " * 40, "over 30 words")}, has) == 0.0
    assert score.has_answer(has) and not score.has_answer(none)


LONG_ANSWER = ("The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region "
               "in France, and they were descended from Norse raiders and pirates from Denmark, Iceland and Norway "
               "who swore fealty to the king.")


def test_squad2_answer_over_the_word_limit_gets_the_squad_f1_of_its_text(tasks):
    """The parser turns an answer over the spec's 30 words into a BadFormat, but SQuAD 2.0's metric has no length
    cut: such an answer is scored on its text. Every other BadFormat (and an Error) still scores 0."""
    from checked_reasons.task import parse_value
    t = tasks["squad2"]
    v = parse_value(LONG_ANSWER, t.field("answer"))
    assert isinstance(v, BadFormat) and v.witness.endswith("over the limit of 30")
    has = {"answers": ["Normans"], "answer_starts": [4], "is_impossible": False}
    em, f1 = score.squad_em_f1(LONG_ANSWER, ["Normans"])
    assert em == 0.0 and f1 == pytest.approx(2 / 37)        # 1 of 36 normalized tokens: P 1/36, R 1
    assert score.squad_scores({"answer": v}, has) == (em, f1)
    assert score.score_item(t, "q", {"answer": v}, has) == pytest.approx(f1)
    assert score.field_scores(t, {"q": {"answer": v}}, {"q": has}, "answer") == {"q": pytest.approx(f1)}
    assert score.cell_right(t, "answer", v, has) is False
    whole = {"answers": [LONG_ANSWER], "answer_starts": [0], "is_impossible": False}   # exact match on the text
    assert score.cell_right(t, "answer", v, whole) is True and score.score_item(t, "q", {"answer": v}, whole) == 1.0
    none = {"answers": [], "answer_starts": [], "is_impossible": True}
    assert score.squad_scores({"answer": v}, none) == (0.0, 0.0)
    other = BadFormat("Normans", "reply is not JSON")
    assert score.squad_scores({"answer": other}, has) == (0.0, 0.0) and not score.cell_right(t, "answer", other, has)
    res = score.score_run(t, score.read_rows([{"key": "q::answer", "value": {"bad_format": str(v),
                                                                            "witness": v.witness}}]), {"q": has})
    assert res["bad_format"] == 1 and res["mean"] == pytest.approx(f1)              # still counted as BadFormat
    assert res["fields"]["answer"]["filled"] == 1 and res["squad"]["all"]["f1"] == pytest.approx(f1)
    # the other tasks keep their rule: a value over its word limit is wrong even when its text is the gold
    e2e = tasks["e2e"]
    near = parse_value("The Riverside Inn by the old stone bridge", e2e.field("near"))
    assert score.over_word_limit(near)
    assert score.cell_right(e2e, "near", near, dict(E2E_GOLD, near=[str(near)])) is False


def test_squad_run_split_by_answerability(tasks):
    t = tasks["squad2"]
    gold = {"a": {"answers": ["Paris"], "answer_starts": [0], "is_impossible": False},
            "b": {"answers": [], "answer_starts": [], "is_impossible": True},
            "c": {"answers": [], "answer_starts": [], "is_impossible": True}}
    out = {"a": {"answer": "Paris"}, "b": {"answer": ""}, "c": {"answer": "Lyon"}}
    res = score.score_run(t, out, gold)
    assert res["n"] == 3 and res["mean"] == pytest.approx(2 / 3)
    assert res["squad"]["has_answer"] == {"n": 1, "em": 1.0, "f1": 1.0}
    assert res["squad"]["no_answer"]["n"] == 2 and res["squad"]["no_answer"]["em"] == 0.5
    f = res["fields"]["answer"]
    assert f["filled"] == 2 and f["gold_filled"] == 1 and f["precision"] == 0.5 and f["recall"] == 1.0


# --------------------------------------------------------------------------- e2e

E2E_GOLD = {"name": ["The Eagle"], "eatType": ["coffee shop"], "food": [], "priceRange": ["\u00a320-25"],
            "customerRating": ["high"], "area": ["city centre"], "familyFriendly": ["yes"], "near": ["Burger King"]}


def test_e2e_cells_all_right(tasks):
    t = tasks["e2e"]
    values = {"name": "the eagle", "eatType": "coffee shop", "food": "", "priceRange": "\u00a320-25",
              "customerRating": "High", "area": "city center", "familyFriendly": "yes", "near": "Burger King"}
    cells = score.score_cells(t, "devel-0001", values, E2E_GOLD)
    assert set(cells) == set(E2E_GOLD) and all(cells.values())
    assert score.score_item(t, "devel-0001", values, E2E_GOLD) == 1.0
    assert score.item_exact(t, "devel-0001", values, E2E_GOLD)


def test_e2e_cells_wrong_cases(tasks):
    t = tasks["e2e"]
    values = {"name": "The Eagle", "eatType": "coffee shop", "food": "Italian", "priceRange": "\u00a320-25",
              "customerRating": "high", "area": "riverside", "familyFriendly": "yes", "near": ""}
    cells = score.score_cells(t, "x", values, E2E_GOLD)
    assert cells["food"] is False          # filled where the record sets nothing
    assert cells["area"] is False          # another allowed value
    assert cells["near"] is False          # empty where the record sets a value
    assert score.score_item(t, "x", values, E2E_GOLD) == pytest.approx(5 / 8)
    assert not score.item_exact(t, "x", values, E2E_GOLD)


def test_e2e_names_are_case_folded_only(tasks):
    t = tasks["e2e"]
    assert score.cell_right(t, "name", "THE EAGLE", E2E_GOLD) is True
    assert score.cell_right(t, "name", "Eagle", E2E_GOLD) is False
    assert score.name_token_f1("Eagle", ["The Eagle"]) == pytest.approx(2 * 1 * 0.5 / 1.5)
    assert score.name_token_f1("", []) == 1.0 and score.name_token_f1("x", []) == 0.0


def test_e2e_record_with_two_values_is_right_on_either(tasks):
    t = tasks["e2e"]
    gold = dict(E2E_GOLD, eatType=["coffee shop", "restaurant"])
    assert score.cell_right(t, "eatType", "restaurant", gold) is True
    assert score.cell_right(t, "eatType", "coffee shop", gold) is True
    assert score.cell_right(t, "eatType", "pub", gold) is False


def test_off_list_label_is_wrong(tasks):
    e2e, b77 = tasks["e2e"], tasks["banking77"]
    assert score.cell_right(e2e, "priceRange", "expensive", dict(E2E_GOLD, priceRange=["high"])) is False
    gold = {"intent": "card_arrival"}
    assert score.cell_right(b77, "intent", "card_arrival", gold) is True
    assert score.cell_right(b77, "intent", "card arrival", gold) is False      # not a label of the list
    assert score.cell_right(b77, "intent", "card arrival status", gold) is False
    assert score.cell_right(b77, "intent", "card_delivery_estimate", gold) is False
    assert score.cell_right(b77, "intent", BadFormat("{", "reply is not JSON"), gold) is False
    assert score.cell_right(b77, "intent", Error("timeout"), gold) is False


def test_banking77_scores_intent_only_and_checks_evidence_without_gold(tasks):
    t = tasks["banking77"]
    gold = {"intent": "card_arrival"}
    values = {"intent": "card_arrival", "evidence": "my card has not arrived"}
    assert score.score_cells(t, "train-00001", values, gold) == {"intent": True}
    assert score.cell_right(t, "evidence", "anything", gold) is None
    assert score.score_item(t, "train-00001", values, gold) == 1.0
    msg = "Hi, my card has not arrived yet and it has been a week."
    assert score.evidence_found(t, msg, "my card has not arrived")
    assert not score.evidence_found(t, msg, "the card was stolen")
    assert not score.evidence_found(t, msg, "")
    assert not score.evidence_found(t, msg + " " + "word " * 30, ("word " * 25).strip())   # over 20 words


# --------------------------------------------------------------------------- cord

CORD_GOLD = {"subtotal": [], "service": [], "tax": ["4.545"], "total": ["50.000"], "cash": ["Rp 100.000"],
             "change": ["50,000"], "items": ["3"]}


def test_cord_numbers_compare_by_value_with_the_receipt_profile(tasks):
    t = tasks["cord"]
    values = {"subtotal": "", "service": "", "tax": "4545", "total": "50000", "cash": "100000", "change": "50000",
              "items": "3"}
    cells = score.score_cells(t, "train-001", values, CORD_GOLD)
    assert set(cells) == set(CORD_GOLD) and all(cells.values())


def test_cord_wrong_cases(tasks):
    t = tasks["cord"]
    assert score.cell_right(t, "total", "100000", CORD_GOLD) is False      # the cash, not the total
    assert score.cell_right(t, "subtotal", "45000", CORD_GOLD) is False    # filled where nothing is printed
    assert score.cell_right(t, "items", "", CORD_GOLD) is False            # empty where a count is printed
    assert score.cell_right(t, "total", BadFormat("fifty", "not a number"), CORD_GOLD) is False
    assert score.cell_right(t, "total", Error("timeout"), CORD_GOLD) is False


def test_cord_gold_with_several_values_is_right_on_any(tasks):
    t = tasks["cord"]
    gold = dict(CORD_GOLD, subtotal=["45.455", "45.000"])
    assert score.cell_right(t, "subtotal", "45000", gold) is True
    assert score.cell_right(t, "subtotal", "45455", gold) is True
    assert score.cell_right(t, "subtotal", "45", gold) is False


def test_outputs_are_read_as_canonical_numbers(tasks):
    # the parser writes "12.5"; with the receipt profile "12.500" would read 12500, so outputs are read by value
    t = tasks["cord"]
    assert score.cell_right(t, "tax", "12.5", dict(CORD_GOLD, tax=["12.5"])) is True
    assert score.cell_right(t, "tax", "12500", dict(CORD_GOLD, tax=["12.500"])) is True


# --------------------------------------------------------------------------- runs and encoded values

def test_score_run_reads_encoded_values_and_counts_unusable_ones(tasks):
    t = tasks["cord"]
    rows = [{"id": "a", "values": {"total": "50000", "tax": {"error": "timeout"}, "items": {"bad_format": "x",
                                                                                           "witness": "not a number"}}}]
    outputs = score.read_rows(rows)
    assert isinstance(outputs["a"]["tax"], Error) and isinstance(outputs["a"]["items"], BadFormat)
    res = score.score_run(t, outputs, {"a": CORD_GOLD})
    assert res["errors"] == 1 and res["bad_format"] == 1
    # total right; tax and items unusable; a field with no value at all scores as wrong, even where the gold is
    # empty (a parsed reply always holds every field, so a missing one means a broken file)
    assert res["items"]["a"] == pytest.approx(1 / 7)
    with pytest.raises(KeyError):
        score.score_run(t, outputs, {})
    with pytest.raises(ValueError):
        score.read_rows(rows + rows)


def test_read_rows_reads_the_per_cell_rows_of_held_out_outputs(tasks):
    """The held-out runs write one {"key": "item::field", "value"} row per cell (run_night._outputs_rows); they
    read to the same {item: {field: value}} as {"id", "values"} rows, encodings included."""
    cells = [{"key": "a::total", "value": "50000"}, {"key": "a::tax", "value": {"error": "timeout"}},
             {"key": "a::items", "value": {"bad_format": "x", "witness": "not a number"}},
             {"key": "b::total", "value": ""}]
    by_item = [{"id": "a", "values": {"total": "50000", "tax": {"error": "timeout"},
                                      "items": {"bad_format": "x", "witness": "not a number"}}},
               {"id": "b", "values": {"total": ""}}]
    out = score.read_rows(cells)
    assert out == score.read_rows(by_item) == {"a": {"total": "50000", "tax": "timeout", "items": "x"},
                                               "b": {"total": ""}}
    assert isinstance(out["a"]["tax"], Error) and isinstance(out["a"]["items"], BadFormat)
    assert out["a"]["items"].witness == "not a number"
    assert score.score_run(tasks["cord"], out, {"a": CORD_GOLD, "b": CORD_GOLD})["errors"] == 1
    with pytest.raises(ValueError, match="twice"):
        score.read_rows(cells + cells[:1])
    with pytest.raises(ValueError, match="both"):
        score.read_rows(cells + by_item[1:])
    with pytest.raises(ValueError, match="output key"):
        score.read_rows([{"key": "a-total", "value": "1"}])
    with pytest.raises(ValueError, match="no value"):                # not read as an empty output
        score.read_rows([{"key": "a::total"}])
    with pytest.raises(ValueError, match="neither"):
        score.read_rows([{"item": "a"}])


def test_score_run_reports_missing_values_and_gold_no_output_can_match(tasks):
    t = tasks["e2e"]
    gold = {"a": dict(E2E_GOLD, priceRange=["pricey"]), "b": E2E_GOLD}    # "pricey" is off the choice list
    out = {"a": {f: "" for f in E2E_GOLD}, "b": {"name": "The Eagle"}}
    res = score.score_run(t, out, gold)
    assert res["fields"]["priceRange"]["gold_unreadable"] == 1
    assert res["missing_values"] == 7 and res["fields"]["food"]["missing"] == 1
    assert score.gold_unreadable(tasks["cord"], "total", dict(CORD_GOLD, total=["fifty", "50.000"])) == 1
    assert score.gold_unreadable(tasks["squad2"], "answer", {"answers": [], "is_impossible": True}) == 0


def test_score_run_reports_the_banking77_evidence_found_rate(tasks):
    from checked_reasons.types import Item
    t = tasks["banking77"]
    msgs = {"m1": "Hi, my card has not arrived yet.", "m2": "How do I top up by card?"}
    items = {i: Item(id=i, parts={"text": m}, evidence_parts=("text",)) for i, m in msgs.items()}
    out = {"m1": {"intent": "card_arrival", "evidence": "my card has not arrived"},
           "m2": {"intent": "top_up_by_card_charge", "evidence": "the card was stolen"}}
    gold = {"m1": {"intent": "card_arrival"}, "m2": {"intent": "topping_up_by_card"}}
    res = score.score_run(t, out, gold, items=items)
    assert res["mean"] == 0.5 and set(res["fields"]) == {"intent"}
    assert res["evidence_found"] == {"n": 2, "found": 1, "rate": 0.5}
    assert "evidence_found" not in score.score_run(t, out, gold)       # no messages given, no rate


def test_field_scores_for_a_planted_cause(tasks):
    t = tasks["e2e"]
    outputs = {"a": {"near": "Burger King"}, "b": {"near": "riverside"}}
    gold = {"a": E2E_GOLD, "b": E2E_GOLD}
    assert score.field_scores(t, outputs, gold, "near") == {"a": 1.0, "b": 0.0}


def test_generic_rule_scores_any_task(stub_task):
    from conftest import STUB_GOLD
    g = STUB_GOLD["s06"]
    assert score.score_cells(stub_task, "s06", {"product": "linen apron", "status": "In Stock", "price": "18.0"},
                             g) == {"product": True, "status": True, "price": True}
    assert score.score_cells(stub_task, "s06", {"product": "Linen Apron", "status": "in stock", "price": "5"},
                             g)["price"] is False
    assert score.score_item(stub_task, "s10", {"product": "Classic Mug", "status": "sold out", "price": "12"},
                            STUB_GOLD["s10"]) == pytest.approx(2 / 3)
