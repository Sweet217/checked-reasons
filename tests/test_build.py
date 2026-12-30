"""The build scripts: items hold inputs only, ids are unique and free of "::", the receipt text is rebuilt from the
word annotations without reading any label, and each builder refuses data that does not have the expected shape.
Synthetic inputs throughout; the checks on the built files run only when data/ exists."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from checked_reasons import task as T

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_scripts_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


squad2 = _load("build_squad2")
e2e = _load("build_e2e")
banking77 = _load("build_banking77")
cord = _load("build_cord")


def _assert_inputs_only(items: list[dict], parts: tuple[str, ...]) -> None:
    assert T.check_item_rows(items, parts) == len(items)
    for row in items:
        assert set(row) <= set(T.ITEM_ROW_KEYS)
        assert not (set(row.get("meta", {})) & T.GOLD_LOOKING_KEYS)


# --------------------------------------------------------------------------- squad2

def _squad_file() -> dict:
    return {"version": "v2.0", "data": [
        {"title": "Rivers", "paragraphs": [
            {"context": "The Nile flows north into the Mediterranean Sea.", "qas": [
                {"id": "q1", "question": "Where does the Nile flow?", "is_impossible": False,
                 "answers": [{"text": "north into the Mediterranean Sea", "answer_start": 15}]},
                {"id": "q2", "question": "Who owns the Nile?", "is_impossible": True, "answers": [],
                 "plausible_answers": [{"text": "Nile", "answer_start": 4}]}]}]},
        {"title": "Lakes", "paragraphs": [
            {"context": "Lake Baikal is the deepest lake.", "qas": [
                {"id": "q3", "question": "Which lake is deepest?", "is_impossible": False,
                 "answers": [{"text": "Lake Baikal", "answer_start": 0}]}]}]}]}


def test_squad2_items_and_reference():
    items, ref = squad2.build(_squad_file(), expected=None)
    _assert_inputs_only(items, ("context", "question"))
    assert [r["id"] for r in items] == ["q1", "q2", "q3"]
    assert items[0]["parts"] == {"context": "The Nile flows north into the Mediterranean Sea.",
                                 "question": "Where does the Nile flow?"}
    assert items[2]["meta"] == {"article": "Lakes", "article_index": 1, "paragraph": 0}
    blob = json.dumps(items)
    assert "is_impossible" not in blob and "answer_start" not in blob and "plausible" not in blob
    assert ref[1] == {"id": "q2", "gold": {"answers": [], "answer_starts": [], "is_impossible": True}}
    assert ref[0]["gold"]["answers"] == ["north into the Mediterranean Sea"]


def test_squad2_refuses_inconsistent_or_unexpected_files():
    bad = _squad_file()
    bad["data"][0]["paragraphs"][0]["qas"][1]["is_impossible"] = False
    with pytest.raises(ValueError):
        squad2.build(bad, expected=None)
    with pytest.raises(ValueError):
        squad2.build(_squad_file())                   # the pinned file's counts
    with pytest.raises(ValueError):
        squad2.build(dict(_squad_file(), version="v1.1"), expected=squad2.EXPECTED)


# --------------------------------------------------------------------------- e2e

def test_e2e_parse_mr():
    gold = e2e.parse_mr("name[The Vaults], eatType[pub], priceRange[more than £30], customer rating[5 out of 5], "
                        "near[Café Adriatic]")
    assert gold == {"name": ["The Vaults"], "eatType": ["pub"], "food": [], "priceRange": ["more than £30"],
                    "customerRating": ["5 out of 5"], "area": [], "familyFriendly": [], "near": ["Café Adriatic"]}
    two = e2e.parse_mr("name[Aromi], eatType[coffee shop], eatType[restaurant], eatType[coffee shop]")
    assert two["eatType"] == ["coffee shop", "restaurant"]
    for bad in ("name[Aromi], rating[high]", "name[Aromi] eatType[pub]", "name[Aromi], eatType[]", "nonsense"):
        with pytest.raises(ValueError):
            e2e.parse_mr(bad)


def test_e2e_items_and_reference():
    tables = {"devel": [{"mr": "name[Aromi], area[riverside]", "ref": " Aromi is by the riverside. ",
                         "fixed": "0", "orig_mr": "name[Aromi]"}],
              "test": [{"mr": "name[Zizzi], food[Italian]", "ref": "Zizzi serves Italian food.", "fixed": "1",
                        "orig_mr": "name[Zizzi]"}]}
    items, ref = e2e.build(tables, expected=None)
    _assert_inputs_only(items, ("text",))
    assert items == [{"id": "devel-0000", "split": "devel", "parts": {"text": "Aromi is by the riverside."}},
                     {"id": "test-0000", "split": "test", "parts": {"text": "Zizzi serves Italian food."}}]
    assert "riverside]" not in json.dumps(items) and ref[1]["gold"]["food"] == ["Italian"]
    with pytest.raises(ValueError):
        e2e.build(tables)                              # the pinned files' row counts


def test_e2e_csv_columns(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("mr,ref\n\"name[A]\",A text.\n", encoding="utf-8")
    with pytest.raises(ValueError):
        e2e.read_csv(path)


# --------------------------------------------------------------------------- banking77

def _labels() -> list[str]:
    spec = json.loads((REPO / "tasks" / "banking77.json").read_text(encoding="utf-8"))
    return banking77.spec_labels(spec)


def test_banking77_label_list_must_match_the_spec():
    labels = _labels()
    banking77.check_categories(list(reversed(labels)), labels)            # order does not matter
    with pytest.raises(ValueError):
        banking77.check_categories([x if x != "Refund_not_showing_up" else "refund_not_showing_up"
                                    for x in labels], labels)              # the quirks are kept exactly
    with pytest.raises(ValueError):
        banking77.check_categories(labels[:-1], labels)
    with pytest.raises(ValueError):
        banking77.check_categories(labels + [labels[0]], labels)


def test_banking77_items_and_reference():
    labels = _labels()
    tables = {"train": [{"text": "Where is my card?", "category": "card_arrival"}],
              "test": [{"text": "Refund missing.", "category": "Refund_not_showing_up"}]}
    items, ref = banking77.build(tables, labels, expected=None)
    _assert_inputs_only(items, ("text",))
    assert [r["id"] for r in items] == ["train-00000", "test-0000"]
    assert "card_arrival" not in json.dumps(items)
    assert ref[1]["gold"] == {"intent": "Refund_not_showing_up"}
    with pytest.raises(ValueError):
        banking77.build({"train": [{"text": "x", "category": "not_a_label"}], "test": []}, labels, expected=None)


# --------------------------------------------------------------------------- cord

class Guarded(dict):
    """A dict that fails the test if a label key is read in any way."""

    FORBIDDEN = {"category", "is_key", "group_id", "sub_group_id", "gt_parse"}

    def __getitem__(self, key):
        assert key not in self.FORBIDDEN, f"read {key!r}"
        return super().__getitem__(key)

    def get(self, key, default=None):
        assert key not in self.FORBIDDEN, f"read {key!r}"
        return super().get(key, default)

    def __contains__(self, key):
        assert key not in self.FORBIDDEN, f"looked for {key!r}"
        return super().__contains__(key)

    def items(self):
        raise AssertionError("iterated over a whole annotation")

    def values(self):
        raise AssertionError("iterated over a whole annotation")


def _word(text: str, row: int, x: int, **extra) -> dict:
    return {"text": text, "row_id": row, "is_key": extra.pop("is_key", 0),
            "quad": {"x1": x, "x2": x + 10, "x3": x + 10, "x4": x, "y1": 0, "y2": 0, "y3": 5, "y4": 5}, **extra}


def _lines() -> list[dict]:
    return [
        {"words": [_word("TOTAL", 30, 5, is_key=1), _word("12.000", 30, 80)], "category": "total.total_price",
         "group_id": 9, "sub_group_id": 0},
        {"words": [_word("Tea", 10, 40), _word("2", 10, 5)], "category": "menu.nm", "group_id": 1,
         "sub_group_id": 0},
        {"words": [_word("6.000", 10, 90), _word("x", 10, 20)], "category": "menu.price", "group_id": 1,
         "sub_group_id": 0},
    ]


def _guard(lines: list[dict]) -> list[dict]:
    return [Guarded({**line, "words": [Guarded(w) for w in line["words"]]}) for line in lines]


def test_cord_receipt_text_reads_no_label():
    text = cord.receipt_text(_guard(_lines()))
    assert text == "2 x Tea 6.000\nTOTAL 12.000"     # rows in row id order, words by their left edge


def test_cord_receipt_text_ignores_label_values():
    a = _lines()
    b = _lines()
    for line in b:
        line["category"] = "void_menu.nm"
        line["group_id"] = 99
        for w in line["words"]:
            w["is_key"] = 1 - w["is_key"]
    c = [{"words": [{k: v for k, v in w.items() if k != "is_key"} for w in line["words"]]} for line in _lines()]
    assert cord.receipt_text(a) == cord.receipt_text(b) == cord.receipt_text(c)


def _receipt(row: int, split: str, parse: dict) -> dict:
    return {"split": split, "file": "f.parquet", "row": row,
            "ground_truth": json.dumps({"gt_parse": parse, "valid_line": _lines(), "meta": {}})}


def test_cord_items_and_gold():
    rows = [_receipt(0, "train", {"menu": [{"nm": "Tea"}], "sub_total": {"subtotal_price": "12.000",
                                                                         "tax_price": ["1.000", "200"]},
                                  "total": {"total_price": "12.000", "cashprice": "20.000"}}),
            _receipt(0, "test", {"subtotal": [{"service_price": "500"}, {"service_price": "100"}],
                                 "total": {"menuqty_cnt": "2"}}),
            _receipt(1, "test", {"menu": {"nm": "Tea"}})]
    items, ref = cord.build(rows, expected=None)
    _assert_inputs_only(items, ("receipt",))
    assert [r["id"] for r in items] == ["train-000", "test-000", "test-001"]
    assert items[0]["parts"]["receipt"] == "2 x Tea 6.000\nTOTAL 12.000"
    assert "menu.nm" not in json.dumps(items) and "gt_parse" not in json.dumps(items)
    assert ref[0]["gold"] == {"subtotal": ["12.000"], "service": [], "tax": ["1.000", "200"],
                              "total": ["12.000"], "cash": ["20.000"], "change": [], "items": []}
    assert ref[1]["gold"]["service"] == ["500", "100"] and ref[1]["gold"]["items"] == ["2"]
    assert all(v == [] for v in ref[2]["gold"].values())


def test_cord_subtotal_group_names_fail_loudly():
    with pytest.raises(ValueError):
        cord.build([_receipt(0, "train", {"sub-total": {"subtotal_price": "1"}})], expected=None)
    with pytest.raises(ValueError):
        cord.build([_receipt(0, "train", {"sub_total": {}, "subtotal": {}})], expected=None)
    with pytest.raises(ValueError):                       # no receipt names the group at all
        cord.build([_receipt(0, "train", {"total": {"total_price": "1"}})], expected=None)
    with pytest.raises(ValueError):
        cord.build([_receipt(0, "train", {"sub_total": {"subtotal_price": "1"}})])   # the pinned counts
    with pytest.raises(ValueError):
        cord.build([_receipt(1, "train", {"sub_total": {}})], expected=None)       # rows out of order


# --------------------------------------------------------------------------- shared write step

def test_write_refuses_a_planted_gold_key(tmp_path):
    items, ref = e2e.build({"devel": [{"mr": "name[A]", "ref": "A is a pub.", "fixed": "0", "orig_mr": ""}],
                            "test": []}, expected=None)
    items[0]["meta"] = {"mr": "name[A]"}
    with pytest.raises(ValueError):
        e2e.write(items, ref, data_dir=tmp_path / "data", reference_dir=tmp_path / "reference",
                  tasks_dir=REPO / "tasks")
    assert not (tmp_path / "data" / "e2e" / "items.jsonl").exists()


def test_write_checks_the_evidence_invariant_and_writes_both_files(tmp_path):
    items, ref = banking77.build({"train": [{"text": "Where is my card?", "category": "card_arrival"}],
                                  "test": []}, _labels(), expected=None)
    n = banking77.write(items, ref, data_dir=tmp_path / "data", reference_dir=tmp_path / "reference",
                        tasks_dir=REPO / "tasks")
    assert n == 1
    assert (tmp_path / "data" / "banking77" / "items.jsonl").exists()
    assert json.loads((tmp_path / "reference" / "banking77" / "reference.jsonl").read_text())["gold"] == {
        "intent": "card_arrival"}


# --------------------------------------------------------------------------- downloads (no network: file URLs)

fetch_data = _load("fetch_data")
fetch_cord = _load("fetch_cord")


def _source(tmp_path: Path, files: dict[str, bytes]) -> str:
    src = tmp_path / "source"
    src.mkdir()
    for name, data in files.items():
        (src / name).write_bytes(data)
    return src.as_uri() + "/"


def test_fetch_refuses_a_size_mismatch_and_leaves_no_file(tmp_path):
    base = _source(tmp_path, {"a.csv": b"x,y\n1,2\n"})
    dest = tmp_path / "out"
    dest.mkdir()
    digest = fetch_data.fetch(base + "a.csv", dest / "a.csv", 8)
    assert digest == fetch_data.sha256_file(dest / "a.csv")
    for wrong in (7, 9):
        with pytest.raises(RuntimeError):
            fetch_data.fetch(base + "a.csv", dest / f"b{wrong}.csv", wrong)
        assert not (dest / f"b{wrong}.csv").exists() and not (dest / f"b{wrong}.csv.partial").exists()


def test_fetch_run_writes_new_dirs_ledger_and_manifest_then_verifies(tmp_path, capsys):
    files = {"t.csv": b"text,category\nhi,card_arrival\n", "c.json": b"[]"}
    base = _source(tmp_path, files)
    d = fetch_data.Download("DX", "demo", "raw/demo", base, tuple((n, len(b)) for n, b in files.items()),
                            "CC BY 4.0")
    repo = tmp_path / "repo"
    assert fetch_data.run([d], repo) == 0
    ledger = fetch_data.read_ledger(repo / "data" / "RAW.sha256")
    assert set(ledger) == {"raw/demo/t.csv", "raw/demo/c.json"}
    assert ledger["raw/demo/t.csv"] == fetch_data.sha256_file(repo / "raw" / "demo" / "t.csv")
    manifest = json.loads((repo / "data" / "downloads.json").read_text(encoding="utf-8"))["downloads"]["DX"]
    assert [f["url"] for f in manifest["files"]] == [base + "t.csv", base + "c.json"]
    assert fetch_data.run([d], repo) == 0                     # the directory is not empty: nothing is fetched
    assert "skipped" in capsys.readouterr().out
    assert fetch_data.run([d], repo, verify=True) == 0
    (repo / "raw" / "demo" / "c.json").write_bytes(b"{}")      # same size, other bytes
    assert fetch_data.run([d], repo, verify=True) == 1


def test_downloads_are_pinned_to_commits():
    for d in fetch_data.DOWNLOADS:
        assert re.search(r"/[0-9a-f]{40}/", d.base), d.id
    assert re.search(r"/resolve/[0-9a-f]{40}/", fetch_cord.BASE)


def test_cord_column_read_stops_before_the_byte_limit():
    budget = fetch_cord.Budget(100)
    f = fetch_cord.RangeFile("http://127.0.0.1:9/never", 1000, budget)
    f._segments[(0, 50)] = bytes(range(50))
    assert f.fetch(10, 20) == bytes(range(10, 20)) and f.requests == 0      # served from a range already read
    f.seek(5)
    assert f.read(5) == bytes(range(5, 10)) and f.tell() == 10
    with pytest.raises(fetch_cord.BudgetExceeded):                         # refused before any request is sent
        f.fetch(100, 300)
    assert budget.used == 0 and f.requests == 0


# --------------------------------------------------------------------------- the built files (when present)

@pytest.mark.parametrize("task_id,count", [("squad2", 11_873), ("e2e", 8_992), ("banking77", 13_083),
                                           ("cord", 1_000)])
def test_built_items(task_id: str, count: int):
    path = REPO / "data" / task_id / "items.jsonl"
    if not path.exists():
        pytest.skip(f"data/{task_id} not built")
    spec = json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    _assert_inputs_only(rows, tuple(spec["parts"]))
    assert len(rows) == count
    assert all("::" not in r["id"] for r in rows) and len({r["id"] for r in rows}) == count
