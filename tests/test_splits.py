"""The split draw: seeded, disjoint, the sizes of the plan, and made from item metadata alone."""
from __future__ import annotations

import builtins
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

from checked_reasons import config

REPO = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_scripts_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ms = _load("make_splits")
SMALL = {"dev_pool": ("train",), "heldout_pool": ("test",), "smoke": 2, "room": 3, "fold": 4, "heldout": 5}


def _rows(n_train: int = 30, n_test: int = 12) -> list[dict]:
    rows = [{"id": f"train-{i:03d}", "split": "train", "parts": {"text": f"message {i}"}} for i in range(n_train)]
    rows += [{"id": f"test-{i:03d}", "split": "test", "parts": {"text": f"held message {i}"}} for i in range(n_test)]
    return rows


def _squad_rows(articles: int = 30, paragraphs: int = 12, questions: int = 3) -> list[dict]:
    rows = []
    for a in range(articles):
        for p in range(paragraphs):
            for q in range(questions):
                rows.append({"id": f"a{a}p{p}q{q}", "split": "dev",
                             "parts": {"context": f"text of {a}/{p}", "question": f"q{q}?"},
                             "meta": {"article": f"Article {a}", "article_index": a, "paragraph": p}})
    return rows


def test_rows_seeded_disjoint_and_sized():
    a = ms.draw_rows(_rows(), SMALL, 0)
    assert a == ms.draw_rows(_rows(), SMALL, 0)
    assert a != ms.draw_rows(_rows(), SMALL, 1)
    ms.check_disjoint(a)
    assert {k: len(v) for k, v in a.items()} == {"smoke": 2, "room": 3, "fold1": 4, "fold2": 4, "fold3": 4,
                                                 "heldout": 5}
    dev = {i for k in ("smoke", "room", "fold1", "fold2", "fold3") for i in a[k]}
    assert all(i.startswith("train-") for i in dev) and all(i.startswith("test-") for i in a["heldout"])


def test_rows_whole_heldout_pool_and_too_small_pools():
    whole = ms.draw_rows(_rows(), dict(SMALL, heldout=None), 0)
    assert sorted(whole["heldout"]) == [f"test-{i:03d}" for i in range(12)]
    with pytest.raises(ValueError):
        ms.draw_rows(_rows(n_train=10), SMALL, 0)
    with pytest.raises(ValueError):
        ms.draw_rows(_rows(n_test=3), SMALL, 0)


def test_check_disjoint_refuses_overlap():
    with pytest.raises(ValueError):
        ms.check_disjoint({"fold1": ["a", "b"], "heldout": ["b"]})


def test_squad2_by_article():
    plan = dict(ms.PLAN["squad2"], smoke=5, room=10, fold=20, heldout=100, articles_a=12)
    rows = _squad_rows()
    splits, articles = ms.draw_by_article(rows, plan, 0)
    assert (splits, articles) == ms.draw_by_article(rows, plan, 0)
    assert splits != ms.draw_by_article(rows, plan, 1)[0]
    ms.check_disjoint(splits)
    assert len(articles["A"]) == 12 and len(articles["B"]) == 18 and not set(articles["A"]) & set(articles["B"])
    assert sorted(articles["A"] + articles["B"]) == list(range(30))     # positions in the file, not titles
    meta = {r["id"]: r["meta"] for r in rows}
    used = [i for ids in splits.values() for i in ids]
    paragraphs = [(meta[i]["article"], meta[i]["paragraph"]) for i in used]
    assert len(paragraphs) == len(set(paragraphs))            # no two items share a passage
    for name, ids in splits.items():
        in_a = {meta[i]["article_index"] in articles["A"] for i in ids}
        assert in_a == ({False} if name == "heldout" else {True})


def _dev_sequence(splits: dict) -> list[str]:
    return [i for k in ("smoke", "room", "fold1", "fold2", "fold3") for i in splits[k]]


def test_a_dev_item_with_a_held_out_input_is_never_dealt():
    """A dev row whose text is also a held-out row's is dropped after the shuffle: it is in no split, the
    held-out draw is unchanged, and the dealt order is the order without it."""
    base = ms.draw_rows(_rows(), SMALL, 0, ("text",))
    base_seq = _dev_sequence(base)
    for k in range(30):
        rows = _rows()
        rows[k]["parts"]["text"] = "  held  message 3 "        # the text of test-003, spaced differently
        excluded: set[str] = set()
        got = ms.draw_rows(rows, SMALL, 0, ("text",), excluded)
        dup = f"train-{k:03d}"
        assert excluded == {dup}
        assert all(dup not in ids for ids in got.values())
        assert got["heldout"] == base["heldout"]
        seq = _dev_sequence(got)
        if dup in base_seq:
            assert seq[:-1] == [i for i in base_seq if i != dup]
        else:
            assert seq == base_seq
        ms.check_no_shared_input(rows, ("text",), got)
    rows = _rows()
    rows[3]["parts"]["text"] = "held message 3"
    ms.check_no_shared_input(rows, ("text",), {"fold1": ["train-004"], "heldout": ["test-003"]})
    with pytest.raises(ValueError):
        ms.check_no_shared_input(rows, ("text",), {"fold1": ["train-003"], "heldout": ["test-003"]})
    with pytest.raises(ValueError):
        ms.draw_rows(_rows(), dict(SMALL, heldout_pool=("train",)), 0)


def test_squad2_passage_shared_across_article_sets_is_never_dealt():
    plan = dict(ms.PLAN["squad2"], smoke=5, room=10, fold=20, heldout=100, articles_a=12)
    base, articles = ms.draw_by_article(_squad_rows(), plan, 0)
    rows = _squad_rows()
    b0 = articles["B"][0]
    for r in rows:                                   # every set-A passage repeats a set-B passage
        if r["meta"]["article_index"] in articles["A"]:
            r["parts"]["context"] = f"text of {b0}/{r['meta']['paragraph']}"
    with pytest.raises(ValueError):                  # nothing is left to deal
        ms.draw_by_article(rows, plan, 0)
    rows = _squad_rows()
    a0 = articles["A"][0]
    for r in rows:
        if r["meta"]["article_index"] == a0:
            r["parts"]["context"] = f"text of {b0}/{r['meta']['paragraph']}"
    excluded: set[str] = set()
    got, _ = ms.draw_by_article(rows, plan, 0, ("context",), excluded)
    assert excluded and all(i.startswith(f"a{a0}p") for i in excluded)
    assert all(not ids or not set(ids) & excluded for ids in got.values())
    assert got["heldout"] == base["heldout"]


def test_long_inputs_counted_without_gold():
    rows = _rows()
    rows[0]["parts"]["text"] = "x" * (config.WHOLE_INPUT_MAX_CHARS + 1)
    splits = {"a": ["train-000", "train-001"], "b": ["train-002"]}
    assert ms.long_inputs(rows, ("text",), splits) == {"threshold_chars": config.WHOLE_INPUT_MAX_CHARS,
                                                         "a": 1, "b": 0}


def test_make_task_reads_no_reference(tmp_path, monkeypatch):
    """The draw opens the items file and the spec, never anything under reference/ (both open() and the Path
    readers, which go through io.open, are watched)."""
    data_dir = tmp_path / "data"
    (data_dir / "banking77").mkdir(parents=True)
    (tmp_path / "reference" / "banking77").mkdir(parents=True)
    rows = [{"id": f"train-{i:05d}", "split": "train", "parts": {"text": f"message {i}"}} for i in range(300)]
    rows += [{"id": f"test-{i:04d}", "split": "test", "parts": {"text": f"text {i}"}} for i in range(450)]
    (data_dir / "banking77" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                         encoding="utf-8")
    opened: list[str] = []
    real_open = io.open

    def guarded(file, *a, **kw):
        opened.append(str(file))
        assert "reference" not in Path(str(file)).parts, f"opened {file}"
        return real_open(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    entry = ms.make_task("banking77", data_dir, REPO / "tasks", 0)
    assert entry["sizes"] == {"smoke": 10, "room": 40, "fold1": 60, "fold2": 60, "fold3": 60, "heldout": 400}
    assert any(p.endswith("items.jsonl") for p in opened)
    assert any(p.endswith("banking77.json") for p in opened)          # Path.read_text was seen too
    assert set(entry) >= {"items_sha256", "splits", "sizes", "long_inputs", "pools", "seed",
                          "same_input_excluded"}


def test_main_refuses_to_change_frozen_splits(tmp_path):
    data_dir = tmp_path / "data"
    (data_dir / "banking77").mkdir(parents=True)
    rows = [{"id": f"train-{i:05d}", "split": "train", "parts": {"text": f"m {i}"}} for i in range(300)]
    rows += [{"id": f"test-{i:04d}", "split": "test", "parts": {"text": f"t {i}"}} for i in range(450)]
    (data_dir / "banking77" / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                                         encoding="utf-8")
    args = ["--tasks", "banking77", "--data-dir", str(data_dir)]
    assert ms.main(args) == 0
    assert ms.main(args + ["--check"]) == 0
    first = (data_dir / "splits.json").read_text(encoding="utf-8")
    with config.override({"SEED": 7}):
        assert ms.main(args) == 1                              # a different draw never overwrites silently
        assert ms.main(args + ["--check"]) == 1
    assert (data_dir / "splits.json").read_text(encoding="utf-8") == first


# --------------------------------------------------------------------------- the real splits (when built)

def test_real_splits_match_the_plan():
    path = REPO / "data" / "splits.json"
    if not path.exists():
        pytest.skip("data/splits.json not made")
    if not all((REPO / "data" / t / "items.jsonl").exists() for t in ("squad2", "e2e", "banking77", "cord")):
        pytest.skip("data not built")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["seed"] == config.SEED == 0
    for task_id, plan in ms.PLAN.items():
        entry = data["tasks"][task_id]
        sizes = entry["sizes"]
        assert sizes["smoke"] == plan["smoke"] and sizes["room"] == plan["room"]
        assert sizes["fold1"] == sizes["fold2"] == sizes["fold3"] == plan["fold"]
        assert sizes["heldout"] == (plan["heldout"] or 200)
        ms.check_disjoint(entry["splits"])
        items = REPO / "data" / task_id / "items.jsonl"
        assert ms.sha256_file(items) == entry["items_sha256"]
        rows = {json.loads(line)["id"]: json.loads(line) for line in items.read_text(encoding="utf-8").splitlines()}
        for name, ids in entry["splits"].items():
            pools = plan["heldout_pool"] if name == "heldout" else plan["dev_pool"]
            assert all(rows[i]["split"] in pools for i in ids)
        spec = json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))
        ms.check_no_shared_input(list(rows.values()), spec["evidence_parts"], entry["splits"])
        assert not set(entry["same_input_excluded"]) & {i for ids in entry["splits"].values() for i in ids}
        if task_id == "squad2":
            assert all(isinstance(a, int) for a in entry["articles"]["A"] + entry["articles"]["B"])
    assert ms.make_all(list(ms.TASKS), REPO / "data", REPO / "tasks", 0)["tasks"] == data["tasks"]
