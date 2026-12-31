"""Study v3's splits: fresh banking77 and e2e folds and held-out items against v1's and v2's splits (by id and by
input), cord's folds copied from v2 and its held-out split from the receipts no earlier split used, the effect
split of v1 ids that no v3 dev fold or held-out split shares, written once, and the near-duplicate list of the
cord held-out receipts (scripts/neardup_v3.py).

Every test here passes with CR_STUDY unset, v2 or v3: the draw takes its study from --study, and the checks of the
real command run in a child process with CR_STUDY=v3. No test reads gold: the draw and the near-duplicate list read
inputs and ids only, and the tests on synthetic trees watch every file they open.
"""
from __future__ import annotations

import builtins
import io
import json
import os
import shutil
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from checked_reasons import config

from eval_tree import REPO, load_script, sha256

ms = load_script("make_splits")
ndp = load_script("neardup_v3")
freeze = load_script("freeze")

SIZES = {"e2e": {"smoke": 10, "effect": 74, "fold1": 72, "fold2": 72, "heldout": 400},
         "banking77": {"smoke": 10, "effect": 110, "fold1": 120, "fold2": 120, "heldout": 600},
         "cord": {"smoke": 10, "effect": 74, "fold1": 72, "fold2": 72, "heldout": 84}}
REAL = REPO / "data" / "splits_v3.json"
EARLIER = {"v1": REPO / "data" / "splits.json", "v2": REPO / "data" / "splits_v2.json"}


def _guard_reference(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Watch open() and io.open (the Path readers): any file under a reference folder fails the test."""
    opened: list[str] = []
    real_open = io.open

    def guarded(file, *a, **kw):
        opened.append(str(file))
        assert "reference" not in Path(str(file)).parts, f"opened {file}"
        return real_open(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    return opened


def _child(study: str | None, args: list[str]) -> subprocess.CompletedProcess:
    """Run a command in a fresh interpreter whose CR_STUDY is `study` (None: unset), from the repository."""
    env = {k: v for k, v in os.environ.items() if k != "CR_STUDY"}
    if study is not None:
        env["CR_STUDY"] = study
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-I", "-B", *args], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=300)


# --------------------------------------------------------------------------- the plan

def test_v3_plan_is_v2s_sizes_on_the_studys_tasks():
    assert ms.V3_TASKS == config.study_settings("v3")["STUDY_TASKS"] == ("e2e", "banking77", "cord")
    assert set(ms.V3_PLAN) == set(ms.V3_TASKS) and "squad2" not in ms.V3_PLAN
    assert ms.V3_EARLIER == ("v1", "v2")
    assert ms.V3_SPLITS == ("smoke", "effect", "fold1", "fold2", "heldout")
    for t in ("e2e", "banking77"):
        assert {k: ms.V3_PLAN[t][k] for k in ("dev_pool", "heldout_pool", "fold", "heldout")} == ms.V2_PLAN[t]
    assert ms.V3_PLAN["cord"]["folds_from"] == "v2" and ms.V3_PLAN["cord"]["heldout"] is None
    assert ms.EFFECT_FROM == ("smoke", "room", "fold3")


# --------------------------------------------------------------------------- the draw (synthetic)

def _rows_two_pools() -> list[dict]:
    rows = [{"id": f"d{i:03d}", "split": "devel", "parts": {"text": f"dev text {i}"}} for i in range(80)]
    rows += [{"id": f"t{i:03d}", "split": "test", "parts": {"text": f"test text {i}"}} for i in range(60)]
    rows.append({"id": "d900", "split": "devel", "parts": {"text": "dev  text 1"}})       # a v1 item's input
    rows.append({"id": "t900", "split": "test", "parts": {"text": "test text 10"}})       # a v2 item's input
    return rows


def test_two_pools_draw_is_v2s_draw_against_both_earlier_studies():
    rows = _rows_two_pools()
    used_by = {"v1": {"d000", "d001", "t000"}, "v2": {"d000", "d010", "d011", "t010", "t011"}}
    plan = {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 10, "heldout": 20}
    excluded: set[str] = set()
    splits, record = ms.draw_rows_v3(rows, plan, 3, used_by, ["text"], excluded, folds=2)
    union = used_by["v1"] | used_by["v2"]
    assert splits == ms.draw_rows_v2(rows, plan, 3, union, ["text"], set(), folds=2)[0]
    every = {i for ids in splits.values() for i in ids}
    assert not every & (union | {"d900", "t900"})
    assert [len(splits[k]) for k in ("fold1", "fold2", "heldout")] == [10, 10, 20]
    assert record["studies"] == ["v1", "v2"]
    assert record["pools"]["devel"] == {"pool": 81, "in_v1_split": 2, "in_v2_split": 3, "in_an_earlier_split": 4,
                                        "same_input_as_earlier": 1, "free": 76}
    assert record["pools"]["test"] == {"pool": 61, "in_v1_split": 1, "in_v2_split": 2, "in_an_earlier_split": 3,
                                       "same_input_as_earlier": 1, "free": 57}
    assert record["same_input_as_earlier"] == ["d900", "t900"]
    assert ms.draw_rows_v3(rows, plan, 3, used_by, ["text"], set(), folds=2)[0] == splits
    assert ms.draw_rows_v3(rows, plan, 2, used_by, ["text"], set(), folds=2)[0] != splits


def test_cord_copies_the_folds_and_holds_out_every_fresh_receipt_once():
    rows = [{"id": f"r{i:03d}", "split": "train", "parts": {"receipt": f"receipt {i}"}} for i in range(60)]
    rows[41]["parts"]["receipt"] = "receipt  40"             # repeats r040, a fresh receipt
    rows[45]["parts"]["receipt"] = "receipt 21"              # repeats r021, a v2 held-out receipt
    v2_entry = {"splits": {"smoke": ["r000"], "fold1": ["r010", "r011"], "fold2": ["r012", "r013"],
                           "heldout": ["r020", "r021"]}}
    used_by = {"v1": {"r000", "r001", "r002"}, "v2": ms.v1_ids(v2_entry)}
    plan = {"dev_pool": ("train",), "heldout_pool": ("train",), "folds_from": "v2", "heldout": None}
    splits, record, repeated = ms.draw_cord_v3(rows, plan, 3, used_by, ["receipt"], v2_entry)
    assert splits["fold1"] == ["r010", "r011"] and splits["fold2"] == ["r012", "r013"]
    fresh = [f"r{i:03d}" for i in range(60) if i not in (0, 1, 2, 10, 11, 12, 13, 20, 21, 41, 45)]
    assert sorted(splits["heldout"]) == fresh and splits["heldout"] != fresh          # all of them, shuffled
    assert repeated == ["r041"]                                                      # the first copy is kept
    assert record["pools"]["train"]["same_input_as_earlier"] == 1 and record["same_input_as_earlier"] == ["r045"]
    assert record["pools"]["train"]["free"] == len(fresh) + 1
    assert ms.draw_cord_v3(rows, plan, 3, used_by, ["receipt"], v2_entry)[0] == splits
    cut, _, _ = ms.draw_cord_v3(rows, {**plan, "heldout": 5}, 3, used_by, ["receipt"], v2_entry)
    assert cut["heldout"] == splits["heldout"][:5]
    with pytest.raises(ValueError, match="distinct inputs"):
        ms.draw_cord_v3(rows, {**plan, "heldout": 500}, 3, used_by, ["receipt"], v2_entry)
    with pytest.raises(ValueError, match="no fold2"):
        ms.draw_cord_v3(rows, plan, 3, used_by, ["receipt"], {"splits": {"fold1": ["r010"]}})
    with pytest.raises(ValueError, match="same"):
        ms.draw_cord_v3(rows, {**plan, "heldout_pool": ("test",)}, 3, used_by, ["receipt"], v2_entry)


def test_effect_is_v1s_smoke_room_and_fold3_in_order():
    v1 = {"splits": {"smoke": ["a", "b"], "room": ["c"], "fold1": ["x"], "fold3": ["d", "e"], "heldout": ["h"]}}
    assert ms.draw_effect_v3(v1) == ["a", "b", "c", "d", "e"]
    with pytest.raises(ValueError, match="room"):
        ms.draw_effect_v3({"splits": {"smoke": ["a"], "fold3": ["d"]}})
    with pytest.raises(ValueError, match="overlap"):
        ms.draw_effect_v3({"splits": {"smoke": ["a"], "room": ["a"], "fold3": []}})


def test_check_fresh_v3_refuses_items_and_inputs_of_both_earlier_studies():
    rows = _rows_two_pools()
    earlier = {"v1": {"splits": {"smoke": ["d000"], "fold1": ["d001"]}},
               "v2": {"splits": {"smoke": ["d000"], "fold1": ["d010"], "heldout": ["t010"]}}}
    ms.check_fresh_v3(rows, ["text"], {"smoke": ["d000"], "effect": ["d000", "d001"], "fold1": ["d020"]}, earlier)
    for split, ids, what in (("fold1", ["d001"], "v1 split items"), ("heldout", ["t010"], "v2 split items"),
                             ("fold2", ["d900"], "input with a v1"), ("heldout", ["t900"], "input with a v2")):
        with pytest.raises(ValueError, match=what):
            ms.check_fresh_v3(rows, ["text"], {split: ids}, earlier)
    ms.check_fresh_v3(rows, ["text"], {"fold1": ["d010"]}, earlier, {"fold1": "v2"})   # copied from v2
    with pytest.raises(ValueError, match="v1 split items"):
        ms.check_fresh_v3(rows, ["text"], {"fold1": ["d001"]}, earlier, {"fold1": "v2"})


def test_check_effect_apart_refuses_a_shared_id_or_input():
    rows = _rows_two_pools()
    ms.check_effect_apart(rows, ["text"], {"smoke": ["d000"], "effect": ["d000", "d001"], "fold1": ["d002"],
                                           "heldout": ["t002"]})
    with pytest.raises(ValueError, match="holds effect items"):
        ms.check_effect_apart(rows, ["text"], {"effect": ["d001"], "fold2": ["d001"]})
    with pytest.raises(ValueError, match="input with an effect item"):
        ms.check_effect_apart(rows, ["text"], {"effect": ["d001"], "heldout": ["d900"]})


# --------------------------------------------------------------------------- main_v3 (a synthetic tree)

def _tree_v3(root: Path) -> tuple[Path, Path]:
    """A two-task tree (e2e's and cord's specs, synthetic inputs) with v1's and v2's splits files."""
    data, tasks = root / "data", root / "tasks"
    tasks.mkdir(parents=True)
    for t in ("e2e", "cord"):
        (data / t).mkdir(parents=True)
        shutil.copy2(REPO / "tasks" / f"{t}.json", tasks / f"{t}.json")
    e2e = [{"id": f"d{i:03d}", "split": "devel", "parts": {"text": f"dev {i}"}} for i in range(100)]
    e2e += [{"id": f"t{i:03d}", "split": "test", "parts": {"text": f"test {i}"}} for i in range(80)]
    e2e[90]["parts"]["text"] = "dev 1"                           # a v1 smoke item's input
    e2e[100 + 70]["parts"]["text"] = "test 15"                   # a v2 held-out item's input
    cord = [{"id": f"r{i:03d}", "split": "train", "parts": {"receipt": f"receipt {i}"}} for i in range(120)]
    cord += [{"id": f"v{i:03d}", "split": "validation", "parts": {"receipt": f"held {i}"}} for i in range(5)]
    cord[51]["parts"]["receipt"] = "receipt 50"                  # repeats a fresh receipt
    cord[60]["parts"]["receipt"] = "receipt 20"                  # repeats a v2 held-out receipt
    for t, rows in (("e2e", e2e), ("cord", cord)):
        (data / t / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    digest = {t: ms.sha256_file(data / t / "items.jsonl") for t in ("e2e", "cord")}
    v1 = {"seed": 0, "splits": list(ms.SPLITS), "tasks": {
        "e2e": {"items_sha256": digest["e2e"], "splits": {
            "smoke": ["d000", "d001"], "room": ["d002", "d003"], "fold1": ["d004"], "fold2": ["d005"],
            "fold3": ["d006", "d007"], "heldout": ["t000", "t001"]}},
        "cord": {"items_sha256": digest["cord"], "splits": {
            "smoke": ["r000", "r001"], "room": ["r002"], "fold1": ["r003"], "fold2": ["r004"], "fold3": ["r005"],
            "heldout": [f"v{i:03d}" for i in range(5)]}}}}
    (data / "splits.json").write_text(json.dumps(v1, indent=1) + "\n", encoding="utf-8")
    v2 = {"study": "v2", "seed": 2, "splits": list(ms.V2_SPLITS),
          "v1_splits": {"file": "data/splits.json", "sha256": ms.sha256_file(data / "splits.json")}, "tasks": {
              "e2e": {"items_sha256": digest["e2e"], "splits": {
                  "smoke": ["d000", "d001"], "fold1": [f"d{i:03d}" for i in range(10, 15)],
                  "fold2": [f"d{i:03d}" for i in range(15, 20)], "heldout": [f"t{i:03d}" for i in range(10, 20)]}},
              "cord": {"items_sha256": digest["cord"], "splits": {
                  "smoke": ["r000", "r001"], "fold1": [f"r{i:03d}" for i in range(10, 15)],
                  "fold2": [f"r{i:03d}" for i in range(15, 20)], "heldout": [f"r{i:03d}" for i in range(20, 40)]}}}}
    (data / "splits_v2.json").write_text(json.dumps(v2, indent=1) + "\n", encoding="utf-8")
    return data, tasks


SMALL_PLAN = {"e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 20, "heldout": 30},
              "cord": {"dev_pool": ("train",), "heldout_pool": ("train",), "folds_from": "v2", "heldout": None}}


def _small(monkeypatch: pytest.MonkeyPatch, plan: dict | None = None) -> None:
    monkeypatch.setattr(ms, "V3_TASKS", ("e2e", "cord"))
    monkeypatch.setattr(ms, "V3_PLAN", plan or SMALL_PLAN)


def test_main_v3_writes_once_and_checks(tmp_path, monkeypatch):
    data, tasks = _tree_v3(tmp_path)
    _small(monkeypatch)
    before = {p: p.read_bytes() for p in (data / "splits.json", data / "splits_v2.json")}
    args = ["--study", "v3", "--data-dir", str(data), "--tasks-dir", str(tasks)]
    assert ms.main(args + ["--check"]) == 1                        # nothing to check yet
    assert ms.main(args + ["--tasks", "e2e"]) == 2                 # written once, for every task
    assert ms.main(args) == 0
    out = data / "splits_v3.json"
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["study"] == "v3" and doc["seed"] == config.study_settings("v3")["SPLIT_SEED"] == 3
    assert doc["splits"] == ["smoke", "effect", "fold1", "fold2", "heldout"]
    assert doc["v1_splits"] == {"file": "data/splits.json", "sha256": sha256(data / "splits.json")}
    assert doc["v2_splits"] == {"file": "data/splits_v2.json", "sha256": sha256(data / "splits_v2.json")}
    e2e, cord = doc["tasks"]["e2e"], doc["tasks"]["cord"]
    assert e2e["sizes"] == {"smoke": 2, "effect": 6, "fold1": 20, "fold2": 20, "heldout": 30}
    assert e2e["splits"]["effect"] == ["d000", "d001", "d002", "d003", "d006", "d007"]
    assert e2e["sources"]["fold1"] == ["fresh"] and e2e["sources"]["effect"] == ["v1.smoke", "v1.room", "v1.fold3"]
    used_e2e = ({f"d{i:03d}" for i in list(range(8)) + list(range(10, 20))} | {"t000", "t001"}
                | {f"t{i:03d}" for i in range(10, 20)} | {"d090", "t070"})
    assert not used_e2e & {i for k in ("fold1", "fold2", "heldout") for i in e2e["splits"][k]}
    assert cord["splits"]["fold1"] == [f"r{i:03d}" for i in range(10, 15)]
    assert cord["sources"]["fold2"] == ["v2.fold2"] and cord["sources"]["heldout"] == ["fresh"]
    assert cord["repeated_input_excluded"] == ["r051"]
    held = set(cord["splits"]["heldout"])
    assert held == {f"r{i:03d}" for i in range(6, 120)} - {f"r{i:03d}" for i in range(10, 40)} - {"r051", "r060"}
    assert cord["sizes"]["heldout"] == len(held) == 114 - 30 - 2
    first = out.read_text(encoding="utf-8")
    assert ms.main(args + ["--check"]) == 0
    assert ms.main(args + ["--check", "--tasks", "cord"]) == 0
    assert ms.main(args) == 0                                      # the same draw: left as it is
    assert ms.main(args + ["--force"]) == 2                        # never overwritten
    _small(monkeypatch, {**SMALL_PLAN, "e2e": {**SMALL_PLAN["e2e"], "fold": 21}})
    assert ms.main(args) == 1 and ms.main(args + ["--check"]) == 1
    assert out.read_text(encoding="utf-8") == first
    assert {p: p.read_bytes() for p in before} == before


def test_main_v3_refuses_unknown_tasks_missing_files_and_other_items(tmp_path, monkeypatch):
    data, tasks = _tree_v3(tmp_path)
    _small(monkeypatch)
    args = ["--study", "v3", "--data-dir", str(data), "--tasks-dir", str(tasks)]
    assert ms.main(args + ["--tasks", "squad2"]) == 2
    doc = json.loads((data / "splits_v2.json").read_text(encoding="utf-8"))
    doc["v1_splits"]["sha256"] = "0" * 64
    (data / "splits_v2.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="drawn against another"):
        ms.main(args)
    doc["v1_splits"]["sha256"] = ms.sha256_file(data / "splits.json")
    doc["tasks"]["cord"]["items_sha256"] = "0" * 64
    (data / "splits_v2.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="not the items file v2's"):
        ms.main(args)
    (data / "splits_v2.json").unlink()
    assert ms.main(args) == 1
    assert not (data / "splits_v3.json").exists()


def test_v3_draw_reads_no_reference(tmp_path, monkeypatch):
    data, tasks = _tree_v3(tmp_path)
    (tmp_path / "reference" / "cord").mkdir(parents=True)
    _small(monkeypatch)
    opened = _guard_reference(monkeypatch)
    doc = ms.make_all_v3(["e2e", "cord"], data, tasks, 3,
                         {"v1": data / "splits.json", "v2": data / "splits_v2.json"})
    assert doc["tasks"]["cord"]["sizes"]["heldout"] == 82
    assert any(p.endswith("items.jsonl") for p in opened)


# --------------------------------------------------------------------------- the real v3 splits (when built)

def _need_real() -> None:
    if not REAL.exists() or not all(p.exists() for p in EARLIER.values()):
        pytest.skip("data/splits_v3.json not made")
    if not all((REPO / "data" / t / "items.jsonl").exists() for t in ms.V3_TASKS):
        pytest.skip("data not built")


def _rows(task_id: str) -> list[dict]:
    path = REPO / "data" / task_id / "items.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _spec(task_id: str) -> dict:
    return json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))


def test_real_v3_splits_match_the_plan_and_are_fresh():
    _need_real()
    doc = json.loads(REAL.read_text(encoding="utf-8"))
    v1, v2 = (json.loads(p.read_text(encoding="utf-8")) for p in EARLIER.values())
    assert doc["study"] == "v3" and doc["seed"] == 3 and doc["splits"] == list(ms.V3_SPLITS)
    assert list(doc["tasks"]) == list(ms.V3_TASKS)
    for s, p in EARLIER.items():
        assert doc[f"{s}_splits"] == {"file": f"data/{p.name}", "sha256": ms.sha256_file(p)}
    for task_id, sizes in SIZES.items():
        entry, e1, e2 = doc["tasks"][task_id], v1["tasks"][task_id], v2["tasks"][task_id]
        assert entry["sizes"] == sizes
        assert {k: len(v) for k, v in entry["splits"].items()} == sizes
        assert entry["splits"]["smoke"] == e1["splits"]["smoke"]
        assert entry["splits"]["effect"] == [i for k in ms.EFFECT_FROM for i in e1["splits"][k]]
        items = REPO / "data" / task_id / "items.jsonl"
        assert ms.sha256_file(items) == entry["items_sha256"] == e1["items_sha256"] == e2["items_sha256"]
        rows, ep = _rows(task_id), _spec(task_id)["evidence_parts"]
        ms.check_disjoint({k: v for k, v in entry["splits"].items() if k != "effect"})
        ms.check_no_shared_input(rows, ep, entry["splits"])
        copied = {k: "v2" for k in ("fold1", "fold2")} if task_id == "cord" else {}
        ms.check_fresh_v3(rows, ep, entry["splits"], {"v1": e1, "v2": e2}, copied)
        plan, by_id = ms.V3_PLAN[task_id], {r["id"]: r for r in rows}
        for name in ("fold1", "fold2", "heldout"):
            pools = plan["heldout_pool"] if name == "heldout" else plan["dev_pool"]
            assert all(by_id[i]["split"] in pools for i in entry["splits"][name])
        used = ms.v1_ids(e1) | ms.v1_ids(e2)
        assert not used & set(entry["splits"]["heldout"])
        if task_id == "cord":
            assert entry["splits"]["fold1"] == e2["splits"]["fold1"]
            assert entry["splits"]["fold2"] == e2["splits"]["fold2"]
        else:
            assert not used & {i for k in ("fold1", "fold2") for i in entry["splits"][k]}


def test_real_effect_ids_are_apart_from_the_v3_folds_and_held_out():
    _need_real()
    doc = json.loads(REAL.read_text(encoding="utf-8"))
    for task_id in ms.V3_TASKS:
        splits = doc["tasks"][task_id]["splits"]
        effect = set(splits["effect"])
        assert set(splits["smoke"]) <= effect and len(effect) == len(splits["effect"])
        for name in ("fold1", "fold2", "heldout"):
            assert not effect & set(splits[name]), (task_id, name)
        ms.check_effect_apart(_rows(task_id), _spec(task_id)["evidence_parts"], splits)


def test_real_cord_held_out_is_every_unused_receipt_once():
    _need_real()
    doc = json.loads(REAL.read_text(encoding="utf-8"))
    v1, v2 = (json.loads(p.read_text(encoding="utf-8")) for p in EARLIER.values())
    rows, ep = _rows("cord"), _spec("cord")["evidence_parts"]
    used_by = {"v1": ms.v1_ids(v1["tasks"]["cord"]), "v2": ms.v1_ids(v2["tasks"]["cord"])}
    fresh, _ = ms.free_rows_v3(rows, ("train",), used_by, ep)
    entry = doc["tasks"]["cord"]
    text = {r["id"]: ms.evidence_text(r, ep) for r in rows}
    held = entry["splits"]["heldout"]
    assert len(fresh) == 85 and len(held) == 84
    assert set(held) | set(entry["repeated_input_excluded"]) == {r["id"] for r in fresh}
    assert len({text[i] for i in held}) == 84
    assert all(text[i] in {text[h] for h in held} for i in entry["repeated_input_excluded"])
    assert entry["sources"] == {"smoke": ["v1.smoke"], "effect": ["v1.smoke", "v1.room", "v1.fold3"],
                                "fold1": ["v2.fold1"], "fold2": ["v2.fold2"], "heldout": ["fresh"]}


def test_real_v3_splits_reproduce_and_pass_the_earlier_splits_check(monkeypatch):
    _need_real()
    doc = json.loads(REAL.read_text(encoding="utf-8"))
    assert ms.make_all_v3(list(ms.V3_TASKS), REPO / "data", REPO / "tasks", 3, EARLIER) == doc
    assert REAL.read_text(encoding="utf-8") == json.dumps(doc, indent=1, ensure_ascii=False) + "\n"
    monkeypatch.setattr(config, "STUDY", "v3")
    monkeypatch.setattr(config, "SPLITS_FILE", config.study_settings("v3")["SPLITS_FILE"])
    assert freeze.earlier_splits_files() == ["data/splits.json", "data/splits_v2.json"]
    assert freeze.earlier_splits_problems(REPO) == []


def test_the_real_commands_check_under_v3_and_v2s_draw_is_unchanged():
    _need_real()
    v3 = _child("v3", ["scripts/make_splits.py", "--check"])
    assert v3.returncode == 0 and "reproduced exactly" in v3.stdout, v3.stdout + v3.stderr
    v2 = _child(None, ["scripts/make_splits.py", "--study", "v2", "--check"])
    assert v2.returncode == 0 and "reproduced exactly" in v2.stdout, v2.stdout + v2.stderr


# --------------------------------------------------------------------------- the cord near-duplicate list

def test_nearest_takes_the_highest_index_and_the_first_on_a_tie():
    a = frozenset({"x", "y", "z"})
    used = [("u1", frozenset({"x", "y"})), ("u2", frozenset({"x", "y", "q"})), ("u3", frozenset({"x", "y", "z"}))]
    assert ndp.nearest(a, used) == ("u3", 3, 3)
    assert ndp.nearest(a, used[:2]) == ("u1", 2, 3)                # 2/3 beats 2/4
    assert ndp.nearest(a, [("u2", used[1][1]), ("u4", frozenset({"x", "y", "w"}))]) == ("u2", 2, 4)
    assert ndp.nearest(a, []) == (None, 0, 0)


def test_near_duplicates_threshold_is_inclusive_and_reads_text_only():
    words = [f"w{k}" for k in range(10)]
    rows = [{"id": "h1", "split": "train", "parts": {"receipt": " ".join(words[:9])}},           # 9/10 with u1
            {"id": "h2", "split": "train", "parts": {"receipt": " ".join(words[:8])}},           # 8/10 with u1
            {"id": "h3", "split": "train", "parts": {"receipt": "W0 w1, w2: w3 w4 w5 w6 w7 w8 w9"}},
            {"id": "u1", "split": "train", "parts": {"receipt": " ".join(words)}},
            {"id": "u2", "split": "train", "parts": {"receipt": " ".join(words)}}]
    used = {"u1": ["v1.fold1"], "u2": ["v2.heldout", "v2.smoke"]}
    got = ndp.near_duplicates(rows, ["receipt"], ["h3", "h2", "h1"], used)
    assert [r["id"] for r in got] == ["h1", "h3"]
    assert got[0] == {"id": "h1", "jaccard": 0.9, "shared_tokens": 9, "union_tokens": 10, "nearest_id": "u1",
                      "nearest_splits": ["v1.fold1"]}
    assert got[1]["jaccard"] == 1.0 and got[1]["nearest_id"] == "u1"   # case and punctuation fold away
    assert ndp.near_duplicates(rows, ["receipt"], ["h2"], used, Fraction(8, 10))[0]["id"] == "h2"
    with pytest.raises(ValueError, match="held-out id and a used one"):
        ndp.near_duplicates(rows, ["receipt"], ["u1"], used)
    with pytest.raises(ValueError, match="not in the items file"):
        ndp.near_duplicates(rows, ["receipt"], ["h9"], used)


def test_real_near_duplicate_list_reproduces_and_matches_the_check(monkeypatch):
    _need_real()
    out = REPO / ndp.OUT_REL
    if not out.exists():
        pytest.skip(f"{ndp.OUT_REL} not made")
    opened = _guard_reference(monkeypatch)
    data = ndp.build(REPO / "data", REPO / "tasks")
    assert any(p.endswith("items.jsonl") for p in opened)
    assert out.read_text(encoding="utf-8") == json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    assert ndp.main(["--check"]) == 0
    assert data["heldout_receipts"] == 84 and data["threshold"] == 0.9
    c = data["counts"]
    assert (c["listed"], c["at_least_0.95"], c["from_0.9_to_0.95"], c["kept"]) == (10, 6, 4, 74)
    assert c["nearest_in"].get("v2.heldout") == 5
    splits = json.loads(REAL.read_text(encoding="utf-8"))["tasks"]["cord"]["splits"]
    v1, v2 = (json.loads(p.read_text(encoding="utf-8")) for p in EARLIER.values())
    used = ms.v1_ids(v1["tasks"]["cord"]) | ms.v1_ids(v2["tasks"]["cord"])
    for r in data["near_duplicates"]:
        assert r["id"] in splits["heldout"] and r["nearest_id"] in used
        assert r["jaccard"] >= 0.9 and r["shared_tokens"] <= r["union_tokens"]
    assert data["inputs"]["v3_splits"] == {"file": "data/splits_v3.json", "sha256": ms.sha256_file(REAL)}


def test_near_duplicate_list_is_written_once(tmp_path, capsys):
    _need_real()
    out = tmp_path / "cord_neardup.json"
    assert ndp.main(["--out", str(out), "--check"]) == 1
    assert ndp.main(["--out", str(out)]) == 0
    first = out.read_text(encoding="utf-8")
    assert ndp.main(["--out", str(out), "--check"]) == 0
    assert ndp.main(["--out", str(out)]) == 0                     # the same list: left as it is
    out.write_text(first.replace('"listed": 10', '"listed": 11'), encoding="utf-8")
    assert ndp.main(["--out", str(out)]) == 1 and ndp.main(["--out", str(out), "--check"]) == 1
    assert '"listed": 11' in out.read_text(encoding="utf-8")       # never overwritten
    assert ndp.main(["--out", str(out), "--data-dir", str(tmp_path)]) == 1
    capsys.readouterr()


def test_near_duplicate_list_sits_outside_v1s_and_v2s_freeze_layers(tmp_path, monkeypatch):
    """data/**/* is an F1 pattern of v1 and v2, so a new file there would be an added file in their F1 checks; the
    list sits under tasks/v3/, which no layer of v1 or v2 matches."""
    (tmp_path / ndp.OUT_REL).parent.mkdir(parents=True)
    (tmp_path / ndp.OUT_REL).write_text("{}", encoding="utf-8")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "splits_v3.json").write_text("{}", encoding="utf-8")
    for study in ("v1", "v2"):
        monkeypatch.setattr(config, "STUDY", study)
        monkeypatch.setattr(config, "SPLITS_FILE", config.study_settings(study)["SPLITS_FILE"])
        for layer_id in ("F1", "F2", "F3"):
            lay = freeze.layer(layer_id, room_gate="")
            assert freeze._matches(lay, tmp_path) == [], (study, layer_id)
