"""cr_eval.reference and scripts/open_reference.py: gold is refused before each opening, outside the ids it
released, and after a change to the reference or the splits; each opening refuses until its checks pass."""
from __future__ import annotations

import ast
import json

import pytest

from cr_eval import reference
from cr_eval.reference import NotOpened

from eval_tree import FOLD1, FOLD2, REPO, ROOM, load_script, tree  # noqa: F401  (tree is a fixture)

opening = load_script("open_reference")
seal = load_script("seal")


def open_room(tree):
    tree.freeze_f1()
    tree.write_pass()
    return opening.open_kind("room")


def sealed_stage(tree, stage: str, runs: list[str], expect: list[str] | None = None):
    for r in runs:
        tree.write_run(r)
        seal.seal_run(r)
    seal.seal_stage(stage, runs, expect=expect or [])


# --------------------------------------------------------------------------- refused before each opening

@pytest.mark.parametrize("kind, ids", [("room", ROOM), ("dev", FOLD1 + FOLD2), ("heldout", ["s01"])])
def test_refused_before_each_opening(tree, kind, ids):
    assert not reference.opened(kind)
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ids, kind=kind)
    with pytest.raises(NotOpened):
        reference.load_opening("stub", kind)


def test_unknown_kind_is_an_error(tree):
    with pytest.raises(ValueError):
        reference.load_reference("stub", ["s01"], kind="smoke")
    with pytest.raises(ValueError):
        reference.opened("all")


def test_room_opening_releases_the_room_sample_only(tree):
    open_room(tree)
    assert reference.opened("room") and not reference.opened("dev") and not reference.opened("heldout")
    gold = reference.load_reference("stub", ROOM, kind="room")
    assert list(gold) == ROOM and gold["s06"]["price"] == "18"
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ["s07"], kind="room")          # a fold id
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ["s01"], kind="dev")           # the dev opening has not happened
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ROOM, kind="heldout")
    with pytest.raises(NotOpened):
        reference.load_reference("other", ["s01"], kind="room")         # a task the opening did not release


def test_reference_changed_after_the_opening_is_refused(tree):
    open_room(tree)
    path = reference.reference_path("stub")
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(NotOpened, match="changed after"):
        reference.load_reference("stub", ROOM, kind="room")


def test_splits_changed_after_the_opening_are_refused(tree):
    open_room(tree)
    doc = json.loads(reference.splits_path().read_text(encoding="utf-8"))
    doc["tasks"]["stub"]["splits"]["room"].append("s07")
    reference.splits_path().write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(NotOpened, match="differ"):
        reference.load_reference("stub", ["s07"], kind="room")


def test_missing_reference_row_is_a_key_error(tree, monkeypatch):
    open_room(tree)
    monkeypatch.setattr(reference, "opening_ids", lambda t, k, path=None: ROOM + ["s99"])
    marker = reference.read_marker("room")
    marker["tasks"]["stub"]["ids_sha256"] = reference.ids_sha256(ROOM + ["s99"])
    reference.marker_path("room").write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(KeyError):
        reference.load_reference("stub", ["s99"], kind="room")


def test_a_marker_of_the_wrong_kind_does_not_open(tree):
    reference.marker_path("dev").parent.mkdir(parents=True, exist_ok=True)
    reference.marker_path("dev").write_text(json.dumps({"format": reference.MARKER_FORMAT, "kind": "room"}))
    assert not reference.opened("dev")


# --------------------------------------------------------------------------- the room opening's checks

def test_room_opening_refuses_without_f1(tree):
    tree.write_pass()
    problems = opening.problems_for("room")
    assert any("F1 is not frozen" in p for p in problems)
    with pytest.raises(opening.OpeningError):
        opening.open_kind("room")
    assert not reference.opened("room")


def test_room_opening_refuses_a_reference_changed_since_f1(tree):
    tree.freeze_f1()
    tree.write_pass()
    path = reference.reference_path("stub")
    path.write_text(path.read_text(encoding="utf-8").replace('"18"', '"19"'), encoding="utf-8")
    assert any("changed: reference/stub/reference.jsonl" in p for p in opening.problems_for("room"))


def test_room_opening_refuses_missing_or_partial_passes(tree):
    tree.freeze_f1()
    assert any("no room run folder" in p or "no room pass" in p for p in opening.problems_for("room"))
    tree.write_pass(ids=ROOM[:-1])
    assert any("not exactly the" in p for p in opening.problems_for("room"))


def test_room_opening_refuses_after_f3(tree):
    tree.freeze_f1()
    tree.write_pass()
    (tree.frozen / "F3.json").write_text("{}")
    assert any("F3 exists" in p for p in opening.problems_for("room"))


def test_room_opening_happens_once_and_records_hashes(tree):
    marker = open_room(tree)
    assert marker["kind"] == "room"
    assert marker["tasks"]["stub"]["ids"] == len(ROOM)
    assert marker["room_run"]["passes"]["stub"]["file"] == "passes/stub.room.natural.v0.jsonl"
    assert marker["freezes"]["F1"] is not None
    with pytest.raises(opening.OpeningError, match="happened already"):
        opening.open_kind("room")
    st = opening.status()
    assert st["room"]["opened"] and not st["dev"]["opened"]


def test_room_opening_checks_a_seal_when_the_run_has_one(tree):
    tree.freeze_f1()
    tree.write_pass()
    run_dir = tree.runs / "room"
    (run_dir / "prompt_v0.json").write_text("{}")
    seal.seal_run("room")
    (run_dir / "passes" / "extra.jsonl").write_text("{}\n")
    assert any("added after the seal" in p for p in opening.problems_for("room"))


# --------------------------------------------------------------------------- dev and held-out

def test_dev_opening_needs_the_dev_stage_seal(tree):
    tree.freeze_f1()
    assert any("dev is not sealed" in p for p in opening.problems_for("dev"))
    sealed_stage(tree, "dev", ["CR.stub.fold1"])
    marker = opening.open_kind("dev")
    assert marker["stage_seal"]["file"] == "dev_seal.json"
    gold = reference.load_reference("stub", FOLD1 + FOLD2, kind="dev")
    assert set(gold) == set(FOLD1 + FOLD2)
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ["s01"], kind="dev")           # a room id is not a dev id
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ["s01"], kind="heldout")


def test_dev_opening_refuses_a_run_changed_after_its_seal(tree):
    tree.freeze_f1()
    sealed_stage(tree, "dev", ["CR.stub.fold1"])
    (tree.runs / "CR.stub.fold1" / "manifest.json").write_text("{}")
    assert any("changed after the seal" in p for p in opening.problems_for("dev"))


def test_heldout_opening_needs_the_expected_run_list(tree):
    tree.freeze_f1()
    sealed_stage(tree, "heldout", ["BASE.stub.heldout"])
    assert any("lists no expected runs" in p for p in opening.problems_for("heldout"))
    assert opening.problems_for("heldout", allow_no_expect=True) == []
    marker = opening.open_kind("heldout", allow_no_expect=True)
    assert marker["allow_no_expect"] is True
    assert reference.load_reference("stub", ["s01", "s02"], kind="heldout")["s02"]["status"] == "sold out"


def test_heldout_opening_with_expected_runs(tree):
    tree.freeze_f1()
    sealed_stage(tree, "heldout", ["BASE.stub.heldout", "CR.stub.heldout"], expect=["CR.stub.heldout"])
    assert opening.problems_for("heldout") == []
    opening.open_kind("heldout")
    assert reference.opened("heldout")


def test_command_line(tree, capsys):
    tree.freeze_f1()
    tree.write_pass()
    assert opening.main(["check", "dev"]) == 1
    assert opening.main(["check", "room"]) == 0
    assert opening.main(["room"]) == 0
    assert "room opened" in capsys.readouterr().out
    assert opening.main(["room"]) == 1
    assert opening.main(["status"]) == 0


# --------------------------------------------------------------------------- boundaries

def _docstrings(module: ast.Module) -> set[int]:
    out = set()
    for node in ast.walk(module):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def test_only_reference_py_opens_the_reference_files():
    for path in sorted((REPO / "cr_eval").glob("*.py")):
        if path.name == "reference.py":
            continue
        module = ast.parse(path.read_text(encoding="utf-8"))
        docs = _docstrings(module)
        for node in ast.walk(module):
            if isinstance(node, ast.Attribute) and node.attr == "REFERENCE_DIR":
                raise AssertionError(f"{path.name} reads config.REFERENCE_DIR; only reference.py may")
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
                assert "reference.jsonl" not in node.value and node.value != "reference", path.name


def test_the_method_package_never_names_the_openings():
    for path in sorted((REPO / "checked_reasons").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for name in reference.MARKERS.values():
            assert name not in text, f"{path.name} names {name}"
        tree_ = ast.parse(text)
        for node in ast.walk(tree_):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not any(n.split(".")[0] == "cr_eval" for n in names), path.name
