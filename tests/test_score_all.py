"""scripts/score_all.py end to end on held-out run folders as the night writes them: per-cell rows written by
run_night's own writer, sealed, the held-out stage sealed and opened, then `score` and `compare` on the files."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from checked_reasons import config, records
from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, Error
from cr_eval import planted

from conftest import STUB_GOLD
from eval_tree import REPO, load_script, tree  # noqa: F401  (tree is a fixture)
from test_study_v2 import use_study

opening = load_script("open_reference")
score_all = load_script("score_all")
seal = load_script("seal")
night = load_script("run_night")

HELDOUT = "outputs_heldout.jsonl"            # the file run_night._write_heldout writes in each run folder


def heldout_run(tree, run: str, changes: dict | None = None) -> Path:
    """A made-up finished held-out run: outputs_heldout.jsonl written by run_night._outputs_rows (one row per
    cell), the right value everywhere except `changes`, then sealed."""
    task = JsonTask.load("stub")
    items = task.items("heldout")
    outputs = {(i.id, f.name): STUB_GOLD[i.id][f.name] for i in items for f in task.fields}
    outputs.update(changes or {})
    d = tree.write_run(run)
    records.append_jsonl(d / HELDOUT, night._outputs_rows(task, items, outputs))
    seal.seal_run(run)
    return d / HELDOUT


def test_score_and_compare_read_the_held_out_outputs_the_night_writes(tree, capsys):
    tree.freeze_f1()
    base = heldout_run(tree, "stub.heldout.natural.BASE", {("s01", "price"): Error("timeout"),
                                                           ("s02", "product"): BadFormat("x", "not a name")})
    cr1 = heldout_run(tree, "stub.fold1.natural.CR.heldout")
    cr2 = heldout_run(tree, "stub.fold2.natural.CR.heldout", {("s03", "status"): "in stock"})
    first = json.loads(base.read_text(encoding="utf-8").splitlines()[0])
    assert set(first) == {"key", "value"} and first["key"] == "s01::product"       # the night's row form
    runs = [p.parent.name for p in (base, cr1, cr2)]
    seal.seal_stage("heldout", runs, expect=runs)
    opening.open_kind("heldout")

    assert score_all.main(["score", str(base), "--task", "stub", "--kind", "heldout"]) == 0
    assert score_all.main(["score", str(cr1), "--task", "stub", "--kind", "heldout"]) == 0
    scores = Path(config.RESULTS_DIR) / "scores"
    res = json.loads((scores / "stub.heldout.natural.BASE.json").read_text(encoding="utf-8"))
    assert res["n"] == 3 and res["errors"] == 1 and res["bad_format"] == 1
    assert res["items"] == {"s01": pytest.approx(2 / 3), "s02": pytest.approx(2 / 3), "s03": 1.0}
    # every held-out file has the same name, so each score is filed under its run folder, not overwritten
    assert json.loads((scores / "stub.fold1.natural.CR.heldout.json").read_text(encoding="utf-8"))["mean"] == 1.0

    assert score_all.main(["compare", "--task", "stub", "--kind", "heldout", "--base", str(base),
                           "--other", str(cr1), "--other", str(cr2), "--resamples", "50"]) == 0
    assert "refused" not in capsys.readouterr().err
    cmp = json.loads((scores / "compare.stub.stub.heldout.natural.BASE.json").read_text(encoding="utf-8"))
    one, two = f"{runs[1]}/{HELDOUT}", f"{runs[2]}/{HELDOUT}"
    assert sorted(cmp["folds"]) == sorted([one, two])
    assert (cmp["folds"][one]["helped"], cmp["folds"][one]["hurt"]) == (2, 0)
    assert (cmp["folds"][two]["helped"], cmp["folds"][two]["hurt"]) == (2, 1)
    assert cmp["pooled"]["n"] == 3


def test_default_score_names(tmp_path):
    assert score_all.default_name(tmp_path / "e2e.heldout.natural.BASE" / "outputs_heldout.jsonl") == \
        "e2e.heldout.natural.BASE"
    assert score_all.default_name(tmp_path / "A0" / "passes" / "e2e.heldout.natural.v0.jsonl") == \
        "e2e.heldout.natural.v0"


def test_planted_judgments_read_the_registry_of_the_study(tmp_path, monkeypatch):
    """judge_runs points cr_eval.planted at the study's registry before it loads it, whatever the module held
    before: v3 reads tasks/v3/planted_registry.json, v1 and v2 tasks/planted_registry.json."""
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    monkeypatch.setattr(planted, "judge_run", lambda rd, c, *, registry, condition: {"cause": c["cause"]})
    rd = tmp_path / "cord.heldout.natural.WR"
    rd.mkdir()
    (rd / "manifest.json").write_text(json.dumps({"task": "cord", "condition": "WR"}), encoding="utf-8")
    old = [c["cause"] for c in json.loads((REPO / "tasks" / "planted_registry.json").read_text(encoding="utf-8"))["causes"]
           if c["task"] == "cord" and c.get("active", True)]
    assert old and not set(old) & {"CORD-3A", "CORD-3B"}
    for study, before, causes in (("v3", "planted_registry.json", ["CORD-3A", "CORD-3B"]),
                                  ("v1", "v3/planted_registry.json", old), ("v2", "v3/planted_registry.json", old)):
        use_study(monkeypatch, study)
        monkeypatch.setattr(planted, "REGISTRY_FILE", before)     # another study's registry, as left by a read
        assert [r["cause"] for r in score_all.judge_runs([rd])] == causes, study
        assert planted.REGISTRY_FILE == config.PLANTED_REGISTRY, study
        monkeypatch.setattr(planted, "REGISTRY_FILE", before)
        if study == "v3":
            assert score_all.judge_runs([rd], cause="CORD-3A") == [{"cause": "CORD-3A"}]
        else:
            with pytest.raises(KeyError, match="no active planted cause 'CORD-3A'"):
                score_all.judge_runs([rd], cause="CORD-3A")
