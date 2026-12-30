"""The reasons report (scripts/report_reasons.py): built from a run's records only, the person's columns before the
machine's judgment, empty values written out, the run folder never written (a sealed run still verifies), and a
run that stopped early still reported."""
from __future__ import annotations

import ast
import csv
import dataclasses
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from checked_reasons import config, prompts, records
from checked_reasons.prompts import PromptHistory
from checked_reasons.types import (
    KEEP_CHECKS,
    BadFormat,
    Critique,
    Decision,
    Effect,
    Error,
    Rule,
    WorkItem,
)

REPO = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_script_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rr = _load("report_reasons")
seal = _load("seal")

SHIP = [("s06", "5", "18", "plus 5 dollars shipping"), ("s07", "4", "22", "with 4 dollars shipping"),
        ("s08", "7", "64", "and 7 dollars shipping"), ("s09", "6", "41", "plus 6 dollars shipping")]
RUN_ID = "stub-cr-fold1-natural"
# The placebo broke 2 of 20 protected outputs at v0: a staging may break floor(2 x protected / 20).
ALLOWANCE = {"task": "stub", "fold": "1", "variant": "natural", "protected_v0": 20, "breaks_v0": 2,
             "filled_v0": 30, "emptied_v0": 1, "mode": "placebo"}


def _ship_rule(h: PromptHistory) -> Rule:
    members = [Critique(item_id=i, field="price", value=old, verdict="wrong_kind_of_thing", status="fault", quote=q,
                        found_in_window=True, found_in_input=True, note="a shipping fee", model="qwen3:8b",
                        call_id=f"crit-{i}") for i, old, _, q in SHIP]
    return Rule(id=h.next_rule_id("wrong_kind_of_thing", "money"), verdict="wrong_kind_of_thing", archetype="money",
                members=members, fields=["price"], round=1, cluster_size=4)


def _mug_rule(h: PromptHistory) -> Rule:
    members = [Critique(item_id=i, field="product", value="Classic Mug", verdict="not_in_input", status="fault",
                        witness="missing value tokens: classic, mug", settled_by="code") for i in ("s10", "s11", "s12")]
    return Rule(id=h.next_rule_id("not_in_input", "short_span"), verdict="not_in_input", archetype="short_span",
                members=members, fields=["product"], round=1, cluster_size=3)


def _decision(**kw) -> Decision:
    base = dict(run_id=RUN_ID, round=1, base_version="v0", condition="CR", fold="1", variant="natural")
    base.update(kw)
    return Decision(**base)


def make_run(task, run_dir: Path) -> dict:
    """A finished run's folder written with the real writers: history, prompts, critiques, decisions, worklist."""
    run_dir.mkdir(parents=True)
    h = PromptHistory(task)
    (run_dir / "prompt_v0.json").write_text(json.dumps(prompts.prompt_record(task, h.head)), encoding="utf-8")

    ship = _ship_rule(h)
    s1 = h.stage(ship, "price")
    e1 = Effect(flag=4, accepted=5, protected=20, fixed=4, drift=1, changed=5, filled_before=33, strict_breaks=1)
    s1.effect, s1.checks = e1, {k: True for k in KEEP_CHECKS}
    ship.outcome["price"] = {"effect": dataclasses.asdict(e1), "kept": True, "decided_by": "kept",
                             "strict_kept": False, "strict_decided_by": "breaks", "staged_version": s1.id}
    h.commit(s1)

    mug = _mug_rule(h)
    s2 = h.stage(mug, "product")
    e2 = Effect(flag=3, accepted=6, protected=21, fixed=0, unfixed=3, broke=3, changed=3, errors=0)
    mug.outcome["product"] = {"effect": dataclasses.asdict(e2), "kept": False, "decided_by": "breaks",
                              "strict_kept": False, "strict_decided_by": "breaks", "staged_version": s2.id}
    h.refuse(mug, "product", "K5", s2)
    h.save(run_dir / "history.json")
    (run_dir / "prompt_final.json").write_text(json.dumps(prompts.prompt_record(task, h.head)), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({"run_id": RUN_ID, "task": "stub", "condition": "CR",
                                                       "fold": "1", "variant": "natural",
                                                       "allowance": ALLOWANCE}), encoding="utf-8")

    crits = [m for m in ship.members] + [m for m in mug.members]
    crits.append(Critique(item_id="s02", field="status", value="sold out", verdict="contradicted", status="fault",
                          quote="it was never on sale", found_in_window=False, found_in_input=False))
    crits.append(Critique(item_id="s03", field="price", value="9", verdict="", status="unparsed"))
    crits += [Critique(item_id=i, field="status", value=v, verdict="ok", status="ok")
              for i, v in (("s01", "in stock"), ("s04", "in stock"))]
    records.append_jsonl(run_dir / "critiques_round1.jsonl", crits)

    d1 = [_decision(rule_id=ship.id, staged_version=s1.id, staged_field="price", field="price", item_id=i,
                    pre_class="FLAG", old_value=old, new_value=new, transition="fixed",
                    target_verdict="wrong_kind_of_thing", target_quote=q, target_found_in_window=True,
                    target_found_in_input=True, new_verdict="ok", new_status="ok", agree_before=False,
                    agree_after=True, call_ids=[f"task-{i}", f"crit2-{i}"], kept=True, decided_by="kept",
                    strict_kept=False, strict_decided_by="breaks", contradiction="skipped")
          for i, old, new, q in SHIP]
    d1.append(_decision(rule_id=ship.id, staged_version=s1.id, staged_field="price", field="status", item_id="s01",
                        pre_class="ACC", old_value="in stock", new_value="In stock", transition="drift",
                        new_verdict="ok", new_status="ok", agree_before=True, agree_after=True, kept=True,
                        decided_by="kept", strict_break=True))
    d2 = [_decision(rule_id=mug.id, staged_version=s2.id, staged_field="product", field="product", item_id=i,
                    pre_class="FLAG", old_value="Classic Mug", new_value="Classic Mug", transition="unfixed",
                    target_verdict="not_in_input", target_witness="missing value tokens: classic, mug",
                    kept=False, decided_by="breaks") for i in ("s10", "s11", "s12")]
    d2.append(_decision(rule_id=mug.id, staged_version=s2.id, staged_field="product", field="product", item_id="s01",
                        pre_class="ACC", old_value="Blue Kettle", new_value="", transition="emptied",
                        new_verdict="missing_but_present", new_status="fault", new_quote="The Blue Kettle",
                        agree_before=True, agree_after=False, kept=False, decided_by="breaks", strict_break=True))
    d2.append(_decision(rule_id=mug.id, staged_version=s2.id, staged_field="product", field="price", item_id="s02",
                        pre_class="ACC", old_value="58", new_value=Error("HTTP 504"), transition="error",
                        kept=False, decided_by="breaks"))
    records.write_decisions(run_dir / "decisions_round1.jsonl", d1 + d2)

    wl = records.Worklist()
    wl.extend([WorkItem(kind="needs_emptying", field="product", verdict="not_in_input", item_id=i, round=1,
                        detail="a support fault whose fix is an empty output") for i in ("s10", "s11", "s12")])
    wl.add(WorkItem(kind="refused", field="product", verdict="not_in_input", rule_id=mug.id, check="breaks", round=1))
    wl.add(WorkItem(kind="unchecked", field="status", verdict="contradicted", item_id="s02", round=1,
                    detail="quote not found in the shown input"))
    wl.write(run_dir / "worklist.jsonl")
    return {"history": h, "ship": ship, "mug": mug, "s1": s1, "s2": s2, "decisions": d1 + d2}


def _hashes(folder: Path) -> dict[str, str]:
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


@pytest.fixture
def run_dir(stub_task) -> Path:
    d = Path(config.RUNS_DIR) / RUN_ID
    make_run(stub_task, d)
    return d


# --------------------------------------------------------------------------- reading

def test_load_run_reads_every_record(run_dir):
    run = rr.load_run(RUN_ID)
    assert run.run_dir == run_dir and run.run_id == RUN_ID
    assert run.meta("task") == "stub" and run.meta("condition") == "CR" and run.meta("fold") == "1"
    assert [v["id"] for v in run.versions] == ["v0", "v1"]
    assert len(run.refusals) == 1 and run.refusals[0]["check"] == "breaks"
    assert len(run.decisions) == 10 and isinstance(run.decisions[-1].new_value, Error)
    assert [w.kind for w in run.worklist].count("needs_emptying") == 3
    assert sorted(run.critiques) == [1] and len(run.critiques[1]) == 11
    assert run.prompt_final["version"] == "v1" and not run.sealed


def test_a_folder_with_no_records_is_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(rr.ReportError, match="no run records"):
        rr.load_run(tmp_path / "empty")
    with pytest.raises(rr.ReportError, match="no run folder"):
        rr.load_run("no-such-run")


def test_a_run_that_stopped_early_is_still_reported(tmp_path):
    d = tmp_path / "early"
    records.Worklist().write(d / "worklist.jsonl")       # nothing written yet: the file does not exist
    wl = records.Worklist()
    wl.add(WorkItem(kind="below_min_support", field="answer", verdict="sentence_not_value", round=1, detail="2 of 3"))
    wl.write(d / "worklist.jsonl")
    run = rr.load_run(d)
    text = rr.report_markdown(run)
    assert "No correction was kept: the final prompt is v0." in text
    assert "No staged correction was refused." in text
    assert "No prompt_final.json in this run." in text
    assert "### below_min_support: 1" in text


# --------------------------------------------------------------------------- the markdown report

def test_report_names_each_kept_correction_with_its_reasons_and_effect(run_dir, stub_task):
    run = rr.load_run(run_dir)
    text = rr.report_markdown(run)
    h = PromptHistory.load(run_dir / "history.json", stub_task)
    v1 = h.get("v1")
    assert f"### v1: {v1.rule_id} in price (round 1)" in text
    assert "> " + v1.instruction in text                                 # the exact instruction text
    assert "It is not a shipping fee." in v1.instruction                  # rendered from the majority note
    for _, old, _, quote in SHIP:
        assert f'"{quote}" (found in the shown input)' in text            # every member with its checked quote
    assert "fixed 4 of 4 FLAG outputs" in text and "drift 1" in text and "net 4" in text
    assert "Breaks and vetoes 0, allowed 2." in text                      # floor(2 x 20 / 20)
    assert "Break allowance (placebo allowance), measured once on the placebo against v0: 2 of 20" in text
    assert "Checks passed: K1 recurrence, K2 non_vacuous, K3 disc_test" in text
    assert "would have been refused by K5 breaks" in text                 # the strict counterfactual
    assert f"Prompt {v1.prompt_sha8} (parent v0)" in text
    assert "Decision records of this staging: 5." in text


def test_report_names_the_check_that_refused_a_correction(run_dir):
    text = rr.report_markdown(rr.load_run(run_dir))
    assert "Refused by check: K5 breaks 1." in text
    row = next(line for line in text.splitlines() if line.startswith("| 1 | not_in_input-short_span-01"))
    assert "| product | K5 breaks |" in row and "breaks and vetoes over every field exceeded" in row
    assert "| 0 of 3 | 3 (allowed 2) | K5 breaks |" in row                # fixed of FLAG, breaks, strict reading


def test_report_counts_faults_per_round_checked_and_not(run_dir):
    text = rr.report_markdown(rr.load_run(run_dir))
    assert "| 1 | wrong_kind_of_thing | 4 | 4 | 0 |" in text
    assert "| 1 | not_in_input | 3 | 3 | 0 |" in text                    # code witnesses are checked reasons
    assert "| 1 | contradicted | 1 | 0 | 1 |" in text                     # a quote not found is not checked
    assert "| 1 | (unparsed critiques) | 1 |  |  |" in text
    assert "| 1 | (all outputs judged) | 10 |  |  |" in text


def test_report_lists_the_worklist_by_kind(run_dir):
    text = rr.report_markdown(rr.load_run(run_dir))
    assert "### needs_emptying: 3" in text and "By field and verdict: product not_in_input 3." in text
    assert "### refused: 1" in text and "### unchecked: 1" in text
    assert text.index("### needs_emptying") < text.index("### unchecked") < text.index("### refused")
    assert "Worklist by kind: needs_emptying 3, unchecked 1, refused 1." in text


def test_report_shows_the_final_prompts_rules(run_dir):
    text = rr.report_markdown(rr.load_run(run_dir))
    assert "Version v1, prompt " in text and ", 1 rule." in text
    assert "| price | wrong_kind_of_thing-money-01 |" in text


def test_markdown_cells_cannot_break_a_table():
    assert rr.md_cell("a | b\nc") == "a \\| b c"
    assert rr.md_cell("x" * 200, 20) == "x" * 17 + "..."
    lines = rr.md_table(("h1", "h2"), [("one | two", "three\nfour")])
    assert lines[2] == "| one \\| two | three four |"
    cells = [re.split(r"(?<!\\)\|", line) for line in lines if not line.startswith("|-")]
    assert all(len(c) == 4 for c in cells)                                # 2 cells between 3 unescaped pipes


def test_values_are_shown_so_a_blank_means_not_filled_in():
    assert rr.show_value("") == "(empty)"
    assert rr.show_value([]) == "(empty)"
    assert rr.show_value(["a", "b"]) == "a; b"
    assert rr.show_value(Error("HTTP 504")) == "(call failed: HTTP 504)"
    assert rr.show_value(BadFormat("twelve", "not a number")) == "(bad format: not a number) twelve"
    assert rr.show_value({"error": "timeout"}) == "(call failed: timeout)"       # the JSON form, as in records
    assert rr.show_value({"bad_format": "x y", "witness": "reply is not JSON"}) == "(bad format: reply is not JSON) x y"
    assert rr.show_value(None) == "(empty)"


# --------------------------------------------------------------------------- the CSV files

def test_person_columns_sit_between_the_reason_and_the_machines_judgment():
    cols = list(rr.DECISION_COLUMNS)
    person = [cols.index(c) for c in ("person", "person_reason_right", "person_new_value_right", "person_note")]
    reason = [cols.index(c) for c in ("old_value", "new_value", "target_verdict", "target_quote", "target_witness")]
    machine = [cols.index(c) for c in ("transition", "new_verdict", "new_quote", "agree_after", "kept", "decided_by",
                                       "strict_break")]
    assert max(reason) < min(person) and max(person) < min(machine)
    wcols = list(rr.WORKLIST_COLUMNS)
    assert wcols.index("detail") < wcols.index("person") < wcols.index("check")
    assert len(set(cols)) == len(cols) and len(set(wcols)) == len(wcols)


def test_decisions_csv_has_one_row_per_record_in_checking_order(run_dir, tmp_path):
    paths = rr.write_report(rr.load_run(run_dir), tmp_path / "reports")
    head, rows = _csv(paths["decisions.csv"])
    assert head == list(rr.DECISION_COLUMNS)
    assert len(rows) == 10
    assert [r["staged_version"] for r in rows] == ["v1"] * 5 + ["v2"] * 5
    assert all(r[c] == "" for r in rows for c in rr.PERSON_COLUMNS if c in r)
    first = rows[0]
    assert first["field"] == "price" and first["item_id"] == "s06" and first["old_value"] == "5"
    assert first["target_quote"] == "plus 5 dollars shipping" and first["target_found_in_window"] == "yes"
    assert first["call_ids"] == "task-s06 crit2-s06" and first["decided_by"] == "kept"
    assert first["strict_kept"] == "no" and first["strict_decided_by"] == "K5 breaks"   # the strict counterfactual
    assert first["contradiction"] == "skipped"
    emptied = next(r for r in rows if r["transition"] == "emptied")
    assert emptied["new_value"] == "(empty)" and emptied["agree_after"] == "no" and emptied["strict_break"] == "yes"
    assert emptied["decided_by"] == "K5 breaks"
    failed = next(r for r in rows if r["transition"] == "error")
    assert failed["new_value"] == "(call failed: HTTP 504)"
    witness = next(r for r in rows if r["item_id"] == "s10")
    assert witness["target_witness"].startswith("missing value tokens") and witness["target_quote"] == ""
    assert next(r for r in rows if r["transition"] == "drift")["agree_before"] == "yes"


def test_worklist_csv_has_one_row_per_entry(run_dir, tmp_path):
    paths = rr.write_report(rr.load_run(run_dir), tmp_path / "reports")
    head, rows = _csv(paths["worklist.csv"])
    assert head == list(rr.WORKLIST_COLUMNS)
    assert [r["kind"] for r in rows] == ["needs_emptying"] * 3 + ["unchecked", "refused"]   # WORK_KINDS order
    assert rows[4]["check"] == "K5 breaks" and rows[4]["rule_id"] == "not_in_input-short_span-01"
    assert all(r["person"] == "" and r["person_agrees"] == "" for r in rows)


# --------------------------------------------------------------------------- the run folder is never written

def test_the_report_never_writes_into_the_run_folder(run_dir):
    before = _hashes(run_dir)
    paths = rr.write_report(rr.load_run(run_dir))
    assert _hashes(run_dir) == before
    assert all(p.parent == Path(config.RESULTS_DIR) / "reports" / RUN_ID for p in paths.values())
    assert sorted(p.name for p in paths.values()) == sorted(rr.REPORT_FILES)


def test_a_sealed_run_still_verifies_after_its_report(run_dir):
    seal.seal_run(run_dir)
    run = rr.load_run(run_dir)
    assert run.sealed and "Sealed: yes." in rr.report_markdown(run)
    rr.write_report(run)
    assert seal.verify_run(run_dir) == []


def test_output_folders_inside_a_run_or_holding_a_seal_are_refused(run_dir, tmp_path):
    run = rr.load_run(run_dir)
    with pytest.raises(rr.ReportError, match="inside the run folder"):
        rr.write_report(run, run_dir)
    with pytest.raises(rr.ReportError, match="inside the run folder"):
        rr.check_out_dir(run_dir / "report", run)
    with pytest.raises(rr.ReportError, match="inside the runs folder"):
        rr.write_report(run, Path(config.RUNS_DIR) / "other-run")
    sealed = tmp_path / "looks-like-a-run"
    sealed.mkdir()
    (sealed / "seal.json").write_text("{}", encoding="utf-8")
    with pytest.raises(rr.ReportError, match="holds a seal.json"):
        rr.check_out_dir(sealed, run)
    with pytest.raises(rr.ReportError, match="reference folder"):
        rr.check_out_dir(Path(config.REFERENCE_DIR) / "reports", run)
    assert not (run_dir / "reasons.md").exists()


# --------------------------------------------------------------------------- the command line

def test_main_reports_every_run_with_all(run_dir, stub_task, tmp_path, capsys):
    other = Path(config.RUNS_DIR) / "second-run"
    make_run(stub_task, other)
    (Path(config.RUNS_DIR) / "not-a-run").mkdir()
    out = tmp_path / "out"
    assert rr.main(["--all", "--out", str(out)]) == 0
    # both folders hold the same manifest run id; each report goes to the folder named after its run folder
    assert (out / RUN_ID / "reasons.md").is_file() and (out / "second-run" / "reasons.md").is_file()
    assert sorted(p.name for p in rr.all_runs()) == ["second-run", RUN_ID]
    assert capsys.readouterr().out.count("reasons.md") == 2


def test_all_leaves_out_the_folders_of_interrupted_runs(run_dir, stub_task, tmp_path, capsys):
    # an interrupted attempt is renamed aside with the run id still in its manifest; its records are not the run's
    aside = Path(config.RUNS_DIR) / f"{RUN_ID}.interrupted-1"
    make_run(stub_task, aside)
    assert [p.name for p in rr.all_runs()] == [RUN_ID]
    assert sorted(p.name for p in rr.all_runs(interrupted=True)) == [RUN_ID, f"{RUN_ID}.interrupted-1"]
    out = tmp_path / "out"
    history_before = (run_dir / "history.json").read_text(encoding="utf-8")
    assert rr.main(["--all", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [RUN_ID]
    assert rr.main(["--all", "--interrupted", "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == [RUN_ID, f"{RUN_ID}.interrupted-1"]
    assert (run_dir / "history.json").read_text(encoding="utf-8") == history_before


def test_two_runs_never_share_a_report_folder(run_dir, stub_task, tmp_path, capsys):
    elsewhere = tmp_path / "copies" / RUN_ID           # another folder with the same name, outside the runs folder
    make_run(stub_task, elsewhere)
    out = tmp_path / "out"
    assert rr.main([str(run_dir), str(elsewhere), "--out", str(out)]) == 1
    assert "would share the report folder" in capsys.readouterr().err
    assert rr.main([str(run_dir), str(run_dir), "--out", str(out)]) == 0     # the same run named twice: once


def test_a_folder_holding_run_records_is_refused_as_output(run_dir, stub_task, tmp_path):
    run = rr.load_run(run_dir)
    unsealed = tmp_path / "copies" / RUN_ID
    make_run(stub_task, unsealed)                       # a run folder outside the runs folder, not sealed yet
    with pytest.raises(rr.ReportError, match="holds run records"):
        rr.check_out_dir(unsealed, run)
    with pytest.raises(rr.ReportError, match="holds run records"):
        rr.write_report(run, unsealed.parent)           # out_base/<run folder name> is that run folder
    assert not (unsealed / "reasons.md").exists()


def test_main_prints_with_stdout_and_writes_nothing(run_dir, tmp_path, capsys):
    assert rr.main([RUN_ID, "--stdout"]) == 0
    assert capsys.readouterr().out.startswith(f"# Reasons report: {RUN_ID}")
    assert not (Path(config.RESULTS_DIR) / "reports").exists()


def test_main_returns_1_for_a_missing_run(capsys):
    assert rr.main(["missing-run"]) == 1
    assert "no run folder" in capsys.readouterr().err


def test_the_report_reads_no_gold():
    tree = ast.parse((REPO / "scripts" / "report_reasons.py").read_text(encoding="utf-8"))
    mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    mods |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any(m == "cr_eval" or m.startswith("cr_eval.") for m in mods)
    assert "reference.jsonl" not in (REPO / "scripts" / "report_reasons.py").read_text(encoding="utf-8")
