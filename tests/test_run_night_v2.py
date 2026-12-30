"""The night runner under study v2: the queue's order and dependencies, the smoke check, --blocks, the refusals of
v1's tiers, of an empty --blocks or --only, of --call-log and of a night without the analysis record, no room gate,
and a whole v2 queue on the stub task, end to end through the run seals, both stage seals, the dev opening and the
held-out opening, on the fixture gold.

Every test sets study v2 itself (`use_study`), so each passes with CR_STUDY unset and with CR_STUDY=v2. The stub
gateway here writes a call log line for every request, as gatewise does, so REFLECT's budget, the run seals and
the smoke check read real lines. No test reads real gold or reaches a real model.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from checked_reasons import conditions, config
from cr_eval import reference

from conftest import STUB_GOLD
from eval_tree import REPO, SMOKE, load_script, sha256, tree  # noqa: F401  (tree is a fixture)
from test_study_v2 import use_study

night_mod = load_script("run_night")
seal_mod = load_script("seal")
opening = load_script("open_reference")

# The smoke is v1's smoke ids of the tree (s01, s02). The stub has only 12 items, so fold 2 reuses the smoke ids
# (v2's real splits are disjoint, which scripts/make_splits.py checks; the runner does not depend on it).
V2_FOLD1 = ["s03", "s04", "s05", "s06", "s07", "s08", "s10", "s11", "s12"]   # price fault on s06 to s08, 3 of 9
                                                                             # (within the revolt guard): one rule
V2_FOLD2 = ["s01", "s02"]                       # no fault: CR commits no rule
V2_HELD = ["s09"]                               # the fourth price fault, in no fold
FOLDS = ("fold1", "fold2")
VARIANTS = ("natural", "planted")
DEV_CONDS = ("CR", "REFLECT", "CR-floorK3")


def _v2_conds(monkeypatch):
    use_study(monkeypatch, "v2")
    return conditions.load_conditions(REPO / "tasks" / "conditions_v2.json")


# --------------------------------------------------------------------------- the queue

def test_v2_queue_order_and_dependencies(monkeypatch):
    conds = _v2_conds(monkeypatch)
    jobs = night_mod.plan(conds)
    ids = [j.id for j in jobs]
    by_id = {j.id: j for j in jobs}
    assert len(ids) == len(set(ids)) == 3 + 12 + 48 + 48 + 3
    assert ids[:3] == ["smoke", "A0", "A1"] and ids[-3:] == ["dev_seal", "dev_opening", "heldout_seal"]
    assert [j.block for j in jobs[3:15]] == ["H0"] * 12
    assert ids[3:6] == ["squad2.heldout.natural.BASE", "squad2.heldout.planted.BASE", "squad2.heldout.natural.PLACEBO"]
    dev = [j for j in jobs if j.kind in ("loop", "reflect")]
    assert [j.block for j in dev] == ["B"] * 16 + ["C"] * 16 + ["D"] * 16
    assert [j.condition for j in dev] == ["CR"] * 16 + ["REFLECT"] * 16 + ["CR-floorK3"] * 16
    # B and C, then their held-out runs, then D and its held-out runs: an overrun cuts the descriptive
    # CR-floorK3 runs first, never a held-out run of CR or REFLECT (the confirmatory families' inputs)
    assert ids[15:47] == [j.id for j in dev[:32]]
    assert ids[79:95] == [j.id for j in dev[32:]]
    held = jobs[47:79] + jobs[95:111]
    assert [j.id for j in held] == [j.id + ".heldout" for j in dev]
    assert all(j.block == "H" and j.kind == "heldout" and j.subsample == 0 and j.depends == (j.source,)
               for j in held)
    assert [j.block for j in jobs[15:111]] == ["B"] * 16 + ["C"] * 16 + ["H"] * 32 + ["D"] * 16 + ["H"] * 16
    assert max(ids.index(j.id) for j in held[:32]) < min(ids.index(j.id) for j in dev[32:])
    # the first dev run of each block and its order: fold, then task, then variant
    assert dev[0].id == "squad2.fold1.natural.CR" and dev[1].id == "squad2.fold1.planted.CR"
    assert dev[8].id == "squad2.fold2.natural.CR" and dev[16].id == "squad2.fold1.natural.REFLECT"
    # dependencies: the smoke gates every call, CR waits for A1, REFLECT for its CR run, CR-floorK3 for A1 and its
    # CR run (the cache has no run in its key: run first, CR-floorK3 would take CR's shared calls from CR's log)
    assert by_id["smoke"].depends == () and by_id["smoke"].kind == "smoke" and by_id["smoke"].passes == ("smoke",)
    assert by_id["A0"].depends == ("smoke",) and by_id["A0"].passes == ("dev", "r0") and by_id["A0"].fold == ""
    assert by_id["A1"].depends == ("A0",)
    assert all(j.depends == ("smoke",) for j in jobs[3:15])
    for j in dev:
        if j.condition == "REFLECT":
            assert j.source == j.id.replace("REFLECT", "CR") and j.depends == (j.source,)
        elif j.condition == "CR-floorK3":
            cr = night_mod.dev_run_id(j.task, j.fold, j.variant, "CR")
            assert j.depends == ("A1", cr) and j.kind == "loop" and not j.source
            assert by_id[cr].condition == "CR" and ids.index(cr) < ids.index(j.id)
        else:
            assert j.depends == ("A1",) and j.kind == "loop"
    assert sum(j.condition == "CR-floorK3" for j in dev) == 16
    assert all(j.tier == 1 for j in jobs if j.id != "heldout_seal")
    # the seals expect every v2 run: 12 fixed and 48 held-out runs, and the 48 dev runs
    assert len(night_mod.expected_heldout(jobs)) == 60 and len(night_mod.main_tier_dev_runs(jobs)) == 48
    pre = night_mod.preregistered(conds, tasks=["e2e"])
    assert [j.id for j in pre] == ids
    # tiers 2 and 3 and --d-tier2 add nothing to v2's queue, so the plan of any of them is the queue
    for tiers in ((1, 2, 3), (1, 2), (1,)):
        for d_tier2 in (True, False):
            assert [j.id for j in night_mod.plan(conds, tiers=tiers, d_tier2=d_tier2)] == ids
    assert [j.id for j in night_mod.plan(conds, tiers=(2,))] == ["heldout_seal"]
    # the blocks --blocks names
    assert sorted({j.block for j in jobs}) == sorted(night_mod.V2_BLOCKS)


def test_v1_queue_is_unchanged_by_v2(monkeypatch):
    use_study(monkeypatch, "v1")
    conds = conditions.load_conditions(REPO / "tasks" / "conditions.json")
    jobs = night_mod.plan(conds)
    assert jobs[0].id == "A0" and not any(j.kind == "smoke" or j.passes for j in jobs)
    assert all("passes" not in j.to_dict() for j in jobs)
    assert night_mod._pass_blocks(jobs[0]) == (["heldout", "dev"], [1, 2]) and night_mod._wants_r0(jobs[0])
    a0f3 = next(j for j in jobs if j.id == "A0.fold3")
    assert night_mod._pass_blocks(a0f3) == (["dev"], [3]) and not night_mod._wants_r0(a0f3)
    assert night_mod.study_prefix() == ""
    use_study(monkeypatch, "v2")
    assert night_mod.study_prefix() == "CR_STUDY=v2 "


def test_v2_refuses_v1s_tiers_and_unknown_blocks(monkeypatch):
    use_study(monkeypatch, "v2")
    for argv in (["--tiers", "1", "2"], ["--tiers", "3"], ["--d-tier2"]):
        lines: list[str] = []
        assert night_mod.main(argv + ["--plan"], log=lines.append) == 2
        assert any("tier 1 only" in line for line in lines), lines
    lines = []
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    assert night_mod.main(["--plan", "--blocks", "T2"], log=lines.append) == 2
    assert any("no block T2" in line for line in lines), lines
    lines = []
    assert night_mod.main(["--plan"], log=lines.append) == 0
    assert any("114 jobs" in line and "expects 60" in line and "waits for 48" in line for line in lines), lines
    assert any("no room gate" in line for line in lines)


def test_v2_refuses_an_empty_blocks_and_a_call_log(monkeypatch, tmp_path):
    """--blocks with no block name would run the whole queue, held-out seal included; --call-log would make the
    runner read another log than the one the gateway's start record names."""
    use_study(monkeypatch, "v2")
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: pytest.fail("the queue ran"))
    args = ["--no-caffeinate", "--no-health-check", "--no-freeze-check", "--stop-at", "none", "--night", "n"]
    for extra, why in ((["--blocks"], "--blocks names no block"),
                       (["--call-log", str(tmp_path / "other.jsonl")], "(no --call-log)")):
        for mode in ([], ["--plan"]):
            lines: list[str] = []
            assert night_mod.main(args + extra + mode, log=lines.append) == 2
            assert any(line.startswith("refused:") and why in line for line in lines), lines
    use_study(monkeypatch, "v1")
    lines = []
    assert night_mod.main(["--plan", "--blocks"], log=lines.append) == 2
    assert any("--blocks names no block" in line for line in lines), lines
    lines = []
    assert night_mod.main(["--plan", "--call-log", str(tmp_path / "other.jsonl")], log=lines.append) == 0


def test_v2_refuses_an_empty_only(monkeypatch):
    """--only with no job id would run the whole queue, held-out seal included, as --blocks with no block name
    would; v1 keeps running the whole queue then, as it did."""
    use_study(monkeypatch, "v2")
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: pytest.fail("the queue ran"))
    args = ["--no-caffeinate", "--no-health-check", "--no-freeze-check", "--stop-at", "none", "--night", "n",
            "--gateway", "http://127.0.0.1:9"]
    for mode in ([], ["--plan"]):
        lines: list[str] = []
        assert night_mod.main(args + ["--only"] + mode, log=lines.append) == 2
        assert lines == ["refused: --only names no job"], lines
    use_study(monkeypatch, "v1")
    seen: list[dict] = []
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: seen.append(k) or {"counts": {}})
    assert night_mod.main(args + ["--only"], log=lambda s: None) == 0
    assert len(seen) == 1 and seen[0]["only"] == []


def test_v2_night_and_preflight_refuse_without_the_analysis_record(monkeypatch, tmp_path):
    """v2's record comes after the freezes and before any run, and is refused once a run exists: a night started
    without it could never be analyzed as pre-registered, so the night refuses before any call and the preflight
    fails. v1's night and preflight read no such record."""
    use_study(monkeypatch, "v2")
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    monkeypatch.setattr(night_mod, "healthy", lambda u, timeout=5.0: True)      # no request leaves the test
    ran: list[dict] = []
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: ran.append(k) or {"counts": {}})
    assert night_mod.ANALYSIS_RECORD == load_script("make_figdata").RECORD_FILE
    args = ["--no-caffeinate", "--no-health-check", "--no-freeze-check", "--stop-at", "none", "--night", "n",
            "--gateway", "http://127.0.0.1:9", "--only", "A0"]
    want = ("refused: no analysis record (results/v2/frozen/analysis.json): make it before any run "
            "(docs/V2-RUNBOOK.md, step 3)")
    name = "the analysis record exists"
    nt = night_mod.Night(night_id="t", gateway="http://127.0.0.1:9", conds={})
    probe = lambda root: {"ollama": {"models": {}}, "gatewise": {}}                                # noqa: E731

    def preflight() -> dict[str, tuple[bool, str]]:
        return {n: (ok, d) for n, ok, d in night_mod.preflight(nt, ollama_url="http://127.0.0.1:9", probe=probe,
                                                                live_log=tmp_path / "none.jsonl", free_path=tmp_path)}

    path = Path(config.FROZEN_DIR) / night_mod.ANALYSIS_RECORD
    for case in ("missing", "unreadable", "another study", "no copy of the freezes"):
        if case == "unreadable":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{not json", encoding="utf-8")
        elif case == "another study":
            write_record(study="v1")
        elif case == "no copy of the freezes":
            write_record(freeze_contents=None)
        lines: list[str] = []
        assert night_mod.main(args, log=lines.append) == 2, case
        assert want in lines and ran == [], (case, lines)
        assert preflight()[name] == (False, want.removeprefix("refused: ")), case
        assert not (Path(config.RESULTS_DIR) / "night" / "n" / "queue.json").exists()
    write_record()
    assert night_mod.main(args, log=lambda s: None) == 0 and len(ran) == 1
    assert preflight()[name] == (True, "results/v2/frozen/analysis.json")
    use_study(monkeypatch, "v1")
    assert not (Path(config.FROZEN_DIR) / night_mod.ANALYSIS_RECORD).exists()
    assert name not in preflight()
    assert night_mod.main(args, log=lambda s: None) == 0 and len(ran) == 2


def test_v2_reads_no_room_gate_result_even_when_one_exists(monkeypatch):
    """v2 has no room gate: a room_gate.json under results/v2/ (written by hand, say) closes no natural arm, so
    the held-out seal still expects every natural run."""
    use_study(monkeypatch, "v2")
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    gate = Path(config.RESULTS_DIR) / "room_gate.json"
    gate.parent.mkdir(parents=True, exist_ok=True)
    gate.write_text(json.dumps({"natural_arm": {t: False for t in night_mod.TASKS}}), encoding="utf-8")
    assert night_mod.read_natural_arm() == {t: False for t in night_mod.TASKS}     # the file reads
    lines: list[str] = []
    assert night_mod.main(["--plan"], log=lines.append) == 0
    assert any("114 jobs" in line and "expects 60" in line and "waits for 48" in line for line in lines), lines
    assert any("has no room gate" in line for line in lines) and not any("skip" in line[:4] for line in lines)
    assert not any("natural arm closed" in line for line in lines)


def test_v2_has_no_room_command(monkeypatch, capsys):
    use_study(monkeypatch, "v2")
    assert opening.main(["room"]) == 2
    assert "study v2 has no room opening" in capsys.readouterr().err


# --------------------------------------------------------------------------- the stub night

class CallLog:
    """Makes the stub gateway write one call-log line per request into config.CALL_LOG, with the fields gatewise
    writes that the runner and the seals read."""

    def __init__(self, server, monkeypatch) -> None:
        self.lock = threading.Lock()
        self.on = True
        answer = server._answer

        def logged(path, body, headers):
            status, payload, extra = answer(path, body, headers)
            if self.on:
                self.write(body, headers, status, payload)
            return status, payload, extra

        monkeypatch.setattr(server, "_answer", logged)

    def write(self, body, headers, status, payload) -> None:
        g = payload.get("gateway") if isinstance(payload, dict) else None
        choices = payload.get("choices") if isinstance(payload, dict) else None
        messages = body.get("messages") or []
        rec = {"call_id": (g or {}).get("call_id"), "prompt_id": headers.get("x-prompt-id"),
               "prompt_version": headers.get("x-prompt-version"), "experiment": headers.get("x-experiment"),
               "requested": body.get("model"), "served": (g or {}).get("served_model"),
               "messages_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
               "params": {"max_tokens": body.get("max_tokens")}, "status": status,
               "finish_reason": choices[0].get("finish_reason") if choices else None}
        path = Path(config.CALL_LOG)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def write_record(**doc) -> Path:
    """The study's analysis record as scripts/make_figdata.py --record writes it, in the fields the night reads."""
    path = Path(config.FROZEN_DIR) / night_mod.ANALYSIS_RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"study": config.STUDY, "freeze_contents": {}, **doc}), encoding="utf-8")
    return path


@pytest.fixture
def v2_night(tree, monkeypatch, stub_gateway):
    """Study v2 on the stub task: v2's splits file (v1's smoke ids, fresh folds and held-out ids), v2's F1 (the
    reference and v2's splits), the analysis record, v2's conditions, the stub task as the whole task set, and a
    logging gateway. Returns the runner's arguments."""
    use_study(monkeypatch, "v2", tree.root)
    monkeypatch.setattr(night_mod, "TASKS", ("stub",))
    shutil.copy2(REPO / "tasks" / "conditions_v2.json", tree.tasks / "conditions_v2.json")
    sp = {"smoke": SMOKE, "fold1": V2_FOLD1, "fold2": V2_FOLD2, "heldout": V2_HELD}
    doc = {"study": "v2", "seed": 2, "splits": list(sp), "tasks": {"stub": {"splits": sp}}}
    (tree.data / "splits_v2.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    files = {"reference/stub/reference.jsonl": sha256(tree.reference / "stub" / "reference.jsonl"),
             "data/splits_v2.json": sha256(tree.data / "splits_v2.json")}
    frozen = Path(config.FROZEN_DIR)
    frozen.mkdir(parents=True, exist_ok=True)
    (frozen / "F1.json").write_text(json.dumps({"layer": "F1", "files": files, "requires": {}, "settings": {}}),
                                    encoding="utf-8")
    write_record()
    stub_gateway.log = CallLog(stub_gateway, monkeypatch)
    return ["--tasks", "stub", "--tasks-dir", str(tree.tasks), "--data-dir", str(tree.data),
            "--gateway", config.GATEWAY_URL, "--no-health-check", "--no-freeze-check", "--no-caffeinate",
            "--stop-at", "none", "--night", "test"]


def _queue(night: str = "test") -> dict:
    return json.loads((Path(config.RESULTS_DIR) / "night" / night / "queue.json").read_text(encoding="utf-8"))


def _on(args: list[str], night: str) -> list[str]:
    """The runner's arguments with another night name."""
    i = args.index("--night")
    return args[:i + 1] + [night] + args[i + 2:]


def _experiments(server) -> list[str]:
    return [str(r["headers"].get("x-experiment") or "") for r in server.calls()]


def test_a_v2_queue_on_the_stub_task(v2_night, stub_gateway, tree):
    runs = Path(config.RUNS_DIR)
    assert runs == tree.root / "results" / "v2" / "runs"

    # night 1: the smoke, the shared first pass and the BASE and PLACEBO held-out passes
    lines: list[str] = []
    assert night_mod.main(_on(v2_night, "n1") + ["--blocks", "S", "A0", "A1", "H0"], log=lines.append) == 0
    queue_path = tree.root / "results" / "v2" / "night" / "n1" / "queue.json"
    assert queue_path.is_file() and not (tree.root / "results" / "night").exists()
    state1 = _queue("n1")
    jobs = state1["jobs"]
    assert state1["order"] == [j.id for j in night_mod.plan(conditions.load_conditions())]
    night1 = ["smoke", "A0", "A1", "stub.heldout.natural.BASE", "stub.heldout.planted.BASE",
              "stub.heldout.natural.PLACEBO"]
    assert sorted(jobs) == sorted(night1) and all(jobs[j]["status"] == "done" for j in night1), jobs
    check = json.loads((runs / "smoke" / night_mod.SMOKE_CHECK_FILE).read_text())
    assert check["passed"] and check["study"] == "v2" and check["parse"]["items"] == 3 * len(SMOKE)
    assert check["call_log"]["answers"] == check["call_log"]["found"] == 3 * len(SMOKE)
    assert jobs["smoke"]["answers_logged"] == 3 * len(SMOKE)
    a0 = json.loads((runs / "A0" / "manifest.json").read_text())
    assert a0["r0"]["calls"] > 0 and {s["split"] for s in a0["passes"]} == set(FOLDS)
    # the calls in order: the smoke, the dev passes, the judges, then the held-out passes
    rank = {"smoke": 0, "A0": 1, "A1": 2, "stub.heldout.natural.BASE": 3, "stub.heldout.planted.BASE": 3,
            "stub.heldout.natural.PLACEBO": 3}
    ranks = [rank[e.split("/")[0]] for e in _experiments(stub_gateway)]
    assert ranks == sorted(ranks) and set(ranks) == {0, 1, 2, 3}
    assert not seal_mod.stage_path("dev").exists() and not seal_mod.stage_path("heldout").exists()

    # night 2, its own queue: night 1's jobs are found done, the rest runs, the stages are sealed
    n1 = len(stub_gateway.calls())
    rc = night_mod.main(_on(v2_night, "n2"), log=lines.append)
    state = _queue("n2")
    jobs = state["jobs"]
    assert state["order"] == state1["order"] and state["order"][-1] == "heldout_seal"
    assert all(jobs[j]["status"] == "done" and jobs[j]["note"] == "found done" for j in night1)
    new = _experiments(stub_gateway)[n1:]
    assert not any(e.split("/")[0] in ("smoke", "A0", "A1") or e.startswith("stub.heldout.") for e in new)
    for fold in FOLDS:
        for variant in VARIANTS:
            for cid in DEV_CONDS:
                rid = f"stub.{fold}.{variant}.{cid}"
                assert jobs[rid]["status"] == "done", (rid, jobs[rid])
                assert jobs[rid + ".heldout"]["status"] == "done", (rid, jobs[rid + ".heldout"])
                assert seal_mod.verify_run(rid) == [] and seal_mod.verify_run(rid + ".heldout") == []
            cr = f"stub.{fold}.{variant}.CR"
            rm = json.loads((runs / f"stub.{fold}.{variant}.REFLECT" / "manifest.json").read_text())
            # the budget is CR's lines in the call log; a CR run whose calls were all cached has none
            logged = json.loads((runs / cr / "seal.json").read_text())["call_log"].get("calls", 0)
            assert rm["budget_from"] == cr and rm["budget"]["source"] == ("call_log" if logged else "manifest")
            assert rm["budget"]["total"] == logged
            fk = json.loads((runs / f"stub.{fold}.{variant}.CR-floorK3" / "manifest.json").read_text())
            assert fk["overrides"] == {"K3_TEST": "floor"}
    for jid in night1[3:]:
        assert seal_mod.verify_run(jid) == []
    # CR commits the price rule on fold 1 and nothing on fold 2: only a changed prompt makes held-out calls
    assert jobs["stub.fold1.natural.CR"]["committed"] == 1 and jobs["stub.fold2.natural.CR"]["committed"] == 0
    assert jobs["stub.fold1.natural.CR.heldout"]["prompt_changed"] is True
    assert jobs["stub.fold2.natural.CR.heldout"]["prompt_changed"] is False
    assert any(e.startswith("stub.fold1.natural.CR.heldout/") for e in new)
    assert not any(e.startswith("stub.fold2.natural.CR.heldout/") for e in new)
    held = {r["key"]: r["value"] for r in map(json.loads, (runs / "stub.fold1.natural.CR.heldout" /
                                                            "outputs_heldout.jsonl").read_text().splitlines())}
    base = {r["key"]: r["value"] for r in map(json.loads, (runs / "stub.heldout.natural.BASE" /
                                                            "outputs_heldout.jsonl").read_text().splitlines())}
    assert held["s09::price"] != base["s09::price"] and held["s09::product"] == base["s09::product"]
    # the queue's held-out runs of CR and REFLECT come after every CR and REFLECT run and before CR-floorK3's
    # runs, whose own held-out runs come last
    order = state["order"]

    def at(cids, suffix=""):
        return [order.index(f"stub.{f}.{v}.{c}{suffix}") for f in FOLDS for v in VARIANTS for c in cids]

    assert max(at(("CR", "REFLECT"))) < min(at(("CR", "REFLECT"), ".heldout"))
    assert max(at(("CR", "REFLECT"), ".heldout")) < min(at(("CR-floorK3",)))
    assert max(at(("CR-floorK3",))) < min(at(("CR-floorK3",), ".heldout"))

    # the stage seals, under results/v2/frozen
    frozen = tree.root / "results" / "v2" / "frozen"
    assert seal_mod.stage_path("dev") == frozen / "dev_seal.json"
    dev = json.loads((frozen / "dev_seal.json").read_text())
    assert set(dev["runs"]) == {f"stub.{f}.{v}.{c}" for f in FOLDS for v in VARIANTS for c in DEV_CONDS}
    assert dev["call_log"]["present"] and seal_mod.verify_stage("dev") == []
    expect = json.loads((Path(config.RESULTS_DIR) / "night" / "n2" / "heldout_expect.json").read_text())
    assert len(expect) == 3 + 12 and jobs["heldout_seal"]["status"] == "done"
    held_seal = json.loads((frozen / "heldout_seal.json").read_text())
    assert sorted(held_seal["expected"]) == sorted(expect) and set(expect) <= set(held_seal["runs"])
    assert seal_mod.verify_stage("heldout") == []

    # the dev opening ran in the queue; the held-out opening is made by hand; both are v2's markers
    assert jobs["dev_opening"]["status"] == "done" and rc == 0
    assert (tree.reference / "v2" / "dev_opened.json").is_file() and not (tree.reference / "dev_opened.json").exists()
    gold = reference.load_reference("stub", V2_FOLD1 + V2_FOLD2, kind="dev")
    assert gold == {i: STUB_GOLD[i] for i in V2_FOLD1 + V2_FOLD2}
    with pytest.raises(reference.NotOpened):
        reference.load_reference("stub", V2_HELD, kind="heldout")
    assert opening.main(["heldout"]) == 0
    assert (tree.reference / "v2" / "opened.json").is_file() and not (tree.reference / "opened.json").exists()
    marker = json.loads((tree.reference / "v2" / "opened.json").read_text())
    assert marker["study"] == "v2" and marker["splits_file"] == "data/splits_v2.json"
    assert reference.load_reference("stub", V2_HELD, kind="heldout") == {i: STUB_GOLD[i] for i in V2_HELD}

    # resuming after the night: every job is found done and no request reaches the gateway again
    n = len(stub_gateway.calls())
    assert night_mod.main(_on(v2_night, "n2"), log=lambda s: None) == 0
    again = _queue("n2")["jobs"]
    assert len(stub_gateway.calls()) == n
    assert all(again[j]["status"] == "done" for j in jobs if jobs[j]["status"] == "done")


def test_a_failed_smoke_check_stops_every_call_after_it(v2_night, stub_gateway):
    # the task model answers no JSON: the smoke's parse failures are over the limit
    stub_gateway.handlers["task"] = lambda body, headers, world: "I cannot answer in JSON today."
    lines: list[str] = []
    assert night_mod.main(v2_night + ["--no-heldout-seal"], log=lines.append) == 1
    jobs = _queue()["jobs"]
    assert jobs["smoke"]["status"] == "failed" and "parse failures" in jobs["smoke"]["error"]
    assert jobs["A0"]["status"] == "skipped" and jobs["A0"]["reason"] == "needs smoke"
    assert jobs["stub.heldout.natural.BASE"]["reason"] == "needs smoke"
    assert jobs["stub.fold1.natural.CR"]["reason"] == "needs A1"
    assert jobs["stub.fold1.natural.CR-floorK3"]["reason"] == "needs A1, stub.fold1.natural.CR"
    assert all(e.startswith("smoke/") for e in _experiments(stub_gateway))
    check = json.loads((Path(config.RUNS_DIR) / "smoke" / night_mod.SMOKE_CHECK_FILE).read_text())
    assert not check["passed"] and check["parse"]["share"] == 1.0
    assert not night_mod.is_done(night_mod.plan_v2(conditions.load_conditions(), tasks=["stub"])[0],
                                 night_mod.Night(night_id="test", gateway="", conds={}))


def test_a_smoke_whose_answers_are_not_in_the_call_log_fails(v2_night, stub_gateway):
    # a gateway that logs elsewhere (started with another CR_STUDY): the study's call log holds no smoke line
    stub_gateway.log.on = False
    assert night_mod.main(v2_night + ["--blocks", "S", "A0"], log=lambda s: None) == 1
    jobs = _queue()["jobs"]
    assert jobs["smoke"]["status"] == "failed" and "not in the call log" in jobs["smoke"]["error"]
    assert "CR_STUDY=v2" in jobs["smoke"]["error"] and jobs["A0"]["reason"] == "needs smoke"
    assert all(e.startswith("smoke/") for e in _experiments(stub_gateway))


def test_the_v2_queue_stops_at_the_job_limit_and_resumes(v2_night, stub_gateway):
    args = v2_night + ["--no-heldout-seal"]
    assert night_mod.main(args + ["--max-jobs", "1"], log=lambda s: None) == 0
    jobs = _queue()["jobs"]
    assert jobs["smoke"]["status"] == "done"
    assert jobs["A0"]["status"] == "stopped" and jobs["A0"]["reason"] == "the job limit was reached"
    assert night_mod.main(args + ["--only", "A0"], log=lambda s: None) == 0
    assert _queue()["jobs"]["A0"]["status"] == "done"


def test_v2_waits_for_a_runner_of_its_own_study(monkeypatch, tree):
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "scripts/run_task_passes.py"])
    try:
        use_study(monkeypatch, "v1", tree.root)
        v1_dir = Path(config.RESULTS_DIR) / night_mod.RUNNER_PID_DIR
        v1_dir.mkdir(parents=True, exist_ok=True)
        (v1_dir / "a0.pid").write_text(f"{p.pid}\n")
        assert [b["file"] for b in night_mod.other_runners()] == ["a0.pid"]
        use_study(monkeypatch, "v2", tree.root)
        assert night_mod.other_runners() == []                 # v1's pid files are not v2's runners
        v2_dir = tree.root / "results" / "v2" / "run"
        v2_dir.mkdir(parents=True, exist_ok=True)
        (v2_dir / "smoke.pid").write_text(f"{p.pid}\n")
        (v2_dir / "gateway8100.pid").write_text(f"{os.getpid()}\n")
        assert [b["file"] for b in night_mod.other_runners()] == ["smoke.pid"]
    finally:
        p.kill()
        p.wait()
