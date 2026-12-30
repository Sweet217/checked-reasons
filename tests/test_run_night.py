"""The night runner: queue order, resuming, budget reading, and a main-tier night on the stub task."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import pytest

from checked_reasons import conditions, config

REPO = Path(__file__).resolve().parent.parent


def _script(name: str):
    mod_name = f"cr_script_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


night_mod = _script("run_night")
seal_mod = _script("seal")


@pytest.fixture(autouse=True)
def _study_v1(monkeypatch):
    """These are v1's queue tests: they run as study v1 whatever CR_STUDY says (v2's queue is tested in
    tests/test_run_night_v2.py)."""
    for name, value in config.study_settings("v1", Path(config.REFERENCE_DIR).parent).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")


@pytest.fixture
def conds():
    return conditions.load_conditions()


@pytest.fixture
def stub_only(monkeypatch):
    """The stub task is the whole pre-registered task set (the seals expect its runs and no others)."""
    monkeypatch.setattr(night_mod, "TASKS", ("stub",))


def _ids(jobs):
    return [j.id for j in jobs]


# --------------------------------------------------------------------------- the queue

def test_queue_order_follows_the_night(conds):
    jobs = night_mod.plan(conds)
    ids = _ids(jobs)
    pos = {j: i for i, j in enumerate(ids)}
    assert len(ids) == len(set(ids))
    assert ids[0] == "A0" and ids[-1] == "heldout_seal"
    assert pos["A0"] < pos["e2e.heldout.natural.BASE"] < pos["A1"] < pos["squad2.fold1.natural.CR"]
    first_c = min(pos[j.id] for j in jobs if j.block == "C")
    last_b = max(pos[j.id] for j in jobs if j.block == "B")
    first_d = min(pos[j.id] for j in jobs if j.block == "D")
    assert last_b < first_c < first_d < pos["dev_seal"] < pos["dev_opening"]
    # fold 1 of every task before fold 2 within B
    assert pos["cord.fold1.planted.CR"] < pos["squad2.fold2.natural.CR"]
    # every held-out run follows its dev run at once; every REFLECT follows its CR run
    for i, j in enumerate(jobs):
        if j.kind == "heldout":
            assert ids[i - 1] == j.source and j.depends == (j.source,)
        if j.kind in ("reflect", "oracle"):
            assert j.source == f"{j.task}.{j.fold}.{j.variant}.CR" and pos[j.source] < i
    # D: the six ablations, planted, fold 1, e2e and banking77 only, with held-out subsamples
    d = [j for j in jobs if j.block == "D" and j.kind == "loop"]
    assert {j.task for j in d} == {"e2e", "banking77"} and {j.variant for j in d} == {"planted"}
    assert sorted({j.condition for j in d}) == sorted(night_mod.ABLATIONS) and {j.fold for j in d} == {"fold1"}
    assert {j.subsample for j in jobs if j.block == "D" and j.kind == "heldout"} == {150, 250}
    # tier 2 opens with ORACLE planted, after the dev opening; CR-goldflags waits for it as well
    t2 = [j for j in jobs if j.tier == 2]
    assert t2[0].condition == "ORACLE" and t2[0].variant == "planted" and pos[t2[0].id] > pos["dev_opening"]
    assert all(j.after == "dev_opening" for j in jobs if j.condition in ("ORACLE", "CR-goldflags"))
    t2_order = []
    for j in t2:
        tag = "fold3" if j.fold == "fold3" else j.condition
        if j.condition in night_mod.ABLATIONS:
            tag = f"abl-{j.variant}"
        if j.kind == "fixed":
            tag = "PLACEBO-planted"
        if not t2_order or t2_order[-1] != tag:
            t2_order.append(tag)
    assert t2_order[:4] == ["ORACLE", "fold3", "abl-planted", "abl-natural"]
    assert t2_order[4:] == ["ORACLE", "CR-none", "REFLECT-raw", "CR-zerobreak", "PLACEBO-planted", "CR-noveto",
                            "CR-nofloor", "CR-goldflags"]
    assert {j.task for j in t2 if j.condition in night_mod.ABLATIONS and j.variant == "planted"} == {"squad2", "cord"}
    # tier 3 after tier 2; TT-repair has no runner; SELF8 gets its own BASE on the same task model
    t3 = [j for j in jobs if j.tier == 3]
    assert min(pos[j.id] for j in t3) > max(pos[j.id] for j in t2)
    assert all(j.kind == "test_time" for j in t3 if j.condition == "TT-repair")
    assert "e2e.heldout.planted.BASE-SELF8" in pos and "e2e.heldout.planted.BASE-J32" not in pos


def test_every_cr_run_waits_for_its_folds_first_pass(conds):
    # CR's call log is REFLECT's budget, so the shared first pass must be in the cache before CR runs: CR on folds
    # 1 and 2 waits for A1, and fold 3 gets a first pass of its own (A0.fold3 then A1.fold3) before its CR runs.
    for d_tier2 in (False, True):
        jobs = night_mod.plan(conds, d_tier2=d_tier2)
        pos = {j.id: i for i, j in enumerate(jobs)}
        by_id = {j.id: j for j in jobs}
        cr = [j for j in jobs if j.kind == "loop" and j.condition == "CR"]
        assert {j.fold for j in cr} == {"fold1", "fold2", "fold3"}
        for j in cr:
            first = "A1" if j.fold in night_mod.MAIN_FOLDS else "A1.fold3"
            assert j.depends == (first,) and pos[first] < pos[j.id], j.id
        a0, a1 = by_id["A0.fold3"], by_id["A1.fold3"]
        assert (a0.kind, a0.fold, a0.tier, a0.depends) == ("passes", "fold3", 2, ())
        assert (a1.kind, a1.fold, a1.tier, a1.depends) == ("judges", "fold3", 2, ("A0.fold3",))
        assert set(a0.tasks) == set(a1.tasks) == set(night_mod.TASKS)
        assert pos["e2e.fold1.planted.ORACLE"] < pos["A0.fold3"] < pos["A1.fold3"] < pos["squad2.fold3.natural.CR"]
        assert by_id["A0"].fold == by_id["A1"].fold == ""
    assert "A0.fold3" not in _ids(night_mod.plan(conds, tiers=[1]))
    t2 = {j.id: j for j in night_mod.plan(conds, tiers=[2])}
    assert "A0" not in t2 and "A1.fold3" in t2 and t2["cord.fold3.planted.CR"].depends == ("A1.fold3",)


def test_block_d_can_open_tier_two(conds):
    jobs = night_mod.plan(conds, d_tier2=True)
    pos = {j.id: i for i, j in enumerate(jobs)}
    d = [j for j in jobs if j.block == "D"]
    assert d and all(j.tier == 2 and j.after == "dev_opening" for j in d)
    assert min(pos[j.id] for j in d) > pos["dev_opening"]
    assert min(pos[j.id] for j in d) < pos["e2e.fold1.planted.ORACLE"]
    assert not [j for j in night_mod.expected_heldout(jobs) if ".CR-no" in j]


def test_tiers_and_tasks_narrow_the_queue(conds):
    jobs = night_mod.plan(conds, tasks=["e2e"], tiers=[1])
    assert {j.task for j in jobs if j.task} == {"e2e"}
    assert {j.tier for j in jobs} == {0, 1}
    assert "dev_seal" in _ids(jobs) and not any(j.condition == "ORACLE" for j in jobs)
    expect = night_mod.expected_heldout(jobs)
    assert len(expect) == 3 + 4 + 4 + 6       # fixed, CR, REFLECT, D
    jobs3 = night_mod.plan(conds, tasks=["squad2"], tiers=[3])
    assert "dev_seal" not in _ids(jobs3) and "A0" not in _ids(jobs3)
    assert night_mod.expected_heldout(jobs3) == []
    # the seals never follow the narrowed queue: the pre-registered main tier covers every task
    prereg = night_mod.preregistered(conds, tasks=["e2e"])
    assert {j.task for j in prereg if j.task} == set(night_mod.TASKS)
    assert len(night_mod.expected_heldout(prereg)) == 4 * (3 + 4 + 4) + 2 * 6
    assert len(night_mod.main_tier_dev_runs(prereg)) == 4 * (4 + 4) + 2 * 6


def test_every_condition_of_the_queue_is_in_the_file(conds):
    used = {j.condition for j in night_mod.plan(conds) if j.condition}
    assert used <= set(conds)
    assert used == set(conds)                     # every condition is scheduled somewhere


def test_unknown_condition_refuses_the_plan(conds):
    smaller = {k: v for k, v in conds.items() if k != "CR-nofloor"}
    with pytest.raises(KeyError):
        night_mod.plan(smaller)


def test_subsample_is_seeded_and_keeps_file_order(stub_task):
    items = stub_task.items("dev")
    a = night_mod.subsample_items(stub_task, items, 5)
    b = night_mod.subsample_items(stub_task, list(reversed(items)), 5)
    assert len(a) == 5 and {i.id for i in a} == {i.id for i in b}
    assert [i.id for i in a] == sorted(i.id for i in a)
    assert night_mod.subsample_items(stub_task, items, 0) == items
    assert night_mod.subsample_items(stub_task, items, 99) == items


def test_stop_time_is_the_next_one():
    now = dt.datetime(2026, 12, 28, 19, 50)
    assert night_mod.stop_time("07:00", now) == dt.datetime(2026, 12, 29, 7, 0)
    assert night_mod.stop_time("21:00", now) == dt.datetime(2026, 12, 28, 21, 0)
    assert night_mod.stop_time("none", now) is None


def test_fold_seeds():
    assert [night_mod.fold_seed(f) for f in ("fold1", "fold2", "fold3")] == list(config.FOLD_SEEDS)


# --------------------------------------------------------------------------- the REFLECT budget

def test_budget_is_read_from_the_call_log(tmp_path):
    log = tmp_path / "calls.jsonl"
    lines = [
        {"experiment": "e2e.fold1.planted.CR/CR/fold1", "status": 200, "requested": "qwen2.5:1.5b"},
        {"experiment": "e2e.fold1.planted.CR/CR/fold1", "status": 200, "requested": "qwen2.5:1.5b"},
        {"experiment": "e2e.fold1.planted.CR/CR/fold1", "status": 200, "requested": "qwen3:8b"},
        {"experiment": "e2e.fold1.planted.CR/CR/fold1", "status": 503, "requested": "qwen3:8b"},
        {"experiment": "e2e.fold1.planted.CR-none/CR-none/fold1", "status": 200, "requested": "qwen3:8b"},
        {"experiment": "e2e.fold1.planted.CR.heldout/heldout", "status": 200, "requested": "qwen2.5:1.5b"},
        {"experiment": "A1/BASE-planted/fold1", "status": 200, "requested": "qwen3:8b"},
    ]
    log.write_text("".join(json.dumps(x) + "\n" for x in lines) + '{"partial": ')
    calls = night_mod.run_calls("e2e.fold1.planted.CR", task_model="qwen2.5:1.5b", call_log=log)
    assert calls == {"task_calls": 2, "critic_calls": 1, "total": 3, "source": "call_log", "log_lines": 4}


def test_budget_falls_back_to_the_manifest(tmp_path):
    manifest = {"calls": {"by_model": {"qwen2.5:1.5b": 40, "qwen3:8b": 25}}}
    calls = night_mod.run_calls("x.fold1.natural.CR", task_model="qwen2.5:1.5b", call_log=tmp_path / "none.jsonl",
                                manifest=manifest)
    assert (calls["task_calls"], calls["critic_calls"], calls["source"]) == (40, 25, "manifest")


def test_settings_a_runner_does_not_take_refuse_the_job():
    def runner(*, task, budget):
        return (task, budget)

    assert night_mod._call_with_settings(runner, {"task": 1, "budget": 2}, {"selection": True},
                                         "run_reflect") == (1, 2)
    with pytest.raises(night_mod.JobError):
        night_mod._call_with_settings(runner, {"task": 1, "budget": 2}, {"selection": False}, "run_reflect")
    assert night_mod._call_with_settings(runner, {"task": 1, "budget": 2}, {"failures": "gold"},
                                         "run_oracle") == (1, 2)

    def takes(*, task, budget, selection=True):
        return selection

    assert night_mod._call_with_settings(takes, {"task": 1, "budget": 2}, {"selection": False},
                                         "run_reflect") is False


def test_reflect_settings_reach_the_reflector(conds):
    from checked_reasons import reflect
    import inspect
    params = inspect.signature(reflect.run_reflect).parameters
    for cid in ("REFLECT", "REFLECT-raw"):
        for k in conds[cid].settings:
            assert k in params, (cid, k)
    assert conds["REFLECT"].settings["selection"] is True and conds["REFLECT-raw"].settings["selection"] is False


# --------------------------------------------------------------------------- preflight

def test_preflight_reports_each_check(tmp_path, stub_gateway, monkeypatch):
    live = tmp_path / "live.jsonl"
    live.write_text("{}\n")
    old = time.time() - 3600
    os.utime(live, (old, old))
    night = night_mod.Night(night_id="t", gateway=stub_gateway.url, conds={})

    def probe(root):
        return {"ollama": {"version": config.OLLAMA_VERSION,
                           "models": {m: {"present": True, "digest": config.MODEL_DIGESTS.get(m, "") + "0" * 52}
                                      for m in night_mod.freeze.models_used()}},
                "gatewise": {"code_sha256": "x"}}

    checks = dict((name, (ok, detail)) for name, ok, detail in night_mod.preflight(
        night, ollama_url="http://127.0.0.1:9", live_log=live, probe=probe, free_path=tmp_path))
    assert checks["experiment gateway not live"][0] is True
    assert checks["live gateway idle"][0] is True
    assert checks["nothing else on Ollama"][0] is False          # nothing answers on port 9
    assert checks["model digests pinned"][0] is True
    assert checks["F1 checks (with the environment: digests match F1)"][0] is False   # not frozen in a test
    assert checks["at least 1 GB free"][0] is True
    os.utime(live, None)
    busy = dict((n, ok) for n, ok, _ in night_mod.preflight(night, ollama_url="http://127.0.0.1:9", live_log=live,
                                                            probe=probe, free_path=tmp_path))
    assert busy["live gateway idle"] is False


def test_the_live_gateway_is_refused(conds):
    assert night_mod.is_live("http://localhost:8000") and not night_mod.is_live("http://localhost:8100")
    assert night_mod.main(["--gateway", "http://localhost:8000", "--no-caffeinate"], log=lambda s: None) == 2


# --------------------------------------------------------------------------- a night on the stub task

def test_the_room_gate_closes_a_natural_arm(conds, tmp_path):
    jobs = night_mod.plan(conds, natural_arm={"e2e": False, "squad2": True})
    closed = [j for j in jobs if j.skip]
    assert closed and all(j.task == "e2e" and j.variant == "natural" and j.skip == night_mod.NO_ROOM
                          for j in closed)
    assert {j.kind for j in closed} == {"loop", "reflect", "oracle", "heldout"}
    by_id = {j.id: j for j in jobs}
    for jid in ("e2e.heldout.natural.BASE", "e2e.heldout.natural.PLACEBO", "e2e.fold1.planted.CR",
                "squad2.fold1.natural.CR", "cord.fold1.natural.REFLECT"):
        assert not by_id[jid].skip, jid                   # fixed runs, the planted arm and other tasks stay
    assert by_id["e2e.fold1.natural.CR"].skip and by_id["e2e.fold3.natural.REFLECT.heldout"].skip
    assert "e2e.fold1.natural.CR.heldout" not in night_mod.expected_heldout(jobs)
    assert "e2e.heldout.natural.BASE" in night_mod.expected_heldout(jobs)
    assert "e2e.fold1.natural.CR" not in night_mod.main_tier_dev_runs(jobs)
    assert any("no room" in line for line in night_mod._plan_lines(
        jobs, night_mod.Night(night_id="t", gateway="http://localhost:8100", conds=conds)))
    # read from the room gate's result file; none before it exists
    assert night_mod.read_natural_arm(tmp_path / "missing.json") is None
    path = tmp_path / "room_gate.json"
    path.write_text(json.dumps({"natural_arm": {"e2e": False, "cord": True}}), encoding="utf-8")
    assert night_mod.read_natural_arm(path) == {"e2e": False, "cord": True}
    path.write_text(json.dumps({"tasks": {}}), encoding="utf-8")
    with pytest.raises(night_mod.JobError):
        night_mod.read_natural_arm(path)


def _stub_night(stub_task_dir):
    tasks_dir, data_dir = stub_task_dir
    ids = [f"s{n:02d}" for n in range(1, 13)]
    splits = {"seed": 0, "splits": ["smoke", "fold1", "fold2", "heldout"],
              "tasks": {"stub": {"splits": {"smoke": ids[:4], "fold1": ids, "fold2": ids, "heldout": ids}}}}
    (data_dir / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    return ["--tasks", "stub", "--tiers", "1", "--tasks-dir", str(tasks_dir), "--data-dir", str(data_dir),
            "--gateway", config.GATEWAY_URL, "--no-health-check", "--no-freeze-check", "--no-caffeinate",
            "--stop-at", "none", "--night", "test"]


def test_a_main_tier_night_on_the_stub_task(stub_task_dir, stub_gateway, stub_only):
    args = _stub_night(stub_task_dir)
    runs = Path(config.RUNS_DIR)
    # a folder an interrupted REFLECT attempt left is moved aside, never deleted
    left = runs / "stub.fold1.natural.REFLECT"
    left.mkdir(parents=True)
    (left / "reflect_rounds.jsonl").write_text("{}\n", encoding="utf-8")
    lines: list[str] = []
    rc = night_mod.main(args, log=lines.append)
    state = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "queue.json").read_text())
    jobs = state["jobs"]
    assert (runs / "stub.fold1.natural.REFLECT.interrupted-1" / "reflect_rounds.jsonl").is_file()
    for jid in ("A0", "A1", "stub.heldout.natural.BASE", "stub.heldout.planted.BASE",
                "stub.heldout.natural.PLACEBO"):
        assert jobs[jid]["status"] == "done", (jid, jobs[jid])
    for fold in ("fold1", "fold2"):
        for variant in ("natural", "planted"):
            cr = f"stub.{fold}.{variant}.CR"
            assert jobs[cr]["status"] == "done" and jobs[cr]["committed"] == 1, jobs[cr]
            assert jobs[cr + ".heldout"]["status"] == "done"
            assert (runs / cr / "seal.json").is_file() and (runs / cr / "night.json").is_file()
            assert seal_mod.verify_run(cr) == [] and seal_mod.verify_run(cr + ".heldout") == []
            rf = f"stub.{fold}.{variant}.REFLECT"
            assert jobs[rf]["status"] == "done" and jobs[rf + ".heldout"]["status"] == "done", jobs[rf]
            assert seal_mod.verify_run(rf) == [] and seal_mod.verify_run(rf + ".heldout") == []
            rm = json.loads((runs / rf / "manifest.json").read_text())
            assert rm["budget_from"] == cr and rm["budget"]["source"] == "manifest"   # no call log in tests
            if fold == "fold1":       # the stub's fold 2 repeats fold 1's items, so its CR calls are all cached
                assert rm["budget"]["total"] > 0
    # the held-out run carries the CR prompt: the price rule fixes the shipping fee on held-out too
    held = json.loads((runs / "stub.fold1.natural.CR.heldout" / "manifest.json").read_text())
    final = json.loads((runs / "stub.fold1.natural.CR.heldout" / "prompt_final.json").read_text())
    assert held["source"]["kind"] == "history" and held["source"]["version"] == "v1"
    assert "RULES FOR Price:" in final["system"] and held["items"] == 12
    rows = {r["key"]: r["value"] for r in
            map(json.loads, (runs / "stub.fold1.natural.CR.heldout" / "outputs_heldout.jsonl").read_text().splitlines())}
    base = {r["key"]: r["value"] for r in
            map(json.loads, (runs / "stub.heldout.natural.BASE" / "outputs_heldout.jsonl").read_text().splitlines())}
    assert rows["s06::price"] != base["s06::price"]
    # the dev seal covers the CR runs; the dev opening refuses (nothing is frozen here)
    assert jobs["dev_seal"]["status"] == "done"
    dev = json.loads(seal_mod.stage_path("dev").read_text())
    assert {f"stub.{f}.{v}.CR" for f in ("fold1", "fold2") for v in ("natural", "planted")} <= set(dev["runs"])
    assert jobs["dev_opening"]["status"] == "failed" and "refused" in jobs["dev_opening"]["error"]
    # the held-out seal expects every tier-1 held-out run, and they all exist
    expect = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "heldout_expect.json").read_text())
    assert "stub.heldout.natural.BASE" in expect and "stub.fold2.planted.REFLECT.heldout" in expect
    assert len(expect) == 3 + 4 + 4
    assert jobs["heldout_seal"]["status"] == "done"
    held_seal = json.loads(seal_mod.stage_path("heldout").read_text())
    assert set(expect) <= set(held_seal["runs"]) and sorted(held_seal["expected"]) == sorted(expect)
    assert rc == 1                                         # the dev opening failed: nothing is frozen here
    # every run's manifest carries the gateway-free config hash F3 freezes
    m = json.loads((runs / "stub.fold1.natural.CR" / "manifest.json").read_text())
    assert m["config_sha256"] == conditions.config_sha256()
    assert json.loads((runs / "stub.fold1.natural.CR" / "seal.json").read_text())["config_sha256"] == \
        conditions.config_sha256()

    # resuming: every done job is found done and no request reaches the gateway again
    n = len(stub_gateway.calls())
    night_mod.main(args, log=lambda s: None)
    again = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "queue.json").read_text())["jobs"]
    assert len(stub_gateway.calls()) == n
    for jid, st in jobs.items():
        if st["status"] == "done":
            assert again[jid]["status"] == "done"


def test_the_queue_stops_at_the_job_limit_and_resumes(stub_task_dir, stub_gateway):
    args = _stub_night(stub_task_dir) + ["--no-heldout-seal"]
    night_mod.main(args + ["--max-jobs", "2"], log=lambda s: None)
    path = Path(config.RESULTS_DIR) / "night" / "test" / "queue.json"
    jobs = json.loads(path.read_text())["jobs"]
    assert jobs["A0"]["status"] == "done" and jobs["stub.heldout.natural.BASE"]["status"] == "done"
    assert jobs["stub.heldout.planted.BASE"]["status"] == "stopped"
    assert jobs["stub.fold1.natural.CR"]["status"] == "stopped"
    night_mod.main(args + ["--only", "stub.heldout.planted.BASE"], log=lambda s: None)
    jobs = json.loads(path.read_text())["jobs"]
    assert jobs["stub.heldout.planted.BASE"]["status"] == "done"
    assert "heldout_seal" not in jobs


def test_a_narrowed_queue_seals_no_stage(stub_task_dir, stub_gateway):
    # the stub task alone is not the pre-registered set: the dev seal waits for the other tasks' main tier,
    # so dev gold stays closed, and the held-out seal refuses while their held-out runs are missing
    args = _stub_night(stub_task_dir)
    rc = night_mod.main(args, log=lambda s: None)
    jobs = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "queue.json").read_text())["jobs"]
    assert jobs["stub.fold1.natural.CR"]["status"] == "done"
    assert jobs["dev_seal"]["status"] == "failed" and "main tier is not finished" in jobs["dev_seal"]["error"]
    assert "squad2.fold1.natural.CR" in jobs["dev_seal"]["error"]
    assert jobs["dev_opening"]["status"] == "skipped"
    assert not seal_mod.stage_path("dev").exists()
    assert jobs["heldout_seal"]["status"] == "failed" and not seal_mod.stage_path("heldout").exists()
    expect = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "heldout_expect.json").read_text())
    assert "squad2.heldout.natural.BASE" in expect and "stub.heldout.natural.BASE" in expect
    assert rc == 1


def test_a_closed_natural_arm_is_skipped_and_not_expected(stub_task_dir, stub_gateway, stub_only):
    path = Path(config.RESULTS_DIR) / "room_gate.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"natural_arm": {"stub": False}}), encoding="utf-8")
    lines: list[str] = []
    night_mod.main(_stub_night(stub_task_dir), log=lines.append)
    jobs = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "queue.json").read_text())["jobs"]
    for fold in ("fold1", "fold2"):
        for cid in ("CR", "REFLECT"):
            for suffix in ("", ".heldout"):
                st = jobs[f"stub.{fold}.natural.{cid}{suffix}"]
                assert st["status"] == "skipped" and st["reason"] == night_mod.NO_ROOM, st
        assert jobs[f"stub.{fold}.planted.CR"]["status"] == "done"
    assert not (Path(config.RUNS_DIR) / "stub.fold1.natural.CR").exists()
    assert jobs["stub.heldout.natural.BASE"]["status"] == "done"
    assert jobs["dev_seal"]["status"] == "done" and jobs["heldout_seal"]["status"] == "done"
    expect = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "heldout_expect.json").read_text())
    assert not [r for r in expect if ".natural.CR" in r or ".natural.REFLECT" in r]
    assert any("natural arm closed for stub" in line for line in lines)


def test_no_cr_run_makes_the_first_pass_when_the_judge_passes_failed(stub_task_dir, stub_gateway, monkeypatch,
                                                                     stub_only):
    # Without A1 the CR run would make every v0 critique, the second read and the placebo critiques itself, under
    # its own X-Experiment, and REFLECT's budget would absorb them; it waits instead.
    args = _stub_night(stub_task_dir) + ["--no-heldout-seal"]

    def broken(job, night):
        raise RuntimeError("the judges broke")

    monkeypatch.setitem(night_mod.RUNNERS, "judges", broken)
    night_mod.main(args, log=lambda s: None)
    jobs = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "queue.json").read_text())["jobs"]
    assert jobs["A0"]["status"] == "done" and jobs["A1"]["status"] == "failed"
    for fold in ("fold1", "fold2"):
        for variant in ("natural", "planted"):
            st = jobs[f"stub.{fold}.{variant}.CR"]
            assert st["status"] == "skipped" and st["reason"] == "needs A1", st
            assert jobs[f"stub.{fold}.{variant}.REFLECT"]["status"] == "skipped"
    assert not stub_gateway.calls("critic") and not stub_gateway.calls("second")


def _with_fold3(stub_task_dir, args: list[str]) -> list[str]:
    """The stub night with a fold 3 (8 of fold 1's items, so its peers and critiques are its own) and tiers 1
    and 2."""
    _, data_dir = stub_task_dir
    path = data_dir / "splits.json"
    splits = json.loads(path.read_text(encoding="utf-8"))
    splits["splits"].append("fold3")
    splits["tasks"]["stub"]["splits"]["fold3"] = list(splits["tasks"]["stub"]["splits"]["fold1"])[:8]
    path.write_text(json.dumps(splits), encoding="utf-8")
    i = args.index("--tiers")
    return args[:i + 1] + ["1", "2"] + args[i + 2:]


def test_fold_three_gets_its_own_first_pass_and_a0_a1_stay_done(stub_task_dir, stub_gateway, stub_only):
    from checked_reasons import prompts
    from checked_reasons.task import JsonTask
    args = _with_fold3(stub_task_dir, _stub_night(stub_task_dir)) + ["--no-heldout-seal"]
    runs = Path(config.RUNS_DIR)
    state_path = Path(config.RESULTS_DIR) / "night" / "test" / "queue.json"
    night_mod.main(args + ["--only", "A0", "A1"], log=lambda s: None)
    a0, a1 = ((runs / j / "manifest.json").read_bytes() for j in ("A0", "A1"))
    night_mod.main(args + ["--only", "A0.fold3", "A1.fold3"], log=lambda s: None)
    jobs = json.loads(state_path.read_text())["jobs"]
    assert jobs["A0.fold3"]["status"] == "done" and jobs["A1.fold3"]["status"] == "done", jobs
    fold3 = json.loads((runs / "A1.fold3" / "manifest.json").read_text())
    assert fold3["splits"] == ["fold3"] and "r0_critic" not in fold3
    assert "r0" not in json.loads((runs / "A0.fold3" / "manifest.json").read_text())
    # A0 and A1 are untouched and still found done (a resumed night does not run them again)
    assert (runs / "A0" / "manifest.json").read_bytes() == a0 and (runs / "A1" / "manifest.json").read_bytes() == a1
    tasks_dir, data_dir = stub_task_dir
    night = night_mod.Night(night_id="test", gateway=config.GATEWAY_URL, conds=conditions.load_conditions(),
                            tasks_dir=tasks_dir, data_dir=data_dir)
    by_id = {j.id: j for j in night_mod.plan(night.conds, tasks=["stub"], tiers=(1, 2))}
    assert all(night_mod.is_done(by_id[j], night) for j in ("A0", "A1", "A0.fold3", "A1.fold3"))
    # fold 3's CR run finds its whole first pass in the cache: no v0 or placebo task call, no second read
    task = JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    first_pass = {prompts.v0(task, "planted").prompt_sha8, prompts.placebo(task, "planted").prompt_sha8}
    n = len(stub_gateway.requests)
    night_mod.main(args + ["--only", "stub.fold3.planted.CR"], log=lambda s: None)
    assert json.loads(state_path.read_text())["jobs"]["stub.fold3.planted.CR"]["status"] == "done"
    during = stub_gateway.requests[n:]
    assert not [r for r in during if r["headers"].get("x-prompt-id") == "task"
                and r["headers"].get("x-prompt-version") in first_pass]
    assert not [r for r in during if r["headers"].get("x-prompt-id") == "second"]
    # its round-1 critiques of v0 are A1.fold3's answers, not calls of its own
    def critic_ids(path: Path) -> set[str]:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        return {r["call_id"] for r in rows if r.get("settled_by") == "critic"}

    round1 = critic_ids(runs / "stub.fold3.planted.CR" / "critiques_round1.jsonl")
    assert round1 and round1 <= critic_ids(runs / "A1.fold3" / "critiques" / "stub.fold3.planted.v0.jsonl")


def test_a_job_whose_dependency_failed_is_skipped(stub_task_dir, stub_gateway, conds, monkeypatch, stub_only):
    args = _stub_night(stub_task_dir) + ["--no-heldout-seal"]

    def broken(job, night):
        raise RuntimeError("the loop broke")

    monkeypatch.setitem(night_mod.RUNNERS, "loop", broken)
    night_mod.main(args, log=lambda s: None)
    jobs = json.loads((Path(config.RESULTS_DIR) / "night" / "test" / "queue.json").read_text())["jobs"]
    assert jobs["stub.fold1.natural.CR"]["status"] == "failed"
    assert "the loop broke" in jobs["stub.fold1.natural.CR"]["error"]
    assert jobs["stub.fold1.natural.CR.heldout"]["status"] == "skipped"
    assert jobs["stub.fold1.natural.REFLECT"]["status"] == "skipped"
    assert "errors.log" in os.listdir(Path(config.RESULTS_DIR) / "night" / "test")
    assert jobs["dev_seal"]["status"] == "failed"          # no dev run to seal


# --------------------------------------------------------------------------- other runners and a stale A0

@pytest.fixture
def sleeper():
    """A live process whose command line names one of this repository's scripts, like a runner started by hand."""
    import subprocess
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "scripts/run_task_passes.py"])
    yield p
    p.kill()
    p.wait()


def _pid_dir(tmp_path):
    d = Path(config.RESULTS_DIR) / night_mod.RUNNER_PID_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_a_live_runner_pid_file_is_found_and_services_are_not(sleeper, tmp_path):
    d = _pid_dir(tmp_path)
    (d / "a0.pid").write_text(f"{sleeper.pid}\n")
    (d / "gateway8100.pid").write_text(f"{sleeper.pid}\n")        # a service the night needs: never waited for
    (d / "old.pid").write_text("999999\n")                        # no such process
    (d / "other.pid").write_text(f"{os.getpid()}\n")              # this process itself
    busy = night_mod.other_runners()
    assert [b["file"] for b in busy] == ["a0.pid"] and busy[0]["pid"] == sleeper.pid
    assert "scripts/run_task_passes.py" in busy[0]["command"]
    sleeper.kill()
    sleeper.wait()
    assert night_mod.other_runners() == []


def test_a_reused_pid_of_another_program_does_not_count(tmp_path):
    import subprocess
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (_pid_dir(tmp_path) / "a0.pid").write_text(f"{p.pid}\n")
        assert night_mod.other_runners() == []
    finally:
        p.kill()
        p.wait()


def test_preflight_fails_while_a0_runs(sleeper, tmp_path, stub_gateway):
    (_pid_dir(tmp_path) / "a0.pid").write_text(f"{sleeper.pid}\n")
    night = night_mod.Night(night_id="t", gateway=stub_gateway.url, conds={})
    checks = {n: (ok, d) for n, ok, d in night_mod.preflight(night, ollama_url="http://127.0.0.1:9",
                                                             live_log=tmp_path / "none", free_path=tmp_path,
                                                             probe=lambda r: {})}
    assert checks["no other runner"][0] is False and str(sleeper.pid) in checks["no other runner"][1]
    sleeper.kill()
    sleeper.wait()
    checks = {n: ok for n, ok, _ in night_mod.preflight(night, ollama_url="http://127.0.0.1:9",
                                                        live_log=tmp_path / "none", free_path=tmp_path,
                                                        probe=lambda r: {})}
    assert checks["no other runner"] is True


def test_the_night_refuses_or_waits_while_a0_runs(sleeper, tmp_path, stub_task_dir, stub_gateway, stub_only,
                                                  monkeypatch):
    (_pid_dir(tmp_path) / "a0.pid").write_text(f"{sleeper.pid}\n")
    args = _stub_night(stub_task_dir)
    lines: list[str] = []
    assert night_mod.main(args + ["--no-wait"], log=lines.append) == 2
    assert any("refused: another runner" in s for s in lines)
    assert len(stub_gateway.calls()) == 0
    # waiting: the queue starts only once the runner is gone (here it ends after the first poll)
    polls = []

    def fake_sleep(s):
        polls.append(s)
        sleeper.kill()
        sleeper.wait()

    monkeypatch.setattr(night_mod.time, "sleep", fake_sleep)
    lines.clear()
    night_mod.main(args + ["--only", "A0"], log=lines.append)
    assert polls and any(s.startswith("waiting for a0.pid") for s in lines)
    assert len(stub_gateway.calls()) > 0


def test_the_wait_gives_up_at_the_stop_time(sleeper, tmp_path):
    (_pid_dir(tmp_path) / "a0.pid").write_text(f"{sleeper.pid}\n")
    night = night_mod.Night(night_id="t", gateway="http://127.0.0.1:9", conds={}, log=lambda s: None)
    past = dt.datetime.now() - dt.timedelta(minutes=1)
    assert night_mod.wait_for_runners(night, stop_at=past, sleep=lambda s: None) is False


def test_a0_with_a_pass_under_an_old_prompt_is_not_done(stub_task_dir, stub_gateway, stub_only):
    """A spec changed after A0 ran one of its passes: A0 is not done, and running it again re-runs only that pass
    (the others are cache hits) without a second set of R0 repeats."""
    args = _stub_night(stub_task_dir)
    night_mod.main(args + ["--only", "A0"], log=lambda s: None)
    night = night_mod.Night(night_id="t", gateway=stub_gateway.url, conds=conditions.load_conditions(),
                            tasks_dir=stub_task_dir[0], data_dir=stub_task_dir[1])
    a0 = next(j for j in night_mod.plan(night.conds, tasks=["stub"], tiers=(1,)) if j.id == "A0")
    assert night_mod.is_done(a0, night) and night_mod.stale_passes(a0, night) == []
    path = Path(config.RUNS_DIR) / "A0" / "manifest.json"
    m = json.loads(path.read_text())
    r0_before = m["r0"]
    target = next(s for s in m["passes"] if s["id"] == "stub.fold1.planted.v0")
    target["prompt_sha8"] = "00000000"
    path.write_text(json.dumps(m))
    stale = night_mod.stale_passes(a0, night)
    assert stale == ["stub.fold1.planted.v0 (prompt 00000000, now %s)" % next(
        s for s in json.loads((Path(config.RUNS_DIR) / "A0" / "manifest.json").read_text())["passes"]
        if s["id"] == "stub.fold2.planted.v0")["prompt_sha8"]]
    assert not night_mod.is_done(a0, night)
    n = len(stub_gateway.calls())
    night_mod.run_passes(a0, night)
    assert night_mod.is_done(a0, night)
    assert len(stub_gateway.calls()) == n                      # every pass a cache hit, and no new R0 repeats
    assert json.loads(path.read_text())["r0"] == r0_before


def test_a0_errors_count_only_when_a_new_attempt_could_change_them(stub_task_dir, stub_gateway, stub_only):
    """An answer cut at max_tokens is cached as it is, so a pass holding one is done; a failed call is asked again."""
    args = _stub_night(stub_task_dir)
    night_mod.main(args + ["--only", "A0"], log=lambda s: None)
    night = night_mod.Night(night_id="t", gateway=stub_gateway.url, conds=conditions.load_conditions(),
                            tasks_dir=stub_task_dir[0], data_dir=stub_task_dir[1])
    a0 = next(j for j in night_mod.plan(night.conds, tasks=["stub"], tiers=(1,)) if j.id == "A0")
    path = Path(config.RUNS_DIR) / "A0" / "manifest.json"
    m = json.loads(path.read_text())
    next(s for s in m["passes"] if s["id"] == "stub.heldout.natural.v0")["errors"] = 1
    path.write_text(json.dumps(m))
    rows_path = Path(config.RUNS_DIR) / "A0" / "passes" / "stub.heldout.natural.v0.jsonl"
    rows = [json.loads(x) for x in rows_path.read_text().splitlines()]
    rows[0]["error"] = "length: the answer was cut at max_tokens 256"
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert night_mod.is_done(a0, night)
    rows[0]["error"] = "http 503 overloaded: try later"
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert night_mod.stale_passes(a0, night) == ["stub.heldout.natural.v0 (1 failed calls to ask again)"]
    assert not night_mod.is_done(a0, night)
