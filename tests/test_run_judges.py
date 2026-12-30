"""The A1 runner, against the stub model server only: critiques of v0 and of the placebo changes, peers from v0,
the second read, R0 repeats, the cache guard and the gateway guard."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

from checked_reasons import cache, config, llm, prompts
from checked_reasons.task import JsonTask
from checked_reasons.types import Error

REPO = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_scripts_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rj = _load("run_judges")

SPLITS = {"smoke": ["s01", "s06", "s10"], "room": ["s02"], "fold1": ["s01", "s02", "s06", "s07", "s10", "s11"],
          "fold2": ["s03", "s04", "s05", "s08", "s09", "s12"], "fold3": ["s02"], "heldout": ["s03"]}


@pytest.fixture
def stub_dirs(stub_task_dir):
    tasks_dir, data_dir = stub_task_dir
    (data_dir / "splits.json").write_text(json.dumps({"tasks": {"stub": {"splits": SPLITS}}}), encoding="utf-8")
    return tasks_dir, data_dir


def _args(dirs, gateway: str, *extra: str) -> list[str]:
    tasks_dir, data_dir = dirs
    return ["--tasks", "stub", "--tasks-dir", str(tasks_dir), "--data-dir", str(data_dir), "--gateway", gateway,
            *extra]


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _user(call: dict) -> str:
    return next(m["content"] for m in call["body"]["messages"] if m["role"] == "user")


def test_missing_task_calls_stop_the_run_before_any_judge_call(stub_dirs, stub_gateway):
    logs: list[str] = []
    assert rj.main(_args(stub_dirs, stub_gateway.url), log=logs.append) == 2
    assert stub_gateway.requests == []
    assert any("not in the cache" in line for line in logs)


def test_a1_pass_files_and_manifest(stub_dirs, stub_gateway):
    logs: list[str] = []
    assert rj.main(_args(stub_dirs, stub_gateway.url, "--task-calls", "allow"), log=logs.append) == 0
    out = Path(config.RUNS_DIR) / "A1"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["block"] == "A1" and manifest["splits"] == ["fold1", "fold2"]
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["verdict_question_sha256"])
    fold1 = manifest["passes"]["stub"]["fold1"]
    assert fold1["items"] == 6 and set(fold1) >= {"natural", "planted", "second"}

    v0 = _rows(out / "critiques" / "stub.fold1.natural.v0.jsonl")
    assert len(v0) == 6 * 3
    by_key = {r["key"]: r for r in v0}
    assert by_key["s06::price"]["verdict"] == "wrong_kind_of_thing" and by_key["s06::price"]["checked"] is True
    assert by_key["s10::product"]["verdict"] == "not_in_input" and by_key["s10::product"]["settled_by"] == "code"
    s = fold1["natural"]["v0"]
    assert s["critiques"] == 18 and s["checked_faults"] == 4 and s["status"]["fault"] == 4
    assert s["fault_verdicts"] == {"wrong_kind_of_thing": 2, "not_in_input": 2}
    assert s["unparsed_share"] == 0 and s["quote_found_share"] == 1.0
    assert s["new_cache_entries"] == 16            # 18 outputs, 2 settled by code

    # the placebo version moves the product slot: the two planted product faults go empty, and only those
    # changed outputs are judged, with the peers of v0
    placebo = _rows(out / "critiques" / "stub.fold1.natural.placebo.jsonl")
    assert sorted(r["key"] for r in placebo) == ["s10::product", "s11::product"]
    assert fold1["natural"]["placebo"]["changed_outputs"] == 2
    assert all(r["value"] == "" and r["status"] == "ok" for r in placebo)
    empty_calls = [c for c in stub_gateway.calls("critic")
                   if "FIELD: Product (product)" in _user(c) and "VALUE: (empty)" in _user(c)]
    assert empty_calls and all("Classic Mug" in _user(c) for c in empty_calls)
    assert fold1["natural"]["peers"]["product"] == ["Blue Kettle", "Harbor Lamp", "Linen Apron", "Copper Ladle",
                                                    "Classic Mug"]

    second_rows = _rows(out / "second" / "stub.fold1.jsonl")
    assert len(second_rows) == 6 * 3
    assert fold1["second"]["read"]["items"] == 6
    agreement = fold1["second"]["agreement_natural"]
    assert sum(agreement.values()) == 18
    assert len(stub_gateway.calls("second")) == 12          # once per item and fold, shared by both variants


def test_a1_again_is_all_cache_hits(stub_dirs, stub_gateway):
    assert rj.main(_args(stub_dirs, stub_gateway.url, "--task-calls", "allow"), log=lambda s: None) == 0
    n = len(stub_gateway.requests)
    assert rj.main(_args(stub_dirs, stub_gateway.url, "--run-id", "A1b"), log=lambda s: None) == 0
    assert len(stub_gateway.requests) == n
    manifest = json.loads((Path(config.RUNS_DIR) / "A1b" / "manifest.json").read_text(encoding="utf-8"))
    for split in ("fold1", "fold2"):
        node = manifest["passes"]["stub"][split]
        for variant in ("natural", "planted"):
            assert node[variant]["v0"]["new_cache_entries"] == 0
            assert node[variant]["placebo"]["new_cache_entries"] == 0
        assert node["second"]["new_cache_entries"] == 0


def test_r0_repeats_are_uncached_and_counted(stub_dirs, stub_gateway):
    assert rj.main(_args(stub_dirs, stub_gateway.url, "--task-calls", "allow", "--splits", "fold1",
                         "--variants", "natural", "--r0-critic", "5", "--r0-second", "2"), log=lambda s: None) == 0
    out = Path(config.RUNS_DIR) / "A1"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["r0_critic"] == {"repeats": 5, "flips": 0, "flips_any_field": 0, "call_failed": 0}
    assert manifest["r0_second"] == {"repeats": 2, "flips": 0, "call_failed": 0}
    assert len(_rows(out / "r0_critic.jsonl")) == 5 and len(_rows(out / "r0_second.jsonl")) == 2
    # 16 v0 critic calls + 2 placebo + 5 repeats; 6 second reads + 2 repeats
    assert len(stub_gateway.calls("critic")) == 16 + 2 + 5
    assert len(stub_gateway.calls("second")) == 6 + 2


def test_live_gateway_is_refused(stub_dirs, stub_gateway):
    logs: list[str] = []
    assert rj.main(_args(stub_dirs, "http://127.0.0.1:8000", "--task-calls", "allow"), log=logs.append) == 2
    assert stub_gateway.requests == [] and "live gateway" in logs[0]


def test_dry_run_lists_the_passes(stub_dirs):
    logs: list[str] = []
    assert rj.main(_args(stub_dirs, "http://127.0.0.1:9", "--dry-run"), log=logs.append) == 0
    assert logs[0].startswith("stub.fold1: 6 items x 3 fields") and logs[-1].startswith("total: 4 variant passes")


def test_changed_keys_ignore_errors_and_equal_values(stub_dirs):
    task = JsonTask.load("stub", tasks_dir=stub_dirs[0], data_dir=stub_dirs[1])
    base = {("a", "price"): "5", ("b", "price"): "5", ("c", "price"): Error("x"), ("d", "product"): "Mug"}
    other = {("a", "price"): "5.00", ("b", "price"): "6", ("c", "price"): "7", ("d", "product"): Error("y")}
    assert rj.changed_keys(task, base, other) == [("b", "price")]


def _answer(model: str, content: str, finish: str) -> dict:
    return {"choices": [{"index": 0, "message": {"content": content}, "finish_reason": finish}],
            "gateway": {"call_id": "c1", "requested": model, "served_model": model, "fallback": False}}


def test_a_cached_answer_cut_at_max_tokens_needs_its_retry_in_the_cache(stub_dirs):
    task = JsonTask.load("stub", tasks_dir=stub_dirs[0], data_dir=stub_dirs[1])
    version = prompts.v0(task, "natural")
    item = task.items("fold1")[0]
    body = llm.request_body(task.task_model, task.render(version, item), max_tokens=task.max_tokens,
                            seed=int(config.SEED))
    where = f"stub/{version.id}/natural/{item.id}"
    assert rj.missing_task_calls(task, version, [item]) == [where]
    store = cache.default_cache()
    store.put(body, _answer(task.task_model, '{"product": "Blue', "length"))
    assert rj.missing_task_calls(task, version, [item]) == [where + " (length retry)"]
    retry = dict(body, max_tokens=int(task.max_tokens * config.LENGTH_RETRY_FACTOR))
    store.put(retry, _answer(task.task_model, '{"product": "Blue Kettle"}', "stop"))
    assert rj.missing_task_calls(task, version, [item]) == []


def test_r0_second_repeats_only_cached_second_reads(stub_dirs, stub_gateway):
    with config.override({"SECOND_ANSWER": False}):
        assert rj.main(_args(stub_dirs, stub_gateway.url, "--task-calls", "allow", "--splits", "fold1",
                             "--variants", "natural", "--r0-second", "3"), log=lambda s: None) == 0
    manifest = json.loads((Path(config.RUNS_DIR) / "A1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["r0_second"] == {"repeats": 0, "flips": 0, "call_failed": 0}
    assert stub_gateway.calls("second") == []
