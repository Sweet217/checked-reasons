"""The A0 runner, against the stub model server only: passes, outputs, manifest, R0 repeats, gateway guard."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from checked_reasons import cache, config
from checked_reasons.types import decode_value

REPO = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_scripts_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rtp = _load("run_task_passes")

SPLITS = {"smoke": ["s01", "s02", "s06"], "room": ["s03"], "fold1": ["s04", "s05", "s07", "s08"],
          "fold2": ["s09", "s10"], "fold3": ["s03"], "heldout": ["s11", "s12"]}


@pytest.fixture
def stub_dirs(stub_task_dir):
    tasks_dir, data_dir = stub_task_dir
    (data_dir / "splits.json").write_text(json.dumps({"tasks": {"stub": {"splits": SPLITS}}}), encoding="utf-8")
    return tasks_dir, data_dir


@pytest.fixture
def stub_json_task(stub_dirs):
    from checked_reasons.task import JsonTask
    return JsonTask.load("stub", tasks_dir=stub_dirs[0], data_dir=stub_dirs[1])


def _args(tasks_dir: Path, data_dir: Path, *extra: str) -> list[str]:
    return ["--tasks", "stub", "--tasks-dir", str(tasks_dir), "--data-dir", str(data_dir), *extra]


def _rows(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())}


def test_plan_of_a0_matches_the_budget():
    passes = rtp.plan(["heldout", "dev"], list(rtp.TASKS), [1, 2])
    assert len(passes) == 4 * 3 + 4 * 2 * 4
    assert [p.id for p in passes[:3]] == ["squad2.heldout.natural.v0", "e2e.heldout.natural.v0",
                                          "banking77.heldout.natural.v0"]
    assert {(p.variant, p.version) for p in passes if p.split == "heldout"} == {
        ("natural", "v0"), ("planted", "v0"), ("natural", "placebo")}
    assert {p.condition for p in passes} == {"BASE", "PLACEBO"}
    with pytest.raises(ValueError):
        rtp.plan(["nightly"], ["stub"], [1])


def test_dry_run_counts_the_calls_of_the_real_tasks():
    if not all((REPO / "data" / t / "items.jsonl").exists() for t in ("squad2", "e2e", "banking77", "cord")):
        pytest.skip("data not built")
    lines: list[str] = []
    assert rtp.main(["--dry-run"], log=lines.append) == 0
    assert lines[-1] == "total: 44 passes, 5094 task calls, plus 100 R0 repeats"
    lines.clear()
    assert rtp.main(["--dry-run", "--blocks", "smoke"], log=lines.append) == 0
    assert lines[-1] == "total: 12 passes, 120 task calls"


def test_live_gateway_and_dead_gateway_are_refused(stub_dirs):
    lines: list[str] = []
    assert rtp.main(_args(*stub_dirs, "--gateway", "http://localhost:8000"), log=lines.append) == 2
    assert "live gateway" in lines[-1]
    assert rtp.main(_args(*stub_dirs, "--gateway", "http://127.0.0.1:9"), log=lines.append) == 2
    assert "healthz" in lines[-1]
    assert rtp.is_live("http://127.0.0.1:8000/") and not rtp.is_live(config.EXPERIMENT_GATEWAY_URL)


def test_smoke_heldout_dev_and_r0_on_the_stub(stub_gateway, stub_dirs):
    lines: list[str] = []
    args = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t1", "--blocks", "smoke", "heldout",
                 "dev", "r0", "--folds", "1", "2", "--r0-calls", "4")
    assert rtp.main(args, log=lines.append) == 0
    out = Path(config.RUNS_DIR) / "t1"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    n_pass_calls = 3 * 3 + 3 * 2 + 4 * 4 + 4 * 2                 # smoke, heldout, fold1, fold2
    assert len(manifest["passes"]) == 3 + 3 + 4 + 4
    assert manifest["planned_calls"] == n_pass_calls + 4
    assert all(s["errors"] == 0 and s["not_json"] == 0 for s in manifest["passes"])

    tasks = stub_gateway.calls("task")
    assert len(tasks) == n_pass_calls + 4                       # every pass item once, plus 4 uncached repeats
    h = tasks[0]["headers"]
    assert h["x-prompt-id"] == "task" and h["x-client-id"] == config.CLIENT_ID
    assert h["x-experiment"] == "t1/BASE/smoke"
    assert tasks[0]["body"]["model"] == config.TASK_MODEL and tasks[0]["body"]["seed"] == config.SEED
    assert tasks[0]["body"]["temperature"] == 0 and tasks[0]["body"]["think"] is False

    v0 = _rows(out / "passes" / "stub.heldout.natural.v0.jsonl")
    placebo = _rows(out / "passes" / "stub.heldout.natural.placebo.jsonl")
    assert decode_value(v0["s11"]["values"]["product"]) == "Classic Mug"      # the stub's invented name
    assert decode_value(placebo["s11"]["values"]["product"]) == ""            # a rule in the first slot fixes it
    fold1 = _rows(out / "passes" / "stub.fold1.planted.v0.jsonl")
    assert decode_value(fold1["s07"]["values"]["price"]) == "4"               # the shipping fee under v0
    assert set(fold1) == {"s04", "s05", "s07", "s08"}
    assert manifest["smoke_changes"]["stub"] == {"product": 0, "status": 0, "price": 0}

    r0 = manifest["r0"]
    assert r0["calls"] == 4 and r0["flips_raw"] == 0 and r0["errors"] == 0
    assert len((out / "r0_task.jsonl").read_text(encoding="utf-8").splitlines()) == 4


def test_a_second_run_is_answered_from_the_cache(stub_gateway, stub_dirs):
    args = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t2", "--blocks", "heldout")
    assert rtp.main(args, log=lambda s: None) == 0
    calls = len(stub_gateway.calls("task"))
    size = len(cache.default_cache())
    assert rtp.main(args, log=lambda s: None) == 0
    assert len(stub_gateway.calls("task")) == calls and len(cache.default_cache()) == size
    manifest = json.loads((Path(config.RUNS_DIR) / "t2" / "manifest.json").read_text(encoding="utf-8"))
    assert all(s["cached"] == s["items"] for s in manifest["passes"])


def test_r0_repeats_never_touch_the_cache(stub_gateway, stub_dirs):
    args = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t3", "--blocks", "heldout")
    assert rtp.main(args, log=lambda s: None) == 0
    size = len(cache.default_cache())
    stub_gateway.enqueue("task", content='{"product": "Other", "status": "in stock", "price": "1"}')
    args = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t3", "--blocks", "heldout", "r0",
                 "--r0-calls", "3")
    assert rtp.main(args, log=lambda s: None) == 0
    assert len(cache.default_cache()) == size
    r0 = json.loads((Path(config.RUNS_DIR) / "t3" / "manifest.json").read_text(encoding="utf-8"))["r0"]
    assert r0["calls"] == 3 and r0["flips_raw"] == 1 and r0["flips_parsed"] == 1


def test_a_later_invocation_keeps_the_earlier_passes(stub_gateway, stub_dirs):
    """Fold 3 run later under the same run id adds to the manifest; the earlier passes and R0 stay recorded."""
    first = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t5", "--blocks", "heldout", "r0",
                  "--r0-calls", "2")
    assert rtp.main(first, log=lambda s: None) == 0
    later = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t5", "--blocks", "dev", "--folds", "3")
    assert rtp.main(later, log=lambda s: None) == 0
    manifest = json.loads((Path(config.RUNS_DIR) / "t5" / "manifest.json").read_text(encoding="utf-8"))
    ids = [s["id"] for s in manifest["passes"]]
    assert ids[:3] == ["stub.heldout.natural.v0", "stub.heldout.planted.v0", "stub.heldout.natural.placebo"]
    assert {"stub.fold3.natural.v0", "stub.fold3.planted.placebo"} <= set(ids) and len(ids) == len(set(ids)) == 7
    assert manifest["r0"]["calls"] == 2 and manifest["blocks"] == ["dev"]
    assert [inv["blocks"] for inv in manifest["invocations"]] == [["heldout", "r0"], ["dev"]]
    assert all("finished" in inv for inv in manifest["invocations"])
    assert rtp.main(first[:-4] + ["--blocks", "heldout"], log=lambda s: None) == 0    # a re-run replaces in place
    again = json.loads((Path(config.RUNS_DIR) / "t5" / "manifest.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in again["passes"]] == ids and len(again["invocations"]) == 3


def test_r0_counts_originals_that_were_not_cached(stub_gateway, stub_dirs):
    """R0 alone, with no pass run before it: every original is made just before its repeat, and is counted."""
    args = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t6", "--blocks", "r0", "--r0-calls", "3")
    lines: list[str] = []
    assert rtp.main(args, log=lines.append) == 0
    r0 = json.loads((Path(config.RUNS_DIR) / "t6" / "manifest.json").read_text(encoding="utf-8"))["r0"]
    assert r0["calls"] == 3 and r0["first_uncached"] == 3
    assert any("not cached" in line for line in lines)
    rows = [json.loads(x) for x in (Path(config.RUNS_DIR) / "t6" / "r0_task.jsonl").read_text().splitlines()]
    assert [r["first_cached"] for r in rows] == [False] * 3


def test_changed_fields_counts_typed_changes(stub_json_task, tmp_path):
    def write(path: Path, values: dict[str, dict]) -> Path:
        path.write_text("".join(json.dumps({"id": k, "values": v}) + "\n" for k, v in values.items()),
                        encoding="utf-8")
        return path
    a = write(tmp_path / "a.jsonl", {"s01": {"product": "Blue Kettle", "status": "in stock", "price": "24"},
                                     "s02": {"product": "Mug", "status": "", "price": "5"},
                                     "s03": {"product": "Lamp", "status": "", "price": {"error": "timeout"}},
                                     "s05": {"product": "", "status": "", "price": "12"}})
    b = write(tmp_path / "b.jsonl", {"s01": {"product": "blue kettle", "status": "in stock", "price": "24.0"},
                                     "s02": {"product": "Cup", "status": "sold out", "price": "5"},
                                     "s03": {"product": "Lamp", "status": "", "price": "7"},
                                     "s04": {"product": "x", "status": "", "price": ""},
                                     "s05": {"product": "", "status": "", "price": "4"}})
    out = rtp.changed_fields(stub_json_task, a, b)
    assert out == {"product": 1, "status": 1, "price": 1}       # s03's error is not a change; s05's price is


def test_errors_and_unparsed_replies_are_counted(stub_gateway, stub_dirs):
    stub_gateway.enqueue("task", status=400, error_code="bad_request")
    stub_gateway.enqueue("task", content="not JSON at all")
    args = _args(*stub_dirs, "--gateway", stub_gateway.url, "--run-id", "t4", "--blocks", "room", "heldout")
    lines: list[str] = []
    assert rtp.main(args, log=lines.append) == 0
    manifest = json.loads((Path(config.RUNS_DIR) / "t4" / "manifest.json").read_text(encoding="utf-8"))
    room = manifest["passes"][0]
    assert room["id"] == "stub.room.natural.v0" and room["errors"] == 1 and room["parse_fail_share"] == 1.0
    rows = _rows(Path(room["file"]))
    assert "error" in rows["s03"]["raw"] and decode_value(rows["s03"]["values"]["price"]).__class__.__name__ == \
        "Error"
    first_heldout = manifest["passes"][1]
    assert first_heldout["not_json"] == 1 and first_heldout["bad_format"]["price"] == 1
    assert any("PARSE FAILURES OVER LIMIT" in line for line in lines)
