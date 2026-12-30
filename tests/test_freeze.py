"""Staged freezes F1 to F3, run and stage seals, and the experiment gateway's start script.

Every test builds a small repository in a temporary folder (the real task specs and the real gateway script,
placeholder code and data), so nothing here reads gold, starts a gateway or calls a model.
"""
from __future__ import annotations

import gzip
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from checked_reasons import config

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "gateway_experiment.sh"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"cr_script_{name}", REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


freeze = _load("freeze")
seal = _load("seal")

PLAN_GATEWAY_ENV = {    # plan 1.9, line by line
    "GATEWISE_PORT": "8100",
    "GATEWISE_KEY_PREFIX": "cr2",
    "GATEWISE_SHARED_PREFIX": "gatewise",
    "GATEWISE_CHAIN": "qwen3:8b",
    "GATEWISE_DEFAULT_THINK": "false",
    "GATEWISE_LOG_BODIES": "1",
    "GATEWISE_DEFAULT_NUM_CTX": "8192",
    "GATEWISE_NUM_CTX": '{"qwen3:32b": 4096}',
    "GATEWISE_DEFAULT_TIMEOUT_S": "300",
    "GATEWISE_TIMEOUTS": '{"qwen3:32b": 600}',
    "GATEWISE_MODEL_BUCKETS": '{"qwen3:8b": [200000, 4000], "qwen2.5:1.5b": [200000, 4000], '
                              '"qwen3:32b": [200000, 4000]}',
    "GATEWISE_CLIENT_BUCKET": "600,10",
    "GATEWISE_DEFAULT_MAX_INFLIGHT": "1",
    "GATEWISE_EXCLUSIVE": '[["qwen3:32b", "qwen3:8b"]]',
}


# --------------------------------------------------------------------------- a small repository

def _digest(model: str) -> str:
    return (config.MODEL_DIGESTS.get(model, "") + "0" * 64)[:64]


def fake_probe(root: Path) -> dict:
    return {"gatewise": {"commit": "a" * 40, "dirty": False, "code_sha256": "b" * 64},
            "ollama": {"url": "stub", "version": config.OLLAMA_VERSION,
                       "models": {m: {"present": True, "digest": _digest(m)} for m in freeze.models_used()}},
            "ollama_service": {"plist": "~/Library/LaunchAgents/stub.ollama.plist",
                               "env": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}}}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "repo"
    (root / "tasks").mkdir(parents=True)
    for p in (REPO / "tasks").iterdir():
        if p.is_file() and (p.suffix in (".json", ".sha256")) and p.name not in freeze.NOT_SPECS:
            shutil.copy2(p, root / "tasks" / p.name)
    shutil.copytree(REPO / "tasks" / "prompts", root / "tasks" / "prompts")
    (root / "scripts").mkdir()
    shutil.copy2(SCRIPT, root / "scripts" / SCRIPT.name)
    code = root / "checked_reasons"
    code.mkdir()
    for rel in freeze.F1_CODE + freeze.F2_CODE + freeze.F3_CODE:
        (root / rel).write_text(f"# {rel}\n", encoding="utf-8")
    (root / "cr_eval").mkdir()
    (root / "cr_eval" / "score.py").write_text("# scorer\n", encoding="utf-8")
    ids = freeze.task_ids(root)
    assert ids == ["banking77", "cord", "e2e", "squad2"]
    (root / "data").mkdir()
    (root / "data" / "splits.json").write_text(json.dumps({t: {"smoke": ["a1"]} for t in ids}), encoding="utf-8")
    for t in ids:
        (root / "data" / t).mkdir()
        (root / "data" / t / "items.jsonl").write_text('{"id": "a1", "split": "dev", "parts": {"text": "x"}}\n')
        (root / "reference" / t).mkdir(parents=True)
        (root / "reference" / t / "reference.jsonl").write_text('{"id": "a1", "gold": "hashed only"}\n')
    monkeypatch.setattr(config, "CALL_LOG", root / "results" / "calls" / "night1.jsonl")
    return root


@pytest.fixture
def frozen_dir(repo: Path) -> Path:
    return repo / "results" / "frozen"


def _write(layer: str, repo: Path, frozen_dir: Path, **kw):
    if layer == "F1":
        kw.setdefault("probe", fake_probe)
    return freeze.write(layer, root=repo, frozen_dir=frozen_dir, **kw)


@pytest.fixture
def judges_built(monkeypatch: pytest.MonkeyPatch):
    from checked_reasons import instruct, verdicts
    monkeypatch.setattr(verdicts, "question_sha256", lambda: "q" * 64)
    monkeypatch.setattr(instruct, "template_sha256", lambda: "t" * 64)


def _f3_inputs(repo: Path) -> None:
    (repo / "tasks" / "conditions.json").write_text('{"CR": {}}', encoding="utf-8")
    (repo / "tasks" / "planted_registry.json").write_text('{"SQ-D3": {}}', encoding="utf-8")
    (repo / "results").mkdir(exist_ok=True)
    (repo / "results" / "room_gate.json").write_text('{"squad2": true}', encoding="utf-8")


# --------------------------------------------------------------------------- F1

def test_f1_written_and_checks(repo: Path, frozen_dir: Path):
    path = _write("F1", repo, frozen_dir)
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["layer"] == "F1" and m["requires"] == {}
    files = m["files"]
    for t in ("squad2", "e2e", "banking77", "cord"):
        assert f"tasks/{t}.json" in files and f"tasks/{t}.parse.json" in files
        assert f"tasks/prompts/{t}.base_prompt.txt" in files and f"tasks/prompts/{t}.planted_prompt.txt" in files
        assert f"data/{t}/items.jsonl" in files and f"reference/{t}/reference.jsonl" in files
    for rel in ("tasks/FROZEN.sha256", "tasks/PARSE.sha256", "data/splits.json", "scripts/gateway_experiment.sh",
                "checked_reasons/llm.py", "checked_reasons/cache.py", "checked_reasons/task.py"):
        assert rel in files
    s = m["settings"]
    assert s["task_requests"]["squad2"] == {"model": "qwen2.5:1.5b", "temperature": 0.0, "think": False, "seed": 0,
                                            "max_tokens": 128, "length_retry_factor": 2,
                                            "length_retry_roles": ["task"]}
    assert s["task_requests"]["cord"]["max_tokens"] == 256
    assert s["gateway_env"]["GATEWISE_CALL_LOG"] == "results/calls/night1.jsonl"
    assert {k: v for k, v in s["gateway_env"].items() if k != "GATEWISE_CALL_LOG"} == PLAN_GATEWAY_ENV
    assert m["environment"]["ollama"]["version"] == config.OLLAMA_VERSION
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == []
    text = path.read_text(encoding="utf-8")
    assert str(Path.home()) not in text and str(repo) not in text


def test_a_freeze_is_written_once(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    with pytest.raises(freeze.FreezeError, match="written once"):
        _write("F1", repo, frozen_dir)


def test_f1_needs_the_probe(repo: Path, frozen_dir: Path):
    with pytest.raises(freeze.FreezeError, match="probe"):
        freeze.write("F1", root=repo, frozen_dir=frozen_dir, probe=None)
    assert not (frozen_dir / "F1.json").exists()


def test_f1_refused_when_a_spec_does_not_match_its_frozen_hash(repo: Path, frozen_dir: Path):
    p = repo / "tasks" / "prompts" / "e2e.base_prompt.txt"
    p.write_text(p.read_text(encoding="utf-8") + "one more line\n", encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="e2e.base_prompt.txt does not match"):
        _write("F1", repo, frozen_dir)


def test_f1_refused_when_a_file_is_missing(repo: Path, frozen_dir: Path):
    (repo / "reference" / "cord" / "reference.jsonl").unlink()
    with pytest.raises(freeze.FreezeError, match="reference/cord/reference.jsonl"):
        _write("F1", repo, frozen_dir)


def test_f1_refused_while_its_code_is_a_stub(repo: Path, frozen_dir: Path):
    (repo / "checked_reasons" / "task.py").write_text('def f():\n    raise NotImplementedError("W3: task")\n')
    with pytest.raises(freeze.FreezeError, match="task.py is still a stub"):
        _write("F1", repo, frozen_dir)


@pytest.mark.parametrize("change,needle", [
    ({"version": "0.33.0"}, "Ollama version"),
    ({"digest": "f" * 64}, "digest"),
    ({"present": False}, "not installed"),
])
def test_f1_refused_when_the_environment_differs_from_the_pins(repo: Path, frozen_dir: Path, change, needle):
    def probe(root):
        env = fake_probe(root)
        if "version" in change:
            env["ollama"]["version"] = change["version"]
        else:
            env["ollama"]["models"]["qwen3:8b"].update(change)
        return env

    with pytest.raises(freeze.FreezeError, match=needle):
        _write("F1", repo, frozen_dir, probe=probe)


@pytest.mark.parametrize("service,needle", [
    ({"plist": None, "env": {}}, "no Ollama launchd plist"),
    ({"plist": "~/x.plist", "env": {"OLLAMA_KV_CACHE_TYPE": "q8_0"}}, "OLLAMA_FLASH_ATTENTION is None"),
    ({"plist": "~/x.plist", "env": {"OLLAMA_FLASH_ATTENTION": "0", "OLLAMA_KV_CACHE_TYPE": "q8_0"}},
     "OLLAMA_FLASH_ATTENTION is '0'"),
    ({"plist": "~/x.plist", "env": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "f16"}},
     "OLLAMA_KV_CACHE_TYPE is 'f16', pinned 'q8_0'"),
])
def test_f1_refused_when_the_ollama_service_settings_are_not_the_pins(repo, frozen_dir, service, needle):
    def probe(root):
        return {**fake_probe(root), "ollama_service": service}

    with pytest.raises(freeze.FreezeError, match=needle):
        _write("F1", repo, frozen_dir, probe=probe)
    assert not (frozen_dir / "F1.json").exists()


def test_flash_attention_may_be_written_as_true(repo: Path, frozen_dir: Path):
    def probe(root):
        env = fake_probe(root)
        env["ollama_service"]["env"]["OLLAMA_FLASH_ATTENTION"] = "true"
        return env

    assert _write("F1", repo, frozen_dir, probe=probe).is_file()


def test_f1_refused_when_the_gateway_script_drifts(repo: Path, frozen_dir: Path):
    s = repo / "scripts" / "gateway_experiment.sh"
    s.write_text(s.read_text(encoding="utf-8").replace("GATEWISE_DEFAULT_MAX_INFLIGHT=1",
                                                       "GATEWISE_DEFAULT_MAX_INFLIGHT=4"), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="GATEWISE_DEFAULT_MAX_INFLIGHT"):
        _write("F1", repo, frozen_dir)


def test_f1_refused_when_the_deadline_is_not_the_gateway_timeout(repo, frozen_dir, monkeypatch):
    monkeypatch.setattr(config, "MODEL_TIMEOUT_S", {**config.MODEL_TIMEOUT_S, "qwen3:32b": 300})
    with pytest.raises(freeze.FreezeError, match="X-Deadline-Ms of qwen3:32b"):
        _write("F1", repo, frozen_dir)


def test_check_finds_changed_missing_and_added_files(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    (repo / "data" / "e2e" / "items.jsonl").write_text('{"id": "other"}\n')
    (repo / "data" / "squad2" / "items.jsonl").unlink()
    (repo / "data" / "cord" / "extra.jsonl").write_text("{}\n")
    problems = freeze.check("F1", root=repo, frozen_dir=frozen_dir)
    assert "changed: data/e2e/items.jsonl" in problems
    assert "missing: data/squad2/items.jsonl" in problems
    assert "added: data/cord/extra.jsonl" in problems


def test_provenance_is_recorded_but_not_compared(repo: Path, frozen_dir: Path):
    (repo / "scripts" / "build_e2e.py").write_text("# builder\n")
    path = _write("F1", repo, frozen_dir)
    m = json.loads(path.read_text(encoding="utf-8"))
    assert "scripts/build_e2e.py" in m["provenance"] and "scripts/build_e2e.py" not in m["files"]
    (repo / "scripts" / "build_e2e.py").write_text("# builder, fixed later\n")
    (repo / "scripts" / "run_task_passes.py").write_text("# runner added later\n")
    (repo / "reference" / "opened.json").write_text("{}")
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == []


def test_check_finds_a_changed_setting(repo: Path, frozen_dir: Path, monkeypatch: pytest.MonkeyPatch):
    _write("F1", repo, frozen_dir)
    monkeypatch.setattr(config, "TASK_MAX_TOKENS", {**config.TASK_MAX_TOKENS, "e2e": 512})
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == ["setting changed: task_requests"]


def test_check_of_the_reference_files_only(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    (repo / "data" / "e2e" / "items.jsonl").write_text("{}\n")
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir, prefixes=("reference/",)) == []
    (repo / "reference" / "e2e" / "reference.jsonl").write_text('{"id": "a1", "gold": "edited"}\n')
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir, prefixes=("reference/",)) == [
        "changed: reference/e2e/reference.jsonl"]


def test_check_with_a_probe_finds_a_changed_environment(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir, probe=fake_probe) == []

    def repulled(root):
        env = fake_probe(root)
        env["ollama"]["models"]["qwen2.5:1.5b"]["digest"] = "9" * 64
        env["gatewise"]["code_sha256"] = "c" * 64
        return env

    problems = freeze.check("F1", root=repo, frozen_dir=frozen_dir, probe=repulled)
    assert "environment changed: digest of qwen2.5:1.5b" in problems
    assert "environment changed: gatewise code_sha256" in problems


def test_a_gatewise_commit_that_leaves_its_code_alone_is_no_change(repo: Path, frozen_dir: Path):
    def at(commit: str, lock: str):
        def probe(root):
            env = fake_probe(root)
            env["gatewise"].update(commit=commit, **{"uv.lock": lock, "pyproject.toml": "p" * 64})
            return env
        return probe

    _write("F1", repo, frozen_dir, probe=at("a" * 40, "l" * 64))
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir, probe=at("e" * 40, "l" * 64)) == []
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir, probe=at("e" * 40, "m" * 64)) == [
        "environment changed: gatewise uv.lock"]


def test_check_with_a_probe_finds_changed_service_settings(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)

    def restarted(root):
        env = fake_probe(root)
        env["ollama_service"]["env"]["OLLAMA_KV_CACHE_TYPE"] = "f16"
        return env

    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir, probe=restarted) == [
        "environment changed: Ollama service settings"]


def test_check_of_a_layer_not_frozen(repo: Path, frozen_dir: Path):
    assert freeze.check("F2", root=repo, frozen_dir=frozen_dir)[0].startswith("F2 is not frozen")


# --------------------------------------------------------------------------- amendments (parse fixes after F1)

def test_amend_a_parser_fix(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    (repo / "checked_reasons" / "task.py").write_text("# task, with a fence fix\n")
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == ["changed: checked_reasons/task.py"]
    with pytest.raises(freeze.FreezeError, match="reason"):
        freeze.amend("F1", "checked_reasons/task.py", "  ", root=repo, frozen_dir=frozen_dir)
    rec = freeze.amend("F1", "checked_reasons/task.py", "a fenced reply with a label echo", root=repo,
                       frozen_dir=frozen_dir)
    assert rec["from_sha256"] != rec["to_sha256"]
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == []
    (repo / "checked_reasons" / "task.py").write_text("# task, fixed twice\n")
    freeze.amend("F1", "checked_reasons/task.py", "a second parse fix", root=repo, frozen_dir=frozen_dir)
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == []
    lines = (frozen_dir / "F1.amendments.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


@pytest.mark.parametrize("rel", ["checked_reasons/llm.py", "tasks/e2e.json", "data/splits.json"])
def test_only_parser_files_may_be_amended(repo: Path, frozen_dir: Path, rel: str):
    _write("F1", repo, frozen_dir)
    with pytest.raises(freeze.FreezeError, match="may not change"):
        freeze.amend("F1", rel, "a reason", root=repo, frozen_dir=frozen_dir)


def test_amend_refuses_an_unchanged_file(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    with pytest.raises(freeze.FreezeError, match="has not changed"):
        freeze.amend("F1", "checked_reasons/evidence.py", "nothing", root=repo, frozen_dir=frozen_dir)


def test_amend_refuses_a_missing_file(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    (repo / "checked_reasons" / "evidence.py").unlink()
    with pytest.raises(freeze.FreezeError, match="missing: checked_reasons/evidence.py"):
        freeze.amend("F1", "checked_reasons/evidence.py", "gone", root=repo, frozen_dir=frozen_dir)


def test_the_value_types_the_parser_returns_may_be_amended(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    (repo / "checked_reasons" / "types.py").write_text("# types, with one more optional field\n")
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == ["changed: checked_reasons/types.py"]
    freeze.amend("F1", "checked_reasons/types.py", "a backward compatible field", root=repo, frozen_dir=frozen_dir)
    assert freeze.check("F1", root=repo, frozen_dir=frozen_dir) == []


def _append_amendment(frozen_dir: Path, line: str) -> None:
    with open(frozen_dir / "F1.amendments.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def test_an_amendment_written_by_hand_cannot_launder_a_frozen_file(repo: Path, frozen_dir: Path):
    _write("F1", repo, frozen_dir)
    m = json.loads((frozen_dir / "F1.json").read_text(encoding="utf-8"))
    p = repo / "tasks" / "e2e.json"
    old = m["files"]["tasks/e2e.json"]
    p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    forged = {"layer": "F1", "path": "tasks/e2e.json", "from_sha256": old, "to_sha256": freeze.sha256_file(p),
              "reason": "looks like a parse fix", "at": "2026-12-28T20:00:00Z"}
    _append_amendment(frozen_dir, json.dumps(forged))
    problems = freeze.check("F1", root=repo, frozen_dir=frozen_dir)
    assert "changed: tasks/e2e.json" in problems
    assert "an amendment of tasks/e2e.json, which may not change after F1" in problems
    assert freeze.effective_hashes(m, freeze.read_amendments("F1", frozen_dir))["tasks/e2e.json"] == old


@pytest.mark.parametrize("line,needle", [
    ("not json", "amendments line 1 is not a JSON record"),
    ('["a", "list"]', "amendments line 1 is not a JSON record"),
    (json.dumps({"layer": "F2", "path": "checked_reasons/task.py", "from_sha256": "x", "to_sha256": "y",
                 "reason": "r"}), "names layer 'F2', not F1"),
    (json.dumps({"layer": "F1", "path": "checked_reasons/task.py", "from_sha256": "x", "to_sha256": "y",
                 "reason": " "}), "without a reason"),
    (json.dumps({"layer": "F1", "path": "checked_reasons/task.py", "from_sha256": "x", "to_sha256": "y",
                 "reason": "r"}), "does not follow from its frozen hash"),
])
def test_a_bad_amendment_record_is_reported(repo: Path, frozen_dir: Path, line: str, needle: str):
    _write("F1", repo, frozen_dir)
    _append_amendment(frozen_dir, line)
    problems = freeze.check("F1", root=repo, frozen_dir=frozen_dir)
    assert any(needle in p for p in problems), problems
    # still reported at an opening, which checks only the reference files
    assert any(needle in p for p in freeze.check("F1", root=repo, frozen_dir=frozen_dir, prefixes=("reference/",)))


# --------------------------------------------------------------------------- F2 and F3

def test_f2_refused_before_f1(repo: Path, frozen_dir: Path, judges_built):
    with pytest.raises(freeze.FreezeError, match="F1: F1 is not frozen"):
        _write("F2", repo, frozen_dir)


def test_f2_refused_while_the_verdicts_are_not_built(repo: Path, frozen_dir: Path, monkeypatch):
    from checked_reasons import verdicts

    def unbuilt():
        raise NotImplementedError("W4: verdicts.question_sha256")

    _write("F1", repo, frozen_dir)
    monkeypatch.setattr(verdicts, "question_sha256", unbuilt)
    with pytest.raises(freeze.FreezeError, match="question_sha256 is not built"):
        _write("F2", repo, frozen_dir)


def test_f2_refused_while_its_code_is_a_stub(repo: Path, frozen_dir: Path, judges_built):
    _write("F1", repo, frozen_dir)
    (repo / "checked_reasons" / "critic.py").write_text('raise NotImplementedError("W4: critic")\n')
    with pytest.raises(freeze.FreezeError, match="critic.py is still a stub"):
        _write("F2", repo, frozen_dir)


def test_f2_and_f3_in_order(repo: Path, frozen_dir: Path, judges_built):
    f1 = _write("F1", repo, frozen_dir)
    f2 = _write("F2", repo, frozen_dir)
    m2 = json.loads(f2.read_text(encoding="utf-8"))
    assert m2["requires"] == {"F1": freeze.sha256_file(f1)}
    assert m2["settings"]["verdict_question_sha256"] == "q" * 64
    assert m2["settings"]["judge_settings"]["CRITIC_MAX_TOKENS"] == 300
    assert m2["settings"]["judge_settings"]["WINDOW"] == 1800
    assert "checked_reasons/critic.py" in m2["files"]
    with pytest.raises(freeze.FreezeError, match="missing"):
        _write("F3", repo, frozen_dir)            # no conditions, registry or room gate yet
    _f3_inputs(repo)
    f3 = _write("F3", repo, frozen_dir)
    m3 = json.loads(f3.read_text(encoding="utf-8"))
    assert set(m3["requires"]) == {"F1", "F2"}
    assert m3["settings"]["config_sha256"] == freeze.config_sha256() == config.sha256(exclude=("RUN_ID", "GATEWAY_URL"))
    assert m3["settings"]["config_sha256_excludes"] == ["RUN_ID", "GATEWAY_URL"]
    assert m3["settings"]["thresholds"]["MIN_SUPPORT"] == 3
    assert m3["settings"]["thresholds"]["HIT_RATE"] == 0.6
    assert m3["settings"]["template_sha256"] == "t" * 64
    for rel in ("tasks/conditions.json", "tasks/planted_registry.json", "results/room_gate.json",
                "cr_eval/score.py", "checked_reasons/apply.py"):
        assert rel in m3["files"]
    for layer in ("F1", "F2", "F3"):
        assert freeze.check(layer, root=repo, frozen_dir=frozen_dir) == []
    # F1 does not claim the F3 inputs that sit in tasks/
    assert "tasks/conditions.json" not in json.loads(f1.read_text(encoding="utf-8"))["files"]


def test_f3_does_not_depend_on_where_the_calls_go(repo: Path, frozen_dir: Path, judges_built, monkeypatch):
    """The night points CR_GATEWAY_URL at the experiment instance; the F3 check must not care which shell runs it."""
    _write("F1", repo, frozen_dir)
    _write("F2", repo, frozen_dir)
    _f3_inputs(repo)
    _write("F3", repo, frozen_dir)
    monkeypatch.setattr(config, "GATEWAY_URL", config.EXPERIMENT_GATEWAY_URL)
    monkeypatch.setattr(config, "RUN_ID", "night-1")
    assert freeze.check("F3", root=repo, frozen_dir=frozen_dir) == []
    monkeypatch.setattr(config, "HIT_RATE", 0.5)
    assert "setting changed: config_sha256" in freeze.check("F3", root=repo, frozen_dir=frozen_dir)


def test_a_later_layer_cannot_change_an_earlier_one(repo: Path, frozen_dir: Path, judges_built):
    _write("F1", repo, frozen_dir)
    (repo / "tasks" / "prompts" / "cord.planted_prompt.txt").write_text("edited after F1\n")
    with pytest.raises(freeze.FreezeError, match="F1: changed: tasks/prompts/cord.planted_prompt.txt"):
        _write("F2", repo, frozen_dir)


def test_an_earlier_freeze_file_edited_after_a_later_one(repo: Path, frozen_dir: Path, judges_built):
    _write("F1", repo, frozen_dir)
    _write("F2", repo, frozen_dir)
    f1 = frozen_dir / "F1.json"
    m = json.loads(f1.read_text(encoding="utf-8"))
    m["created_at"] = "2026-12-28T00:00:00Z"
    f1.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    assert "F1.json changed after F2 was written" in freeze.check("F2", root=repo, frozen_dir=frozen_dir)


def test_cli_check_and_dry_run(repo: Path, frozen_dir: Path, capsys):
    assert freeze.main(["check", "--root", str(repo)]) == 1
    capsys.readouterr()
    assert freeze.main(["F1", "--dry-run", "--no-probe", "--root", str(repo)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["layer"] == "F1" and printed["environment"] is None
    assert not (frozen_dir / "F1.json").exists()
    _write("F1", repo, frozen_dir)
    assert freeze.main(["check", "F1", "--root", str(repo)]) == 0


# --------------------------------------------------------------------------- the probe, against stub servers

class _Ollama(BaseHTTPRequestHandler):
    """Answers /api/version, /api/tags and /api/show like Ollama; any other path is a failure."""

    seen: list[str] = []

    def log_message(self, *args):
        pass

    def _json(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.seen.append(self.path)
        if self.path == "/api/version":
            self._json({"version": config.OLLAMA_VERSION})
        elif self.path == "/api/tags":
            self._json({"models": [{"name": m, "digest": _digest(m), "size": 1, "details": {"family": "qwen"}}
                                   for m in sorted(freeze.models_used())]})
        else:
            self.send_error(404)

    def do_POST(self):
        self.seen.append(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n))
        if self.path == "/api/show":
            self._json({"details": {"quantization_level": "Q4_K_M", "model": body["model"]},
                        "parameters": "temperature 0.7", "template": "{{ .Prompt }}", "capabilities": ["completion"]})
        else:
            self.send_error(404)


def test_the_real_probe_reads_metadata_only(tmp_path: Path, repo: Path, frozen_dir: Path):
    gw = tmp_path / "gatewise"
    (gw / "gateway").mkdir(parents=True)
    (gw / "gateway" / "__main__.py").write_text("# gateway\n")
    plist = tmp_path / "svc.ollama.plist"
    import plistlib
    with open(plist, "wb") as f:
        plistlib.dump({"EnvironmentVariables": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0",
                                                "UNRELATED": "x"}}, f)
    _Ollama.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Ollama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        probe = freeze.Probe(f"http://127.0.0.1:{server.server_address[1]}", gw, [plist])
        envr = probe(repo)
        path = _write("F1", repo, frozen_dir, probe=probe)
    finally:
        server.shutdown()
        server.server_close()
    assert set(_Ollama.seen) == {"/api/version", "/api/tags", "/api/show"}     # no chat, no generate
    assert envr["ollama_service"]["env"] == {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
    models = envr["ollama"]["models"]
    assert models["qwen3:8b"]["digest"].startswith(config.MODEL_DIGESTS["qwen3:8b"])
    assert models["qwen3:8b"]["details"]["quantization_level"] == "Q4_K_M"
    assert envr["gatewise"]["code_sha256"] and envr["gatewise"]["commit"] is None
    assert json.loads(path.read_text())["environment"]["ollama"]["version"] == config.OLLAMA_VERSION


# --------------------------------------------------------------------------- the experiment gateway script

def test_script_settings_are_the_plan_and_the_config(monkeypatch: pytest.MonkeyPatch):
    env = freeze.gateway_env(REPO)
    log = env.pop("GATEWISE_CALL_LOG")
    assert env == PLAN_GATEWAY_ENV
    assert {k: v for k, v in config.EXPERIMENT_GATEWAY_ENV.items()} == PLAN_GATEWAY_ENV
    assert os.path.isabs(log)
    assert Path(log) == (REPO / "results" / "calls" / "night1.jsonl").resolve()
    monkeypatch.setattr(config, "CALL_LOG", REPO / "results" / "calls" / "night1.jsonl")
    assert freeze.gateway_problems({**env, "GATEWISE_CALL_LOG": log}) == []


def test_client_deadlines_match_the_script_timeouts():
    env = freeze.gateway_env(REPO)
    timeouts = json.loads(env["GATEWISE_TIMEOUTS"])
    default = float(env["GATEWISE_DEFAULT_TIMEOUT_S"])
    for model in ("qwen3:8b", "qwen2.5:1.5b", "qwen3:32b"):
        assert config.deadline_ms(model) == int(timeouts.get(model, default) * 1000)
    assert config.EXPERIMENT_GATEWAY_URL.endswith(":" + env["GATEWISE_PORT"])


def _fake_bin(tmp_path: Path, *, port_busy: bool = False) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text('#!/bin/sh\n{ echo "ARGS=$*"; echo "PWD=$(pwd -P)"; env; } > "$CR_TEST_OUT"\n')
    (bin_dir / "uv").chmod(0o755)
    (bin_dir / "lsof").write_text(f"#!/bin/sh\nexit {0 if port_busy else 1}\n")
    (bin_dir / "lsof").chmod(0o755)
    return bin_dir


def _run_script(tmp_path: Path, bin_dir: Path, *args: str, gatewise: bool = True):
    repo = tmp_path / "cr"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPT, repo / "scripts" / SCRIPT.name)
    gw = tmp_path / "gw"
    if gatewise:
        (gw / "gateway").mkdir(parents=True)
        (gw / "gateway" / "__main__.py").write_text("# not run\n")
    out = tmp_path / "uv_saw.txt"
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "CR_GATEWISE_DIR": str(gw),
           "CR_TEST_OUT": str(out), "GATEWISE_MAX_INFLIGHT": '{"qwen3:8b": 9}', "GATEWISE_PORT": "8000"}
    proc = subprocess.run(["/bin/sh", str(repo / "scripts" / SCRIPT.name), *args], env=env, capture_output=True,
                          text=True, timeout=30)
    return proc, out, repo, gw


def test_script_starts_gatewise_with_exactly_the_plan_settings(tmp_path: Path):
    proc, out, repo, gw = _run_script(tmp_path, _fake_bin(tmp_path))
    assert proc.returncode == 0, proc.stderr
    seen = out.read_text().splitlines()
    assert "ARGS=run python -m gateway" in seen
    assert f"PWD={gw.resolve()}" in seen
    started = dict(line.split("=", 1) for line in seen if line.startswith("GATEWISE_"))
    log = started.pop("GATEWISE_CALL_LOG")
    assert started == PLAN_GATEWAY_ENV               # the inherited GATEWISE_* values were cleared
    assert Path(log) == (repo / "results" / "calls" / "night1.jsonl").resolve()
    assert (repo / "results" / "calls").is_dir()


def test_script_print_mode_starts_nothing(tmp_path: Path):
    proc, out, _, _ = _run_script(tmp_path, _fake_bin(tmp_path), "--print")
    assert proc.returncode == 0 and not out.exists()
    printed = dict(line.split("=", 1) for line in proc.stdout.splitlines())
    printed.pop("GATEWISE_CALL_LOG")
    assert printed == PLAN_GATEWAY_ENV


def test_script_refuses_a_busy_port(tmp_path: Path):
    proc, out, _, _ = _run_script(tmp_path, _fake_bin(tmp_path, port_busy=True))
    assert proc.returncode == 1 and "already listens on port 8100" in proc.stderr and not out.exists()


def test_script_refuses_without_a_gatewise_checkout(tmp_path: Path):
    proc, out, _, _ = _run_script(tmp_path, _fake_bin(tmp_path), gatewise=False)
    assert proc.returncode == 1 and "no gatewise checkout" in proc.stderr and not out.exists()


def test_script_refuses_unknown_arguments(tmp_path: Path):
    proc, out, _, _ = _run_script(tmp_path, _fake_bin(tmp_path), "--port", "8000")
    assert proc.returncode == 2 and not out.exists()


# --------------------------------------------------------------------------- run seals

def _log_records(run_id: str) -> list[dict]:
    return [
        {"ts": 1.0, "call_id": "a1", "experiment": "other/CR/1", "status": 200},
        {"ts": 2.0, "call_id": "b1", "experiment": f"{run_id}/CR/1", "status": 200},
        {"ts": 3.0, "call_id": "b2", "experiment": f"{run_id}/CR/1", "status": 429},
        {"ts": 4.0, "call_id": "a2", "experiment": f"{run_id}x/CR/1", "status": 200},   # another run's id
        {"ts": 5.0, "call_id": "b3", "experiment": run_id, "status": 200},
    ]


def _write_log(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


@pytest.fixture
def run_dir() -> Path:
    d = Path(config.RUNS_DIR) / "cr-e2e-natural-f1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"run_id": d.name, "config_sha256": "c" * 64}))
    (d / "prompt_v0.json").write_text('{"system": "v0"}')
    (d / "prompt_final.json").write_text('{"system": "v0 plus one rule"}')
    (d / "decisions_round1.jsonl").write_text('{"kept": true}\n')
    _write_log(Path(config.CALL_LOG), _log_records(d.name))
    return d


def test_seal_a_run(run_dir: Path):
    s = seal.seal_run(run_dir.name)
    assert s["run_id"] == run_dir.name and s["config_sha256"] == "c" * 64 and s["config_source"] == "manifest"
    assert s["final_prompt"] == {"file": "prompt_final.json", "sha256": seal.sha256_file(run_dir / "prompt_final.json")}
    assert set(s["files"]) == {"manifest.json", "prompt_v0.json", "prompt_final.json", "decisions_round1.jsonl"}
    cl = s["call_log"]
    assert cl["present"] and cl["calls"] == 3 and cl["statuses"] == {"200": 2, "429": 1}
    assert cl["first"]["line"] == 2 and cl["first"]["call_id"] == "b1"
    assert cl["last"]["line"] == 5 and cl["last"]["call_id"] == "b3"
    assert cl["log_bytes"] == Path(config.CALL_LOG).stat().st_size
    assert seal.verify_run(run_dir.name) == []
    with pytest.raises(seal.SealError, match="sealed once"):
        seal.seal_run(run_dir.name)


def test_seal_refuses_an_unfinished_run(tmp_path: Path):
    d = Path(config.RUNS_DIR) / "unfinished"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text("{}")
    with pytest.raises(seal.SealError, match="did not finish"):
        seal.seal_run(d)


def test_seal_names_its_config_source(run_dir: Path):
    (run_dir / "manifest.json").write_text("{}")
    assert seal.seal_run(run_dir, config_sha256="d" * 64)["config_source"] == "caller"
    other = run_dir.parent / "base-run"
    other.mkdir()
    (other / "prompt_v0.json").write_text("{}")
    s = seal.seal_run(other)
    assert s["config_source"] == "process" and s["config_sha256"] == freeze.config_sha256()
    assert s["final_prompt"]["file"] == "prompt_v0.json"


def test_one_config_hash_rule_for_freezes_seals_and_run_manifests():
    """F3, the seals and the runs' manifests leave out the same settings, so a run's hash can equal F3's."""
    from checked_reasons import conditions
    assert freeze.CONFIG_HASH_EXCLUDE == seal.CONFIG_HASH_EXCLUDE == tuple(conditions.CONFIG_HASH_EXCLUDE)
    assert freeze.config_sha256() == conditions.config_sha256()


def test_seal_without_a_call_log(run_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(config, "CALL_LOG", tmp_path / "none.jsonl")
    s = seal.seal_run(run_dir)
    assert s["call_log"]["present"] is False and seal.verify_run(run_dir) == []


@pytest.mark.parametrize("edit,needle", [
    (lambda d: (d / "prompt_final.json").write_text('{"system": "edited"}'), "changed after the seal"),
    (lambda d: (d / "decisions_round1.jsonl").unlink(), "removed after the seal"),
    (lambda d: (d / "outputs_v1.jsonl").write_text("{}\n"), "added after the seal"),
])
def test_verify_finds_a_changed_run(run_dir: Path, edit, needle):
    seal.seal_run(run_dir)
    edit(run_dir)
    problems = seal.verify_run(run_dir)
    assert problems and needle in problems[0]


def test_log_appended_after_the_seal_still_verifies(run_dir: Path):
    seal.seal_run(run_dir)
    _write_log(Path(config.CALL_LOG), [{"ts": 9.0, "call_id": "z", "experiment": "later/CR/1", "status": 200}])
    assert seal.verify_run(run_dir) == []


def test_log_rewritten_before_the_seal_point(run_dir: Path):
    seal.seal_run(run_dir)
    log = Path(config.CALL_LOG)
    log.write_text(log.read_text().replace('"status": 429', '"status": 200'))
    assert seal.verify_run(run_dir) == [f"{run_dir.name}: the call log up to the seal was changed"]


def test_compressed_log_still_verifies(run_dir: Path):
    seal.seal_run(run_dir)
    log = Path(config.CALL_LOG)
    with open(log, "rb") as src, gzip.open(log.with_name(log.name + ".gz"), "wb") as dst:
        dst.write(src.read())
    log.unlink()
    assert seal.verify_run(run_dir) == []


def test_a_line_still_being_written_is_not_counted(run_dir: Path):
    with open(config.CALL_LOG, "a", encoding="utf-8") as f:
        f.write('{"ts": 6.0, "call_id": "b4", "experiment": "' + run_dir.name + '/CR/1"')
    s = seal.seal_run(run_dir)
    assert s["call_log"]["calls"] == 3


# --------------------------------------------------------------------------- stage seals

def test_stage_seal(run_dir: Path, tmp_path: Path):
    expect = tmp_path / "expected.json"
    expect.write_text(json.dumps([run_dir.name, "cr-e2e-natural-f2"]))
    seal.seal_run(run_dir)
    with pytest.raises(seal.SealError, match="cr-e2e-natural-f2: not sealed"):
        seal.seal_stage("dev", [run_dir.name], expect=seal.read_expect(expect))
    s = seal.seal_stage("dev", [run_dir.name])
    assert s["runs"] == {run_dir.name: seal.sha256_file(run_dir / "seal.json")}
    assert seal.verify_stage("dev") == []
    assert seal.verify_stage("heldout") == ["heldout is not sealed"]
    with pytest.raises(seal.SealError, match="sealed once"):
        seal.seal_stage("dev", [run_dir.name])


def test_stage_seal_notices_a_run_changed_later(run_dir: Path):
    seal.seal_run(run_dir)
    seal.seal_stage("heldout", seal.sealed_runs())
    (run_dir / "prompt_final.json").write_text("{}")
    assert any("changed after the seal" in p for p in seal.verify_stage("heldout"))


def test_stage_seal_refuses_a_run_that_no_longer_checks(run_dir: Path):
    seal.seal_run(run_dir)
    (run_dir / "manifest.json").write_text("{}")
    with pytest.raises(seal.SealError, match="changed after the seal"):
        seal.seal_stage("dev", [run_dir.name])


def test_stage_seal_records_run_ids_for_run_folders(run_dir: Path, tmp_path: Path):
    seal.seal_run(run_dir)
    s = seal.seal_stage("dev", [str(run_dir)], expect=[str(run_dir)])
    assert list(s["runs"]) == [run_dir.name] and s["expected"] == [run_dir.name]
    text = seal.stage_path("dev").read_text(encoding="utf-8")
    assert str(run_dir) not in text and str(Path.home()) not in text
    assert seal.verify_stage("dev") == []


def test_stage_seal_refuses_a_run_folder_outside_the_runs_folder(run_dir: Path, tmp_path: Path):
    elsewhere = tmp_path / "elsewhere" / run_dir.name
    shutil.copytree(run_dir, elsewhere)
    seal.seal_run(elsewhere)
    with pytest.raises(seal.SealError, match="is not in the runs folder"):
        seal.seal_stage("heldout", [str(elsewhere)])
    assert not seal.stage_path("heldout").exists()


def test_a_file_browser_note_is_not_a_change(run_dir: Path):
    seal.seal_run(run_dir)
    (run_dir / ".DS_Store").write_bytes(b"\0\0\0\1Bud1")
    assert seal.verify_run(run_dir) == []
    (run_dir / ".hidden_output.jsonl").write_text("{}\n")
    assert "added after the seal: .hidden_output.jsonl" in seal.verify_run(run_dir)[0]


def test_an_unreadable_stage_seal_is_a_problem_not_a_crash(run_dir: Path):
    seal.seal_run(run_dir)
    seal.seal_stage("dev", [run_dir.name])
    seal.stage_path("dev").write_text("{cut", encoding="utf-8")
    assert seal.verify_stage("dev") == ["the dev seal is not JSON"]


def test_unknown_stage(run_dir: Path):
    with pytest.raises(seal.SealError, match="unknown stage"):
        seal.seal_stage("room", [run_dir.name])


def test_seal_cli(run_dir: Path, capsys):
    assert seal.main(["verify", run_dir.name]) == 1
    assert seal.main(["run", run_dir.name]) == 0
    assert seal.main(["verify"]) == 0
    assert seal.main(["dev", "--all"]) == 0
    assert seal.main(["status"]) == 0
    out = capsys.readouterr().out
    assert "dev stage: sealed" in out
