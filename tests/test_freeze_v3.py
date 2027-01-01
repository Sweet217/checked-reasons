"""Study v3's freeze layers and its experiment gateway script.

v3's layers add its own files (the task loader, the planted specs and their hash list at F1, the witnesses and the
relations file at F2, the repair code and the v3 planted registry at F3) and read the gateway settings from
scripts/gateway_experiment_v3.sh, while v1's and v2's layers stay exactly as they were frozen: in a copy of the
repository with every v3 file present, v2's check passes and v1's prints the failures it printed before v3.

Other parts of the build write v3's code and task files, so every test makes its own stand-ins for them in a
temporary folder (never in the repository). No test reads gold, starts a gateway or calls a model: the gateway
script is started with a stand-in `uv` that only records what it was given.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from checked_reasons import config

from eval_tree import REPO, load_script, sha256

freeze = load_script("freeze")

SCRIPT_V3 = REPO / "scripts" / "gateway_experiment_v3.sh"
V3_TASKS = ("e2e", "banking77", "cord")
PLANTED_TASKS = ("e2e", "cord")                       # v3 has no planted variant of banking77
V3_PLANTED = [f"tasks/v3/planted/{t}.json" for t in PLANTED_TASKS]
V3_F1 = ["checked_reasons/studytask.py", *V3_PLANTED, "tasks/v3/PLANTED.sha256", "tasks/v3/cord_neardup.json"]
V3_F2 = ["checked_reasons/witness.py", "tasks/v3/relations.json"]
V3_F3 = ["checked_reasons/repair.py", "tasks/v3/planted_registry.json"]
V3_CODE = ["checked_reasons/studytask.py", "checked_reasons/witness.py", "checked_reasons/repair.py"]
V1_V2_F1_PATTERNS = ["tasks/*.json", "tasks/*.parse.json", "tasks/prompts/*", "tasks/*.sha256", "data/**/*",
                     "reference/**/*"]

# What `CR_STUDY=v1 python3 -I -B scripts/freeze.py check` prints on the repository as it stands: the known
# failures (v1 verifies at tag v1, README "Study v2"). The v3 build must leave it exactly so.
V1_CHECK = """F1: FAILED
  changed: checked_reasons/task.py
  changed: scripts/gateway_experiment.sh
F2: ok
F3: FAILED
  changed: checked_reasons/apply.py
  changed: checked_reasons/conditions.py
  changed: cr_eval/__init__.py
  changed: cr_eval/reference.py
"""
V2_CHECK = "F1: ok\nF2: ok\nF3: ok\n"


def use_study(monkeypatch: pytest.MonkeyPatch, study: str, root: Path | None = None) -> None:
    """Set every study-dependent setting to `study`'s, with its folders and call log under `root` (default: the
    isolated root of this test)."""
    base = Path(root) if root is not None else Path(config.REFERENCE_DIR).parent
    for name, value in config.study_settings(study, base).items():
        monkeypatch.setattr(config, name, value)


def _fake_probe(root: Path) -> dict:
    def digest(model: str) -> str:
        return (config.MODEL_DIGESTS.get(model, "") + "0" * 64)[:64]
    return {"gatewise": {"commit": "a" * 40, "dirty": False, "code_sha256": "b" * 64},
            "ollama": {"url": "stub", "version": config.OLLAMA_VERSION,
                       "models": {m: {"present": True, "digest": digest(m)} for m in freeze.models_used()}},
            "ollama_service": {"plist": "~/Library/LaunchAgents/stub.ollama.plist",
                               "env": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}}}


@pytest.fixture
def judges_built(monkeypatch: pytest.MonkeyPatch):
    from checked_reasons import instruct, verdicts
    monkeypatch.setattr(verdicts, "question_sha256", lambda: "q" * 64)
    monkeypatch.setattr(instruct, "template_sha256", lambda: "t" * 64)


# --------------------------------------------------------------------------- a small tree with v3's files

def _write_planted_list(root: Path, *, prefix: str = "") -> None:
    """tasks/v3/PLANTED.sha256 of the planted specs as they are, named bare (prefix "") or by their folder."""
    lines = [f"{sha256(root / rel)}  {prefix}{Path(rel).name}" for rel in V3_PLANTED]
    (root / "tasks" / "v3" / "PLANTED.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _v3_tree(root: Path) -> Path:
    """A small repository tree with every study's splits and conditions files and stand-ins for v3's own files
    (the real task specs, prompts and gateway scripts; placeholder code, items and gold)."""
    (root / "tasks").mkdir(parents=True)
    for p in (REPO / "tasks").iterdir():
        if p.is_file() and p.suffix in (".json", ".sha256") and p.name not in freeze.NOT_SPECS:
            shutil.copy2(p, root / "tasks" / p.name)
    shutil.copytree(REPO / "tasks" / "prompts", root / "tasks" / "prompts")
    (root / "scripts").mkdir()
    for name in ("gateway_experiment.sh", "gateway_experiment_v3.sh"):
        shutil.copy2(REPO / "scripts" / name, root / "scripts" / name)
    (root / "checked_reasons").mkdir()
    for rel in freeze.F1_CODE + freeze.F2_CODE + freeze.F3_CODE + V3_CODE:
        (root / rel).write_text(f"# {rel}\n", encoding="utf-8")
    (root / "cr_eval").mkdir()
    (root / "cr_eval" / "score.py").write_text("# scorer\n", encoding="utf-8")
    ids = freeze.task_ids(root)
    (root / "data").mkdir()
    for name in ("splits.json", "splits_v2.json"):
        (root / "data" / name).write_text(json.dumps({t: {"smoke": ["a1"]} for t in ids}), encoding="utf-8")
    # v3's splits file records both earlier ones, as scripts/make_splits.py writes it
    earlier = {f"{s}_splits": {"file": f"data/{n}", "sha256": sha256(root / "data" / n)}
               for s, n in (("v1", "splits.json"), ("v2", "splits_v2.json"))}
    (root / "data" / "splits_v3.json").write_text(json.dumps({**earlier, "tasks": {}}), encoding="utf-8")
    for t in ids:
        (root / "data" / t).mkdir()
        (root / "data" / t / "items.jsonl").write_text('{"id": "a1", "split": "dev", "parts": {"text": "x"}}\n')
        (root / "reference" / t).mkdir(parents=True)
        (root / "reference" / t / "reference.jsonl").write_text('{"id": "a1", "gold": "hashed only"}\n')
    for name in ("conditions.json", "conditions_v2.json", "conditions_v3.json"):
        (root / "tasks" / name).write_text('{"BASE": {}}', encoding="utf-8")
    (root / "tasks" / "planted_registry.json").write_text('{"SQ-D3": {}}', encoding="utf-8")
    (root / "tasks" / "v3" / "planted").mkdir(parents=True)
    for t in V3_TASKS:
        (root / "tasks" / "v3" / "planted" / f"{t}.json").write_text(
            json.dumps({"task": t, "prompt_planted": f"stand-in planted prompt of {t}"}), encoding="utf-8")
    _write_planted_list(root)
    (root / "tasks" / "v3" / "relations.json").write_text('{"relations": []}', encoding="utf-8")
    (root / "tasks" / "v3" / "cord_neardup.json").write_text('{"near_duplicates": []}', encoding="utf-8")
    (root / "tasks" / "v3" / "planted_registry.json").write_text('{"causes": {}}', encoding="utf-8")
    (root / "results").mkdir()
    (root / "results" / "room_gate.json").write_text('{"squad2": true}', encoding="utf-8")
    return root


# --------------------------------------------------------------------------- the layers of each study

def test_the_gateway_script_follows_the_study(monkeypatch):
    assert freeze.gateway_script("v1") == freeze.gateway_script("v2") == "scripts/gateway_experiment.sh"
    assert freeze.gateway_script("v3") == "scripts/gateway_experiment_v3.sh"
    assert SCRIPT_V3.is_file() and os.access(SCRIPT_V3, os.X_OK)
    for study in config.studies():
        use_study(monkeypatch, study)
        assert freeze.gateway_script() == freeze.gateway_script(study)
    with pytest.raises(freeze.FreezeError):
        freeze.gateway_script("v4")


def test_v1_and_v2_layers_add_nothing(monkeypatch):
    for study in ("v1", "v2"):
        for layer_id in freeze.LAYER_IDS:
            assert freeze.study_extra_files(layer_id, study) == [], (study, layer_id)
            assert freeze.study_code(layer_id, study) == [] and freeze.study_patterns(layer_id, study) == []
        assert freeze.study_hash_lists(study) == []
        use_study(monkeypatch, study)
        f1 = freeze._f1_required(REPO)
        assert "scripts/gateway_experiment.sh" in f1 and not [f for f in f1 if "gateway_experiment_" in f]
        assert not set(V3_F1) & set(f1)
        assert freeze._f2_required(REPO) == freeze.F2_CODE
        f3 = freeze._f3_required_for(freeze.default_room_gate())(REPO)
        assert not (set(V3_F3) | {"tasks/conditions_v3.json"}) & set(f3)
        lay = {x: freeze.layer(x) for x in freeze.LAYER_IDS}
        assert list(lay["F1"].patterns) == V1_V2_F1_PATTERNS
        assert (list(lay["F1"].code), list(lay["F2"].code), list(lay["F3"].code)) == (
            freeze.F1_CODE, freeze.F2_CODE, freeze.F3_CODE)
    use_study(monkeypatch, "v1")
    assert freeze.thresholds() == freeze.THRESHOLDS
    use_study(monkeypatch, "v2")
    assert freeze.thresholds() == freeze.THRESHOLDS + freeze.THRESHOLDS_SINCE_V1


def test_the_v3_thresholds_are_its_new_settings(monkeypatch):
    since = set(freeze.THRESHOLDS_SINCE_V2)
    assert {"REPAIR_VERDICTS", "REPAIR_LEXICAL", "REFLECT_BUDGET_ROUNDS"} <= since
    # WR has one plan, the fixed default one: there is no dev judge setting; REFLECT_ROUNDS stays v1's constant
    assert "REPAIR_JUDGE" not in since and not hasattr(config, "REPAIR_JUDGE")
    assert "REFLECT_ROUNDS" not in since
    assert since <= set(config.names()) and since <= set(config._SINCE_V1)
    assert not since & (set(freeze.THRESHOLDS) | set(freeze.THRESHOLDS_SINCE_V1))
    # every hashed setting whose v3 value is not v2's is recorded, but the study's name and its split seed (F1
    # hashes the splits file the seed drew)
    v2, v3 = config.study_settings("v2"), config.study_settings("v3")
    changed = {n for n in config._SINCE_V1 if n in v3 and v3[n] != v2[n]} - {"STUDY", "SPLIT_SEED"}
    assert changed <= since
    use_study(monkeypatch, "v3")
    assert freeze.thresholds() == freeze.THRESHOLDS + freeze.THRESHOLDS_SINCE_V1 + freeze.THRESHOLDS_SINCE_V2


def test_v3_layers_list_its_own_files(tmp_path, monkeypatch):
    root = _v3_tree(tmp_path / "repo")
    use_study(monkeypatch, "v3", root)
    assert freeze.study_extra_files("F1") == V3_F1
    assert freeze.study_extra_files("F2") == V3_F2 and freeze.study_extra_files("F3") == V3_F3
    assert freeze.study_patterns("F1") == ["tasks/v3/planted/*"] and freeze.study_patterns("F3") == []
    assert freeze.study_hash_lists() == [("tasks/v3/PLANTED.sha256", ("planted",))]
    f1 = freeze._f1_required(root)
    assert set(V3_F1) <= set(f1)
    assert "scripts/gateway_experiment_v3.sh" in f1 and "scripts/gateway_experiment.sh" not in f1
    assert {"data/splits_v3.json", "data/splits.json", "data/splits_v2.json"} <= set(f1)
    assert set(V3_F2) <= set(freeze._f2_required(root))
    assert freeze.default_room_gate() == ""
    f3 = freeze._f3_required_for(freeze.default_room_gate())(root)
    assert (set(V3_F3) | {"tasks/conditions_v3.json", "tasks/planted_registry.json"}) <= set(f3)
    assert not {"tasks/conditions.json", "tasks/conditions_v2.json"} & set(f3)
    assert not [f for f in f3 if f.endswith("room_gate.json")]
    for x, rel in (("F1", "checked_reasons/studytask.py"), ("F2", "checked_reasons/witness.py"),
                   ("F3", "checked_reasons/repair.py")):
        assert rel in freeze.layer(x).code
    assert freeze.default_frozen_dir(root) == root / "results" / "v3" / "frozen"
    # the gateway settings come from v3's own script
    env = freeze.gateway_env(root)
    assert Path(env["GATEWISE_CALL_LOG"]) == (root / "results" / "v3" / "calls" / "v3.jsonl").resolve()
    assert freeze.gateway_problems(env) == []
    (root / "scripts" / "gateway_experiment_v3.sh").unlink()
    with pytest.raises(freeze.FreezeError, match="missing: scripts/gateway_experiment_v3.sh"):
        freeze.gateway_env(root)


def test_v3_freezes_its_own_files(tmp_path, monkeypatch, judges_built):
    root = _v3_tree(tmp_path / "repo")
    use_study(monkeypatch, "v3", root)
    frozen = freeze.default_frozen_dir(root)
    f1 = json.loads(freeze.write("F1", root=root, frozen_dir=frozen, probe=_fake_probe).read_text(encoding="utf-8"))
    f2 = json.loads(freeze.write("F2", root=root, frozen_dir=frozen).read_text(encoding="utf-8"))
    f3 = json.loads(freeze.write("F3", root=root, frozen_dir=frozen).read_text(encoding="utf-8"))
    assert set(V3_F1) <= set(f1["files"])
    assert "scripts/gateway_experiment_v3.sh" in f1["files"] and "scripts/gateway_experiment.sh" not in f1["files"]
    assert {"data/splits.json", "data/splits_v2.json", "data/splits_v3.json"} <= set(f1["files"])
    assert not [f for f in f1["files"] if "conditions" in f or "registry" in f or "relations" in f]
    shown = dict(f1["settings"]["gateway_env"])
    assert shown.pop("GATEWISE_CALL_LOG") == "results/v3/calls/v3.jsonl"
    assert shown == dict(config.EXPERIMENT_GATEWAY_ENV)
    assert f1["settings"]["study_tasks"] == {"STUDY_TASKS": list(V3_TASKS), "PLANTED_TASKS": list(PLANTED_TASKS),
                                             "PLANTED_PROMPTS": "v3/planted"}
    assert set(V3_F2) <= set(f2["files"]) and f2["requires"]["F1"] == sha256(frozen / "F1.json")
    assert (set(V3_F3) | {"tasks/conditions_v3.json"}) <= set(f3["files"])
    assert not {"tasks/conditions.json", "tasks/conditions_v2.json"} & set(f3["files"])
    assert f3["settings"]["room_gate_file"] == ""
    th = f3["settings"]["thresholds"]
    assert th["REPAIR_VERDICTS"] == ["not_in_input", "not_in_vocabulary", "bad_format"]
    assert th["REPAIR_LEXICAL"] is True and th["REFLECT_BUDGET"] == "rounds" and th["REFLECT_BUDGET_ROUNDS"] == 3
    assert th["REPAIR_RELATIONS"] == "v3/relations.json" and th["PLANTED_PROMPTS"] == "v3/planted"
    assert "REPAIR_JUDGE" not in th
    assert f3["settings"]["config_sha256"] == config.sha256(("RUN_ID", "GATEWAY_URL"))
    for x in freeze.LAYER_IDS:
        assert freeze.check(x, root=root, frozen_dir=frozen) == [], x

    def edit(rel: str, text: str) -> str:
        old = (root / rel).read_text(encoding="utf-8")
        (root / rel).write_text(text, encoding="utf-8")
        return old

    # a file added to the planted folder after F1 is found (the one-level globs of tasks/ never reach it)
    extra = root / "tasks" / "v3" / "planted" / "squad2.json"
    extra.write_text("{}", encoding="utf-8")
    assert freeze.check("F1", root=root, frozen_dir=frozen) == ["added: tasks/v3/planted/squad2.json"]
    extra.unlink()
    for x, rel in (("F1", "tasks/v3/planted/cord.json"), ("F1", "checked_reasons/studytask.py"),
                   ("F1", "tasks/v3/PLANTED.sha256"), ("F1", "tasks/v3/cord_neardup.json"),
                   ("F2", "tasks/v3/relations.json"),
                   ("F2", "checked_reasons/witness.py"), ("F3", "tasks/v3/planted_registry.json"),
                   ("F3", "checked_reasons/repair.py"), ("F3", "tasks/conditions_v3.json")):
        old = edit(rel, "{}\n")
        assert freeze.check(x, root=root, frozen_dir=frozen) == [f"changed: {rel}"], rel
        edit(rel, old)
    # v1's and v2's gateway script and conditions files are not v3's
    for rel in ("scripts/gateway_experiment.sh", "tasks/conditions.json", "tasks/conditions_v2.json"):
        old = edit(rel, (root / rel).read_text(encoding="utf-8") + "\n# edited\n")
        assert all(freeze.check(x, root=root, frozen_dir=frozen) == [] for x in freeze.LAYER_IDS), rel
        edit(rel, old)
    old = edit("scripts/gateway_experiment_v3.sh",
               (root / "scripts" / "gateway_experiment_v3.sh").read_text(encoding="utf-8") + "# edited\n")
    assert freeze.check("F1", root=root, frozen_dir=frozen) == ["changed: scripts/gateway_experiment_v3.sh"]
    edit("scripts/gateway_experiment_v3.sh", old)
    # the planted folder the task passes read is part of F1's settings
    monkeypatch.setattr(config, "PLANTED_PROMPTS", "")
    assert freeze.check("F1", root=root, frozen_dir=frozen) == ["setting changed: study_tasks"]


def test_v3_f3_records_the_registry_the_study_names(tmp_path, monkeypatch, judges_built):
    """PLANTED_REGISTRY is a place setting, so the config hash leaves it out: F3 of a study after v2 records it,
    and config.PLANTED_REGISTRY pointed at another file after F3 is a changed setting of F3 and a problem of the
    figure data's record (scripts/make_figdata.py frozen_problems). v1's and v2's F3 settings stay as they were
    frozen, with no such key."""
    for study in ("v1", "v2"):
        use_study(monkeypatch, study)
        assert "planted_registry" not in freeze._f3_settings(tmp_path, {}), study
    root = _v3_tree(tmp_path / "repo")
    use_study(monkeypatch, "v3", root)
    frozen = freeze.default_frozen_dir(root)
    freeze.write("F1", root=root, frozen_dir=frozen, probe=_fake_probe)
    freeze.write("F2", root=root, frozen_dir=frozen)
    f3 = json.loads(freeze.write("F3", root=root, frozen_dir=frozen).read_text(encoding="utf-8"))
    assert f3["settings"]["planted_registry"] == config.PLANTED_REGISTRY == "v3/planted_registry.json"
    for x in freeze.LAYER_IDS:
        assert freeze.check(x, root=root, frozen_dir=frozen) == [], x
    figdata = load_script("make_figdata")
    assert figdata.frozen_problems() == []
    # v1's and v2's registry file (present in the tree): no frozen file changed and the config hash is the same
    monkeypatch.setattr(config, "PLANTED_REGISTRY", "planted_registry.json")
    assert freeze.config_sha256() == f3["settings"]["config_sha256"]
    assert freeze.check("F3", root=root, frozen_dir=frozen) == ["setting changed: planted_registry"]
    assert freeze.check("F1", root=root, frozen_dir=frozen) == freeze.check("F2", root=root, frozen_dir=frozen) == []
    assert figdata.frozen_problems() == ["config.PLANTED_REGISTRY is 'planted_registry.json', not the registry F3 "
                                         "froze ('v3/planted_registry.json')"]


def test_v3_f1_refuses_planted_specs_that_do_not_match_their_list(tmp_path, monkeypatch):
    root = _v3_tree(tmp_path / "repo")
    use_study(monkeypatch, "v3", root)
    for prefix in ("", "planted/"):                       # bare names or names under the list's folder
        _write_planted_list(root, prefix=prefix)
        assert freeze.build("F1", root=root, frozen_dir=tmp_path / "frozen")["layer"] == "F1"
    spec = root / "tasks" / "v3" / "planted" / "e2e.json"
    spec.write_text(spec.read_text(encoding="utf-8").replace("stand-in", "edited"), encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="tasks/v3/PLANTED.sha256: planted/e2e.json does not match"):
        freeze.build("F1", root=root, frozen_dir=tmp_path / "frozen")
    (root / "tasks" / "v3" / "PLANTED.sha256").write_text("# nothing\n", encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match="tasks/v3/PLANTED.sha256 lists no files"):
        freeze.build("F1", root=root, frozen_dir=tmp_path / "frozen")
    spec.unlink()
    with pytest.raises(freeze.FreezeError, match="missing: tasks/v3/planted/e2e.json"):
        freeze.build("F1", root=root, frozen_dir=tmp_path / "frozen")


@pytest.mark.parametrize("layer_id, rel", [("F1", "checked_reasons/studytask.py"),
                                           ("F2", "checked_reasons/witness.py"),
                                           ("F3", "checked_reasons/repair.py")])
def test_v3_layers_refuse_a_stub_of_their_code(tmp_path, monkeypatch, judges_built, layer_id, rel):
    root = _v3_tree(tmp_path / "repo")
    use_study(monkeypatch, "v3", root)
    (root / rel).write_text(f'def f():\n    {freeze.STUB_MARK}3 builds this")\n', encoding="utf-8")
    with pytest.raises(freeze.FreezeError, match=f"{rel} is still a stub"):
        freeze.build(layer_id, root=root, frozen_dir=tmp_path / "frozen", require_earlier=False)
    use_study(monkeypatch, "v2", root)                    # v2's layers do not read v3's code
    (root / "checked_reasons" / "witness.py").write_text(f"{freeze.STUB_MARK}\n", encoding="utf-8")
    assert not [p for x in freeze.LAYER_IDS for p in freeze.stub_problems(freeze.layer(x), root)]


# --------------------------------------------------------------------------- v1 and v2 with every v3 file present

COPIED = ("checked_reasons", "cr_eval", "data", "reference", "tasks", "scripts")
V3_STAND_INS = {
    "checked_reasons/studytask.py": "# stand-in\n",
    "checked_reasons/witness.py": "# stand-in\n",
    "checked_reasons/repair.py": "# stand-in\n",
    **{rel: '{"task": "stand-in"}\n' for rel in V3_PLANTED},
    "tasks/v3/PLANTED.sha256": "0" * 64 + "  e2e.json\n",
    "tasks/v3/relations.json": "{}\n",
    "tasks/v3/cord_neardup.json": "{}\n",
    "tasks/v3/planted_registry.json": "{}\n",
    "tasks/conditions_v3.json": '{"BASE": {"loop": "none"}}\n',
    "data/splits_v3.json": "{}\n",
    "scripts/build_planted_v3.py": "# stand-in\n",
    "scripts/pilot_v3.py": "# stand-in\n",
    "reference/v3/dev_opened.json": "{}\n",
    "reference/v3/opened.json": "{}\n",
    "results/v3/run/gateway8100.json": "{}\n",
    "results/v3/calls/v3.jsonl": "",
}


def _copy_repo(dest: Path) -> Path:
    """A copy of everything a freeze of v1 or v2 reads: the code, the data, the gold, the task files, the scripts,
    both studies' freeze records and v1's room gate result (and any other file a freeze record names)."""
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    dest.mkdir(parents=True)
    for name in COPIED:
        shutil.copytree(REPO / name, dest / name, ignore=ignore)
    for name in ("pyproject.toml", "uv.lock"):
        if (REPO / name).is_file():
            shutil.copy2(REPO / name, dest / name)
    for rel in ("results/frozen", "results/v2/frozen"):
        shutil.copytree(REPO / rel, dest / rel, ignore=ignore)
    shutil.copy2(REPO / "results" / "room_gate.json", dest / "results" / "room_gate.json")
    for rel in ("results/frozen", "results/v2/frozen"):
        for x in freeze.LAYER_IDS:
            for name in json.loads((REPO / rel / f"{x}.json").read_text(encoding="utf-8"))["files"]:
                if not (dest / name).exists() and (REPO / name).is_file():
                    (dest / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(REPO / name, dest / name)
    return dest


def _check(root: Path, study: str, *args: str) -> subprocess.CompletedProcess:
    """`CR_STUDY=<study> python -I -B scripts/freeze.py check` in the copy, with the copy's own code."""
    env = {k: v for k, v in os.environ.items() if k != "CR_STUDY"}
    env.update(CR_STUDY=study, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-I", "-B", str(root / "scripts" / "freeze.py"), "check", *args],
                          cwd=root, env=env, capture_output=True, text=True, timeout=120)


def test_v1_and_v2_checks_are_unchanged_with_every_v3_file_present(tmp_path):
    if any(not (REPO / d / t / f).exists() for d, f in (("data", "items.jsonl"), ("reference", "reference.jsonl"))
           for t in ("squad2", "e2e", "banking77", "cord")):
        pytest.skip("data not built")
    root = _copy_repo(tmp_path / "copy")
    added = []
    for rel, text in V3_STAND_INS.items():
        p = root / rel
        if not p.exists():                                # stand-ins only for what the build has not written yet
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            added.append(rel)
    assert all((root / rel).exists() for rel in V3_STAND_INS) and (root / "scripts" / SCRIPT_V3.name).is_file()
    proc = _check(root, "v2")
    assert (proc.returncode, proc.stdout) == (0, V2_CHECK), proc.stdout + proc.stderr
    proc = _check(root, "v1")
    assert (proc.returncode, proc.stdout) == (1, V1_CHECK), proc.stdout + proc.stderr
    # the check reads the copy: a file a v2 layer would hash, added to the copy, is found by both studies
    (root / "cr_eval" / "zz_added.py").write_text("# added\n", encoding="utf-8")
    for study in ("v1", "v2"):
        assert "  added: cr_eval/zz_added.py" in _check(root, study, "F3").stdout.splitlines(), study
    # v3 has frozen nothing yet in the copy
    proc = _check(root, "v3")
    assert proc.returncode == 1 and proc.stdout.strip() == "nothing is frozen yet", proc.stdout + proc.stderr


# --------------------------------------------------------------------------- v3's gateway script

def _fake_bin(tmp_path: Path, *, port_busy: bool = False) -> Path:
    """A stand-in `uv` that writes its pid, arguments, folder and environment to $CR_TEST_OUT and exits, and an
    `lsof` that says whether the port is taken."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "uv").write_text('#!/bin/sh\n{ echo "PID=$$"; echo "ARGS=$*"; echo "PWD=$(pwd -P)"; env; } '
                                '> "$CR_TEST_OUT"\n', encoding="utf-8")
    (bin_dir / "uv").chmod(0o755)
    (bin_dir / "lsof").write_text(f"#!/bin/sh\nexit {0 if port_busy else 1}\n", encoding="utf-8")
    (bin_dir / "lsof").chmod(0o755)
    return bin_dir


def _run_v3_script(tmp_path: Path, study: str | None, *args: str, port_busy: bool = False,
                   gatewise: bool = True) -> tuple[subprocess.CompletedProcess, Path, Path, Path]:
    """Run scripts/gateway_experiment_v3.sh from a copy in `tmp_path`/cr with the stand-in `uv` and `lsof` (no
    gateway starts). Returns (the process, what `uv` saw, the copy, the gatewise folder)."""
    repo = tmp_path / "cr"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(SCRIPT_V3, repo / "scripts" / SCRIPT_V3.name)
    gw = tmp_path / "gw"
    if gatewise:
        (gw / "gateway").mkdir(parents=True, exist_ok=True)
        (gw / "gateway" / "__main__.py").write_text("# not run\n", encoding="utf-8")
    out = tmp_path / "uv_saw.txt"
    env = {"PATH": f"{_fake_bin(tmp_path, port_busy=port_busy)}:/usr/bin:/bin", "HOME": str(tmp_path),
           "CR_GATEWISE_DIR": str(gw), "CR_TEST_OUT": str(out), "GATEWISE_MAX_INFLIGHT": '{"qwen3:8b": 9}',
           "GATEWISE_PORT": "8000"}
    if study is not None:
        env["CR_STUDY"] = study
    proc = subprocess.run(["/bin/sh", str(repo / "scripts" / SCRIPT_V3.name), *args], env=env,
                          capture_output=True, text=True, timeout=30)
    return proc, out, repo, gw


def test_v3_script_prints_v3s_call_log_and_writes_nothing(tmp_path):
    proc, out, repo, _ = _run_v3_script(tmp_path, "v3", "--print")
    assert proc.returncode == 0, proc.stderr
    printed = dict(line.split("=", 1) for line in proc.stdout.splitlines())
    assert Path(printed.pop("GATEWISE_CALL_LOG")) == repo.resolve() / "results" / "v3" / "calls" / "v3.jsonl"
    assert printed == dict(config.EXPERIMENT_GATEWAY_ENV)       # the inherited GATEWISE_* values were cleared
    assert not out.exists() and not (repo / "results").exists()
    # the settings are v2's, line for line; only the call log differs
    v2 = subprocess.run(["/bin/sh", str(REPO / "scripts" / "gateway_experiment.sh"), "--print"],
                        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CR_REPO": str(repo),
                             "CR_STUDY": "v2"}, capture_output=True, text=True, timeout=30)
    v2_printed = dict(line.split("=", 1) for line in v2.stdout.splitlines())
    assert v2_printed.pop("GATEWISE_CALL_LOG").endswith("/results/v2/calls/v2.jsonl") and v2_printed == printed


@pytest.mark.parametrize("study", [None, "", "v1", "v2", "v4"])
@pytest.mark.parametrize("args", [("--print",), ()])
def test_v3_script_refuses_every_other_study(tmp_path, study, args):
    proc, out, repo, _ = _run_v3_script(tmp_path, study, *args)
    assert proc.returncode == 2 and not proc.stdout, proc.stdout
    assert "CR_STUDY=v3" in proc.stderr and "scripts/gateway_experiment.sh" in proc.stderr
    assert not out.exists() and not (repo / "results").exists()


def test_v3_script_records_its_start_for_the_night(tmp_path):
    proc, out, repo, gw = _run_v3_script(tmp_path, "v3")
    assert proc.returncode == 0, proc.stderr
    seen = out.read_text(encoding="utf-8").splitlines()
    assert "ARGS=run python -m gateway" in seen and f"PWD={gw.resolve()}" in seen
    started = dict(line.split("=", 1) for line in seen if line.startswith("GATEWISE_"))
    log = started.pop("GATEWISE_CALL_LOG")
    assert started == dict(config.EXPERIMENT_GATEWAY_ENV)
    assert Path(log) == repo.resolve() / "results" / "v3" / "calls" / "v3.jsonl" and Path(log).parent.is_dir()
    rec = json.loads((repo / "results" / "v3" / "run" / "gateway8100.json").read_text(encoding="utf-8"))
    pid = int(next(line for line in seen if line.startswith("PID=")).split("=", 1)[1])
    assert rec["pid"] == pid, "the record names the gateway's own pid (the script execs it)"
    assert (rec["study"], rec["port"], rec["call_log"]) == ("v3", 8100, log)
    assert len(rec["started"]) == 20 and rec["started"].endswith("Z")


def test_v3_script_refuses_a_busy_port_or_no_checkout_before_writing(tmp_path):
    for kw, needle in (({"port_busy": True}, "already listens on port 8100"),
                       ({"gatewise": False}, "no gatewise checkout")):
        d = tmp_path / needle.split()[0]
        proc, out, repo, _ = _run_v3_script(d, "v3", **kw)
        assert proc.returncode == 1 and needle in proc.stderr and not out.exists(), proc.stderr
        assert not (repo / "results" / "v3" / "run").exists()
    proc, out, repo, _ = _run_v3_script(tmp_path / "args", "v3", "--port", "8000")
    assert proc.returncode == 2 and not out.exists() and not (repo / "results").exists()


def test_the_night_reads_v3s_start_record(tmp_path, monkeypatch):
    """The record the script writes is the one run_night.gateway_log_problems reads under v3 (this process stands
    in for the gateway's process table and sockets), and it names v3, so v2's settings refuse it."""
    night = load_script("run_night")
    proc, out, repo, _ = _run_v3_script(tmp_path, "v3")
    assert proc.returncode == 0, proc.stderr
    pid = json.loads((repo / "results" / "v3" / "run" / "gateway8100.json").read_text(encoding="utf-8"))["pid"]
    monkeypatch.setattr(night, "_pid_command", lambda p: "uv run python -m gateway" if p == pid else None)
    monkeypatch.setattr(night, "_listener_pids", lambda port: [pid] if port == 8100 else [])
    monkeypatch.setattr(night, "_parent_pid", lambda p: None)
    url = "http://127.0.0.1:8100"
    use_study(monkeypatch, "v3", repo.resolve())
    assert night.gateway_log_problems(url, run_dir=repo / "results" / "v3" / "run") == []
    use_study(monkeypatch, "v2", repo.resolve())
    probs = night.gateway_log_problems(url, run_dir=repo / "results" / "v3" / "run")
    assert any("names study 'v3'" in p for p in probs) and any("not this study's call log" in p for p in probs)


def test_no_dash_in_the_freeze_files():
    for rel in ("scripts/freeze.py", "scripts/gateway_experiment_v3.sh", "tests/test_freeze_v3.py"):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "\u2013" not in text and "\u2014" not in text, rel
