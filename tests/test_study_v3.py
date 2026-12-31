"""Study v3's settings: the v3 row's places, the new Witnessed Repair settings in every row (v1 and v2 hold the off
values, so their config hashes are the ones their freezes recorded), the study's tasks, and the files of v3 that
v1's and v2's freezes leave out.

Every test here passes with CR_STUDY unset, v2 or v3: a test that needs one study sets that study's settings
itself (`use_study`), and the checks of a process's defaults run in a child process with CR_STUDY set. No test
reads gold.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from checked_reasons import conditions, config

from eval_tree import REPO, load_script

freeze = load_script("freeze")

# The config hashes v1's and v2's F3 recorded (results/frozen/F3.json, results/v2/frozen/F3.json "config_sha256").
V1_CONFIG_SHA256 = "aa33904cdbcd15288f41caf05da8342bb988ac96928840110e203cc7789fe6b8"
V2_CONFIG_SHA256 = "977ceed42cac63c38276390a85587acc8c5a66c4b7c68775e4a625e87f8e4f5e"

# The settings v3 adds: their value in v1 and v2 (off) and in v3.
OFF = {
    "REPAIR_VERDICTS": (), "REPAIR_LEXICAL": False, "REPAIR_RELATIONS": "", "REPAIR_SOURCE": "template",
    "REFLECT_BUDGET": "matched", "REFLECT_BUDGET_ROUNDS": 0, "PLANTED_PROMPTS": "",
    "STUDY_TASKS": ("squad2", "e2e", "banking77", "cord"), "PLANTED_REGISTRY": "planted_registry.json",
}
ON = {
    "REPAIR_VERDICTS": ("not_in_input", "not_in_vocabulary", "bad_format"), "REPAIR_LEXICAL": True,
    "REPAIR_RELATIONS": "v3/relations.json", "REPAIR_SOURCE": "template", "REFLECT_BUDGET": "rounds",
    "REFLECT_BUDGET_ROUNDS": 3, "PLANTED_PROMPTS": "v3/planted", "STUDY_TASKS": ("e2e", "banking77", "cord"),
    "PLANTED_REGISTRY": "v3/planted_registry.json",
}
HASHED = ("REPAIR_VERDICTS", "REPAIR_LEXICAL", "REPAIR_RELATIONS", "REPAIR_SOURCE", "REFLECT_BUDGET",
          "REFLECT_BUDGET_ROUNDS", "PLANTED_PROMPTS")
PLACES = ("STUDY_TASKS", "PLANTED_REGISTRY")
HASH_EXCLUDE = ("RUN_ID", "GATEWAY_URL")


def use_study(monkeypatch: pytest.MonkeyPatch, study: str, root: Path | None = None) -> None:
    """Set every study-dependent setting to `study`'s, with its results folders under `root` (default: the
    isolated root of this test)."""
    base = Path(root) if root is not None else Path(config.REFERENCE_DIR).parent
    for name, value in config.study_settings(study, base).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")


def child_config(study: str | None, code: str) -> subprocess.CompletedProcess:
    """Run `code` in a fresh interpreter whose CR_STUDY is `study` (None: unset), from the repository."""
    env = {k: v for k, v in os.environ.items() if k != "CR_STUDY"}
    if study is not None:
        env["CR_STUDY"] = study
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=60)


SHOW = """
import json
from checked_reasons import config
names = %r
print(json.dumps({
    "STUDY": config.STUDY, "RESULTS_DIR": str(config.RESULTS_DIR), "RUNS_DIR": str(config.RUNS_DIR),
    "FROZEN_DIR": str(config.FROZEN_DIR), "CALLS_DIR": str(config.CALLS_DIR), "CACHE_DIR": str(config.CACHE_DIR),
    "CALL_LOG": str(config.CALL_LOG), "SPLITS": str(config.splits_path()), "CONDITIONS": str(config.conditions_path()),
    "MARKER_SUBDIR": config.MARKER_SUBDIR, "OPENINGS": {k: list(v) for k, v in config.OPENINGS.items()},
    "FOLD_SEEDS": list(config.FOLD_SEEDS), "SPLIT_SEED": config.SPLIT_SEED, "K1_FIELD_MIN": config.K1_FIELD_MIN,
    "MIN_SUPPORT": config.MIN_SUPPORT, "K3_TEST": config.K3_TEST, "K3_ALPHA": config.K3_ALPHA,
    "REFLECT_ROUNDS": config.REFLECT_ROUNDS, "new": {n: getattr(config, n) for n in names},
    "hash": config.sha256(("RUN_ID", "GATEWAY_URL")),
}))
""" % (sorted(ON),)


def show(study: str | None) -> dict:
    proc = child_config(study, SHOW)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def as_json(values: dict) -> dict:
    return {k: list(v) if isinstance(v, tuple) else v for k, v in values.items()}


# --------------------------------------------------------------------------- the v3 row

def test_v3_paths_and_settings():
    got = show("v3")
    res = REPO / "results" / "v3"
    assert got["STUDY"] == "v3"
    assert got["RESULTS_DIR"] == str(res) and got["RUNS_DIR"] == str(res / "runs")
    assert got["FROZEN_DIR"] == str(res / "frozen") and got["CALLS_DIR"] == str(res / "calls")
    assert got["CACHE_DIR"] == str(res / "cache") and got["CALL_LOG"] == str(res / "calls" / "v3.jsonl")
    assert got["SPLITS"] == str(REPO / "data" / "splits_v3.json")
    assert got["CONDITIONS"] == str(REPO / "tasks" / "conditions_v3.json")
    assert got["MARKER_SUBDIR"] == "v3"
    assert got["OPENINGS"] == {"dev": ["fold1", "fold2"], "heldout": ["heldout"]}
    assert got["FOLD_SEEDS"] == [1, 2] and got["SPLIT_SEED"] == 3
    assert got["K1_FIELD_MIN"] == got["MIN_SUPPORT"] == 3
    assert got["K3_TEST"] == "binomial" and got["K3_ALPHA"] == 0.05
    assert got["new"] == as_json(ON)
    assert got["hash"] not in (V1_CONFIG_SHA256, V2_CONFIG_SHA256)


def test_v1_and_v2_hold_the_off_values():
    for study in (None, "v1", "v2"):
        assert show(study)["new"] == as_json(OFF)


def test_an_unknown_study_is_refused():
    proc = child_config("v4", "from checked_reasons import config")
    assert proc.returncode != 0 and "CR_STUDY must be one of v1, v2, v3" in proc.stderr
    with pytest.raises(ValueError):
        config.study_settings("v4")


def test_the_studies_in_order():
    assert config.studies() == ("v1", "v2", "v3")


# --------------------------------------------------------------------------- the frozen config hashes

def test_the_literal_hashes_are_the_ones_the_freezes_recorded():
    for rel, literal in (("results/frozen/F3.json", V1_CONFIG_SHA256),
                         ("results/v2/frozen/F3.json", V2_CONFIG_SHA256)):
        recorded = json.loads((REPO / rel).read_text(encoding="utf-8"))["settings"]
        assert tuple(recorded["config_sha256_excludes"]) == HASH_EXCLUDE
        assert recorded["config_sha256"] == literal, rel


def test_v1_and_v2_config_hashes_are_unchanged():
    assert show(None)["hash"] == show("v1")["hash"] == V1_CONFIG_SHA256
    assert show("v2")["hash"] == V2_CONFIG_SHA256


def test_v1_config_hash_in_process(monkeypatch):
    use_study(monkeypatch, "v1")
    assert config.sha256(HASH_EXCLUDE) == V1_CONFIG_SHA256
    use_study(monkeypatch, "v2")
    assert config.sha256(HASH_EXCLUDE) == V2_CONFIG_SHA256


# --------------------------------------------------------------------------- the new settings

def test_every_new_setting_is_a_setting_in_every_row():
    names = set(config.names())
    assert set(ON) <= names
    for study in config.studies():
        st = config.study_settings(study)
        assert set(ON) <= set(st), study
        assert {n: st[n] for n in ON} == (ON if study == "v3" else OFF), study


def test_the_hashed_and_the_place_settings():
    assert set(HASHED) <= set(config._SINCE_V1)
    assert set(PLACES) <= set(config._PLACES)
    assert not set(HASHED) & set(config._PLACES) and not set(PLACES) & set(config._SINCE_V1)
    assert set(HASHED) | set(PLACES) == set(ON)


def test_no_dev_plan_setting_and_reflect_rounds_untouched():
    # the dev-chosen plan (WR-DEV) is not built in v3, so there is no judge setting
    assert "REPAIR_JUDGE" not in config.names()
    assert all("REPAIR_JUDGE" not in config.study_settings(s) for s in config.studies())
    # REFLECT_ROUNDS stays the module constant every study reads (the round loop of reflect.py)
    assert config.REFLECT_ROUNDS == 3
    assert all("REFLECT_ROUNDS" not in config.study_settings(s) for s in config.studies())
    assert show("v3")["REFLECT_ROUNDS"] == show("v2")["REFLECT_ROUNDS"] == show("v1")["REFLECT_ROUNDS"] == 3


@pytest.mark.parametrize("name", HASHED)
def test_a_new_setting_enters_the_hash_only_when_it_differs_from_v1(monkeypatch, name):
    use_study(monkeypatch, "v1")
    if ON[name] == OFF[name]:
        monkeypatch.setattr(config, name, ON[name])
        assert config.sha256(HASH_EXCLUDE) == V1_CONFIG_SHA256
        return
    monkeypatch.setattr(config, name, ON[name])
    assert config.sha256(HASH_EXCLUDE) != V1_CONFIG_SHA256
    monkeypatch.setattr(config, name, OFF[name])
    assert config.sha256(HASH_EXCLUDE) == V1_CONFIG_SHA256


@pytest.mark.parametrize("name", PLACES)
def test_the_new_places_never_enter_the_hash(monkeypatch, name):
    use_study(monkeypatch, "v2")
    monkeypatch.setattr(config, name, ON[name])
    assert config.sha256(HASH_EXCLUDE) == V2_CONFIG_SHA256


def test_repair_source_reflect_changes_the_v3_hash(monkeypatch):
    use_study(monkeypatch, "v3")
    before = config.sha256(HASH_EXCLUDE)
    with config.override({"REPAIR_SOURCE": "reflect"}):
        assert config.REPAIR_SOURCE == "reflect" and config.sha256(HASH_EXCLUDE) != before
    assert config.REPAIR_SOURCE == "template" and config.sha256(HASH_EXCLUDE) == before


def test_study_tasks_are_known_tasks():
    known = {p.name[: -len(".parse.json")] for p in (REPO / "tasks").glob("*.parse.json")}
    for study in config.studies():
        tasks = config.study_settings(study)["STUDY_TASKS"]
        assert set(tasks) <= known and len(set(tasks)) == len(tasks)
    assert "squad2" not in config.study_settings("v3")["STUDY_TASKS"]


def test_no_conditions_file_overrides_a_place():
    places = set(config._PLACES) | set(conditions.NOT_OVERRIDABLE)
    seen = 0
    for study in config.studies():
        path = REPO / "tasks" / config.study_settings(study)["CONDITIONS_FILE"]
        if not path.is_file():
            continue
        seen += 1
        rows = json.loads(path.read_text(encoding="utf-8"))["conditions"]
        bad = [(r["id"], k) for r in rows for k in (r.get("overrides") or {}) if k in places]
        assert bad == [], (study, bad)
    assert seen == len(config.studies())


# --------------------------------------------------------------------------- the v3 layout

def test_study_settings_of_v3(tmp_path):
    st = config.study_settings("v3", tmp_path)
    res = tmp_path / "results" / "v3"
    assert st["RESULTS_DIR"] == res and st["RUNS_DIR"] == res / "runs" and st["FROZEN_DIR"] == res / "frozen"
    assert st["CALLS_DIR"] == res / "calls" and st["CACHE_DIR"] == res / "cache"
    assert st["CALL_LOG"] == res / "calls" / "v3.jsonl"
    assert st["STUDY"] == "v3" and st["MARKER_SUBDIR"] == "v3"
    assert st["K1_FIELD_MIN"] == config.MIN_SUPPORT
    assert config.study_settings("v3")["RESULTS_DIR"] == REPO / "results" / "v3"


def test_use_study_v3_points_every_place_at_v3(monkeypatch, tmp_path):
    use_study(monkeypatch, "v3", tmp_path)
    assert config.STUDY == "v3" and config.RESULTS_PLACE == "results/v3"
    assert config.repo_of(config.RESULTS_DIR) == tmp_path
    assert config.splits_path().name == "splits_v3.json"
    assert config.conditions_path() == config.TASKS_DIR / "conditions_v3.json"
    assert config.STUDY_TASKS == ON["STUDY_TASKS"] and config.REPAIR_VERDICTS == ON["REPAIR_VERDICTS"]


def test_v1_and_v2_freezes_leave_the_v3_files_out(monkeypatch):
    assert "conditions_v3.json" in freeze.NOT_SPECS
    for study in ("v1", "v2"):
        use_study(monkeypatch, study)
        others = freeze.other_study_files()
        assert {"data/splits_v3.json", "tasks/conditions_v3.json"} <= others, study
        assert freeze._excluded("tasks/conditions_v3.json", "F1") and freeze._excluded("data/splits_v3.json", "F1")
        assert freeze._excluded("tasks/conditions_v3.json", "F3")
    use_study(monkeypatch, "v3")
    assert freeze.earlier_splits_files() == ["data/splits.json", "data/splits_v2.json"]
    assert "tasks/conditions_v3.json" not in freeze.other_study_files()
    assert {"tasks/conditions.json", "tasks/conditions_v2.json"} <= freeze.other_study_files()


def test_make_figdata_has_a_row_per_study():
    mf = load_script("make_figdata")
    assert set(mf.STUDIES) == set(config.studies())
    row = mf.STUDIES["v3"]
    assert row["prior"] == "v2" and tuple(row["priors"]) == ("v1", "v2") and row["record_before"] == "runs"
    assert row["prereg"] == "notes/v3-preregistration.md"


def test_no_dash_in_the_v3_files():
    for rel in ("checked_reasons/config.py", "tasks/conditions_v3.json", "tests/test_study_v3.py",
                "tests/test_conditions_v3.py"):
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "\u2013" not in text and "\u2014" not in text, rel
