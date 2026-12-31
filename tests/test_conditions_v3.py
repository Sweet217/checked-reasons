"""v3's conditions file: it reads under v3's settings, holds BASE, CR (not run), REFLECT, WR and REFLECT-gate with
their loops, overrides only REPAIR_SOURCE, and changes no place setting."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from checked_reasons import conditions, config

from eval_tree import REPO

FILE = REPO / "tasks" / "conditions_v3.json"
IDS = ["BASE", "CR", "REFLECT", "WR", "REFLECT-gate"]
LOOPS = {"BASE": "none", "CR": "cr", "REFLECT": "reflect", "WR": "test_time", "REFLECT-gate": "test_time"}
HASH_EXCLUDE = ("RUN_ID", "GATEWAY_URL")


def use_v3(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every study-dependent setting as v3's, with its results folders under the isolated root of this test."""
    for name, value in config.study_settings("v3", Path(config.REFERENCE_DIR).parent).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")


@pytest.fixture
def raw() -> dict:
    return json.loads(FILE.read_text(encoding="utf-8"))


@pytest.fixture
def conds(monkeypatch) -> dict:
    use_v3(monkeypatch)
    assert config.conditions_path() == FILE
    return conditions.load_conditions()


def test_the_file_reads_under_v3(conds, raw):
    assert raw["format"] == conditions.FORMAT
    assert list(conds) == IDS
    assert conditions.parse_conditions(raw).keys() == conds.keys()
    assert all(c.question for c in conds.values()) and raw["note"]


def test_a_v3_process_reads_its_conditions_file():
    env = {k: v for k, v in os.environ.items() if k != "CR_STUDY"}
    env.update(CR_STUDY="v3", PYTHONDONTWRITEBYTECODE="1")
    code = ("import json\nfrom checked_reasons import conditions, config\n"
            "c = conditions.load_conditions()\n"
            "print(json.dumps({'path': str(config.conditions_path()), 'ids': list(c),"
            " 'loops': {k: v.loop for k, v in c.items()}}))")
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=60)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert got["path"] == str(FILE) and got["ids"] == IDS and got["loops"] == LOOPS


def test_loops_tiers_and_settings(conds):
    assert {k: c.loop for k, c in conds.items()} == LOOPS
    assert all(c.tier == 1 for c in conds.values())
    assert conds["BASE"].version == "v0" and conds["BASE"].overrides == {}
    assert conds["REFLECT"].settings == {"selection": True} and conds["REFLECT"].overrides == {}
    assert all(not c.after and not c.flag_filter for c in conds.values())
    assert all(not c.settings for k, c in conds.items() if k != "REFLECT")


def test_cr_is_the_defaults(conds):
    cr = conds["CR"]
    assert cr.loop == "cr" and cr.overrides == {} and cr.config_sha256() == conditions.config_sha256()


def test_wr_is_the_v3_defaults_and_reflect_gate_only_switches_the_source(conds):
    assert conds["WR"].overrides == {}
    assert conds["WR"].config_sha256() == conditions.config_sha256() == config.sha256(HASH_EXCLUDE)
    gate = conds["REFLECT-gate"]
    assert gate.overrides == {"REPAIR_SOURCE": "reflect"}
    assert config.REPAIR_SOURCE == "template"
    with conditions.applied(gate):
        assert config.REPAIR_SOURCE == "reflect"
    assert config.REPAIR_SOURCE == "template"
    assert gate.config_sha256() != conds["WR"].config_sha256()


def test_overrides_only_of_the_repair_source(raw):
    names = {k for row in raw["conditions"] for k in (row.get("overrides") or {})}
    assert names == {"REPAIR_SOURCE"}


def test_no_place_setting_is_overridden(raw):
    places = set(config._PLACES) | set(conditions.NOT_OVERRIDABLE)
    bad = [(row["id"], k) for row in raw["conditions"] for k in (row.get("overrides") or {}) if k in places]
    assert bad == []


def test_conditions_not_in_v3(conds):
    # no dev-chosen plan, no fixed-plan alias, no placebo arm and no ablation is run in v3
    assert not {"WR-DEV", "CODE-GATE", "PLACEBO", "ORACLE", "REFLECT-raw"} & set(conds)
    assert not [c for c in conds if c.startswith("CR-")]


def test_the_v3_settings_the_file_relies_on(conds):
    assert config.REFLECT_BUDGET == "rounds" and config.REFLECT_BUDGET_ROUNDS == 3
    assert config.REPAIR_VERDICTS == ("not_in_input", "not_in_vocabulary", "bad_format")
    assert "REPAIR_JUDGE" not in config.names()


def test_v1_and_v2_read_their_own_files(monkeypatch):
    assert config.conditions_path().name == "conditions.json"
    assert "WR" not in conditions.load_conditions()
    for name, value in config.study_settings("v2", Path(config.REFERENCE_DIR).parent).items():
        monkeypatch.setattr(config, name, value)
    assert config.conditions_path().name == "conditions_v2.json"
    assert "WR" not in conditions.load_conditions()


def test_no_dash_in_the_file():
    text = FILE.read_text(encoding="utf-8")
    assert "\u2013" not in text and "\u2014" not in text
