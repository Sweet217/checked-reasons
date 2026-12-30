"""Conditions as config overrides: the frozen file reads, every override is a real setting, and applying one
restores the defaults afterwards."""
from __future__ import annotations

import copy
import json

import pytest

from checked_reasons import conditions, config

ABLATIONS = {"CR-noquote": {"QUOTE_CHECK": False}, "CR-norecur": {"MIN_SUPPORT": 1},
             "CR-nodisc": {"DISC_TEST": False}, "CR-noreverify": {"REVERIFY": False},
             "CR-nosplit": {"ACT_ON_SUPPORT": True}, "CR-norevolt": {"REVOLT_GUARD": False}}


@pytest.fixture
def raw() -> dict:
    return json.loads((config.TASKS_DIR / "conditions.json").read_text(encoding="utf-8"))


@pytest.fixture
def conds() -> dict:
    return conditions.load_conditions()


def test_the_file_holds_every_condition_of_the_plan(conds):
    tier1 = {"BASE", "PLACEBO", "CR", "REFLECT", *ABLATIONS}
    tier2 = {"ORACLE", "CR-zerobreak", "CR-none", "REFLECT-raw", "CR-noveto", "CR-nofloor", "CR-goldflags"}
    tier3 = {"J1.5", "SELF8", "J32", "TT-repair"}
    assert set(conds) == tier1 | tier2 | tier3
    assert {c.id for c in conditions.by_tier(conds, 1)} == tier1
    assert {c.id for c in conditions.by_tier(conds, 2)} == tier2
    assert {c.id for c in conditions.by_tier(conds, 3)} == tier3
    assert all(c.question for c in conds.values())


def test_cr_is_the_defaults(conds):
    cr = conds["CR"]
    assert cr.loop == "cr" and cr.overrides == {} and cr.config_sha256() == conditions.config_sha256()


def test_the_ablations_switch_one_check_each(conds):
    for cid, overrides in ABLATIONS.items():
        c = conds[cid]
        assert c.loop == "cr" and c.overrides == overrides
        for name, value in overrides.items():
            assert getattr(config, name) != value       # the default is the other way
        assert c.config_sha256() != conditions.config_sha256()


def test_the_other_conditions(conds):
    assert conds["BASE"].loop == "none" and conds["BASE"].version == "v0"
    assert conds["PLACEBO"].loop == "none" and conds["PLACEBO"].version == "placebo"
    assert conds["REFLECT"].loop == "reflect" and conds["REFLECT"].settings == {"selection": True}
    assert conds["REFLECT-raw"].loop == "reflect" and conds["REFLECT-raw"].settings == {"selection": False}
    assert conds["ORACLE"].loop == "oracle" and conds["ORACLE"].after == "dev_opening"
    assert conds["CR-zerobreak"].overrides == {"BREAK_ALLOWANCE": "zero"}
    assert conds["CR-noveto"].overrides == {"SECOND_ANSWER": False}
    assert conds["CR-nofloor"].overrides == {"COVERAGE_FLOOR": 1.0}
    none = conds["CR-none"].overrides
    assert none == {"QUOTE_CHECK": False, "MIN_SUPPORT": 1, "DISC_TEST": False, "REVERIFY": False,
                    "ACT_ON_SUPPORT": True, "REVOLT_GUARD": False, "SECOND_ANSWER": False, "COVERAGE_FLOOR": 1.0}
    gf = conds["CR-goldflags"]
    assert gf.loop == "cr" and gf.overrides == {} and gf.flag_filter == "dev_gold" and gf.after == "dev_opening"
    assert conds["J1.5"].overrides == {"CRITIC_MODEL": "qwen2.5:1.5b", "CONFIRM_MODEL": "qwen2.5:1.5b"}
    assert conds["SELF8"].overrides == {"TASK_MODEL": "qwen3:8b"}
    assert conds["J32"].overrides == {"CRITIC_MODEL": config.STRONG_CRITIC_MODEL,
                                      "CONFIRM_MODEL": config.STRONG_CRITIC_MODEL}
    assert conds["TT-repair"].loop == "test_time"


def test_every_override_names_a_setting_of_the_same_type(conds):
    names = set(config.names())
    for c in conds.values():
        for name, value in c.overrides.items():
            assert name in names
            default = getattr(config, name)
            assert type(value) is type(default) or (isinstance(default, float) and isinstance(value, (int, float)))


def test_applied_sets_and_restores(conds):
    before = config.as_dict()
    with conditions.applied(conds["CR-none"]):
        assert config.QUOTE_CHECK is False and config.MIN_SUPPORT == 1 and config.COVERAGE_FLOOR == 1.0
        assert config.SECOND_ANSWER is False and config.ACT_ON_SUPPORT is True
    assert config.as_dict() == before
    with pytest.raises(RuntimeError):
        with conditions.applied(conds["SELF8"]):
            assert config.TASK_MODEL == "qwen3:8b"
            raise RuntimeError("inside")
    assert config.as_dict() == before


def test_applied_conditions_change_the_task_model_read_at_call_time(conds, stub_task_dir):
    from checked_reasons.task import JsonTask
    tasks_dir, data_dir = stub_task_dir
    task = JsonTask.load("stub", tasks_dir=tasks_dir, data_dir=data_dir)
    assert task.task_model == config.TASK_MODEL
    with conditions.applied(conds["SELF8"]):
        assert task.task_model == "qwen3:8b"
    assert task.task_model == "qwen2.5:1.5b"


def _with(raw: dict, cid: str, **changes) -> dict:
    data = copy.deepcopy(raw)
    for row in data["conditions"]:
        if row["id"] == cid:
            row.update(changes)
    return data


@pytest.mark.parametrize("cid,changes,message", [
    ("CR-noquote", {"overrides": {"QUOTE_CHEK": False}}, "not a setting"),
    ("CR-noquote", {"overrides": {"QUOTE_CHECK": "off"}}, "must be like"),
    ("CR-norecur", {"overrides": {"MIN_SUPPORT": 1.5}}, "must be like"),
    ("CR-norecur", {"overrides": {"MIN_SUPPORT": True}}, "must be like"),
    ("CR-zerobreak", {"overrides": {"BREAK_ALLOWANCE": "none"}}, "placebo' or 'zero"),
    ("CR-noveto", {"overrides": {"RUNS_DIR": "/tmp/x"}}, "where things are"),
    ("CR-noveto", {"overrides": {"GATEWAY_URL": "http://localhost:8000"}}, "where things are"),
    ("CR-noveto", {"tier": 4}, "tier"),
    ("CR-noveto", {"loop": "reflection"}, "loop"),
    ("BASE", {"version": ""}, "names its version"),
    ("BASE", {"overrides": {"MIN_SUPPORT": 1}}, "no overrides"),
    ("CR-noveto", {"version": "v0"}, "only a fixed-prompt"),
    ("ORACLE", {"after": ""}, "waits for the dev opening"),
    ("CR-goldflags", {"after": ""}, "gold flag filter"),
    ("CR-noveto", {"settings": {"selection": True}}, "settings belong"),
    ("REFLECT", {"settings": {"selection": "none"}}, "selection is true"),
    ("CR-noveto", {"unknown": 1}, "unknown keys"),
    ("CR-noveto", {"id": "CR noveto"}, "non-empty word"),
])
def test_bad_conditions_are_refused(raw, cid, changes, message):
    with pytest.raises(conditions.ConditionError, match=message):
        conditions.parse_conditions(_with(raw, cid, **changes))


def test_duplicates_and_missing_cr_are_refused(raw):
    dup = copy.deepcopy(raw)
    dup["conditions"].append(dict(dup["conditions"][2]))
    with pytest.raises(conditions.ConditionError, match="twice"):
        conditions.parse_conditions(dup)
    no_cr = copy.deepcopy(raw)
    no_cr["conditions"] = [r for r in no_cr["conditions"] if r["id"] != "CR"]
    with pytest.raises(conditions.ConditionError, match="no CR"):
        conditions.parse_conditions(no_cr)
    with pytest.raises(conditions.ConditionError, match="CR is the correction loop"):
        conditions.parse_conditions(_with(raw, "CR", overrides={"MIN_SUPPORT": 1}))
    with pytest.raises(conditions.ConditionError, match="format"):
        conditions.parse_conditions(dict(raw, format="other"))


def test_a_file_that_is_not_json_is_refused(tmp_path):
    p = tmp_path / "conditions.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(conditions.ConditionError, match="not JSON"):
        conditions.load_conditions(p)


def test_list_values_become_tuples(raw, tmp_path):
    data = _with(raw, "CR-noveto", overrides={"FOLD_SEEDS": [4, 5, 6]})
    c = conditions.parse_conditions(data)["CR-noveto"]
    assert c.overrides["FOLD_SEEDS"] == (4, 5, 6)
    with conditions.applied(c):
        assert config.FOLD_SEEDS == (4, 5, 6)
    assert config.FOLD_SEEDS == (1, 2, 3)


def test_conditions_change_what_the_loop_keeps(conds, stub_task, stub_gateway):
    from checked_reasons import loop
    items = stub_task.items("dev")
    cr = loop.run(stub_task, items=items, fold="fold1", fold_seed=1, run_id="c-cr", condition="CR",
                  overrides=conds["CR"].overrides)
    split = loop.run(stub_task, items=items, fold="fold1", fold_seed=1, run_id="c-nosplit", condition="CR-nosplit",
                     overrides=conds["CR-nosplit"].overrides)
    assert cr.committed == 1 and split.committed == 2
    assert cr.manifest["config_sha256"] == conditions.config_sha256()
    assert split.manifest["config_sha256"] == conds["CR-nosplit"].config_sha256()


def test_the_config_hash_leaves_out_the_run_id_and_the_gateway_address(conds):
    import importlib.util
    import sys
    from pathlib import Path
    h = conditions.config_sha256()
    with config.override({"GATEWAY_URL": "http://localhost:8100", "RUN_ID": "any.run"}):
        assert conditions.config_sha256() == h
        assert conds["CR"].config_sha256() == h
    with config.override({"MIN_SUPPORT": 4}):
        assert conditions.config_sha256() != h
    # the same hash F3 freezes, so a run's manifest compares with it
    name = "cr_script_freeze"
    if name not in sys.modules:
        path = Path(__file__).resolve().parent.parent / "scripts" / "freeze.py"
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    assert sys.modules[name].config_sha256() == h
