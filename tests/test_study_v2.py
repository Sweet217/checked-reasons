"""The study switch and v2's three changes: the paths and settings of each study (v1's unchanged), K3's binomial
control test, K1 at field level, CR-floorK3, the fresh v2 splits and the openings of v2's gold.

Every test here passes with CR_STUDY unset and with CR_STUDY=v2: a test that needs one study sets that study's
settings itself (`use_study`), and the checks of a process's defaults run in a child process with CR_STUDY set.
No test reads gold: the openings run on the stub task's fixture tree.
"""
from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import pytest

from checked_reasons import apply, conditions, config
from checked_reasons.apply import binomial_allowance, binomial_tail, k3_allowed
from checked_reasons.conditions import K3_TESTS
from checked_reasons.types import Allowance, Critique, Effect, Rule
from cr_eval import reference
from cr_eval.reference import NotOpened

from eval_tree import REPO, SMOKE, load_script, sha256, tree  # noqa: F401  (tree is a fixture)

ms = load_script("make_splits")
freeze = load_script("freeze")
opening = load_script("open_reference")
seal = load_script("seal")
night_mod = load_script("run_night")
report = load_script("report_reasons")
budget = load_script("budget")

V2_FOLD1 = ["s04", "s05"]
V2_FOLD2 = ["s06", "s07"]
V2_HELD = ["s08", "s09", "s10"]


def use_study(monkeypatch: pytest.MonkeyPatch, study: str, root: Path | None = None) -> None:
    """Set every study-dependent setting to `study`'s, with its results folders under `root` (default: keep the
    isolated ones of this test, in the study's layout under the isolated root)."""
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
print(json.dumps({
    "STUDY": config.STUDY, "RESULTS_DIR": str(config.RESULTS_DIR), "RUNS_DIR": str(config.RUNS_DIR),
    "FROZEN_DIR": str(config.FROZEN_DIR), "CALLS_DIR": str(config.CALLS_DIR), "CACHE_DIR": str(config.CACHE_DIR),
    "CALL_LOG": str(config.CALL_LOG), "SPLITS": str(config.splits_path()), "CONDITIONS": str(config.conditions_path()),
    "MARKER_SUBDIR": config.MARKER_SUBDIR, "OPENINGS": {k: list(v) for k, v in config.OPENINGS.items()},
    "FOLD_SEEDS": list(config.FOLD_SEEDS), "SPLIT_SEED": config.SPLIT_SEED, "K1_FIELD_MIN": config.K1_FIELD_MIN,
    "MIN_SUPPORT": config.MIN_SUPPORT, "K3_TEST": config.K3_TEST, "K3_ALPHA": config.K3_ALPHA,
    "SEED": config.SEED, "hash": config.sha256(("RUN_ID", "GATEWAY_URL")),
}))
"""


# --------------------------------------------------------------------------- the study switch

def test_v1_is_the_default_and_keeps_its_paths_and_settings():
    proc = child_config(None, SHOW)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    res = REPO / "results"
    assert got["STUDY"] == "v1"
    assert got["RESULTS_DIR"] == str(res) and got["RUNS_DIR"] == str(res / "runs")
    assert got["FROZEN_DIR"] == str(res / "frozen") and got["CALLS_DIR"] == str(res / "calls")
    assert got["CACHE_DIR"] == str(res / "cache") and got["CALL_LOG"] == str(res / "calls" / "night1.jsonl")
    assert got["SPLITS"] == str(REPO / "data" / "splits.json")
    assert got["CONDITIONS"] == str(REPO / "tasks" / "conditions.json")
    assert got["MARKER_SUBDIR"] == ""
    assert got["OPENINGS"] == {"room": ["room"], "dev": ["fold1", "fold2", "fold3"], "heldout": ["heldout"]}
    assert got["FOLD_SEEDS"] == [1, 2, 3] and got["SPLIT_SEED"] is None and got["SEED"] == 0
    assert got["K1_FIELD_MIN"] == 1 and got["K3_TEST"] == "floor" and got["K3_ALPHA"] == 0.05
    assert child_config("v1", SHOW).stdout == proc.stdout


def test_v1_config_hash_is_the_one_its_freeze_recorded():
    """The settings added for v2 leave v1's config hash as F3 and every v1 seal recorded it."""
    f3 = REPO / "results" / "frozen" / "F3.json"
    if not f3.is_file():
        pytest.skip("v1's F3 is not in this tree")
    recorded = json.loads(f3.read_text(encoding="utf-8"))["settings"]
    assert tuple(recorded["config_sha256_excludes"]) == ("RUN_ID", "GATEWAY_URL")
    got = json.loads(child_config(None, SHOW).stdout)
    assert got["hash"] == recorded["config_sha256"]


def test_v2_paths_and_settings():
    proc = child_config("v2", SHOW)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    res = REPO / "results" / "v2"
    assert got["STUDY"] == "v2"
    assert got["RESULTS_DIR"] == str(res) and got["RUNS_DIR"] == str(res / "runs")
    assert got["FROZEN_DIR"] == str(res / "frozen") and got["CALLS_DIR"] == str(res / "calls")
    assert got["CACHE_DIR"] == str(res / "cache") and got["CALL_LOG"] == str(res / "calls" / "v2.jsonl")
    assert got["SPLITS"] == str(REPO / "data" / "splits_v2.json")
    assert got["CONDITIONS"] == str(REPO / "tasks" / "conditions_v2.json")
    assert got["MARKER_SUBDIR"] == "v2"
    assert got["OPENINGS"] == {"dev": ["fold1", "fold2"], "heldout": ["heldout"]}
    assert got["FOLD_SEEDS"] == [1, 2] and got["SPLIT_SEED"] == 2 and got["SEED"] == 0
    assert got["K1_FIELD_MIN"] == got["MIN_SUPPORT"] == 3
    assert got["K3_TEST"] == "binomial" and got["K3_ALPHA"] == 0.05
    assert got["hash"] != json.loads(child_config(None, SHOW).stdout)["hash"]


def test_an_unknown_study_is_refused():
    proc = child_config("v4", "from checked_reasons import config")
    assert proc.returncode != 0 and "CR_STUDY must be one of v1, v2, v3" in proc.stderr


def test_study_settings_match_the_module_of_each_study(tmp_path):
    for study in config.studies():
        st = config.study_settings(study, tmp_path)
        res = tmp_path.joinpath(*st["RESULTS_PLACE"].split("/"))
        assert st["RESULTS_DIR"] == res and st["RUNS_DIR"] == res / "runs" and st["FROZEN_DIR"] == res / "frozen"
        assert st["CALL_LOG"] == res / "calls" / st["CALL_LOG_NAME"]
        assert config.repo_of(st["RESULTS_DIR"]) == tmp_path or study != config.STUDY
    assert config.study_settings("v1", tmp_path)["RESULTS_DIR"] == tmp_path / "results"
    assert config.study_settings("v2", tmp_path)["RESULTS_DIR"] == tmp_path / "results" / "v2"
    assert config.study_settings("v2")["K1_FIELD_MIN"] == config.MIN_SUPPORT
    with pytest.raises(ValueError):
        config.study_settings("v4")


def test_the_new_settings_are_settings_and_the_table_is_not():
    names = config.names()
    assert {"STUDY", "K1_FIELD_MIN", "K3_TEST", "K3_ALPHA", "OPENINGS", "SPLITS_FILE"} <= set(names)
    assert not [n for n in names if n.startswith("_")]
    with config.override({"K3_TEST": "floor", "K3_ALPHA": 0.1, "K1_FIELD_MIN": 2}):
        assert (config.K3_TEST, config.K3_ALPHA, config.K1_FIELD_MIN) == ("floor", 0.1, 2)
    with pytest.raises(Exception):
        with config.override({"_STUDIES": {}}):
            pass


def test_the_places_never_enter_the_config_hash(monkeypatch):
    before = config.sha256(("RUN_ID", "GATEWAY_URL"))
    monkeypatch.setattr(config, "SPLITS_FILE", "elsewhere.json")
    monkeypatch.setattr(config, "MARKER_SUBDIR", "elsewhere")
    assert config.sha256(("RUN_ID", "GATEWAY_URL")) == before
    monkeypatch.setattr(config, "K3_TEST", "binomial" if config.K3_TEST == "floor" else "floor")
    assert config.sha256(("RUN_ID", "GATEWAY_URL")) != before


# --------------------------------------------------------------------------- K3: the binomial control test

# p0 (the placebo break rate) -> the breaks allowed among 12 controls at alpha 0.05
CUTOFFS_12 = {"0.015": 1, "0.02": 1, "0.029": 1, "0.036": 2, "0.041": 2, "0.09": 3, "0.14": 4, "0.151": 4,
              "0.267": 6, "0.348": 7, "0.424": 8}


def allowance(breaks_v0: int, protected_v0: int, mode: str = "placebo") -> Allowance:
    return Allowance(task="stub", fold="fold1", variant="natural", protected_v0=protected_v0, breaks_v0=breaks_v0,
                     filled_v0=10, emptied_v0=0, mode=mode)


@pytest.mark.parametrize("p0, allowed", sorted(CUTOFFS_12.items()))
def test_binomial_cutoffs_out_of_12_controls(p0, allowed):
    rate = Fraction(p0)
    a = allowance(rate.numerator, rate.denominator)
    assert k3_allowed(a, 12, test="binomial", alpha=0.05) == allowed
    assert binomial_allowance(12, rate, 0.05) == allowed
    # the definition: the largest b whose upper tail is still at least alpha
    assert binomial_tail(12, rate, allowed) >= Fraction(1, 20) > binomial_tail(12, rate, allowed + 1)


def test_binomial_tail_is_exact():
    assert binomial_tail(12, Fraction(1, 2), 0) == 1
    assert binomial_tail(12, Fraction(1, 2), 12) == Fraction(1, 4096)
    assert binomial_tail(3, Fraction(1, 3), 2) == Fraction(7, 27)
    assert binomial_tail(5, 0.1, 6) == 0


def test_binomial_allows_nothing_in_zero_mode_without_breaks_or_controls():
    assert k3_allowed(allowance(3, 100, mode="zero"), 12, test="binomial", alpha=0.05) == 0
    assert k3_allowed(allowance(0, 100), 12, test="binomial", alpha=0.05) == 0
    assert k3_allowed(allowance(3, 0), 12, test="binomial", alpha=0.05) == 0
    assert k3_allowed(allowance(3, 100), 0, test="binomial", alpha=0.05) == 0
    assert binomial_allowance(12, 0, 0.05) == 0 and binomial_allowance(0, Fraction(1, 2), 0.05) == 0


def test_floor_is_v1s_rule_and_unknown_tests_or_levels_are_refused():
    a = allowance(9, 100)
    assert K3_TESTS == ("floor", "binomial")
    assert k3_allowed(a, 12, test="floor", alpha=0.05) == a.breaks_allowed(12) == 1
    assert k3_allowed(a, 12, test="binomial", alpha=0.05) == 3
    with pytest.raises(ValueError):
        k3_allowed(a, 12, test="exact", alpha=0.05)
    # without a test or a level, the settings decide (read at call time)
    with config.override({"K3_TEST": "floor"}):
        assert k3_allowed(a, 12) == 1
    with config.override({"K3_TEST": "binomial", "K3_ALPHA": 0.05}):
        assert k3_allowed(a, 12) == 3
    for bad in (0, 1, 1.5):
        with pytest.raises(ValueError):
            binomial_allowance(12, Fraction(1, 10), bad)
    with pytest.raises(ValueError):
        binomial_allowance(12, Fraction(3, 2), 0.05)


def test_a_higher_level_allows_no_more():
    rate = Fraction(9, 100)
    assert binomial_allowance(12, rate, 0.01) >= binomial_allowance(12, rate, 0.05) >= binomial_allowance(12, rate,
                                                                                                          0.2)


def test_k3s_rule_is_in_a_file_f3_hashes_and_never_in_one_a_freeze_lets_change():
    """K3's tests and their rules live in apply.py and conditions.py, which F3 hashes and nothing may amend. The
    parser files F1 lets be amended after a smoke hold none of it, and types.py is v1's file byte for byte."""
    assert {"checked_reasons/apply.py", "checked_reasons/conditions.py"} <= set(freeze.F3_CODE)
    assert not {"checked_reasons/apply.py", "checked_reasons/conditions.py"} & set(freeze.F1_PARSER)
    assert apply.K3_TESTS is conditions.K3_TESTS and apply.k3_allowed.__module__ == "checked_reasons.apply"
    for rel in freeze.F1_PARSER:
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "binomial" not in text and "K3_TEST" not in text and "K3_ALPHA" not in text, rel
    f1 = REPO / "results" / "frozen" / "F1.json"
    if f1.is_file():
        frozen = json.loads(f1.read_text(encoding="utf-8"))["files"]
        assert sha256(REPO / "checked_reasons" / "types.py") == frozen["checked_reasons/types.py"]


def _member(item: str, fld: str = "x") -> Critique:
    return Critique(item_id=item, field=fld, value="v", verdict="wrong_kind_of_thing", status="ok")


def _checks(rule: Rule, effect: Effect, a: Allowance, **kw) -> dict[str, bool]:
    base = dict(kind="type", emptied_since_v0=0, filled_in_v0=10)
    return apply.checks(effect, rule, "x", a, **{**base, **kw})


def test_checks_read_k3_by_its_test():
    rule = Rule(id="r-x-01", verdict="wrong_kind_of_thing", archetype="x", cluster_size=3,
                members=[_member(f"m{i}") for i in range(3)])
    one = Effect(flag=3, fixed=3, accepted=5, protected=20, sample_targets=3, sample_changed=3, sample_controls=12,
                 sample_control_breaks=1)
    two = Effect(flag=3, fixed=3, accepted=5, protected=20, sample_targets=3, sample_changed=3, sample_controls=12,
                 sample_control_breaks=2)
    a = allowance(3, 100)                          # p0 = 0.03: floor allows 0 of 12, binomial 1
    with config.override({"K3_TEST": "floor", "DISC_TEST": True}):
        assert not _checks(rule, one, a)["disc_test"]
    with config.override({"K3_TEST": "binomial", "K3_ALPHA": 0.05, "DISC_TEST": True}):
        assert _checks(rule, one, a)["disc_test"]
        assert not _checks(rule, two, a)["disc_test"]
        assert not _checks(rule, one, allowance(3, 100, mode="zero"))["disc_test"]
    with config.override({"K3_TEST": "binomial", "K3_ALPHA": 0.5, "DISC_TEST": True}):
        assert not _checks(rule, one, a)["disc_test"]     # a stricter test allows fewer breaks
    clean = Effect(flag=3, fixed=3, accepted=5, protected=20, sample_targets=3, sample_changed=3, sample_controls=12)
    for test in K3_TESTS:
        with config.override({"K3_TEST": test, "DISC_TEST": True}):
            assert _checks(rule, clean, a)["disc_test"]


# --------------------------------------------------------------------------- K1 at field level

def test_k1_asks_for_field_members():
    two_here = Rule(id="r-x-01", verdict="wrong_kind_of_thing", archetype="x", cluster_size=4,
                    members=[_member("a"), _member("b"), _member("c", "y"), _member("d", "y")])
    three_here = Rule(id="r-x-02", verdict="wrong_kind_of_thing", archetype="x", cluster_size=3,
                      members=[_member("a"), _member("b"), _member("c")])
    e = Effect(flag=3, fixed=3, accepted=5, protected=20)
    a = allowance(0, 100)
    with config.override({"K1_FIELD_MIN": 1}):
        assert _checks(two_here, e, a)["recurrence"]
    with config.override({"K1_FIELD_MIN": 3}):
        assert not _checks(two_here, e, a)["recurrence"]          # members of another field do not count
        assert _checks(three_here, e, a)["recurrence"]
        assert _checks(two_here, e, a, transfer=True)["recurrence"]
        nobody = Rule(id="r-x-03", verdict="wrong_kind_of_thing", archetype="x", cluster_size=0, members=[])
        assert _checks(nobody, e, a, transfer=True, person=True)["recurrence"]
        small = Rule(id="r-x-04", verdict="wrong_kind_of_thing", archetype="x", cluster_size=2,
                     members=[_member("a"), _member("b")])
        assert not _checks(small, e, a, transfer=True)["recurrence"]   # transfer still needs the cluster


def test_v2s_field_minimum_is_min_support():
    assert config.study_settings("v2")["K1_FIELD_MIN"] == config.MIN_SUPPORT
    assert config.study_settings("v1")["K1_FIELD_MIN"] == 1


# --------------------------------------------------------------------------- the conditions of v2

def test_conditions_v2_hold_v1s_conditions_and_cr_floork3():
    v1 = conditions.load_conditions(REPO / "tasks" / "conditions.json")
    v2 = conditions.load_conditions(REPO / "tasks" / "conditions_v2.json")
    assert set(v2) == set(v1) | {"CR-floorK3"}
    for cid, c in v1.items():
        d = v2[cid]
        assert (d.tier, d.loop, d.question, d.version, d.after, d.flag_filter) == (
            c.tier, c.loop, c.question, c.version, c.after, c.flag_filter)
        extra = {"K1_FIELD_MIN": 1} if cid in ("CR-norecur", "CR-none") else {}
        assert d.overrides == {**c.overrides, **extra}, cid
    floor = v2["CR-floorK3"]
    assert floor.loop == "cr" and floor.overrides == {"K3_TEST": "floor"} and floor.tier == 1


def test_conditions_follow_the_study(tree, monkeypatch):
    shutil.copy2(REPO / "tasks" / "conditions.json", tree.tasks / "conditions.json")
    shutil.copy2(REPO / "tasks" / "conditions_v2.json", tree.tasks / "conditions_v2.json")
    use_study(monkeypatch, "v1")
    assert "CR-floorK3" not in conditions.load_conditions()
    use_study(monkeypatch, "v2")
    assert "CR-floorK3" in conditions.load_conditions()


def test_conditions_may_not_move_the_study_and_check_the_new_settings():
    for name in ("STUDY", "SPLITS_FILE", "CONDITIONS_FILE", "MARKER_SUBDIR", "OPENINGS", "RESULTS_PLACE",
                 "CALL_LOG_NAME", "SPLIT_SEED"):
        assert name in conditions.NOT_OVERRIDABLE
    for overrides in ({"K3_TEST": "exact"}, {"K3_ALPHA": 0}, {"K3_ALPHA": 1.5}, {"K1_FIELD_MIN": 0},
                      {"STUDY": "v1"}, {"SPLITS_FILE": "splits.json"}):
        with pytest.raises(conditions.ConditionError):
            conditions.check_overrides("X", overrides)
    ok = conditions.check_overrides("X", {"K3_TEST": "floor", "K3_ALPHA": 0.1, "K1_FIELD_MIN": 2})
    assert ok == {"K3_TEST": "floor", "K3_ALPHA": 0.1, "K1_FIELD_MIN": 2}
    doc = json.loads((REPO / "tasks" / "conditions_v2.json").read_text(encoding="utf-8"))
    doc["conditions"].append({"id": "X", "tier": 1, "loop": "cr", "overrides": {"K3_TEST": "exact"},
                              "question": "q"})
    with pytest.raises(conditions.ConditionError, match="K3_TEST"):
        conditions.parse_conditions(doc)


# --------------------------------------------------------------------------- the v2 split draw (fixtures)

def _v1_entry(ids_by_split: dict[str, list[str]], **extra) -> dict:
    return {"splits": ids_by_split, **extra}


def _rows_two_pools() -> list[dict]:
    rows = [{"id": f"d{i:03d}", "split": "devel", "parts": {"text": f"dev text {i}"}} for i in range(60)]
    rows += [{"id": f"t{i:03d}", "split": "test", "parts": {"text": f"test text {i}"}} for i in range(40)]
    rows.append({"id": "d900", "split": "devel", "parts": {"text": "dev  text 1"}})       # a v1 item's input
    rows.append({"id": "t900", "split": "test", "parts": {"text": "test text 0"}})        # a v1 item's input
    rows.append({"id": "d901", "split": "devel", "parts": {"text": "test text 39"}})      # a fresh held-out input
    return rows


def test_v2_two_pools_draw_only_fresh_items():
    rows = _rows_two_pools()
    used = {"d000", "d001", "d002", "t000", "t001"}
    plan = {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 10, "heldout": 20}
    excluded: set[str] = set()
    splits, record = ms.draw_rows_v2(rows, plan, 2, used, ["text"], excluded, folds=2)
    assert set(splits) == {"fold1", "fold2", "heldout"}
    assert [len(splits[k]) for k in ("fold1", "fold2", "heldout")] == [10, 10, 20]
    every = {i for ids in splits.values() for i in ids}
    assert not every & (used | {"d900", "t900"})
    assert "d901" in excluded and "d901" not in every
    assert record["pools"]["devel"] == {"pool": 62, "in_v1_split": 3, "same_input_as_v1": 1, "free": 58}
    assert record["pools"]["test"] == {"pool": 41, "in_v1_split": 2, "same_input_as_v1": 1, "free": 38}
    assert record["same_input_as_v1"] == ["d900", "t900"]
    again, _ = ms.draw_rows_v2(rows, plan, 2, used, ["text"], set(), folds=2)
    assert again == splits
    other, _ = ms.draw_rows_v2(rows, plan, 3, used, ["text"], set(), folds=2)
    assert other != splits


def test_v2_one_pool_keeps_identical_inputs_on_one_side():
    rows = [{"id": f"r{i:03d}", "split": "train", "parts": {"receipt": f"receipt {i % 50}"}} for i in range(100)]
    used = {"r000", "r001"}                         # v1 items; r050 and r051 repeat their receipts
    plan = {"dev_pool": ("train",), "heldout_pool": ("train",), "fold": 10, "heldout": 30}
    excluded: set[str] = set()
    splits, record = ms.draw_pool_v2(rows, plan, 2, used, ["receipt"], excluded, folds=2)
    text = {r["id"]: r["parts"]["receipt"] for r in rows}
    held = {text[i] for i in splits["heldout"]}
    dev = [i for k in ("fold1", "fold2") for i in splits[k]]
    assert len(splits["heldout"]) == 30 and len(dev) == 20
    assert not {text[i] for i in dev} & held
    assert not set(dev + splits["heldout"]) & {"r000", "r001", "r050", "r051"}
    assert record["pools"]["train"]["same_input_as_v1"] == 2 and record["pools"]["train"]["free"] == 96
    assert excluded and all(text[i] in held for i in excluded)
    with pytest.raises(ValueError):
        ms.draw_pool_v2(rows, {**plan, "heldout": 90}, 2, used, ["receipt"], folds=2)


def _squad_rows() -> list[dict]:
    rows = []
    for a in range(6):
        for p in range(10):
            for q in range(2):
                rows.append({"id": f"a{a}p{p}q{q}", "split": "dev",
                             "parts": {"context": f"passage {a}.{p}", "question": f"question {a}.{p}.{q}"},
                             "meta": {"article": f"Article {a}", "article_index": a, "paragraph": p}})
    rows[-1]["parts"]["context"] = "passage 0.9"        # set B's last passage repeats a set-A passage
    rows[-2]["parts"]["context"] = "passage 0.9"
    return rows


def test_v2_squad2_one_question_per_fresh_paragraph():
    rows = _squad_rows()
    v1 = _v1_entry({"smoke": ["a0p0q0"], "fold1": ["a1p0q1", "a1p1q0"], "heldout": ["a3p0q0", "a4p4q1"]},
                   articles={"A": [0, 1, 2], "B": [3, 4, 5]})
    plan = {"dev_pool": ("dev",), "heldout_pool": ("dev",), "fold": 10, "heldout": None}
    excluded: set[str] = set()
    splits, record = ms.draw_squad2_v2(rows, plan, 2, v1, ("context",), excluded, folds=2)
    paragraph = {r["id"]: (r["meta"]["article_index"], r["meta"]["paragraph"]) for r in rows}
    used_paragraphs = {paragraph[i] for ids in v1["splits"].values() for i in ids}
    every = [i for ids in splits.values() for i in ids]
    assert len({paragraph[i] for i in every}) == len(every)                  # one question per paragraph
    assert not {paragraph[i] for i in every} & used_paragraphs
    assert all(paragraph[i][0] in (0, 1, 2) for k in ("fold1", "fold2") for i in splits[k])
    assert all(paragraph[i][0] in (3, 4, 5) for i in splits["heldout"])
    assert record["unit"] == "paragraph"
    assert record["pools"]["set A"] == {"pool": 30, "in_v1_split": 3, "same_input_as_v1": 0, "free": 27}
    assert record["pools"]["set B"] == {"pool": 30, "in_v1_split": 2, "same_input_as_v1": 0, "free": 28}
    assert len(splits["heldout"]) == 28
    assert {paragraph[i] for i in excluded} <= {(0, 9)}                       # the shared passage stays held out
    assert "a0p9q0" not in every[:20] and "a0p9q1" not in every[:20]


def test_check_fresh_refuses_v1_items_and_v1_inputs():
    rows = _rows_two_pools()
    v1 = _v1_entry({"smoke": ["d000"], "fold1": ["d001"]})
    ms.check_fresh(rows, ["text"], {"smoke": ["d000"], "fold1": ["d010"]}, v1)        # smoke is v1's by design
    with pytest.raises(ValueError, match="v1 split items"):
        ms.check_fresh(rows, ["text"], {"fold1": ["d001"]}, v1)
    with pytest.raises(ValueError, match="shares its input"):
        ms.check_fresh(rows, ["text"], {"heldout": ["d900"]}, v1)


def _small_tree(root: Path) -> tuple[Path, Path]:
    """A one-task tree (e2e's spec, synthetic inputs) with a v1 splits file, for main_v2."""
    data, tasks = root / "data", root / "tasks"
    (data / "e2e").mkdir(parents=True)
    tasks.mkdir()
    shutil.copy2(REPO / "tasks" / "e2e.json", tasks / "e2e.json")
    spec = json.loads((tasks / "e2e.json").read_text(encoding="utf-8"))
    rows = [{"id": f"d{i:03d}", "split": "devel", "parts": {p: f"dev {p} {i}" for p in spec["parts"]}}
            for i in range(80)]
    rows += [{"id": f"t{i:03d}", "split": "test", "parts": {p: f"test {p} {i}" for p in spec["parts"]}}
             for i in range(60)]
    items = data / "e2e" / "items.jsonl"
    items.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    v1 = {"seed": 0, "splits": list(ms.SPLITS), "tasks": {"e2e": {
        "items_sha256": ms.sha256_file(items),
        "splits": {"smoke": ["d000", "d001"], "room": ["d002"], "fold1": ["d003"], "fold2": ["d004"],
                   "fold3": ["d005"], "heldout": ["t000", "t001"]}}}}
    (data / "splits.json").write_text(json.dumps(v1, indent=1) + "\n", encoding="utf-8")
    return data, tasks


def test_main_v2_writes_once_and_checks(tmp_path, monkeypatch):
    data, tasks = _small_tree(tmp_path)
    monkeypatch.setattr(ms, "TASKS", ("e2e",))
    monkeypatch.setattr(ms, "V2_PLAN", {"e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 20,
                                                "heldout": 30}})
    v1_before = (data / "splits.json").read_bytes()
    args = ["--study", "v2", "--tasks", "e2e", "--data-dir", str(data), "--tasks-dir", str(tasks)]
    assert ms.main(args + ["--check"]) == 1                        # nothing to check yet
    assert ms.main(args) == 0
    out = data / "splits_v2.json"
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["study"] == "v2" and doc["seed"] == config.study_settings("v2")["SPLIT_SEED"] == 2
    assert doc["splits"] == ["smoke", "fold1", "fold2", "heldout"]
    assert doc["v1_splits"] == {"file": "data/splits.json", "sha256": sha256(data / "splits.json")}
    entry = doc["tasks"]["e2e"]
    assert entry["splits"]["smoke"] == ["d000", "d001"]
    assert entry["sizes"] == {"smoke": 2, "fold1": 20, "fold2": 20, "heldout": 30}
    v1_ids = {"d000", "d001", "d002", "d003", "d004", "d005", "t000", "t001"}
    assert not v1_ids & {i for k in ("fold1", "fold2", "heldout") for i in entry["splits"][k]}
    assert entry["v1_exclusions"]["pools"]["devel"]["in_v1_split"] == 6
    first = out.read_text(encoding="utf-8")
    assert ms.main(args + ["--check"]) == 0
    assert ms.main(args) == 0                                      # the same draw: left as it is
    assert ms.main(args + ["--force"]) == 2                        # never overwritten
    monkeypatch.setattr(ms, "V2_PLAN", {"e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 21,
                                                "heldout": 30}})
    assert ms.main(args) == 1 and ms.main(args + ["--check"]) == 1
    assert out.read_text(encoding="utf-8") == first
    assert (data / "splits.json").read_bytes() == v1_before


def test_main_v2_needs_v1s_file_and_the_same_items(tmp_path, monkeypatch):
    data, tasks = _small_tree(tmp_path)
    monkeypatch.setattr(ms, "TASKS", ("e2e",))
    args = ["--study", "v2", "--tasks", "e2e", "--data-dir", str(data), "--tasks-dir", str(tasks)]
    doc = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    doc["tasks"]["e2e"]["items_sha256"] = "0" * 64
    (data / "splits.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="not the items file"):
        ms.main(args)
    (data / "splits.json").unlink()
    assert ms.main(args) == 1
    assert not (data / "splits_v2.json").exists()


def test_v2_draw_reads_no_reference(tmp_path, monkeypatch):
    data, tasks = _small_tree(tmp_path)
    (tmp_path / "reference" / "e2e").mkdir(parents=True)
    plan = {"e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 20, "heldout": 30}}
    monkeypatch.setattr(ms, "V2_PLAN", plan)
    opened: list[str] = []
    real_open = io.open

    def guarded(file, *a, **kw):
        opened.append(str(file))
        assert "reference" not in Path(str(file)).parts, f"opened {file}"
        return real_open(file, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded)
    monkeypatch.setattr(io, "open", guarded)
    doc = ms.make_all_v2(["e2e"], data, tasks, 2, data / "splits.json")
    assert doc["tasks"]["e2e"]["sizes"]["heldout"] == 30
    assert any(p.endswith("items.jsonl") for p in opened)


# --------------------------------------------------------------------------- the real v2 splits (when built)

def test_real_v2_splits_are_fresh_and_match_the_plan():
    path = REPO / "data" / "splits_v2.json"
    v1_path = REPO / "data" / "splits.json"
    if not path.exists() or not v1_path.exists():
        pytest.skip("data/splits_v2.json not made")
    if not all((REPO / "data" / t / "items.jsonl").exists() for t in ms.TASKS):
        pytest.skip("data not built")
    doc = json.loads(path.read_text(encoding="utf-8"))
    v1 = json.loads(v1_path.read_text(encoding="utf-8"))
    assert doc["study"] == "v2" and doc["seed"] == 2 and doc["splits"] == list(ms.V2_SPLITS)
    assert doc["v1_splits"] == {"file": "data/splits.json", "sha256": ms.sha256_file(v1_path)}
    for task_id, plan in ms.V2_PLAN.items():
        entry, v1_entry = doc["tasks"][task_id], v1["tasks"][task_id]
        sizes = entry["sizes"]
        assert sizes["fold1"] == sizes["fold2"] == plan["fold"]
        if plan["heldout"] is not None:
            assert sizes["heldout"] == plan["heldout"]
        assert entry["splits"]["smoke"] == v1_entry["splits"]["smoke"]
        ms.check_disjoint(entry["splits"])
        items = REPO / "data" / task_id / "items.jsonl"
        assert ms.sha256_file(items) == entry["items_sha256"] == v1_entry["items_sha256"]
        rows = [json.loads(line) for line in items.read_text(encoding="utf-8").splitlines() if line.strip()]
        spec = json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))
        ms.check_no_shared_input(rows, spec["evidence_parts"], entry["splits"])
        ms.check_fresh(rows, spec["evidence_parts"], entry["splits"], v1_entry)
        fresh = {i for k in ("fold1", "fold2", "heldout") for i in entry["splits"][k]}
        assert not fresh & ms.v1_ids(v1_entry)                      # no item of any v1 split, room and fold 3 too
        by_id = {r["id"]: r for r in rows}
        for name in ("fold1", "fold2", "heldout"):
            pools = plan["heldout_pool"] if name == "heldout" else plan["dev_pool"]
            assert all(by_id[i]["split"] in pools for i in entry["splits"][name])
        if task_id == "squad2":
            assert entry["articles"] == v1_entry["articles"]
            set_a = set(entry["articles"]["A"])
            assert all(by_id[i]["meta"]["article_index"] in set_a for k in ("fold1", "fold2")
                       for i in entry["splits"][k])
            assert not any(by_id[i]["meta"]["article_index"] in set_a for i in entry["splits"]["heldout"])
    assert ms.make_all_v2(list(ms.TASKS), REPO / "data", REPO / "tasks", 2, v1_path) == doc


# --------------------------------------------------------------------------- v2's openings

def write_v2_tree(t) -> None:
    """v2's splits file and v2's F1 (the reference and v2's splits) in the stub tree; the study is v2."""
    sp = {"smoke": SMOKE, "fold1": V2_FOLD1, "fold2": V2_FOLD2, "heldout": V2_HELD}
    doc = {"study": "v2", "seed": 2, "splits": list(sp), "tasks": {"stub": {"splits": sp}}}
    (t.data / "splits_v2.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    files = {"reference/stub/reference.jsonl": sha256(t.reference / "stub" / "reference.jsonl"),
             "data/splits_v2.json": sha256(t.data / "splits_v2.json")}
    frozen = Path(config.FROZEN_DIR)
    frozen.mkdir(parents=True, exist_ok=True)
    (frozen / "F1.json").write_text(json.dumps({"layer": "F1", "files": files, "requires": {}, "settings": {}}),
                                    encoding="utf-8")


def seal_v2_stage(stage: str, runs: list[str]) -> None:
    for r in runs:
        d = Path(config.RUNS_DIR) / r
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"run_id": r, "task": "stub"}), encoding="utf-8")
        (d / "prompt_v0.json").write_text(json.dumps({"system": "x"}), encoding="utf-8")
        seal.seal_run(r)
    seal.seal_stage(stage, runs, expect=[])


@pytest.fixture
def v2_tree(tree, monkeypatch):
    use_study(monkeypatch, "v2", tree.root)
    write_v2_tree(tree)
    return tree


def test_v2_has_no_room_opening(v2_tree):
    assert reference.kinds() == ("dev", "heldout")
    assert reference.splits_of("dev") == ("fold1", "fold2")
    with pytest.raises(ValueError):
        reference.opened("room")
    with pytest.raises(opening.OpeningError):
        opening.problems_for("room")
    assert reference.marker_path("dev") == v2_tree.reference / "v2" / "dev_opened.json"
    assert reference.splits_path() == v2_tree.data / "splits_v2.json"


def test_v2_gold_needs_v2s_own_marker(v2_tree):
    # v1's dev opening (a marker in reference/, as v1 wrote it) opens nothing in v2
    (v2_tree.reference / "dev_opened.json").write_text(json.dumps({"format": reference.MARKER_FORMAT,
                                                                   "kind": "dev", "tasks": {}}))
    assert not reference.opened("dev")
    with pytest.raises(NotOpened):
        reference.load_reference("stub", V2_FOLD1, kind="dev")
    assert any("dev is not sealed" in p for p in opening.problems_for("dev"))
    seal_v2_stage("dev", ["CR.stub.fold1"])
    assert opening.problems_for("dev") == []
    marker = opening.open_kind("dev")
    assert marker["study"] == "v2" and marker["splits_file"] == "data/splits_v2.json"
    assert marker["tasks"]["stub"]["splits"] == ["fold1", "fold2"]
    assert (v2_tree.reference / "v2" / "dev_opened.json").is_file()
    gold = reference.load_reference("stub", V2_FOLD1 + V2_FOLD2, kind="dev")
    assert set(gold) == set(V2_FOLD1 + V2_FOLD2)
    for not_released in (["s11"], ["s01"], V2_HELD[:1]):           # v1's fold 2, smoke, v2's held-out
        with pytest.raises(NotOpened):
            reference.load_reference("stub", not_released, kind="dev")
    with pytest.raises(NotOpened):
        reference.load_reference("stub", V2_HELD, kind="heldout")


def test_a_v2_marker_opens_nothing_in_v1(v2_tree, monkeypatch):
    seal_v2_stage("dev", ["CR.stub.fold1"])
    opening.open_kind("dev")
    use_study(monkeypatch, "v1", v2_tree.root)
    assert not reference.opened("dev")
    shutil.copy2(v2_tree.reference / "v2" / "dev_opened.json", v2_tree.reference / "dev_opened.json")
    assert reference.read_marker("dev") is None and not reference.opened("dev")
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ["s07"], kind="dev")


def test_v2_heldout_opening(v2_tree):
    seal_v2_stage("heldout", ["BASE.stub.heldout"])
    opening.open_kind("heldout", allow_no_expect=True)
    assert (v2_tree.reference / "v2" / "opened.json").is_file()
    assert set(reference.load_reference("stub", V2_HELD, kind="heldout")) == set(V2_HELD)
    with pytest.raises(NotOpened):
        reference.load_reference("stub", ["s01"], kind="heldout")
    st = opening.status()
    assert set(st) == {"dev", "heldout"} and st["heldout"]["opened"] and st["heldout"]["study"] == "v2"


# --------------------------------------------------------------------------- freezes and the gateway of v2

def test_freeze_layers_follow_the_study(monkeypatch):
    use_study(monkeypatch, "v1")
    assert freeze.default_room_gate() == "results/room_gate.json"
    assert "data/splits.json" in freeze._f1_required(REPO) and "data/splits_v2.json" not in freeze._f1_required(REPO)
    f3 = freeze._f3_required_for(freeze.default_room_gate())(REPO)
    assert "tasks/conditions.json" in f3 and "results/room_gate.json" in f3
    assert freeze._excluded("data/splits_v2.json", "F1") and freeze._excluded("tasks/conditions_v2.json", "F3")
    assert not freeze._excluded("data/splits.json", "F1")
    assert freeze.thresholds() == freeze.THRESHOLDS
    use_study(monkeypatch, "v2")
    assert freeze.default_room_gate() == ""
    # v2's F1 hashes its own splits file and v1's, whose items and inputs v2's splits leave out
    assert {"data/splits_v2.json", "data/splits.json"} <= set(freeze._f1_required(REPO))
    assert freeze.earlier_splits_files() == ["data/splits.json"]
    f3 = freeze._f3_required_for(freeze.default_room_gate())(REPO)
    assert "tasks/conditions_v2.json" in f3 and "tasks/conditions.json" not in f3
    assert not [f for f in f3 if f.endswith("room_gate.json")]
    assert freeze._excluded("tasks/conditions.json", "F3") and not freeze._excluded("data/splits.json", "F1")
    assert not freeze._excluded("data/splits_v2.json", "F1")
    # the repository's v2 splits file was drawn against v1's as it is
    assert freeze.earlier_splits_problems(REPO) == []
    assert set(freeze.THRESHOLDS_SINCE_V1) <= set(freeze.thresholds())
    assert freeze.default_frozen_dir(REPO) == REPO / "results" / "v2" / "frozen"
    assert "conditions_v2.json" in freeze.NOT_SPECS and "conditions.json" in freeze.NOT_SPECS


def test_gateway_call_log_follows_the_study(monkeypatch):
    use_study(monkeypatch, "v2")
    env = freeze.gateway_env(REPO)
    assert Path(env["GATEWISE_CALL_LOG"]) == (REPO / "results" / "v2" / "calls" / "v2.jsonl").resolve()
    monkeypatch.setattr(config, "CALL_LOG", REPO / "results" / "v2" / "calls" / "v2.jsonl")
    assert freeze.gateway_problems(env) == []
    use_study(monkeypatch, "v1")
    env = freeze.gateway_env(REPO)
    assert Path(env["GATEWISE_CALL_LOG"]) == (REPO / "results" / "calls" / "night1.jsonl").resolve()


def _print_script(tmp_path: Path, study: str | None) -> subprocess.CompletedProcess:
    repo = tmp_path / "cr"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "scripts" / "gateway_experiment.sh", repo / "scripts" / "gateway_experiment.sh")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "CR_REPO": str(repo)}
    if study is not None:
        env["CR_STUDY"] = study
    return subprocess.run(["/bin/sh", str(repo / "scripts" / "gateway_experiment.sh"), "--print"], env=env,
                          capture_output=True, text=True, timeout=30)


def test_gateway_script_prints_the_studys_call_log(tmp_path):
    logs = {}
    for study in (None, "v1", "v2"):
        proc = _print_script(tmp_path, study)
        assert proc.returncode == 0, proc.stderr
        logs[study] = dict(line.split("=", 1) for line in proc.stdout.splitlines())["GATEWISE_CALL_LOG"]
    repo = tmp_path / "cr"
    assert Path(logs[None]) == Path(logs["v1"]) == repo / "results" / "calls" / "night1.jsonl"
    assert Path(logs["v2"]) == repo / "results" / "v2" / "calls" / "v2.jsonl"
    bad = _print_script(tmp_path, "v4")
    assert bad.returncode == 2 and "unknown CR_STUDY" in bad.stderr and not bad.stdout


def _start_script(tmp_path: Path, study: str | None) -> tuple[subprocess.CompletedProcess, Path]:
    """Start the gateway script in a copy of the repository with a stand-in `uv` that records the call log it was
    given and exits (no gateway starts, no port is read: lsof is not on the PATH)."""
    repo = tmp_path / "cr"
    (repo / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "scripts" / "gateway_experiment.sh", repo / "scripts" / "gateway_experiment.sh")
    gw = tmp_path / "gatewise"
    (gw / "gateway").mkdir(parents=True, exist_ok=True)
    (gw / "gateway" / "__main__.py").write_text("", encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    uv = bin_dir / "uv"
    uv.write_text('#!/bin/sh\necho "pid $$ log $GATEWISE_CALL_LOG"\n', encoding="utf-8")
    uv.chmod(0o755)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp_path), "CR_REPO": str(repo),
           "CR_GATEWISE_DIR": str(gw)}
    if study is not None:
        env["CR_STUDY"] = study
    proc = subprocess.run(["/bin/sh", str(repo / "scripts" / "gateway_experiment.sh")], env=env,
                          capture_output=True, text=True, timeout=30)
    return proc, repo


def test_the_gateway_script_records_its_call_log_when_started_for_v2(tmp_path):
    proc, repo = _start_script(tmp_path, "v2")
    assert proc.returncode == 0, proc.stderr
    pid, log = proc.stdout.split()[1], proc.stdout.split()[3]
    rec = json.loads((repo / "results" / "v2" / "run" / "gateway8100.json").read_text(encoding="utf-8"))
    assert rec["pid"] == int(pid), "the record names the gateway's own pid (the script execs it)"
    assert rec["study"] == "v2" and rec["port"] == 8100 and rec["call_log"] == log
    assert Path(log) == repo / "results" / "v2" / "calls" / "v2.jsonl"
    proc, repo = _start_script(tmp_path / "v1", None)
    assert proc.returncode == 0, proc.stderr
    assert not (repo / "results" / "v2").exists() and not (repo / "results" / "run").exists()


FAKE_CHILD = 4_000_001                         # the listener's pid in the stubbed process table (no such process)


def _gateway_record(d: Path, **over) -> Path:
    rec = {"pid": os.getpid(), "study": "v2", "port": 9, "call_log": str(config.CALL_LOG),
           "started": "2099-01-01T00:00:00Z", **over}
    d.mkdir(parents=True, exist_ok=True)
    (d / night_mod.GATEWAY_RECORD).write_text(json.dumps(rec), encoding="utf-8")
    return d


def test_v2_refuses_a_gateway_not_started_for_v2(tmp_path, monkeypatch):
    use_study(monkeypatch, "v2")
    url = "http://127.0.0.1:9"                   # the isolated gateway; the health check answers here
    monkeypatch.setattr(night_mod, "healthy", lambda u, timeout=5.0: True)
    run_dir = Path(config.RESULTS_DIR) / night_mod.RUNNER_PID_DIR
    assert "no start record" in night_mod.gateway_log_problems(url)[0]
    # this process stands in for the gateway (`uv run`): the record's pid must be a running gateway, and the
    # process listening on the port (its python child) a child of it
    monkeypatch.setattr(night_mod, "_pid_command", lambda pid: "uv run python -m gateway" if pid == os.getpid()
                        else None)
    monkeypatch.setattr(night_mod, "_listener_pids", lambda port: [FAKE_CHILD] if port == 9 else [])
    monkeypatch.setattr(night_mod, "_parent_pid", lambda pid: os.getpid() if pid == FAKE_CHILD else None)
    _gateway_record(run_dir)
    assert night_mod.gateway_log_problems(url) == []
    v1_log = config.study_settings("v1", Path(config.REFERENCE_DIR).parent)["CALL_LOG"]
    _gateway_record(run_dir, call_log=str(v1_log))
    probs = night_mod.gateway_log_problems(url)
    assert len(probs) == 1 and "not this study's call log" in probs[0] and "CR_STUDY=v2" in probs[0]
    _gateway_record(run_dir, pid=os.getpid() + 999_999)
    assert "is not running" in night_mod.gateway_log_problems(url)[0]
    _gateway_record(run_dir, port=8000)
    assert "for port 8000" in night_mod.gateway_log_problems(url)[0]
    _gateway_record(run_dir, study="v1")
    assert "names study 'v1'" in night_mod.gateway_log_problems(url)[0]
    (run_dir / night_mod.GATEWAY_RECORD).write_text("not json", encoding="utf-8")
    assert "does not read" in night_mod.gateway_log_problems(url)[0]
    # the preflight names the check under v2, and v1's preflight has no such check
    name = "experiment gateway writes this study's call log"
    nt = night_mod.Night(night_id="t", gateway=url, conds={})
    probe = lambda root: {"ollama": {"models": {}}, "gatewise": {}}                                # noqa: E731
    checks = {n: ok for n, ok, _ in night_mod.preflight(nt, ollama_url="http://127.0.0.1:9", probe=probe,
                                                         live_log=tmp_path / "none.jsonl", free_path=tmp_path)}
    assert checks[name] is False
    _gateway_record(run_dir)
    checks = {n: ok for n, ok, _ in night_mod.preflight(nt, ollama_url="http://127.0.0.1:9", probe=probe,
                                                         live_log=tmp_path / "none.jsonl", free_path=tmp_path)}
    assert checks[name] is True
    use_study(monkeypatch, "v1")
    assert name not in {n for n, _, _ in night_mod.preflight(nt, ollama_url="http://127.0.0.1:9", probe=probe,
                                                             live_log=tmp_path / "none.jsonl", free_path=tmp_path)}
    use_study(monkeypatch, "v2")
    (run_dir / night_mod.GATEWAY_RECORD).write_text("not json", encoding="utf-8")
    # the night refuses before any call; --no-health-check skips it with the health check
    lines: list[str] = []
    args = ["--tasks", "e2e", "--no-caffeinate", "--no-freeze-check", "--stop-at", "none", "--night", "n",
            "--gateway", url]
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: pytest.fail("the queue ran"))
    assert night_mod.main(args, log=lines.append) == 2
    assert any(line.startswith("refused:") and "does not read" in line for line in lines), lines


def test_v2_refuses_a_gateway_record_whose_pid_does_not_serve_the_port(monkeypatch):
    """A stale record whose pid now belongs to another process with "gateway" in its command line (a gatewise
    instance on port 8000, say) must not pass: the process listening on the night's port must be the record's
    pid or a child of it. A process table or socket list that does not read is a problem, not a pass."""
    use_study(monkeypatch, "v2")
    url = "http://127.0.0.1:9"
    run_dir = _gateway_record(Path(config.RESULTS_DIR) / night_mod.RUNNER_PID_DIR)
    me, other = os.getpid(), FAKE_CHILD + 1
    table = {FAKE_CHILD: me, other: 1}
    command = {"cmd": "uv run python -m gateway"}
    listening: dict[str, list[int] | None] = {"pids": [FAKE_CHILD]}
    monkeypatch.setattr(night_mod, "_pid_command", lambda pid: command["cmd"] if pid == me else None)
    monkeypatch.setattr(night_mod, "_listener_pids", lambda port: listening["pids"] if port == 9 else [])
    monkeypatch.setattr(night_mod, "_parent_pid", lambda pid: table.get(pid))
    assert night_mod.gateway_log_problems(url, run_dir=run_dir) == []          # its child listens
    listening["pids"] = [me]
    assert night_mod.gateway_log_problems(url, run_dir=run_dir) == []          # it listens itself
    for pids, want in (([other], f"pid {other} listens on port 9"), ([], "nothing listens on port 9"),
                       (None, "lsof does not run")):
        listening["pids"] = pids
        probs = night_mod.gateway_log_problems(url, run_dir=run_dir)
        assert len(probs) == 1 and want in probs[0], probs
        if pids is not None:
            assert "not the gateway" in probs[0] and "stale" in probs[0] and "CR_STUDY=v2" in probs[0]
    listening["pids"] = [FAKE_CHILD]
    command["cmd"] = ""                                                         # ps ran but gave nothing
    probs = night_mod.gateway_log_problems(url, run_dir=run_dir)
    assert len(probs) == 1 and "ps does not give the command line" in probs[0], probs


def test_a_gateway_started_as_the_run_book_says_passes_the_check(tmp_path, monkeypatch):
    """The real process table and socket list: sh execs a stand-in for `uv run` (the record's pid), which starts
    a python child that listens on a free local port, as `exec uv run python -m gateway` does. The record of that
    tree passes; a record naming another live "gateway" process for the same port is refused as stale."""
    if night_mod._listener_pids(1) is None:
        pytest.skip("lsof does not run here")
    use_study(monkeypatch, "v2")
    stand_in = tmp_path / "gateway_stand_in.py"
    stand_in.write_text(
        "import os, socket, subprocess, sys, time\n"
        "if sys.argv[1] == 'serve':\n"
        "    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "    s.bind(('127.0.0.1', 0))\n"
        "    s.listen(1)\n"
        "    with open(sys.argv[2] + '.partial', 'w') as f:\n"
        "        f.write(str(s.getsockname()[1]))\n"
        "    os.replace(sys.argv[2] + '.partial', sys.argv[2])\n"
        "    time.sleep(120)\n"
        "elif sys.argv[1] == 'run':\n"
        "    subprocess.run([sys.executable, __file__, 'serve', sys.argv[2]])\n"
        "else:\n"
        "    time.sleep(120)\n", encoding="utf-8")
    port_file = tmp_path / "port"
    procs = []
    try:
        for mode in ("run", "idle"):
            procs.append(subprocess.Popen(["/bin/sh", "-c", 'exec "$0" "$1" "$2" "$3"', sys.executable,
                                           str(stand_in), mode, str(port_file)], start_new_session=True))
        deadline = time.monotonic() + 30
        while not port_file.is_file() and procs[0].poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert port_file.is_file(), "the stand-in child did not listen"
        port = int(port_file.read_text(encoding="utf-8"))
        url = f"http://127.0.0.1:{port}"
        run_dir = _gateway_record(Path(config.RESULTS_DIR) / night_mod.RUNNER_PID_DIR, pid=procs[0].pid, port=port)
        assert "gateway" in (night_mod._pid_command(procs[0].pid) or "")
        assert night_mod.gateway_log_problems(url, run_dir=run_dir) == []
        _gateway_record(run_dir, pid=procs[1].pid, port=port)
        probs = night_mod.gateway_log_problems(url, run_dir=run_dir)
        assert len(probs) == 1 and f"listens on port {port}" in probs[0] and "stale" in probs[0], probs
    finally:
        for p in procs:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=30)


def test_v1_runs_no_gateway_record_check(monkeypatch):
    use_study(monkeypatch, "v1")
    checked = []
    monkeypatch.setattr(night_mod, "gateway_log_problems", lambda *a, **k: checked.append(a) or ["x"])
    monkeypatch.setattr(night_mod, "healthy", lambda u, timeout=5.0: True)      # no request leaves the test
    monkeypatch.setattr(night_mod, "run_queue", lambda *a, **k: {"counts": {}})
    monkeypatch.setattr(config, "TASKS_DIR", REPO / "tasks")
    args = ["--tasks", "e2e", "--no-caffeinate", "--no-freeze-check", "--stop-at", "none", "--night", "n",
            "--gateway", "http://127.0.0.1:9", "--only", "A0"]
    assert night_mod.main(args, log=lambda s: None) == 0 and checked == []


def test_the_reasons_report_names_the_runs_field_minimum(tmp_path):
    def text(manifest):
        return report.Run(run_dir=tmp_path, run_id="r", manifest=manifest).check_text("K1")
    v1_text = report.CHECK_TEXT["recurrence"]
    assert text({}) == text({"settings": {"MIN_SUPPORT": 3}}) == text({"settings": {"K1_FIELD_MIN": 1}}) == v1_text
    three = text({"settings": {"K1_FIELD_MIN": 3}})
    assert three == ("the cluster had too few checked members, or the staged field kept fewer than 3 of them after "
                     "the stale refresh")
    assert report.Run(run_dir=tmp_path, run_id="r").check_text("disc_test") == report.CHECK_TEXT["disc_test"]


def test_the_budget_model_refuses_under_v2(monkeypatch, capsys):
    use_study(monkeypatch, "v2")
    assert budget.main([]) == 2
    assert "study v1's plan" in capsys.readouterr().err


def _fake_probe(root: Path) -> dict:
    def digest(model: str) -> str:
        return (config.MODEL_DIGESTS.get(model, "") + "0" * 64)[:64]
    return {"gatewise": {"commit": "a" * 40, "dirty": False, "code_sha256": "b" * 64},
            "ollama": {"url": "stub", "version": config.OLLAMA_VERSION,
                       "models": {m: {"present": True, "digest": digest(m)} for m in freeze.models_used()}},
            "ollama_service": {"plist": "~/Library/LaunchAgents/stub.ollama.plist",
                               "env": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}}}


def _freeze_repo(root: Path) -> Path:
    """A small repository tree with both studies' splits and conditions files (stand-in code and data)."""
    (root / "tasks").mkdir(parents=True)
    for p in (REPO / "tasks").iterdir():
        if p.is_file() and p.suffix in (".json", ".sha256") and p.name not in freeze.NOT_SPECS:
            shutil.copy2(p, root / "tasks" / p.name)
    shutil.copytree(REPO / "tasks" / "prompts", root / "tasks" / "prompts")
    (root / "scripts").mkdir()
    shutil.copy2(REPO / "scripts" / "gateway_experiment.sh", root / "scripts" / "gateway_experiment.sh")
    (root / "checked_reasons").mkdir()
    for rel in freeze.F1_CODE + freeze.F2_CODE + freeze.F3_CODE:
        (root / rel).write_text(f"# {rel}\n", encoding="utf-8")
    (root / "cr_eval").mkdir()
    (root / "cr_eval" / "score.py").write_text("# scorer\n", encoding="utf-8")
    ids = freeze.task_ids(root)
    (root / "data").mkdir()
    for name in ("splits.json", "splits_v2.json"):
        (root / "data" / name).write_text(json.dumps({t: {"smoke": ["a1"]} for t in ids}), encoding="utf-8")
    for t in ids:
        (root / "data" / t).mkdir()
        (root / "data" / t / "items.jsonl").write_text('{"id": "a1", "split": "dev", "parts": {"text": "x"}}\n')
        (root / "reference" / t).mkdir(parents=True)
        (root / "reference" / t / "reference.jsonl").write_text('{"id": "a1", "gold": "hashed only"}\n')
    for name in ("conditions.json", "conditions_v2.json"):
        (root / "tasks" / name).write_text('{"CR": {}}', encoding="utf-8")
    (root / "tasks" / "planted_registry.json").write_text('{"SQ-D3": {}}', encoding="utf-8")
    (root / "results").mkdir()
    (root / "results" / "room_gate.json").write_text('{"squad2": true}', encoding="utf-8")
    return root


def test_v2_freezes_its_own_files(tmp_path, monkeypatch):
    from checked_reasons import instruct, verdicts
    monkeypatch.setattr(verdicts, "question_sha256", lambda: "q" * 64)
    monkeypatch.setattr(instruct, "template_sha256", lambda: "t" * 64)
    root = _freeze_repo(tmp_path / "repo")
    use_study(monkeypatch, "v2", root)
    monkeypatch.setattr(config, "CALL_LOG", root / "results" / "v2" / "calls" / "v2.jsonl")
    frozen = freeze.default_frozen_dir(root)
    assert frozen == root / "results" / "v2" / "frozen"
    f1 = json.loads(freeze.write("F1", root=root, frozen_dir=frozen, probe=_fake_probe).read_text(encoding="utf-8"))
    freeze.write("F2", root=root, frozen_dir=frozen)
    f3 = json.loads(freeze.write("F3", root=root, frozen_dir=frozen).read_text(encoding="utf-8"))
    assert "data/splits_v2.json" in f1["files"] and "data/splits.json" in f1["files"]
    assert not {"tasks/conditions.json", "tasks/conditions_v2.json"} & set(f1["files"])
    assert f1["settings"]["gateway_env"]["GATEWISE_CALL_LOG"] == "results/v2/calls/v2.jsonl"
    assert "tasks/conditions_v2.json" in f3["files"] and "tasks/conditions.json" not in f3["files"]
    assert not [f for f in f3["files"] if f.endswith("room_gate.json")] and f3["settings"]["room_gate_file"] == ""
    assert f3["settings"]["thresholds"]["K3_TEST"] == "binomial"
    assert f3["settings"]["thresholds"]["K1_FIELD_MIN"] == 3
    assert f3["settings"]["config_sha256"] == config.sha256(("RUN_ID", "GATEWAY_URL"))
    for layer in ("F1", "F2", "F3"):
        assert freeze.check(layer, root=root, frozen_dir=frozen) == []
    # v1's conditions file and room gate are not v2's: editing them changes no v2 freeze; editing v2's splits file
    # does, and so does editing v1's splits file, which v2's splits were drawn against
    (root / "tasks" / "conditions.json").write_text("{}", encoding="utf-8")
    (root / "results" / "room_gate.json").write_text("{}", encoding="utf-8")
    assert all(freeze.check(layer, root=root, frozen_dir=frozen) == [] for layer in ("F1", "F2", "F3"))
    (root / "data" / "splits.json").write_text("{}", encoding="utf-8")
    assert freeze.check("F1", root=root, frozen_dir=frozen) == ["changed: data/splits.json"]
    (root / "data" / "splits_v2.json").write_text("{}", encoding="utf-8")
    assert "changed: data/splits_v2.json" in freeze.check("F1", root=root, frozen_dir=frozen)
    assert not (root / "results" / "frozen").exists()


def test_v2_f1_refuses_splits_drawn_against_another_v1_splits_file(tmp_path, monkeypatch):
    root = _freeze_repo(tmp_path / "repo")
    use_study(monkeypatch, "v2", root)
    monkeypatch.setattr(config, "CALL_LOG", root / "results" / "v2" / "calls" / "v2.jsonl")
    v1 = root / "data" / "splits.json"
    doc = json.loads((root / "data" / "splits_v2.json").read_text(encoding="utf-8"))
    doc["v1_splits"] = {"file": "data/splits.json", "sha256": sha256(v1)}
    (root / "data" / "splits_v2.json").write_text(json.dumps(doc), encoding="utf-8")
    assert freeze.earlier_splits_problems(root) == []
    v1.write_text("{}", encoding="utf-8")                      # v1's splits file is not the one v2 was drawn from
    problems = freeze.earlier_splits_problems(root)
    assert len(problems) == 1 and "drawn against another data/splits.json" in problems[0]
    with pytest.raises(freeze.FreezeError, match="drawn against another data/splits.json"):
        freeze.build("F1", root=root, frozen_dir=freeze.default_frozen_dir(root), probe=_fake_probe)
    use_study(monkeypatch, "v1", root)
    assert freeze.earlier_splits_problems(root) == []          # v1 has no earlier study
