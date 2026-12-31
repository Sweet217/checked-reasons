"""The study's task loader (checked_reasons.studytask) and v3's planted prompts (scripts/build_planted_v3.py).

The built v3 planted prompts have the hashes written before any v3 run; under v1 and v2 the loader renders every
prompt exactly as JsonTask.load does; under v3 only the planted prompt changes (and a task without a v3 planted file
has none); a planted file that does not match its hash list, its task or its spec is refused; the v3 registry passes
the registry checks. Every test reads the repository's task files only (no item, no gold) and writes only under the
test's own folder. Each study's settings are set in the test (use_study), whatever CR_STUDY the suite runs under.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from checked_reasons import config, studytask
from checked_reasons.task import JsonTask
from checked_reasons.types import Item, PromptVersion
from cr_eval import planted

from eval_tree import REPO, load_script

builder = load_script("build_planted_v3")

TASK_IDS = ("squad2", "e2e", "banking77", "cord")
V3_TASKS = ("banking77", "e2e", "cord")
PLANTED_TASKS = ("e2e", "cord")        # banking77's causes and their spares failed the pilot of 2026-12-31 (D31)
# sha256 of each built planted system prompt (rules slots included). e2e was rebuilt after that pilot: one cause was
# swapped for its spare, and the spare failed too and was dropped; no night run had been made.
PLANTED_SHA256 = {
    "e2e": "83fc972a987778b01108bf08c4f0443f6ba31fc9b13e6c5e04e17e2be47f5421",
    "cord": "6795d0c7b9cbb82580a48e06ef7ec55a9e0664c1f25b69e75b49b38fc99b9f88",
}
CAUSES = {"banking77": [], "e2e": ["E2E-3A"], "cord": ["CORD-3A", "CORD-3B"]}
SWAPPED = {"B77-3A2": "B77-3A2-s", "B77-3B": "B77-3B-s", "E2E-3C": "E2E-3C-s"}    # failed the pilot -> spare
DROPPED = {"E2E-3C-s", "B77-3A2-s", "B77-3B-s"}      # the spares, which failed the pilot too
FIELDS = {"E2E-3A": "customerRating", "CORD-3A": "tax",
          "CORD-3B": "service"}
V3_REGISTRY = REPO / "tasks" / "v3" / "planted_registry.json"

# Modules a v3 run reaches that load a task (decision C16). The ones below are compared by v1's and v2's F3, so
# they keep their direct JsonTask.load: audit.task_of loads only when no task is passed (every v3 caller passes
# one from study_task), room_gate runs only at a room opening (v3 has none), and critique_only's command line is
# not used by the night (it calls critique_only() with its own task).
COMPARED_LOADERS = ("checked_reasons/critique_only.py", "cr_eval/audit.py", "cr_eval/room_gate.py")
# Modules the runner and analysis units route through study_task; each is checked once it imports studytask.
ROUTED_LATER = ("scripts/run_task_passes.py", "scripts/run_judges.py", "scripts/score_all.py",
                "scripts/run_night.py", "scripts/make_figdata.py")
LOADER_FILES = ("checked_reasons/task.py", "checked_reasons/studytask.py")
_DIRECT_LOAD = re.compile(r"\bJsonTask\.load\(|(?<![A-Za-z0-9_])load_task\(")
UNIT_FILES = ("checked_reasons/studytask.py", "scripts/build_planted_v3.py", "tests/test_studytask.py",
              "tasks/v3/planted_registry.json", "tasks/v3/PLANTED.sha256",
              "tasks/v3/planted/e2e.json", "tasks/v3/planted/cord.json")


def use_study(monkeypatch: pytest.MonkeyPatch, study: str) -> None:
    """Every study-dependent setting as `study`'s, with its results folders under the isolated test root."""
    base = Path(config.REFERENCE_DIR).parent
    for name, value in config.study_settings(study, base).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sample_item(task: JsonTask) -> Item:
    parts = {p: f"Sample {p} text, 12.50 and a word." for p in task.parts}
    return Item(id="sample-1", parts=parts, evidence_parts=task.evidence_parts,
                query=parts[task.query_part] if task.query_part else "")


def versions(task: JsonTask, variant: str) -> list[PromptVersion]:
    """v0, the placebo version and one version with a rule in every field, of one variant."""
    first = task.fields[0].name
    out = [PromptVersion(id="v0", parent=None, round=0, rule_id=None, field=None, variant=variant),
           PromptVersion(id="placebo", parent="v0", round=0, rule_id=config.PLACEBO_RULE_ID, field=first,
                         rules_by_field={first: [config.PLACEBO_RULE_ID]},
                         instructions={config.PLACEBO_RULE_ID: task.placebo}, variant=variant)]
    rules = {f.name: [f"rule-{f.name}-01"] for f in task.fields}
    texts = {f"rule-{f.name}-01": f"Write the {f.label} only when the input states it." for f in task.fields}
    out.append(PromptVersion(id="v1", parent="v0", round=1, rule_id=None, field=None, rules_by_field=rules,
                             instructions=texts, variant=variant))
    return out


def copy_tasks(tmp_path: Path) -> Path:
    """A tasks folder holding the specs, parse profiles and v3 planted files of the v3 tasks (copies)."""
    dst = tmp_path / "tasks"
    dst.mkdir(parents=True)
    for t in V3_TASKS:
        for name in (f"{t}.json", f"{t}.parse.json"):
            shutil.copy(REPO / "tasks" / name, dst / name)
    shutil.copytree(REPO / "tasks" / "v3", dst / "v3")
    return dst


def rewrite_planted(tasks_dir: Path, task_id: str, doc: dict, *, relist: bool = True) -> None:
    """Write a planted file and (relist) put its new hash into the hash list, as a careful forger would."""
    path = tasks_dir / "v3" / "planted" / f"{task_id}.json"
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if relist:
        lp = tasks_dir / "v3" / studytask.HASH_LIST
        lines = []
        for line in lp.read_text(encoding="utf-8").splitlines():
            if line.endswith(f"  planted/{task_id}.json"):
                line = f"{hashlib.sha256(path.read_bytes()).hexdigest()}  planted/{task_id}.json"
            lines.append(line)
        lp.write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- the build


def test_the_built_planted_prompts_have_the_hashes_written_before_any_v3_run() -> None:
    built = builder.build(REPO / "tasks")
    docs = {json.loads(text)["task"]: json.loads(text) for rel, text in built.items() if rel.endswith(".json")}
    assert sorted(docs) == sorted(PLANTED_TASKS) == sorted(config.study_settings("v3")["PLANTED_TASKS"])
    for t, doc in docs.items():
        assert sha(doc["prompt_planted"]["system"]) == PLANTED_SHA256[t]
        assert doc["causes"] == CAUSES[t]
    assert sorted(built) == sorted([f"v3/planted/{t}.json" for t in PLANTED_TASKS] + ["v3/PLANTED.sha256"])


def test_the_planted_files_on_disk_are_the_build() -> None:
    assert builder.check(REPO / "tasks") == []
    assert builder.main(["--check"]) == 0


def test_the_planted_files_hold_only_their_keys_and_name_the_spec_they_were_built_from() -> None:
    for t in PLANTED_TASKS:
        doc = json.loads((REPO / "tasks" / "v3" / "planted" / f"{t}.json").read_text(encoding="utf-8"))
        assert list(doc) == list(studytask.PLANTED_KEYS)
        assert doc["task"] == t
        assert set(doc["prompt_planted"]) == set(studytask.PROMPT_KEYS)
        spec = json.loads((REPO / "tasks" / f"{t}.json").read_text(encoding="utf-8"))
        assert doc["prompt_planted"]["user_template"] == spec["prompt_planted"]["user_template"]
        assert doc["built_from_sha256"] == hashlib.sha256((REPO / "tasks" / f"{t}.json").read_bytes()).hexdigest()


def test_the_hash_list_checks_with_the_repository_and_with_the_freeze_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v3")
    assert studytask.planted_hash_problems() == []
    assert studytask.check_planted_hashes() == 2
    listed = studytask.read_hash_list(REPO / "tasks" / "v3" / "PLANTED.sha256")
    assert sorted(listed) == sorted(f"planted/{t}.json" for t in PLANTED_TASKS)
    freeze = load_script("freeze")
    assert freeze.check_hash_list(REPO, "tasks/v3/PLANTED.sha256") == []


def test_each_edit_changes_only_its_own_field_block() -> None:
    for t in PLANTED_TASKS:
        spec = json.loads((REPO / "tasks" / f"{t}.json").read_text(encoding="utf-8"))
        base = spec["prompt_base"]["system"].split("\n")
        doc = json.loads((REPO / "tasks" / "v3" / "planted" / f"{t}.json").read_text(encoding="utf-8"))
        new = doc["prompt_planted"]["system"].split("\n")
        old_blocks, new_blocks = builder.field_blocks(base), builder.field_blocks(new)
        assert list(old_blocks) == list(new_blocks)
        edited = {FIELDS[c] for c in CAUSES[t]}
        for name in old_blocks:
            a, b = old_blocks[name]
            c, d = new_blocks[name]
            assert (base[a:b] == new[c:d]) == (name not in edited), name
        first = min(a for a, _ in old_blocks.values())
        assert base[:first] == new[:first]               # the prompt's head is the natural one


# --------------------------------------------------------------------------- the edit operations

SYSTEM = "\n".join([
    "Read the listing.", "", "FIELD: Price (price)", "DEFINITION: The price.", "EMPTY: Leave it empty.",
    "{rules:price}", "", "FIELD: Status (status)", "DEFINITION: The price.", "ALLOWED VALUES:", "new", "used",
    "{rules:status}", "", "Return JSON.",
])


def test_an_edit_acts_inside_its_block_only() -> None:
    out = builder.apply_edit(SYSTEM, {"block": "status", "op": "replace_line", "old": "DEFINITION: The price.",
                                      "new": "DEFINITION: The state of the item."})
    assert out.count("DEFINITION: The price.") == 1 and "DEFINITION: The state of the item." in out
    assert out.index("DEFINITION: The price.") < out.index("FIELD: Status (status)")
    out = builder.apply_edit(SYSTEM, {"block": "price", "op": "insert_after", "after": "DEFINITION: The price.",
                                      "line": "Example: 5 is 5."})
    assert out.split("\n")[3:5] == ["DEFINITION: The price.", "Example: 5 is 5."]
    assert out.split("\n")[9] == "DEFINITION: The price."
    out = builder.apply_edit(SYSTEM, {"block": "status", "op": "delete_lines", "lines": ["used"]})
    assert "used" not in out.split("\n") and "new" in out.split("\n")


@pytest.mark.parametrize("edit", [
    {"block": "status", "op": "delete_lines", "lines": ["broken"]},
    {"block": "status", "op": "delete_lines", "lines": ["used", "used"]},
    {"block": "price", "op": "replace_line", "old": "ALLOWED VALUES:", "new": "x"},
    {"block": "price", "op": "insert_after", "after": "DEFINITION: The price", "line": "x"},
    {"block": "price", "op": "insert_after", "after": "DEFINITION: The price.", "line": "two\nlines"},
    {"block": "colour", "op": "replace_line", "old": "DEFINITION: The price.", "new": "x"},
    {"block": "price", "op": "append", "line": "x"},
])
def test_an_edit_that_does_not_fit_its_block_is_refused(edit: dict) -> None:
    with pytest.raises(ValueError):
        builder.apply_edit(SYSTEM, edit)


# --------------------------------------------------------------------------- the loader under each study


@pytest.mark.parametrize("study", ["v1", "v2"])
@pytest.mark.parametrize("task_id", TASK_IDS)
def test_v1_and_v2_load_exactly_as_jsontask_load(monkeypatch: pytest.MonkeyPatch, study: str, task_id: str) -> None:
    use_study(monkeypatch, study)
    assert config.PLANTED_PROMPTS == ""
    assert studytask.planted_dir() is None and studytask.planted_spec(task_id) is None
    a, b = studytask.study_task(task_id), JsonTask.load(task_id)
    assert a.spec == b.spec and a.prompts == b.prompts
    assert a.items_path == b.items_path and a.splits_path == b.splits_path
    item = sample_item(b)
    for variant in ("natural", "planted"):
        for v in versions(b, variant):
            assert a.system_text(v).encode("utf-8") == b.system_text(v).encode("utf-8")
        assert a.user_text(item, variant) == b.user_text(item, variant)


@pytest.mark.parametrize("task_id", PLANTED_TASKS)
def test_v3_changes_only_the_planted_prompt(monkeypatch: pytest.MonkeyPatch, task_id: str) -> None:
    use_study(monkeypatch, "v3")
    a, b = studytask.study_task(task_id), JsonTask.load(task_id)
    assert {k: v for k, v in a.spec.items() if k != "prompt_planted"} == \
        {k: v for k, v in b.spec.items() if k != "prompt_planted"}
    assert a.fields == b.fields and a.placebo == b.placebo and a.prompt == b.prompt
    assert a.items_path == b.items_path and a.splits_path == b.splits_path
    item = sample_item(b)
    for v in versions(b, "natural"):
        assert a.system_text(v).encode("utf-8") == b.system_text(v).encode("utf-8")
    for v in versions(b, "planted"):
        assert a.system_text(v) != b.system_text(v)
    assert a.user_text(item, "planted") == b.user_text(item, "planted") == b.user_text(item, "natural")
    assert sha(a.prompts["planted"].system) == PLANTED_SHA256[task_id]
    assert a.prompts["planted"].system != b.prompts["planted"].system


@pytest.mark.parametrize("task_id", ["squad2", "banking77"])
def test_v3_gives_a_task_without_a_planted_file_no_planted_prompt(monkeypatch: pytest.MonkeyPatch,
                                                                  task_id: str) -> None:
    use_study(monkeypatch, "v3")
    a, b = studytask.study_task(task_id), JsonTask.load(task_id)
    assert a.prompt == b.prompt and a.fields == b.fields
    assert "planted" not in a.prompts and "planted" in b.prompts
    assert a.system_text(None) == b.system_text(None)
    with pytest.raises(KeyError):
        a.system_text(PromptVersion(id="v0", parent=None, round=0, rule_id=None, field=None, variant="planted"))


def test_the_variants_the_study_runs_of_a_task(monkeypatch: pytest.MonkeyPatch) -> None:
    both = ("natural", "planted")
    for study in ("v1", "v2"):
        use_study(monkeypatch, study)
        assert config.PLANTED_TASKS == config.STUDY_TASKS == TASK_IDS
        assert all(config.variants_of(t) == both for t in TASK_IDS)
    use_study(monkeypatch, "v3")
    assert config.PLANTED_TASKS == PLANTED_TASKS
    assert {t: config.variants_of(t) for t in V3_TASKS} == {"banking77": ("natural",), "e2e": both, "cord": both}
    for t in V3_TASKS:                                       # the setting and the planted files agree
        assert tuple(studytask.study_task(t).prompts) == config.variants_of(t)


def test_the_builder_refuses_a_registry_that_plants_other_tasks(tmp_path: Path) -> None:
    for cause, active in (("B77-3A2-s", True), ("E2E-3A", False)):
        tasks_dir = copy_tasks(tmp_path / cause)
        path = tasks_dir / "v3" / "planted_registry.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        next(c for c in doc["causes"] if c["cause"] == cause)["active"] = active
        path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError, match="PLANTED_TASKS"):
            builder.build(tasks_dir)


def test_the_loader_reads_the_planted_folder_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v3")
    assert sha(studytask.study_task("e2e").prompts["planted"].system) == PLANTED_SHA256["e2e"]
    with config.override({"PLANTED_PROMPTS": ""}):
        assert studytask.study_task("e2e").prompts == JsonTask.load("e2e").prompts
    with config.override({"PLANTED_PROMPTS": "../v3/planted"}):
        with pytest.raises(ValueError):
            studytask.study_task("e2e")


# --------------------------------------------------------------------------- refusals


def test_an_edited_planted_file_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    use_study(monkeypatch, "v3")
    tasks_dir = copy_tasks(tmp_path)
    assert sha(studytask.study_task("cord", tasks_dir=tasks_dir).prompts["planted"].system) == PLANTED_SHA256["cord"]
    path = tasks_dir / "v3" / "planted" / "cord.json"
    path.write_text(path.read_text(encoding="utf-8").replace("the tax is 10", "the tax is 4,500"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its hash"):
        studytask.study_task("cord", tasks_dir=tasks_dir)
    with pytest.raises(ValueError, match="does not match its hash"):
        studytask.check_planted_hashes(tasks_dir)
    assert any("differs from a rebuild" in p for p in builder.check(tasks_dir))
    studytask.study_task("e2e", tasks_dir=tasks_dir)          # the other tasks still load


def test_a_planted_file_the_hash_list_leaves_out_is_refused(monkeypatch: pytest.MonkeyPatch,
                                                            tmp_path: Path) -> None:
    use_study(monkeypatch, "v3")
    tasks_dir = copy_tasks(tmp_path)
    lp = tasks_dir / "v3" / studytask.HASH_LIST
    lp.write_text("\n".join(x for x in lp.read_text(encoding="utf-8").splitlines()
                            if not x.endswith("planted/cord.json")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not listed"):
        studytask.study_task("cord", tasks_dir=tasks_dir)
    assert studytask.planted_hash_problems(tasks_dir) == [f"{studytask.HASH_LIST} does not list planted/cord.json"]
    (tasks_dir / "v3" / studytask.HASH_LIST).unlink()
    with pytest.raises(ValueError, match=studytask.HASH_LIST):
        studytask.study_task("e2e", tasks_dir=tasks_dir)


@pytest.mark.parametrize("change", ["task", "extra_key", "no_causes", "prompt_keys", "spec"])
def test_a_relisted_planted_file_that_is_not_right_is_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
                                                               change: str) -> None:
    use_study(monkeypatch, "v3")
    tasks_dir = copy_tasks(tmp_path)
    doc = json.loads((tasks_dir / "v3" / "planted" / "e2e.json").read_text(encoding="utf-8"))
    if change == "task":
        doc["task"] = "cord"
    elif change == "extra_key":
        doc["note"] = "added"
    elif change == "no_causes":
        doc["causes"] = []
    elif change == "prompt_keys":
        doc["prompt_planted"]["layout"] = "joint"
    if change == "spec":                  # the spec changed after the build: the file names the old one
        spec_path = tasks_dir / "e2e.json"
        spec_path.write_text(spec_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        match = "built from another"
    else:
        rewrite_planted(tasks_dir, "e2e", doc)
        match = "e2e.json"
    assert studytask.planted_hash_problems(tasks_dir) == []      # the hash list itself is consistent
    with pytest.raises(ValueError, match=match):
        studytask.study_task("e2e", tasks_dir=tasks_dir)


def test_check_reports_a_planted_file_the_registry_does_not_build(tmp_path: Path) -> None:
    tasks_dir = copy_tasks(tmp_path)
    shutil.copy(tasks_dir / "v3" / "planted" / "e2e.json", tasks_dir / "v3" / "planted" / "squad2.json")
    assert builder.check(tasks_dir) == ["not built from the registry: tasks/v3/planted/squad2.json"]


def test_the_builder_writes_the_same_files_into_an_empty_folder(tmp_path: Path) -> None:
    tasks_dir = copy_tasks(tmp_path)
    shutil.rmtree(tasks_dir / "v3" / "planted")
    (tasks_dir / "v3" / studytask.HASH_LIST).unlink()
    assert len(builder.check(tasks_dir)) == 3
    builder.write(tasks_dir)
    assert builder.check(tasks_dir) == []
    for rel in [f"v3/planted/{t}.json" for t in PLANTED_TASKS] + ["v3/PLANTED.sha256"]:
        assert (tasks_dir / rel).read_bytes() == (REPO / "tasks" / rel).read_bytes()


# --------------------------------------------------------------------------- the v3 registry


def test_the_v3_registry_passes_the_registry_checks() -> None:
    reg = planted.load_registry(V3_REGISTRY)
    assert reg["format"] == planted.REGISTRY_FORMAT
    assert reg["frozen_at"] == "F3 (v3)"
    assert "comparability" not in reg
    assert sorted(reg["by_cause"]) == sorted(FIELDS)
    for cid, c in reg["by_cause"].items():
        assert c["field"] == FIELDS[cid] and cid in CAUSES[c["task"]]
        assert c["prompt_edit"]["block"] == c["field"]
        assert c["probed_with_v2_gold"] is True
        assert c["known_clear_fixable"] is (cid in ("E2E-3A", "CORD-3B"))
        assert c["spare"] and c["effect_check"] and c["predicted"]
    assert {cid for cid, c in reg["by_cause"].items() if not c["cr_may_act"]} == {"CORD-3A"}
    every = {c["cause"]: c for c in reg["causes"]}          # the replaced causes stay, inactive, with the reason
    assert {k for k, c in every.items() if not c["active"]} == set(SWAPPED) | DROPPED
    assert {k for k, c in every.items() if c.get("dropped_after_pilot", {}).get("why")} == DROPPED
    for old, new in SWAPPED.items():
        assert every[old]["replaced_after_pilot"]["by"] == new and every[old]["replaced_after_pilot"]["why"]
        assert every[new]["replaces"] == old and every[new]["swapped_in_after_pilot"] is True


def test_the_v3_registry_is_the_study_registry_under_v3(monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v3")
    monkeypatch.setattr(planted, "REGISTRY_FILE", config.PLANTED_REGISTRY)
    assert planted.registry_path() == V3_REGISTRY
    assert sorted(planted.load_registry()["by_cause"]) == sorted(FIELDS)
    for t in V3_TASKS:
        assert [c["cause"] for c in planted.causes_of_task(t)] == CAUSES[t]
    assert planted.causes_of_task("squad2") == []


def test_the_v3_registry_names_no_v2_cause_and_no_retired_method_name() -> None:
    text = V3_REGISTRY.read_text(encoding="utf-8")
    v2 = json.loads((REPO / "tasks" / "planted_registry.json").read_text(encoding="utf-8"))
    for c in v2["causes"]:
        assert f'"{c["cause"]}"' not in text
    for word in ("CR3", "CODE-GATE", "planted_v2"):
        assert word not in text


# --------------------------------------------------------------------------- one loader for every v3 caller (C16)


def test_only_the_loaders_and_the_compared_modules_call_jsontask_load_in_the_packages() -> None:
    direct = sorted(p.relative_to(REPO).as_posix() for pkg in ("checked_reasons", "cr_eval")
                    for p in (REPO / pkg).glob("*.py") if _DIRECT_LOAD.search(p.read_text(encoding="utf-8")))
    assert set(direct) - set(LOADER_FILES) == set(COMPARED_LOADERS)


@pytest.mark.parametrize("rel", COMPARED_LOADERS)
def test_a_module_left_on_jsontask_load_is_compared_by_v1_and_v2(rel: str) -> None:
    for frozen in (REPO / "results" / "frozen" / "F3.json", REPO / "results" / "v2" / "frozen" / "F3.json"):
        assert rel in json.loads(frozen.read_text(encoding="utf-8"))["files"], (rel, frozen)


@pytest.mark.parametrize("rel", ROUTED_LATER)
def test_a_routed_script_loads_only_through_study_task(rel: str) -> None:
    text = (REPO / rel).read_text(encoding="utf-8")
    if "studytask" not in text:
        pytest.skip(f"{rel} is not routed through studytask yet")
    assert not _DIRECT_LOAD.search(text), rel


def test_the_new_files_load_no_task_directly() -> None:
    assert not _DIRECT_LOAD.search((REPO / "scripts" / "build_planted_v3.py").read_text(encoding="utf-8"))
    assert "cr_eval" not in (REPO / "checked_reasons" / "studytask.py").read_text(encoding="utf-8")


def test_the_unit_files_hold_no_em_or_en_dash() -> None:
    for rel in UNIT_FILES:
        text = (REPO / rel).read_text(encoding="utf-8")
        assert "\u2013" not in text and "\u2014" not in text, rel
