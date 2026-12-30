"""The task specs, prompts and parse profiles are exactly the frozen files."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

TASKS = Path(__file__).resolve().parent.parent / "tasks"
TASK_IDS = ("squad2", "e2e", "banking77", "cord")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entries(name: str) -> list[tuple[str, str]]:
    rows = []
    for line in (TASKS / name).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, filename = line.split(maxsplit=1)
        rows.append((digest, filename.strip()))
    return rows


def _spec_file(filename: str) -> Path:
    return TASKS / filename if filename.endswith(".json") else TASKS / "prompts" / filename


def test_frozen_lists_twelve_files():
    names = sorted(f for _, f in _entries("FROZEN.sha256"))
    expected = sorted([f"{t}.json" for t in TASK_IDS] + [f"{t}.{k}_prompt.txt" for t in TASK_IDS
                                                         for k in ("base", "planted")])
    assert names == expected


@pytest.mark.parametrize("digest,filename", _entries("FROZEN.sha256"))
def test_frozen_hash(digest: str, filename: str):
    assert _sha256(_spec_file(filename)) == digest, filename


def test_parse_profiles_listed():
    assert sorted(f for _, f in _entries("PARSE.sha256")) == sorted(f"{t}.parse.json" for t in TASK_IDS)


@pytest.mark.parametrize("digest,filename", _entries("PARSE.sha256"))
def test_parse_profile_hash(digest: str, filename: str):
    assert _sha256(TASKS / filename) == digest, filename


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_prompt_files_match_spec(task_id: str):
    spec = json.loads((TASKS / f"{task_id}.json").read_text(encoding="utf-8"))
    assert spec["id"] == task_id
    for kind, key in (("base", "prompt_base"), ("planted", "prompt_planted")):
        text = (TASKS / "prompts" / f"{task_id}.{kind}_prompt.txt").read_text(encoding="utf-8")
        p = spec[key]
        assert text == p["system"] + "\n\nUSER:\n" + p["user_template"] + "\n"
        assert p["user_template"] == spec["user_template"]


@pytest.mark.parametrize("task_id", TASK_IDS)
@pytest.mark.parametrize("key", ("prompt_base", "prompt_planted"))
def test_one_rules_slot_per_field(task_id: str, key: str):
    spec = json.loads((TASKS / f"{task_id}.json").read_text(encoding="utf-8"))
    system = spec[key]["system"]
    names = [f["name"] for f in spec["fields"]]
    assert sorted(re.findall(r"\{rules:([A-Za-z0-9_]+)\}", system)) == sorted(names)
    for name in names:
        line = "{rules:%s}" % name
        assert system.count(line) == 1
        assert (line + "\n") in system, "each slot sits on its own line"


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_placebo_length(task_id: str):
    spec = json.loads((TASKS / f"{task_id}.json").read_text(encoding="utf-8"))
    assert len(spec["placebo"].split()) in (28, 29)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_user_template_names_every_part(task_id: str):
    spec = json.loads((TASKS / f"{task_id}.json").read_text(encoding="utf-8"))
    slots = set(re.findall(r"\{([a-z_]+)\}", spec["user_template"]))
    assert slots == set(spec["parts"])
    assert set(spec["evidence_parts"]) <= set(spec["parts"])
    if spec["query_part"] is not None:
        assert spec["query_part"] in spec["parts"]
        assert spec["query_part"] not in spec["evidence_parts"]
