"""Build v3's planted prompts: each task's natural prompt with the v3 registry's edits, one file per task.

The frozen task specs never change, so v3's planted variant cannot live in tasks/<task>.json. This script reads the
v3 planted registry (tasks/v3/planted_registry.json, its active causes in registry order) and each task's spec
(tasks/<task>.json), applies every cause's `prompt_edit` to the natural system prompt (`prompt_base.system`), checks
the result with the task loader (one rules slot per field, the user template naming every part), and writes

* tasks/v3/planted/<task>.json: {"task", "prompt_planted": {"system", "user_template"}, "causes",
  "built_from_sha256"} (the user template is the spec's planted one; built_from_sha256 is the spec file's sha256);
* tasks/v3/PLANTED.sha256: the sha256 of each planted file, named relative to tasks/v3/.

checked_reasons/studytask.py loads these under v3. Nothing else is read: no item, no gold, no model output. An edit
names a field block (its FIELD line up to the next blank line) and one operation inside it:

* delete_lines: remove each listed line (each must occur exactly once in the block);
* replace_line: replace the one line equal to `old` with `new`;
* insert_after: insert `line` right after the one line equal to `after`.

The tasks with an active cause must be v3's PLANTED_TASKS (checked_reasons/config.py): a task whose causes were all
dropped has no planted file and no planted variant.

`--check` rebuilds in memory and compares with the files on disk (exit 1 on any difference, and nothing written).

    python3 -I -B scripts/build_planted_v3.py            # write tasks/v3/planted/ and tasks/v3/PLANTED.sha256
    python3 -I -B scripts/build_planted_v3.py --check    # compare the files on disk with a rebuild
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, studytask  # noqa: E402
from checked_reasons.task import JsonTask, load_profile  # noqa: E402
from checked_reasons.types import PromptVersion  # noqa: E402
from cr_eval import planted  # noqa: E402

STUDY = "v3"
HEADER = ("# v3 planted prompts, written by scripts/build_planted_v3.py: each task's natural prompt with the "
          "prompt_edit operations of v3/planted_registry.json")
_FIELD_LINE = re.compile(r"^FIELD: .* \((?P<name>[A-Za-z][A-Za-z0-9_]*)\)$")
OPS = ("delete_lines", "replace_line", "insert_after")


def places(tasks_dir: Path) -> tuple[Path, Path]:
    """(planted folder, registry file) of v3 in a tasks folder, from v3's row of the settings."""
    row = config.study_settings(STUDY)
    return (tasks_dir.joinpath(*PurePosixPath(row["PLANTED_PROMPTS"]).parts),
            tasks_dir.joinpath(*PurePosixPath(row["PLANTED_REGISTRY"]).parts))


def field_blocks(lines: Sequence[str]) -> dict[str, tuple[int, int]]:
    """(start, end) line range of every field block: its FIELD line up to the next blank line (end excluded)."""
    out: dict[str, tuple[int, int]] = {}
    cur, start = None, 0
    for i, line in enumerate(list(lines) + [""]):
        m = _FIELD_LINE.match(line)
        if m:
            cur, start = m.group("name"), i
        elif not line.strip() and cur is not None:
            if cur in out:
                raise ValueError(f"field block {cur!r} appears twice")
            out[cur] = (start, i)
            cur = None
    return out


def _one(seg: Sequence[str], line: str, edit: Mapping[str, Any]) -> int:
    n = list(seg).count(line)
    if n != 1:
        raise ValueError(f"{edit['op']} in block {edit['block']!r}: {line!r} occurs {n} times, not once")
    return list(seg).index(line)


def apply_edit(system: str, edit: Mapping[str, Any]) -> str:
    """The system prompt with one prompt_edit applied inside its field block."""
    if edit.get("op") not in OPS:
        raise ValueError(f"unknown prompt_edit op {edit.get('op')!r} (one of {', '.join(OPS)})")
    lines = system.split("\n")
    blocks = field_blocks(lines)
    if edit.get("block") not in blocks:
        raise ValueError(f"no field block {edit.get('block')!r} in the prompt")
    a, b = blocks[edit["block"]]
    seg = lines[a:b]
    if edit["op"] == "delete_lines":
        gone = list(edit["lines"])
        if not gone or len(set(gone)) != len(gone):
            raise ValueError(f"delete_lines in block {edit['block']!r}: empty or repeated lines")
        for line in gone:
            _one(seg, line, edit)
        seg = [x for x in seg if x not in set(gone)]
    elif edit["op"] == "replace_line":
        seg[_one(seg, edit["old"], edit)] = edit["new"]
    else:
        k = _one(seg, edit["after"], edit)
        seg = seg[:k + 1] + [edit["line"]] + seg[k + 1:]
    for new in [edit.get("new"), edit.get("line")]:
        if new is not None and ("\n" in new or not new.strip()):
            raise ValueError(f"{edit['op']} in block {edit['block']!r}: a new line must be one non-empty line")
    return "\n".join(lines[:a] + seg + lines[b:])


def build_task(task_id: str, causes: Sequence[Mapping[str, Any]], tasks_dir: Path) -> dict[str, Any]:
    """The planted file of one task: its spec's natural system prompt with every cause's edit, in order."""
    raw = (tasks_dir / f"{task_id}.json").read_bytes()
    spec = json.loads(raw.decode("utf-8"))
    if spec.get("id") != task_id:
        raise ValueError(f"tasks/{task_id}.json holds task {spec.get('id')!r}")
    system = spec["prompt_base"]["system"]
    for c in causes:
        if c["task"] != task_id:
            raise ValueError(f"cause {c['cause']} is a cause of {c['task']!r}, not {task_id!r}")
        if c["prompt_edit"].get("block") != c["field"]:
            raise ValueError(f"cause {c['cause']} edits block {c['prompt_edit'].get('block')!r}, not its field")
        system = apply_edit(system, c["prompt_edit"])
    if system == spec["prompt_base"]["system"]:
        raise ValueError(f"the edits leave the natural prompt of {task_id} unchanged")
    prompt = {"system": system, "user_template": spec["prompt_planted"]["user_template"]}
    # the task loader's own checks (slots, user template), on a spec copy that holds the new planted prompt
    check = copy.deepcopy(spec)
    check["prompt_planted"] = dict(prompt)
    task = JsonTask(check, load_profile(task_id, tasks_dir))
    task.system_text(PromptVersion(id="v0", parent=None, round=0, rule_id=None, field=None, variant="planted"))
    return {"task": task_id, "prompt_planted": prompt, "causes": [c["cause"] for c in causes],
            "built_from_sha256": hashlib.sha256(raw).hexdigest()}


def file_text(doc: Mapping[str, Any]) -> str:
    return json.dumps({k: doc[k] for k in studytask.PLANTED_KEYS}, indent=1, ensure_ascii=False) + "\n"


def build(tasks_dir: Path | None = None) -> dict[str, str]:
    """{path relative to the tasks folder: file text} of every planted file and of the hash list."""
    tasks_dir = Path(tasks_dir) if tasks_dir is not None else Path(config.TASKS_DIR)
    planted_dir, registry_file = places(tasks_dir)
    reg = planted.load_registry(registry_file)
    by_task: dict[str, list[dict]] = {}
    for c in reg["by_cause"].values():
        if not c.get("prompt_edit"):
            raise ValueError(f"cause {c['cause']} has no prompt_edit")
        by_task.setdefault(c["task"], []).append(c)
    if not by_task:
        raise ValueError(f"{registry_file.name} has no active cause")
    want = set(config.study_settings(STUDY)["PLANTED_TASKS"])
    if set(by_task) != want:
        raise ValueError(f"{registry_file.name} has active causes for {', '.join(sorted(by_task))}, and v3 plants "
                         f"{', '.join(sorted(want))} (config PLANTED_TASKS)")
    list_dir = planted_dir.parent
    out: dict[str, str] = {}
    lines = [HEADER]
    for task_id in sorted(by_task):
        text = file_text(build_task(task_id, by_task[task_id], tasks_dir))
        path = planted_dir / f"{task_id}.json"
        out[path.relative_to(tasks_dir).as_posix()] = text
        lines.append(f"{hashlib.sha256(text.encode('utf-8')).hexdigest()}  {path.relative_to(list_dir).as_posix()}")
    out[(list_dir / studytask.HASH_LIST).relative_to(tasks_dir).as_posix()] = "\n".join(lines) + "\n"
    return out


def check(tasks_dir: Path | None = None) -> list[str]:
    """Differences between a rebuild and the files on disk (planted files, hash list, no extra planted file)."""
    tasks_dir = Path(tasks_dir) if tasks_dir is not None else Path(config.TASKS_DIR)
    built = build(tasks_dir)
    problems = []
    for rel, text in sorted(built.items()):
        p = tasks_dir / rel
        if not p.is_file():
            problems.append(f"missing: tasks/{rel}")
        elif p.read_bytes() != text.encode("utf-8"):
            problems.append(f"differs from a rebuild: tasks/{rel}")
    planted_dir, _ = places(tasks_dir)
    if planted_dir.is_dir():
        for p in sorted(planted_dir.iterdir()):
            rel = p.relative_to(tasks_dir).as_posix()
            if rel not in built and not p.name.startswith("."):
                problems.append(f"not built from the registry: tasks/{rel}")
    return problems


def write(tasks_dir: Path | None = None) -> dict[str, str]:
    tasks_dir = Path(tasks_dir) if tasks_dir is not None else Path(config.TASKS_DIR)
    built = build(tasks_dir)
    for rel, text in built.items():
        p = tasks_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return built


def report(built: Mapping[str, str]) -> list[str]:
    out = []
    for rel, text in sorted(built.items()):
        if rel.endswith(".json"):
            doc = json.loads(text)
            digest = hashlib.sha256(doc["prompt_planted"]["system"].encode("utf-8")).hexdigest()
            out.append(f"{doc['task']}: {', '.join(doc['causes'])}; planted system sha256 {digest}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build (or check) v3's planted prompts from the v3 registry.")
    ap.add_argument("--check", action="store_true", help="compare the files on disk with a rebuild; write nothing")
    ap.add_argument("--tasks-dir", type=Path, default=None, help=f"default {config.TASKS_DIR}")
    a = ap.parse_args(argv)
    if a.check:
        problems = check(a.tasks_dir)
        for line in report(build(a.tasks_dir)):
            print(line)
        print("planted prompts: " + ("ok" if not problems else "FAILED"))
        for p in problems:
            print(f"  {p}")
        return 1 if problems else 0
    built = write(a.tasks_dir)
    for line in report(built):
        print(line)
    print(f"wrote {len(built)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
