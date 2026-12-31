"""The study's task loader: a task spec with the study's own planted prompt, when the study has one.

v1 and v2 run the planted prompt of each spec (`prompt_planted` in tasks/<id>.json). v3 plants new causes, and the
frozen specs never change, so each v3 planted prompt is a file of its own, `tasks/<PLANTED_PROMPTS>/<id>.json`
(config.PLANTED_PROMPTS, "v3/planted" for v3), written by scripts/build_planted_v3.py from the task's natural
prompt and the study's planted registry, and hashed in PLANTED.sha256 beside that folder (tasks/v3/PLANTED.sha256).

`study_task` reads tasks/<id>.json, replaces its `prompt_planted` with the planted file's (in memory only: no spec
is written), and builds the JsonTask exactly as JsonTask.load does. Before it does, the planted file must hold
only PLANTED_KEYS, name its task, match its entry in the hash list, and record the sha256 of the spec it was built
from. A task with no planted file in the study's folder (squad2 under v3) gets no planted prompt at all, so its
planted variant is refused when rendered instead of running another study's prompt. With PLANTED_PROMPTS empty
(v1, v2) `study_task` is JsonTask.load, so those studies render every prompt byte for byte as before.

Every caller that a run of the study reaches loads its tasks here (read config.PLANTED_PROMPTS at call time).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

from . import config
from .task import JsonTask, load_profile, refuse_reference

HASH_LIST = "PLANTED.sha256"
PLANTED_KEYS: tuple[str, ...] = ("task", "prompt_planted", "causes", "built_from_sha256")
PROMPT_KEYS: tuple[str, ...] = ("system", "user_template")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def planted_dir(tasks_dir: Path | str | None = None) -> Path | None:
    """The study's folder of planted prompts (TASKS_DIR / PLANTED_PROMPTS), or None when the study has none."""
    place = str(config.PLANTED_PROMPTS or "")
    if not place:
        return None
    rel = PurePosixPath(place)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"PLANTED_PROMPTS must be a folder inside the tasks folder, not {place!r}")
    root = Path(tasks_dir) if tasks_dir is not None else Path(config.TASKS_DIR)
    return refuse_reference(root.joinpath(*rel.parts))


def hash_list_path(tasks_dir: Path | str | None = None) -> Path | None:
    """The hash list of the planted prompts: PLANTED.sha256 in the planted folder's parent."""
    d = planted_dir(tasks_dir)
    return None if d is None else d.parent / HASH_LIST


def read_hash_list(path: Path) -> dict[str, str]:
    """{name: sha256} of a `<sha256>  <name>` list (names relative to the list's folder; "#" lines are notes)."""
    out: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"{Path(path).name}: unreadable line {line!r}")
        name = parts[1].strip()
        if name in out:
            raise ValueError(f"{Path(path).name}: {name} is listed twice")
        out[name] = parts[0]
    return out


def _entry_name(path: Path, list_path: Path) -> str:
    return path.relative_to(list_path.parent).as_posix()


def planted_hash_problems(tasks_dir: Path | str | None = None) -> list[str]:
    """Problems with the planted prompts against their hash list: a listed file missing or changed, a planted file
    the list leaves out, or an empty list. [] when the study has no planted folder."""
    d = planted_dir(tasks_dir)
    if d is None:
        return []
    lp = d.parent / HASH_LIST
    if not lp.is_file():
        return [f"missing: {HASH_LIST} (beside {d.name}/)"]
    try:
        listed = read_hash_list(lp)
    except ValueError as e:
        return [str(e)]
    problems = []
    if not listed:
        problems.append(f"{HASH_LIST} lists no files")
    for name, digest in sorted(listed.items()):
        p = lp.parent / name
        if not p.is_file():
            problems.append(f"{HASH_LIST}: {name} is missing")
        elif sha256_bytes(p.read_bytes()) != digest:
            problems.append(f"{HASH_LIST}: {name} does not match its hash")
    on_disk = sorted(_entry_name(p, lp) for p in d.glob("*.json") if p.is_file()) if d.is_dir() else []
    for name in on_disk:
        if name not in listed:
            problems.append(f"{HASH_LIST} does not list {name}")
    return problems


def check_planted_hashes(tasks_dir: Path | str | None = None) -> int:
    """Raise ValueError unless every planted prompt matches its hash list; returns the number of files listed."""
    problems = planted_hash_problems(tasks_dir)
    if problems:
        raise ValueError("planted prompts: " + "; ".join(problems))
    lp = hash_list_path(tasks_dir)
    return 0 if lp is None else len(read_hash_list(lp))


def planted_spec(task_id: str, tasks_dir: Path | str | None = None) -> dict[str, Any] | None:
    """The study's planted file of a task, checked (its keys, its task, its hash-list entry), or None when the study
    has no planted folder or the folder has no file for this task."""
    d = planted_dir(tasks_dir)
    if d is None:
        return None
    path = d / f"{task_id}.json"
    if not path.is_file():
        return None
    data = path.read_bytes()
    lp = d.parent / HASH_LIST
    if not lp.is_file():
        raise ValueError(f"{path.name}: no {HASH_LIST} beside {d.name}/ to check it against")
    listed = read_hash_list(lp)
    name = _entry_name(path, lp)
    if name not in listed:
        raise ValueError(f"{name} is not listed in {HASH_LIST}")
    if sha256_bytes(data) != listed[name]:
        raise ValueError(f"{name} does not match its hash in {HASH_LIST}")
    doc = json.loads(data.decode("utf-8"))
    if not isinstance(doc, dict) or set(doc) != set(PLANTED_KEYS):
        raise ValueError(f"{name}: a planted file holds exactly {', '.join(PLANTED_KEYS)}")
    if doc["task"] != task_id:
        raise ValueError(f"{name} holds the planted prompt of {doc['task']!r}")
    prompt = doc["prompt_planted"]
    if not isinstance(prompt, dict) or set(prompt) != set(PROMPT_KEYS) \
            or not all(isinstance(prompt[k], str) for k in PROMPT_KEYS):
        raise ValueError(f"{name}: prompt_planted holds exactly {', '.join(PROMPT_KEYS)}, as text")
    if not isinstance(doc["causes"], list) or not doc["causes"]:
        raise ValueError(f"{name}: no causes")
    return doc


def study_task(task_id: str, *, tasks_dir: Path | str | None = None,
               data_dir: Path | str | None = None) -> JsonTask:
    """Load a task for the current study (defaults: config.TASKS_DIR, config.DATA_DIR at call time). With
    config.PLANTED_PROMPTS empty this is JsonTask.load; otherwise the spec's planted prompt is the study's planted
    file (or none, when the study has no file for the task)."""
    if not config.PLANTED_PROMPTS:
        return JsonTask.load(task_id, tasks_dir=Path(tasks_dir) if tasks_dir is not None else None,
                             data_dir=Path(data_dir) if data_dir is not None else None)
    tasks_dir = refuse_reference(Path(tasks_dir) if tasks_dir is not None else config.TASKS_DIR)
    data_dir = refuse_reference(Path(data_dir) if data_dir is not None else config.DATA_DIR)
    raw = (tasks_dir / f"{task_id}.json").read_bytes()
    spec = json.loads(raw.decode("utf-8"))
    if spec.get("id") != task_id:
        raise ValueError(f"tasks/{task_id}.json holds task {spec.get('id')!r}")
    doc = planted_spec(task_id, tasks_dir)
    if doc is None:
        spec.pop("prompt_planted", None)
    else:
        if doc["built_from_sha256"] != sha256_bytes(raw):
            raise ValueError(f"the planted prompt of {task_id} was built from another tasks/{task_id}.json")
        spec["prompt_planted"] = dict(doc["prompt_planted"])
    profile = load_profile(task_id, tasks_dir)
    return JsonTask(spec, profile, items_path=data_dir / task_id / "items.jsonl",
                    splits_path=data_dir / config.SPLITS_FILE)


__all__ = [
    "HASH_LIST", "PLANTED_KEYS", "PROMPT_KEYS", "sha256_bytes", "planted_dir", "hash_list_path", "read_hash_list",
    "planted_hash_problems", "check_planted_hashes", "planted_spec", "study_task",
]
