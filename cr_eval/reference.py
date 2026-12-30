"""Gold, behind the openings.

`reference/<task>/reference.jsonl` holds the (id, gold) rows the build scripts wrote. This module is the only
reader of those files. Gold is released per opening, and only for the ids of that opening:

| kind    | marker (in config.REFERENCE_DIR) | ids it releases (data/splits.json)  | written after                   |
|---------|----------------------------------|-------------------------------------|---------------------------------|
| room    | room_opened.json                 | each task's room sample             | the room passes are hashed      |
| dev     | dev_opened.json                  | each task's folds 1, 2 and 3        | the dev stage seal checks       |
| heldout | opened.json                      | each task's held-out split          | the held-out stage seal checks  |

The markers are written by scripts/open_reference.py, once each, after its checks. A marker records, per task,
the sha256 of the reference file and of the sorted id list it released, so a reference file or a split edited
after the opening is refused here as well. Ids outside the opening (the smoke split, another opening's ids, an id
in no split) are always refused: opening the room sample never opens a fold.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from checked_reasons import config

KINDS: tuple[str, ...] = ("room", "dev", "heldout")
MARKERS: dict[str, str] = {"room": "room_opened.json", "dev": "dev_opened.json", "heldout": "opened.json"}
SPLITS_OF: dict[str, tuple[str, ...]] = {"room": ("room",), "dev": ("fold1", "fold2", "fold3"),
                                         "heldout": ("heldout",)}
MARKER_FORMAT = "checked-reasons/opening/1"


class NotOpened(PermissionError):
    """Raised when gold is asked for before its opening, or for ids the opening did not release."""


def _kind(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"unknown opening {kind!r} (one of {', '.join(KINDS)})")
    return kind


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    """sha256 of the sorted ids, one per line (how a marker records the ids it released)."""
    return hashlib.sha256("\n".join(sorted(set(map(str, ids)))).encode("utf-8")).hexdigest()


def marker_path(kind: str) -> Path:
    return Path(config.REFERENCE_DIR) / MARKERS[_kind(kind)]


def reference_path(task_id: str) -> Path:
    """reference/<task>/reference.jsonl under config.REFERENCE_DIR (read at call time)."""
    if not task_id or "/" in task_id or task_id.startswith("."):
        raise ValueError(f"not a task id: {task_id!r}")
    return Path(config.REFERENCE_DIR) / task_id / "reference.jsonl"


def splits_path() -> Path:
    return Path(config.DATA_DIR) / "splits.json"


def read_marker(kind: str) -> dict[str, Any] | None:
    """The marker of an opening, or None when it does not exist or is not a marker of that kind."""
    p = marker_path(kind)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("kind") != kind or data.get("format") != MARKER_FORMAT:
        return None
    return data


def opened(kind: str) -> bool:
    """Whether the opening of `kind` ("heldout", "dev", "room") has happened (its marker exists and reads)."""
    return read_marker(kind) is not None


def opening_ids(task_id: str, kind: str, *, path: Path | None = None) -> list[str]:
    """The ids an opening of `kind` releases for one task, from data/splits.json, in split order."""
    p = Path(path) if path is not None else splits_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    entry = ((data.get("tasks") or {}).get(task_id) or {}).get("splits") or {}
    out: list[str] = []
    for name in SPLITS_OF[_kind(kind)]:
        if name not in entry:
            raise KeyError(f"data/splits.json has no split {name!r} for task {task_id!r}")
        out += [str(i) for i in entry[name]]
    return out


def load_reference(task_id: str, ids: Iterable[str], *, kind: str) -> dict[str, Any]:
    """Gold of the given ids, {id: gold}. Refused (NotOpened) before the opening of `kind`, for any id that the
    opening did not release, and when the reference file or the released id list changed after the opening.
    KeyError when an id has no reference row."""
    _kind(kind)
    marker = read_marker(kind)
    if marker is None:
        raise NotOpened(f"{kind} gold is not opened ({MARKERS[kind]} does not exist): seal the runs, then run "
                        f"scripts/open_reference.py {kind}")
    rec = (marker.get("tasks") or {}).get(task_id)
    if rec is None:
        raise NotOpened(f"the {kind} opening did not release task {task_id!r}")
    allowed = opening_ids(task_id, kind)
    if ids_sha256(allowed) != rec.get("ids_sha256"):
        raise NotOpened(f"the {kind} ids of {task_id} in data/splits.json differ from the ones released")
    wanted = list(dict.fromkeys(str(i) for i in ids))
    released = set(allowed)
    outside = [i for i in wanted if i not in released]
    if outside:
        raise NotOpened(f"{len(outside)} of the requested {task_id} ids are not in the {kind} opening "
                        f"(first: {outside[0]})")
    path = reference_path(task_id)
    if sha256_file(path) != rec.get("reference_sha256"):
        raise NotOpened(f"{path.name} of {task_id} changed after the {kind} opening")
    want = set(wanted)
    gold: dict[str, Any] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("id") in want:
                if row["id"] in gold:
                    raise ValueError(f"{task_id}: id {row['id']} appears twice in the reference")
                gold[row["id"]] = row["gold"]
    absent = [i for i in wanted if i not in gold]
    if absent:
        raise KeyError(f"{task_id}: no reference row for {len(absent)} ids (first: {absent[0]})")
    return {i: gold[i] for i in wanted}


def load_opening(task_id: str, kind: str) -> dict[str, Any]:
    """Gold of every id an opening released for one task."""
    return load_reference(task_id, opening_ids(task_id, kind), kind=kind)


__all__ = [
    "KINDS", "MARKERS", "SPLITS_OF", "MARKER_FORMAT", "NotOpened", "sha256_file", "ids_sha256", "marker_path",
    "reference_path", "splits_path", "read_marker", "opened", "opening_ids", "load_reference", "load_opening",
]
