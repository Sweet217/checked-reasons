"""Gold, behind the openings.

`reference/<task>/reference.jsonl` holds the (id, gold) rows the build scripts wrote. This module is the only
reader of those files. Gold is released per opening, and only for the ids of that opening:

| kind    | marker (in marker_dir()) | ids it releases (the study's splits file)  | written after                  |
|---------|--------------------------|--------------------------------------------|--------------------------------|
| room    | room_opened.json         | each task's room sample (v1 only)          | the room passes are hashed     |
| dev     | dev_opened.json          | each task's folds (v1: 1, 2, 3; v2: 1, 2)  | the dev stage seal checks      |
| heldout | opened.json              | each task's held-out split                 | the held-out stage seal checks |

The gold files are shared by the studies; the markers and the splits are not. The current study (config.STUDY)
names its openings and the splits each releases (config.OPENINGS), its splits file (config.SPLITS_FILE in
config.DATA_DIR) and its markers' folder (config.MARKER_SUBDIR in config.REFERENCE_DIR: reference/ for v1,
reference/v2/ for v2). So v2's gold opens only after v2's own marker exists, and only for v2's ids: v1's markers
open nothing in v2, and an opening that is not one of the study's (room in v2) is an error.

The markers are written by scripts/open_reference.py, once each, after its checks. A marker records, per task,
the sha256 of the reference file and of the sorted id list it released, so a reference file or a split edited
after the opening is refused here as well; it also records its study, and a marker of another study is not read.
Ids outside the opening (the smoke split, another opening's ids, an id in no split) are always refused: opening
the room sample never opens a fold.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from checked_reasons import config

KINDS: tuple[str, ...] = ("room", "dev", "heldout")       # every kind of opening; a study has some (kinds())
MARKERS: dict[str, str] = {"room": "room_opened.json", "dev": "dev_opened.json", "heldout": "opened.json"}
MARKER_FORMAT = "checked-reasons/opening/1"


class NotOpened(PermissionError):
    """Raised when gold is asked for before its opening, or for ids the opening did not release."""


def kinds() -> tuple[str, ...]:
    """The current study's openings, in KINDS order (v1: room, dev, heldout; v2: dev, heldout)."""
    return tuple(k for k in KINDS if k in config.OPENINGS)


def _kind(kind: str) -> str:
    if kind not in kinds():
        raise ValueError(f"unknown opening {kind!r} (study {config.STUDY}: one of {', '.join(kinds())})")
    return kind


def splits_of(kind: str) -> tuple[str, ...]:
    """The splits an opening of `kind` releases in the current study (config.OPENINGS)."""
    return tuple(config.OPENINGS[_kind(kind)])


def _shown(path: Path) -> str:
    """A marker's path as a message names it: relative to the reference folder's parent when it can be."""
    try:
        return Path(path).relative_to(Path(config.REFERENCE_DIR).parent).as_posix()
    except ValueError:
        return Path(path).name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids: Iterable[str]) -> str:
    """sha256 of the sorted ids, one per line (how a marker records the ids it released)."""
    return hashlib.sha256("\n".join(sorted(set(map(str, ids)))).encode("utf-8")).hexdigest()


def marker_dir() -> Path:
    """The current study's folder of opening markers (config.MARKER_SUBDIR in config.REFERENCE_DIR)."""
    return Path(config.REFERENCE_DIR) / config.MARKER_SUBDIR


def marker_path(kind: str) -> Path:
    return marker_dir() / MARKERS[_kind(kind)]


def reference_path(task_id: str) -> Path:
    """reference/<task>/reference.jsonl under config.REFERENCE_DIR (read at call time)."""
    if not task_id or "/" in task_id or task_id.startswith("."):
        raise ValueError(f"not a task id: {task_id!r}")
    return Path(config.REFERENCE_DIR) / task_id / "reference.jsonl"


def splits_path() -> Path:
    """The current study's splits file (config.SPLITS_FILE in config.DATA_DIR)."""
    return config.splits_path()


def read_marker(kind: str) -> dict[str, Any] | None:
    """The marker of an opening, or None when it does not exist or is not a marker of that kind and study (a marker
    without a study is v1's: v1 wrote none)."""
    p = marker_path(kind)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("kind") != kind or data.get("format") != MARKER_FORMAT:
        return None
    if data.get("study", "v1") != config.STUDY:
        return None
    return data


def opened(kind: str) -> bool:
    """Whether the opening of `kind` ("heldout", "dev", "room") has happened (its marker exists and reads)."""
    return read_marker(kind) is not None


def opening_ids(task_id: str, kind: str, *, path: Path | None = None) -> list[str]:
    """The ids an opening of `kind` releases for one task, from the study's splits file, in split order."""
    p = Path(path) if path is not None else splits_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    entry = ((data.get("tasks") or {}).get(task_id) or {}).get("splits") or {}
    out: list[str] = []
    for name in splits_of(kind):
        if name not in entry:
            raise KeyError(f"{p.name} has no split {name!r} for task {task_id!r}")
        out += [str(i) for i in entry[name]]
    return out


def load_reference(task_id: str, ids: Iterable[str], *, kind: str) -> dict[str, Any]:
    """Gold of the given ids, {id: gold}. Refused (NotOpened) before the opening of `kind`, for any id that the
    opening did not release, and when the reference file or the released id list changed after the opening.
    KeyError when an id has no reference row."""
    _kind(kind)
    marker = read_marker(kind)
    if marker is None:
        raise NotOpened(f"{kind} gold of study {config.STUDY} is not opened ({_shown(marker_path(kind))} does not "
                        f"exist): seal the runs, then run scripts/open_reference.py {kind}")
    rec = (marker.get("tasks") or {}).get(task_id)
    if rec is None:
        raise NotOpened(f"the {kind} opening did not release task {task_id!r}")
    allowed = opening_ids(task_id, kind)
    if ids_sha256(allowed) != rec.get("ids_sha256"):
        raise NotOpened(f"the {kind} ids of {task_id} in {splits_path().name} differ from the ones released")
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
    "KINDS", "MARKERS", "MARKER_FORMAT", "NotOpened", "kinds", "splits_of", "sha256_file", "ids_sha256", "marker_dir",
    "marker_path", "reference_path", "splits_path", "read_marker", "opened", "opening_ids", "load_reference",
    "load_opening",
]
