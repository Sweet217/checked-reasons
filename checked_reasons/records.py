"""Decision records and the worklist.

Decision records (types.Decision, one per staged output that was FLAG or changed) go to `decisions_roundN.jsonl`,
worklist entries (types.WorkItem) to `worklist.jsonl`, both as one JSON object per line via types.to_jsonable.
Files are appended, never rewritten: a run that resumes adds lines after the ones already there. The one
exception is a last line an interrupted write cut short: before the next append it is completed with its newline
when it is a whole JSON object, and cut off otherwise (read_jsonl skips such a line, so nothing readable is lost),
since a new line written after it would join it and make the file unreadable.

Values keep their type through the file: an Error is written as {"error": text}, a BadFormat as
{"bad_format": text, "witness": ...}, a list as a JSON list (types.encode_value), and read back with
types.decode_value, so a record read from disk equals the record written.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any, Iterable

from .types import WORK_KINDS, Decision, WorkItem, decode_value, to_jsonable

_DECISION_FIELDS = {f.name for f in dataclasses.fields(Decision)}
_WORK_FIELDS = {f.name for f in dataclasses.fields(WorkItem)}
_VALUE_FIELDS = ("old_value", "new_value")


def _end_on_a_line(path: Path) -> None:
    """Make a file that does not end with a newline end on a line boundary: a last line that is a whole JSON
    object gets its newline, a torn one is cut off."""
    if not path.exists():
        return
    with open(path, "rb+") as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        if size == 0:
            return
        f.seek(size - 1)
        if f.read(1) == b"\n":
            return
        f.seek(0)
        data = f.read()
        start = data.rfind(b"\n") + 1
        try:
            whole = isinstance(json.loads(data[start:].decode("utf-8")), dict)
        except (UnicodeDecodeError, json.JSONDecodeError):
            whole = False
        if whole:
            f.seek(size)
            f.write(b"\n")
        else:
            f.truncate(start)


def append_jsonl(path: Path, rows: Iterable[Any]) -> int:
    """Append rows (dataclasses or dicts) as JSON lines; returns the number written."""
    path = Path(path)
    lines = [json.dumps(to_jsonable(row), ensure_ascii=False, sort_keys=False) + "\n" for row in rows]
    if not lines:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    _end_on_a_line(path)
    with open(path, "a", encoding="utf-8") as f:
        f.writelines(lines)
    return len(lines)


def read_jsonl(path: Path) -> list[dict]:
    """Every JSON object of a JSON-lines file, in order ([] when the file does not exist). Blank lines are
    skipped. A last line cut short by an interrupted write (no newline at the end, not valid JSON) is skipped;
    any other bad line is an error naming its line number."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    out: list[dict] = []
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            torn = n == len(lines) and not text.endswith("\n")
            if torn:
                break
            raise ValueError(f"{path}: line {n} is not JSON ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}: line {n} is not a JSON object")
        out.append(row)
    return out


def write_decisions(path: Path, decisions: Iterable[Decision]) -> int:
    """Append decision records; returns the number written."""
    rows = list(decisions)
    for d in rows:
        if not isinstance(d, Decision):
            raise TypeError(f"not a Decision: {d!r}")
    return append_jsonl(path, rows)


def decision_from_dict(data: dict) -> Decision:
    """A Decision from its JSON form (unknown keys are ignored, so older readers accept newer records)."""
    kwargs = {k: v for k, v in data.items() if k in _DECISION_FIELDS}
    for name in _VALUE_FIELDS:
        if name in kwargs:
            kwargs[name] = decode_value(kwargs[name])
    kwargs["call_ids"] = list(kwargs.get("call_ids") or [])
    return Decision(**kwargs)


def read_decisions(path: Path) -> list[Decision]:
    """Every decision record of a file, in order."""
    return [decision_from_dict(row) for row in read_jsonl(path)]


def work_item_from_dict(data: dict) -> WorkItem:
    return WorkItem(**{k: v for k, v in data.items() if k in _WORK_FIELDS})


class Worklist:
    """What the method recorded and did not act on, for a person.

    Kinds (types.WORK_KINDS): needs_emptying, persists_under_rule, below_min_support, unchecked, refused.
    `write()` appends only the entries added since the last write, so calling it after every round never
    duplicates a line.
    """

    def __init__(self) -> None:
        self._entries: list[WorkItem] = []
        self._written = 0

    def add(self, entry: WorkItem) -> None:
        if not isinstance(entry, WorkItem):
            raise TypeError(f"not a WorkItem: {entry!r}")
        if entry.kind not in WORK_KINDS:
            raise ValueError(f"unknown worklist kind {entry.kind!r}; expected one of {WORK_KINDS}")
        self._entries.append(entry)

    def extend(self, entries: Iterable[WorkItem]) -> None:
        for entry in entries:
            self.add(entry)

    @property
    def entries(self) -> list[WorkItem]:
        return list(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    def counts(self) -> dict[str, int]:
        """Entries per kind (every kind listed, zero included)."""
        out = {k: 0 for k in WORK_KINDS}
        for e in self._entries:
            out[e.kind] += 1
        return out

    def write(self, path: Path) -> int:
        """Append the entries not written yet; returns the number written."""
        n = append_jsonl(path, self._entries[self._written:])
        self._written = len(self._entries)
        return n

    @classmethod
    def load(cls, path: Path) -> "Worklist":
        """A worklist holding the entries of a file, all counted as written (a resumed run appends after them)."""
        wl = cls()
        wl.extend(work_item_from_dict(row) for row in read_jsonl(path))
        wl._written = len(wl._entries)
        return wl


__all__ = [
    "Worklist", "append_jsonl", "decision_from_dict", "read_decisions", "read_jsonl", "work_item_from_dict",
    "write_decisions",
]
