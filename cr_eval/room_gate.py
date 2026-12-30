"""The pre-registered room gate.

Before F3 the task model answers each task's room sample (config.ROOM_SAMPLE items, used for nothing else) with
the base prompt, and only that sample's gold is opened (reference kind "room"). A task's natural arm runs when its
base error is at least config.ROOM_GATE[task]: a share of items for squad2 and banking77 (an item is an error
unless every scored cell is right: squad2's answer is an exact match, banking77's intent is the gold label), a
share of cells for e2e and cord. A task below its gate keeps its planted arm and reports "no room at this model
size".

Units whose value is an Error (a failed call) say nothing about the prompt: they are left out of the share and
counted. A BadFormat value (an unparseable reply, a value without the field's form) is an error of the base
prompt and counts as one. The comparison is exact (fractions), so 4 errors of 40 items meet a 0.10 gate.

A task with no scored unit left (every call failed) is undecided, not "no room": `run_room_gate` refuses to
write a result with an undecided task, or with fewer tasks than the room opening released, since F3 freezes the
file and it is written once. Gold values no output can match (a label off the choice list, a number the profile
cannot read) are counted (`gold_unreadable`), so a gate that passes on them can be seen.

    uv run python scripts/score_all.py room-gate            # after scripts/open_reference.py room
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from checked_reasons import config
from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, Error, Outputs, Task, Value

from . import reference, score

RESULT_FORMAT = "checked-reasons/room-gate/1"
RESULT_FILE = "room_gate.json"          # in config.RESULTS_DIR; F3 hashes it
SPLIT = "room"
NOTE = ("A task whose base error is below its gate keeps its planted arm and reports no room at this model size; "
        "a backup task may be offered, never swapped in without the author's approval.")


def _by_item(outputs: Outputs | Mapping[str, Mapping[str, Value]]) -> dict[str, dict[str, Value]]:
    """{item: {field: value}} from Outputs keyed by (item, field), or from an item-keyed mapping."""
    out: dict[str, dict[str, Value]] = {}
    for k, v in outputs.items():
        if isinstance(k, tuple):
            out.setdefault(str(k[0]), {})[str(k[1])] = v
        else:
            out[str(k)] = dict(v)  # type: ignore[arg-type]
    return out


def gate_of(task_id: str) -> tuple[str, float]:
    """(unit, minimum error share) of a task's pre-registered gate."""
    try:
        unit, threshold = config.ROOM_GATE[task_id]
    except KeyError:
        raise KeyError(f"no pre-registered room gate for task {task_id!r}") from None
    if unit not in ("items", "cells"):
        raise ValueError(f"room gate unit must be items or cells, not {unit!r}")
    return unit, float(threshold)


def room_gate(task: Task, outputs: Outputs, gold: Mapping[str, Any]) -> dict[str, Any]:
    """{"unit", "errors", "n", "share", "threshold", "passes", "decided"} for one task, plus the call errors left
    out, the items with no scored cell, the BadFormat values counted, the gold values no output can match, and
    errors per field (cells) or the item F1 mean (squad2). "decided" is False when no unit is left to score.

    Every item of `outputs` needs a gold row; gold rows without outputs are ignored."""
    unit, threshold = gate_of(task.name)
    rows = _by_item(outputs)
    missing = [i for i in rows if i not in gold]
    if missing:
        raise KeyError(f"{task.name}: no gold for {len(missing)} items (first: {missing[0]})")
    errors = n = left_out = bad = no_cell = unreadable = 0
    per_field: dict[str, dict[str, int]] = {}
    f1: list[float] = []
    for item_id in sorted(rows):
        values, g = rows[item_id], gold[item_id]
        cells = score.score_cells(task, item_id, values, g)
        scored = {name: values.get(name, BadFormat("", "no value for this field")) for name in cells}
        bad += sum(isinstance(v, BadFormat) for v in scored.values())
        unreadable += sum(score.gold_unreadable(task, name, g) for name in cells)
        if score.is_squad_gold(g):
            f1.append(score.score_item(task, item_id, values, g))
        if not cells:
            no_cell += 1
            continue
        if unit == "items":
            if any(isinstance(v, Error) for v in scored.values()):
                left_out += 1
                continue
            n += 1
            errors += not all(cells.values())
        else:
            for name, right in cells.items():
                if isinstance(scored[name], Error):
                    left_out += 1
                    continue
                pf = per_field.setdefault(name, {"n": 0, "errors": 0})
                pf["n"] += 1
                pf["errors"] += not right
                n += 1
                errors += not right
    passes = n > 0 and Fraction(errors, n) >= Fraction(str(threshold))
    out: dict[str, Any] = {
        "task": task.name, "unit": unit, "errors": errors, "n": n,
        "share": (errors / n) if n else None, "threshold": threshold, "passes": bool(passes),
        "decided": n > 0, "items": len(rows), "call_errors_left_out": left_out, "items_without_scored_cell": no_cell,
        "bad_format": bad, "gold_unreadable": unreadable,
    }
    if unit == "cells":
        out["per_field"] = per_field
    if f1:
        out["mean_f1"] = sum(f1) / len(f1)
    return out


def pass_file(run_dir: Path, task_id: str) -> Path:
    """The room pass of one task as scripts/run_task_passes.py writes it."""
    return Path(run_dir) / "passes" / f"{task_id}.{SPLIT}.natural.v0.jsonl"


def read_pass(path: Path) -> dict[str, dict[str, Value]]:
    """{item: {field: value}} of a pass file (rows {"id", "values", ...})."""
    with open(path, encoding="utf-8") as f:
        return score.read_rows(json.loads(line) for line in f if line.strip())


def result_path() -> Path:
    return Path(config.RESULTS_DIR) / RESULT_FILE


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_room_gate(tasks: Sequence[str] | None = None, *, run_dir: Path | None = None, write: bool = True,
                  out_path: Path | None = None) -> dict[str, Any]:
    """The room gate of every task the room opening released, from the room passes it hashed.

    Refused unless the room opening exists, each pass file still has the sha256 the opening recorded, and its
    ids are exactly the task's room sample. Writes config.RESULTS_DIR / room_gate.json once (never overwritten:
    F3 freezes it) unless `write` is False; writing also needs every task the opening released and a decided gate
    for each (ValueError otherwise: nothing is written)."""
    marker = reference.read_marker("room")
    if marker is None:
        raise reference.NotOpened("the room sample is not opened: run scripts/open_reference.py room first")
    room = marker.get("room_run") or {}
    if run_dir is None:
        run_dir = Path(config.RUNS_DIR) / str(room.get("run") or SPLIT)
    released = sorted((marker.get("tasks") or {}))
    task_ids = list(tasks) if tasks else released
    if write and sorted(set(task_ids)) != released:
        raise ValueError(f"the room gate is written once for every released task ({', '.join(released)}), not "
                         f"for {', '.join(task_ids)}: compute a subset with write=False (--print-only)")
    results: dict[str, Any] = {}
    hashes: dict[str, str] = {}
    for t in task_ids:
        recorded = ((room.get("passes") or {}).get(t) or {}).get("sha256")
        path = pass_file(run_dir, t)
        if not path.is_file():
            raise FileNotFoundError(f"no room pass for {t}: {path.name}")
        digest = reference.sha256_file(path)
        if recorded != digest:
            raise reference.NotOpened(f"the room pass of {t} is not the one the room opening hashed")
        values = read_pass(path)
        ids = reference.opening_ids(t, "room")
        if set(values) != set(ids):
            raise ValueError(f"the room pass of {t} holds {len(values)} items, not the {len(ids)} of its room "
                             "sample")
        task = JsonTask.load(t)
        gold = reference.load_reference(t, ids, kind="room")
        outputs = {(i, f): v for i, row in values.items() for f, v in row.items()}
        results[t] = room_gate(task, outputs, gold)
        hashes[t] = digest
    doc = {
        "format": RESULT_FORMAT,
        "computed_at": _now(),
        "run": Path(run_dir).name,
        "opening": {"marker": reference.MARKERS["room"],
                    "sha256": reference.sha256_file(reference.marker_path("room"))},
        "passes": hashes,
        "gates": {t: {"unit": gate_of(t)[0], "threshold": gate_of(t)[1]} for t in task_ids},
        "tasks": results,
        "natural_arm": {t: r["passes"] for t, r in results.items()},
        "below_gate": sorted(t for t, r in results.items() if r["decided"] and not r["passes"]),
        "note": NOTE,
    }
    undecided = sorted(t for t, r in results.items() if not r["decided"])
    doc["undecided"] = undecided
    if write and undecided:
        raise ValueError(f"no scored unit left for {', '.join(undecided)} (every call failed): the gate is "
                         "undecided, so nothing is written")
    if write:
        target = Path(out_path) if out_path is not None else result_path()
        if target.exists():
            raise FileExistsError(f"{target.name} exists: the room gate is computed once")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    return doc


def natural_arm(task_id: str, path: Path | None = None) -> bool:
    """Whether a task's natural arm runs, from the written room gate result (KeyError when it has none)."""
    p = Path(path) if path is not None else result_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    return bool(data["natural_arm"][task_id])


__all__ = ["RESULT_FORMAT", "RESULT_FILE", "NOTE", "gate_of", "room_gate", "pass_file", "read_pass", "result_path",
           "run_room_gate", "natural_arm"]
