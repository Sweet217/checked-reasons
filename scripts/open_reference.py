"""The openings: the only way gold becomes readable, once per kind, after the checks that guard it.

    uv run python -I scripts/open_reference.py room [--run room]     # before F3: the room sample only
    uv run python -I scripts/open_reference.py dev                    # after the dev stage seal
    uv run python -I scripts/open_reference.py heldout                # after the held-out stage seal
    uv run python -I scripts/open_reference.py check KIND             # list what would refuse, write nothing
    uv run python -I scripts/open_reference.py status

Every opening refuses while:

* its marker already exists (an opening happens once);
* F1 is not frozen, or a reference file or data/splits.json differs from its F1 hash (the gold and the splits
  were fixed before any task-model call);
* a task with splits has no reference file, or config.REFERENCE_DIR and config.DATA_DIR are not the folders
  the freeze hashed.

Then, by kind:

* room: the room run (results/runs/<run>) holds every task's room pass, each with exactly the room sample's ids;
  if the run has a seal, it checks; F3 does not exist yet (the room gate result is one of F3's inputs). The marker
  records the sha256 of every room pass, so the room gate scores exactly the answers that existed before the gold
  was readable.
* dev: the dev stage seal (results/frozen/dev_seal.json) checks.
* heldout: the held-out stage seal checks and lists the pre-registered runs it expected (--allow-no-expect waives
  the list and says so in the marker).

The marker (reference/room_opened.json, dev_opened.json or opened.json) records, per task, the splits released,
the number of ids, the sha256 of the sorted id list and of the reference file, plus the freeze hashes and the
seal it rests on. cr_eval.reference refuses any read that does not match it.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config  # noqa: E402
from cr_eval import reference  # noqa: E402


def _script(name: str):
    """A sibling script loaded as a module by its path (never through sys.path)."""
    mod_name = f"cr_script_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


freeze = _script("freeze")
seal = _script("seal")

ROOM_RUN = "room"
F1_PREFIXES = ("reference/", "data/splits.json")


class OpeningError(Exception):
    """An opening is refused."""


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _root(root: Path | None) -> Path:
    return Path(root) if root is not None else Path(config.REFERENCE_DIR).resolve().parent


def _frozen(frozen_dir: Path | None) -> Path:
    return Path(frozen_dir) if frozen_dir is not None else Path(config.FROZEN_DIR)


def _runs(runs_dir: Path | None) -> Path:
    return Path(runs_dir) if runs_dir is not None else Path(config.RUNS_DIR)


def task_ids() -> list[str]:
    """The tasks that have splits in data/splits.json."""
    data = json.loads(reference.splits_path().read_text(encoding="utf-8"))
    return sorted((data.get("tasks") or {}))


def _common_problems(kind: str, root: Path, frozen_dir: Path) -> list[str]:
    problems: list[str] = []
    if reference.marker_path(kind).exists():
        problems.append(f"{reference.MARKERS[kind]} exists: the {kind} opening happened already")
    if Path(config.REFERENCE_DIR).resolve() != (root / "reference").resolve():
        problems.append("config.REFERENCE_DIR is not the reference folder of the frozen tree")
    if Path(config.DATA_DIR).resolve() != (root / "data").resolve():
        problems.append("config.DATA_DIR is not the data folder of the frozen tree")
    if not reference.splits_path().is_file():
        problems.append("data/splits.json does not exist")
        return problems
    if not (frozen_dir / "F1.json").is_file():
        problems.append("F1 is not frozen: gold opens only after the task layer is")
    else:
        problems += [f"F1: {p}" for p in freeze.check("F1", root=root, frozen_dir=frozen_dir, prefixes=F1_PREFIXES)]
    for t in task_ids():
        if not reference.reference_path(t).is_file():
            problems.append(f"{t}: no reference file")
        try:
            if not reference.opening_ids(t, kind):
                problems.append(f"{t}: the {kind} opening would release no id")
        except KeyError as e:
            problems.append(str(e).strip("'\""))
    return problems


def _room_problems(run: str, runs_dir: Path, frozen_dir: Path, call_log: Path | None) -> list[str]:
    problems: list[str] = []
    if (frozen_dir / "F3.json").is_file():
        problems.append("F3 exists: the room gate is an input of F3, so the room sample opens before it")
    run_dir = runs_dir / run
    if not run_dir.is_dir():
        return problems + [f"no room run folder results/runs/{run}"]
    if (run_dir / seal.SEAL_FILE).is_file():
        problems += seal.verify_run(run_dir, call_log=call_log)
    from cr_eval import room_gate
    for t in task_ids():
        path = room_gate.pass_file(run_dir, t)
        if not path.is_file():
            problems.append(f"{t}: no room pass ({path.name})")
            continue
        try:
            values = room_gate.read_pass(path)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            problems.append(f"{t}: the room pass cannot be read ({e})")
            continue
        ids = set(reference.opening_ids(t, "room"))
        if set(values) != ids:
            problems.append(f"{t}: the room pass holds {len(values)} items, not exactly the {len(ids)} room ids")
    return problems


def _stage_problems(stage: str, runs_dir: Path, frozen_dir: Path, call_log: Path | None,
                    allow_no_expect: bool) -> list[str]:
    problems = [f"{stage} seal: {p}" for p in seal.verify_stage(stage, runs_dir=runs_dir, frozen_dir=frozen_dir,
                                                                  call_log=call_log)]
    if stage == "heldout" and not problems and not allow_no_expect:
        data = json.loads(seal.stage_path(stage, frozen_dir).read_text(encoding="utf-8"))
        if not data.get("expected"):
            problems.append("the held-out seal lists no expected runs: seal it with --expect (the pre-registered "
                            "queue) or open with --allow-no-expect")
    return problems


def problems_for(kind: str, *, run: str = ROOM_RUN, root: Path | None = None, frozen_dir: Path | None = None,
                 runs_dir: Path | None = None, call_log: Path | None = None,
                 allow_no_expect: bool = False) -> list[str]:
    """Everything that refuses the opening of `kind` now (an empty list: it may open)."""
    if kind not in reference.KINDS:
        raise OpeningError(f"unknown opening {kind!r} (one of {', '.join(reference.KINDS)})")
    root, frozen_dir, runs_dir = _root(root), _frozen(frozen_dir), _runs(runs_dir)
    problems = _common_problems(kind, root, frozen_dir)
    if not reference.splits_path().is_file():
        return problems
    if kind == "room":
        problems += _room_problems(run, runs_dir, frozen_dir, call_log)
    else:
        problems += _stage_problems(kind, runs_dir, frozen_dir, call_log, allow_no_expect)
    return problems


def open_kind(kind: str, *, run: str = ROOM_RUN, root: Path | None = None, frozen_dir: Path | None = None,
              runs_dir: Path | None = None, call_log: Path | None = None,
              allow_no_expect: bool = False) -> dict[str, Any]:
    """Write the marker of one opening after every check passes; returns the marker."""
    problems = problems_for(kind, run=run, root=root, frozen_dir=frozen_dir, runs_dir=runs_dir, call_log=call_log,
                            allow_no_expect=allow_no_expect)
    if problems:
        raise OpeningError("refused:\n  " + "\n  ".join(problems))
    frozen_dir, runs_dir = _frozen(frozen_dir), _runs(runs_dir)
    tasks: dict[str, Any] = {}
    for t in task_ids():
        ids = reference.opening_ids(t, kind)
        tasks[t] = {"splits": list(reference.SPLITS_OF[kind]), "ids": len(ids), "ids_sha256": reference.ids_sha256(ids),
                    "reference_sha256": reference.sha256_file(reference.reference_path(t))}
    marker: dict[str, Any] = {
        "format": reference.MARKER_FORMAT,
        "kind": kind,
        "opened_at": now_utc(),
        "tasks": tasks,
        "freezes": seal.freeze_hashes(frozen_dir),
        "checks": ["written once", "F1 reference and splits hashes", "reference files present"],
    }
    if kind == "room":
        from cr_eval import room_gate
        run_dir = runs_dir / run
        sealed = run_dir / seal.SEAL_FILE
        marker["room_run"] = {
            "run": run,
            "passes": {t: {"file": room_gate.pass_file(run_dir, t).relative_to(run_dir).as_posix(),
                           "sha256": reference.sha256_file(room_gate.pass_file(run_dir, t))} for t in task_ids()},
            "seal_sha256": reference.sha256_file(sealed) if sealed.is_file() else None,
        }
        marker["checks"] += ["room passes hold exactly the room ids", "F3 not yet written"]
    else:
        sp = seal.stage_path(kind, frozen_dir)
        marker["stage_seal"] = {"file": sp.name, "sha256": reference.sha256_file(sp)}
        marker["checks"] += [f"{kind} stage seal verifies"]
        if kind == "heldout":
            marker["allow_no_expect"] = bool(allow_no_expect)
    target = reference.marker_path(kind)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(marker, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return marker


def status() -> dict[str, Any]:
    """Which openings happened, and when."""
    out: dict[str, Any] = {}
    for kind in reference.KINDS:
        m = reference.read_marker(kind)
        out[kind] = {"opened": m is not None, "opened_at": (m or {}).get("opened_at"),
                     "marker": reference.MARKERS[kind]}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Open gold once per kind, after its checks.")
    ap.add_argument("command", help="room, dev, heldout, check or status")
    ap.add_argument("kind", nargs="?", help="check: the opening to check")
    ap.add_argument("--run", default=ROOM_RUN, help="room: the run folder holding the room passes")
    ap.add_argument("--call-log", type=Path, default=None)
    ap.add_argument("--allow-no-expect", action="store_true",
                    help="heldout: open although the stage seal lists no expected runs (recorded)")
    a = ap.parse_args(argv)
    try:
        if a.command == "status":
            print(json.dumps(status(), indent=1))
            return 0
        if a.command == "check":
            if a.kind not in reference.KINDS:
                print(f"check needs one of {', '.join(reference.KINDS)}", file=sys.stderr)
                return 2
            problems = problems_for(a.kind, run=a.run, call_log=a.call_log, allow_no_expect=a.allow_no_expect)
            print("\n".join(problems) if problems else f"{a.kind}: no problem; it may open")
            return 1 if problems else 0
        if a.command in reference.KINDS:
            marker = open_kind(a.command, run=a.run, call_log=a.call_log, allow_no_expect=a.allow_no_expect)
            print(f"{a.command} opened: {reference.MARKERS[a.command]} "
                  f"({sum(t['ids'] for t in marker['tasks'].values())} ids over {len(marker['tasks'])} tasks)")
            return 0
    except OpeningError as e:
        print(str(e), file=sys.stderr)
        return 1
    print(f"unknown command {a.command!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
