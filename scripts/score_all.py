"""Scoring after the openings: the room gate, per-condition scores, paired comparisons, the flag audit, and the
planted-cause judgments. Every gold read goes through cr_eval.reference, which refuses before its opening, so
nothing here can score a run whose gold is still closed. Results go to the study's results folder (config.STUDY:
results/ for v1, results/v2/ for v2), under scores/ (v1's room gate to results/room_gate.json, which F3 freezes; v2
has no room opening, so its --kind is dev or heldout).

    uv run python -I scripts/score_all.py room-gate [--run room] [--tasks squad2 e2e ...]
    uv run python -I scripts/score_all.py score --task e2e --kind heldout FILE [--label NAME]
    uv run python -I scripts/score_all.py compare --task e2e --kind heldout --base FILE --other FILE [--other FILE]
    uv run python -I scripts/score_all.py audit RUN_DIR [--task e2e] [--resamples N]
    uv run python -I scripts/score_all.py planted RUN_DIR [RUN_DIR ...] [--cause ID]

FILE is a JSON-lines file of {"id", "values"} rows (a pass file of scripts/run_task_passes.py) or of
{"key": "item::field", "value"} rows (the outputs_heldout.jsonl that scripts/run_night.py writes in each held-out
run folder); cr_eval.score.read_rows reads both. `compare` treats each --other file as one fold of the same
condition: it reports each fold against the base, and with two or more, the pooled per-item mean difference.
Fold files often share a file name (one per run folder), so each fold is reported under its run folder and file
name; the same file given twice is refused. Without --label, a result is named after its file, or after its run
folder for an outputs_heldout.jsonl (every held-out run has one), so one held-out score never replaces another.
`planted` reads each run's task and condition from manifest.json (a loop run) or reflect.json and the prompt
files (a REFLECT or ORACLE run, which writes no manifest).

Every task is loaded through studytask.study_task, so a study with planted prompts of its own (v3) scores with the
spec it ran (the scorer reads the spec's fields, which the planted file never changes).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, studytask  # noqa: E402
from cr_eval import audit, planted, reference, room_gate, score, stats  # noqa: E402


HELDOUT_OUTPUTS = "outputs_heldout.jsonl"      # the outputs file of every held-out run folder (run_night)


def scores_dir() -> Path:
    return Path(config.RESULTS_DIR) / "scores"


def default_name(path: Path) -> str:
    """The name of a result without --label: the file's stem, or its run folder's name for a held-out outputs
    file, whose name every held-out run shares."""
    path = Path(path)
    return path.parent.name if path.name == HELDOUT_OUTPUTS and path.parent.name else path.stem


def write_json(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_outputs(path: Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return score.read_rows(json.loads(line) for line in f if line.strip())


def score_file(task_id: str, kind: str, path: Path) -> dict[str, Any]:
    """score.score_run of one outputs file against the opened gold of its ids."""
    task = studytask.study_task(task_id)
    outputs = read_outputs(path)
    gold = reference.load_reference(task_id, outputs, kind=kind)
    items = None
    if task_id == "banking77":
        items = {i: task.item(i) for i in outputs}
    res = score.score_run(task, outputs, gold, items=items)
    res.update({"kind": kind, "file": Path(path).name, "file_sha256": reference.sha256_file(Path(path))})
    return res


def fold_label(path: Path, others: Sequence[Path]) -> str:
    """A fold's name in a comparison: its file name, or, when another fold file has the same name (one pass file
    per run folder), the shortest tail of its path that no other fold shares ("<run>/passes/<file>")."""
    names = [Path(p).name for p in others]
    if names.count(Path(path).name) == 1:
        return Path(path).name
    full = [Path(p).resolve().parts for p in others]
    mine = Path(path).resolve().parts
    for depth in range(2, len(mine) + 1):
        if len({q[-depth:] for q in full}) == len(full):
            return "/".join(mine[-depth:])
    return Path(path).resolve().as_posix()


def compare_files(task_id: str, kind: str, base: Path, others: Sequence[Path], *, field: str | None = None,
                  resamples: int | None = None) -> dict[str, Any]:
    """Each other file against the base, item by item (item scores, or one field's scores with `field`), and the
    pooled per-item mean difference over the other files when there are two or more."""
    task = studytask.study_task(task_id)

    def item_scores(path: Path) -> dict[str, float]:
        outputs = read_outputs(path)
        gold = reference.load_reference(task_id, outputs, kind=kind)
        if field:
            return score.field_scores(task, outputs, gold, field)
        return {i: score.score_item(task, i, outputs[i], gold[i]) for i in outputs}

    resolved = [Path(p).resolve() for p in others]
    if len(set(resolved)) != len(resolved):
        raise ValueError("the same file is given twice as --other: each fold needs its own outputs")
    base_scores = item_scores(base)
    folds: dict[str, Any] = {}
    diffs: dict[str, dict[str, float]] = {}
    for p in others:
        other = item_scores(p)
        label = fold_label(Path(p), others)
        folds[label] = stats.paired_summary(base_scores, other, resamples=resamples)
        diffs[label] = stats.paired(base_scores, other)["diffs"]
    out: dict[str, Any] = {"task": task_id, "kind": kind, "field": field, "base": Path(base).name, "folds": folds}
    if len(others) >= 2:
        pooled = stats.pool_folds(diffs)
        mean, low, high = stats.bootstrap_mean(list(pooled.values()), resamples=resamples)
        out["pooled"] = {"n": len(pooled), "mean_diff": mean, "low": low, "high": high,
                         "helps": stats.claim_helps(low, [f["mean_diff"] for f in folds.values()])}
    return out


def audit_run(run_dir: Path, task_id: str | None = None, *, resamples: int | None = None) -> dict[str, Any]:
    """Flag precision, the funnel and the dev accounting of one dev run (dev gold, after the dev opening)."""
    mp = Path(run_dir) / "manifest.json"
    manifest = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {}
    name = task_id or manifest.get("task")      # audit.task_of's rule: --task, else the manifest's task
    task = audit.task_of(run_dir, studytask.study_task(str(name)) if name else None)
    ids = {str(i) for i in manifest.get("items") or []}           # the fold's items (decisions may name any)
    ids |= {r["item_id"] for r in audit.critique_rows(run_dir, 1)}
    gold = reference.load_reference(task.name, sorted(ids), kind="dev")
    return {"flag_precision": audit.flag_precision(run_dir, gold, task=task, resamples=resamples),
            "funnel": audit.funnel(run_dir, gold, task=task),
            "dev_accounting": audit.dev_accounting(run_dir, gold, task=task)}


def judge_runs(run_dirs: Sequence[Path], cause: str | None = None) -> list[dict[str, Any]]:
    """The automatic judgment of every active cause of each run's task (or of one cause). A run whose task and
    condition cannot be read is refused rather than judged as having nothing to find."""
    planted.REGISTRY_FILE = config.PLANTED_REGISTRY     # the study's registry (v3: tasks/v3/), as make_figdata does
    reg = planted.load_registry()
    out = []
    for rd in run_dirs:
        info = planted.run_info(Path(rd))
        if not info["condition"]:
            raise ValueError(f"{Path(rd).name}: no manifest.json, reflect.json or prompt file names its condition")
        if cause:
            causes = [planted.cause_of(cause, reg)]
        else:
            if not info["task"]:
                raise ValueError(f"{Path(rd).name}: its artifacts name no task; pass --cause")
            causes = planted.causes_of_task(info["task"], reg)
            if not causes:
                raise ValueError(f"{Path(rd).name}: task {info['task']!r} has no active planted cause")
        out += [planted.judge_run(Path(rd), c, registry=reg, condition=info["condition"]) for c in causes]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score after the openings.")
    sub = ap.add_subparsers(dest="command", required=True)

    g = sub.add_parser("room-gate", help="the pre-registered room gate (writes results/room_gate.json once)")
    g.add_argument("--run", default=None, help="the room run folder name (default: the one the opening hashed)")
    g.add_argument("--tasks", nargs="*", default=None)
    g.add_argument("--print-only", action="store_true", help="compute and print, write nothing")

    s = sub.add_parser("score", help="score one outputs file")
    s.add_argument("file", type=Path)
    s.add_argument("--task", required=True)
    s.add_argument("--kind", required=True, choices=reference.kinds())
    s.add_argument("--label", default=None)

    c = sub.add_parser("compare", help="paired comparison against a base")
    c.add_argument("--task", required=True)
    c.add_argument("--kind", required=True, choices=reference.kinds())
    c.add_argument("--base", type=Path, required=True)
    c.add_argument("--other", type=Path, action="append", required=True)
    c.add_argument("--field", default=None, help="compare one field's scores (a planted cause's field)")
    c.add_argument("--label", default=None)
    c.add_argument("--resamples", type=int, default=None)

    a = sub.add_parser("audit", help="flag precision, funnel and dev accounting of a dev run")
    a.add_argument("run_dir", type=Path)
    a.add_argument("--task", default=None)
    a.add_argument("--resamples", type=int, default=None)

    p = sub.add_parser("planted", help="automatic planted-cause judgments (no gold)")
    p.add_argument("run_dirs", type=Path, nargs="+")
    p.add_argument("--cause", default=None)

    args = ap.parse_args(argv)
    try:
        if args.command == "room-gate":
            run_dir = Path(config.RUNS_DIR) / args.run if args.run else None
            doc = room_gate.run_room_gate(args.tasks, run_dir=run_dir, write=not args.print_only)
            for t, r in doc["tasks"].items():
                share = "n/a" if r["share"] is None else f"{r['share']:.3f}"
                print(f"{t}: {r['errors']} of {r['n']} {r['unit']} wrong ({share}; gate {r['threshold']}): "
                      f"{'natural arm runs' if r['passes'] else 'no room at this model size'}")
            if not args.print_only:
                print(f"written: {room_gate.result_path()}")
            return 0
        if args.command == "score":
            res = score_file(args.task, args.kind, args.file)
            path = write_json(scores_dir() / f"{args.label or default_name(args.file)}.json", res)
            print(f"{args.task} {args.file.name}: mean {res['mean']}, n {res['n']} -> {path}")
            return 0
        if args.command == "compare":
            res = compare_files(args.task, args.kind, args.base, args.other, field=args.field,
                                resamples=args.resamples)
            label = args.label or f"compare.{args.task}.{default_name(args.base)}"
            path = write_json(scores_dir() / f"{label}.json", res)
            print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))
            print(f"-> {path}")
            return 0
        if args.command == "audit":
            res = audit_run(args.run_dir, args.task, resamples=args.resamples)
            path = write_json(scores_dir() / f"audit.{args.run_dir.name}.json", res)
            print(f"audit of {args.run_dir.name}: {res['funnel']['flags']} round-1 flags -> {path}")
            return 0
        if args.command == "planted":
            res = judge_runs(args.run_dirs, args.cause)
            path = write_json(scores_dir() / "planted.json", res) if len(args.run_dirs) > 1 else None
            print(json.dumps(res, indent=1))
            if path:
                print(f"-> {path}")
            return 0
    except (reference.NotOpened, FileExistsError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
