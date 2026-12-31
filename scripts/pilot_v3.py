#!/usr/bin/env python3
"""The v3 pilot: every v3 arm on the effect split only, before F1, in a session of its own.

    CR_STUDY=v3 uv run python -I scripts/pilot_v3.py --dry-run        # the steps and their calls; no call
    CR_STUDY=v3 uv run python -I scripts/pilot_v3.py                  # the pilot (about 1 h)
    CR_STUDY=v3 uv run python -I scripts/pilot_v3.py --tasks cord     # one task

For each task of config.STUDY_TASKS and each variant it has (config.variants_of: natural, then planted), in order:

  BASE           v0 on the effect split (task calls)
  WR             checked_reasons/repair.py with the fixed default plan on BASE's effect outputs (its re-asks are
                 the only calls)
  REFLECT        REFLECT with one round (PILOT_ROUNDS) on the effect split, its budget reflect_rounds_budget of
                 one round, then its final prompt on the effect split (REFLECT.apply), as the night's held-out run
                 of a REFLECT run makes it
  REFLECT-gate   derived from WR's and REFLECT.apply's effect outputs (no call)

then, per task, the planted effect check (gold-free, effect_check.json): for each active cause of the study's
planted registry (tasks/<config.PLANTED_REGISTRY>), the count its effect_check text names (EFFECT_RULES: BASE
natural against BASE planted on each effect item, typed comparison, an Error never counts), at least
config.PLANTED_EFFECT_MIN_CHANGED, and on each BASE pass the task role's parse failures (failed calls and replies
that are not JSON) at most config.PARSE_FAIL_MAX. The text is copied beside its count, with the plain count of
changed values; a cause that fails is replaced by its spare by hand, once, before F1.

The pilot reads no gold, and it never reads a v3 dev fold or held-out item: it refuses any split but "effect"
(v1's smoke, room and fold-3 ids, which share no id or input with v3's folds and held-out split). There are no
second reads and no dev-chosen plan in v3. Every call goes through the v3 experiment gateway (the night's checks:
not the live instance, /healthz, and the gateway's start record, results/v3/run/gateway8100.json, naming this
study's call log) with an X-Experiment under "pilot/", so its lines in the study's call log are told apart from
the night's, and the study's cache is shared (the night's smoke is answered from it). Records go to
results/v3/pilot/ (tracked, committed before F1), never to results/v3/runs/: one folder per step,
<task>.effect.<variant>.<condition>, plus pilot.json and effect_check.json. A step whose folder holds a finished
manifest is found done, so the pilot resumes; a folder left by an interrupted step is moved aside, never deleted.
While it runs, results/v3/run/pilot.pid names it, so a night started meanwhile waits for it, and caffeinate -i
keeps the machine from idle sleep (not from a closed lid), as the night runner does.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import (apply, conditions, config, evidence, prompts, records, reflect,  # noqa: E402
                             repair, studytask)
from checked_reasons.task import JsonTask  # noqa: E402
from checked_reasons.types import BadFormat, Error, Item, Outputs, encode_value, key_str  # noqa: E402


def _script(name: str):
    """A sibling script loaded as a module by its path (shared with the other scripts that load it)."""
    mod_name = f"cr_script_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


night = _script("run_night")

STUDY = "v3"                      # the only study with a pilot
PILOT_SPLIT = "effect"            # the only split the pilot reads
PREFIX = "pilot/"                 # every call's X-Experiment starts with it
PILOT_ROUNDS = 1                  # REFLECT's rounds in the pilot
PILOT_FORMAT = "checked-reasons/pilot/1"
EFFECT_FORMAT = "checked-reasons/pilot-effect/1"
PID_FILE = "pilot.pid"            # in <results>/run/: the night waits for a live pilot
STEPS = ("BASE", "WR", "REFLECT", "REFLECT-gate")
NOT_JSON = "reply is not JSON"    # run_task_passes.NOT_JSON


class PilotError(Exception):
    """The pilot cannot run as asked (refused before any call)."""


def check_study() -> None:
    if config.STUDY != STUDY:
        raise PilotError(f"the pilot is study {STUDY}'s (CR_STUDY={STUDY}), not {config.STUDY}'s")


def check_split(split: str) -> None:
    """Refuse every split but the effect split: a pilot on a v3 dev fold or held-out item would read it before
    the freezes."""
    if split != PILOT_SPLIT:
        raise PilotError(f"the pilot runs on the {PILOT_SPLIT} split only, not {split!r} (v3's dev folds and "
                         "held-out split are read only by the night)")


def pilot_dir() -> Path:
    return Path(config.RESULTS_DIR) / "pilot"


def step_id(task: str, variant: str, condition: str) -> str:
    return f"{task}.{PILOT_SPLIT}.{variant}.{condition}"


def experiment_of(rid: str) -> str:
    return PREFIX + rid


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def is_done(step_dir: Path) -> bool:
    m = _read_json(step_dir / "manifest.json")
    return bool(m and m.get("status") == "finished" and (step_dir / repair.BASE_OUTPUTS).is_file())


def fresh_dir(step_dir: Path) -> Path:
    """The step's folder, empty: one left by an interrupted attempt is renamed (never deleted)."""
    if step_dir.exists() and any(step_dir.iterdir()):
        n = 1
        while step_dir.with_name(f"{step_dir.name}.interrupted-{n}").exists():
            n += 1
        step_dir.rename(step_dir.with_name(f"{step_dir.name}.interrupted-{n}"))
    step_dir.mkdir(parents=True, exist_ok=True)
    return step_dir


def _rows(task: JsonTask, items: Sequence[Item], outputs: Outputs) -> list[dict[str, Any]]:
    names = [f.name for f in task.fields]
    return [{"key": key_str((i.id, n)), "value": encode_value(outputs[(i.id, n)])}
            for i in items for n in names if (i.id, n) in outputs]


def parse_failures(task: JsonTask, items: Sequence[Item], outputs: Outputs) -> dict[str, Any]:
    """Items whose task call failed (an Error) or whose reply was not JSON (every field BadFormat "reply is not
    JSON"), as run_task_passes counts them, over the items."""
    names = [f.name for f in task.fields]
    failed = 0
    for it in items:
        vals = [outputs.get((it.id, n)) for n in names]
        if any(isinstance(v, Error) for v in vals) or all(
                isinstance(v, BadFormat) and v.witness == NOT_JSON for v in vals):
            failed += 1
    n = len(items)
    share = failed / n if n else None
    return {"items": n, "failed": failed, "share": round(share, 4) if share is not None else None,
            "max": config.PARSE_FAIL_MAX, "passed": share is not None and share <= config.PARSE_FAIL_MAX}


def _write_outputs(step_dir: Path, task: JsonTask, items: Sequence[Item], outputs: Outputs, prompt: Mapping[str, Any],
                   manifest: Mapping[str, Any]) -> None:
    _write_json(step_dir / "prompt_final.json", dict(prompt))
    records.append_jsonl(step_dir / repair.BASE_OUTPUTS, _rows(task, items, outputs))
    _write_json(step_dir / "manifest.json", dict(manifest))


def _manifest(task: JsonTask, rid: str, condition: str, variant: str, items: Sequence[Item], outputs: Outputs,
              started: str, **extra: Any) -> dict[str, Any]:
    return {
        "format": PILOT_FORMAT, "run_id": rid, "task": task.name, "condition": condition, "variant": variant,
        "split": PILOT_SPLIT, "pilot": True, "items": len(items),
        "items_sha256": hashlib.sha256("\n".join(i.id for i in items).encode("utf-8")).hexdigest(),
        "config_sha256": conditions.config_sha256(), "task_model": task.task_model,
        "errors": sum(1 for v in outputs.values() if isinstance(v, Error)),
        "parse": parse_failures(task, items, outputs), **extra,
        "status": "finished", "started": started, "finished": _now(), "experiment": experiment_of(rid),
    }


# --------------------------------------------------------------------------- the steps

def run_base(task: JsonTask, variant: str, items: Sequence[Item], conds: Mapping[str, conditions.Condition], *,
             log: Callable[[str], None]) -> Path:
    """BASE (v0) on the effect items; returns its outputs file."""
    rid = step_id(task.name, variant, "BASE")
    d = pilot_dir() / rid
    if not is_done(d):
        started = _now()
        fresh_dir(d)
        with conditions.applied(conds["BASE"]), config.override({"RUN_ID": rid}):
            version = prompts.v0(task, variant)
            outputs, _ = apply.run_version(task, version, items, experiment=experiment_of(rid))
            _write_outputs(d, task, items, outputs, prompts.prompt_record(task, version),
                           _manifest(task, rid, "BASE", variant, items, outputs, started,
                                     prompt_sha8=version.prompt_sha8))
        log(f"{rid}: done")
    return d / repair.BASE_OUTPUTS


def run_wr(task: JsonTask, variant: str, items: Sequence[Item], conds: Mapping[str, conditions.Condition],
           base_path: Path, *, log: Callable[[str], None]) -> Path:
    """WR (the fixed default plan) on BASE's effect outputs; returns its outputs file."""
    rid = step_id(task.name, variant, night.WR)
    d = pilot_dir() / rid
    if not is_done(d):
        fresh_dir(d)
        with conditions.applied(conds[night.WR]), config.override({"RUN_ID": rid}):
            m = repair.run_heldout(task, variant, base_path=base_path, out_dir=d, run_id=rid, condition=night.WR,
                                   items=items, experiment=experiment_of(rid), source="template",
                                   require_seal=False, extra={"split": PILOT_SPLIT, "pilot": True})
        log(f"{rid}: {m['repair']['witnessed']} witnessed, {m['repair']['changed']} changed, "
            f"{m['repair']['calls']} re-ask calls")
    return d / repair.BASE_OUTPUTS


def run_reflect(task: JsonTask, variant: str, items: Sequence[Item], conds: Mapping[str, conditions.Condition], *,
                log: Callable[[str], None]) -> Path:
    """One round of REFLECT on the effect items, then its final prompt on them (REFLECT.apply); returns the
    outputs file of the latter."""
    rid = step_id(task.name, variant, "REFLECT")
    d = pilot_dir() / rid
    cond = conds["REFLECT"]
    selection = bool(cond.settings.get("selection", True))
    if not (_read_json(d / "reflect.json") and (d / "prompt_final.json").is_file()):
        fresh_dir(d)
        budget = night.reflect_rounds_budget(task, len(items), rounds=PILOT_ROUNDS, selection=selection)
        with conditions.applied(cond), config.override({"RUN_ID": rid, "REFLECT_ROUNDS": PILOT_ROUNDS}):
            res = night._call_with_settings(reflect.run_reflect, dict(
                task=task, items=list(items), fold=PILOT_SPLIT, fold_seed=int(config.FOLD_SEEDS[0]),
                variant=variant, budget=budget, run_id=rid, out_dir=d,
                experiment=f"{experiment_of(rid)}/REFLECT/{PILOT_SPLIT}", call_log=config.CALL_LOG),
                cond.settings, "run_reflect")
        log(f"{rid}: {res.rounds} round(s), stop {res.stop}, spent {res.spent.task_calls} task and "
            f"{res.spent.critic_calls} critic calls")
    final = _read_json(d / "prompt_final.json") or {}
    system = str(final.get("system") or "")
    if not system:
        raise PilotError(f"{rid} left no final prompt")
    aid = rid + ".apply"
    a = pilot_dir() / aid
    if not is_done(a):
        started = _now()
        fresh_dir(a)
        with conditions.applied(cond), config.override({"RUN_ID": aid}):
            sha = str(final.get("prompt_sha8") or "")
            outputs = night.system_outputs(task, system, items, variant, experiment=experiment_of(aid),
                                           prompt_sha8=sha)
            record = dict(final, task=task.name, variant=variant, system=system)
            changed = system != task.system_text(prompts.v0(task, variant))
            _write_outputs(a, task, items, outputs, record,
                           _manifest(task, aid, "REFLECT", variant, items, outputs, started,
                                     source={"run": rid, "kind": "system"}, prompt_changed=changed))
        log(f"{aid}: done")
    return a / repair.BASE_OUTPUTS


def run_gate(task: JsonTask, variant: str, items: Sequence[Item], conds: Mapping[str, conditions.Condition],
             base_path: Path, wr_path: Path, reflect_path: Path, *, log: Callable[[str], None]) -> Path:
    """REFLECT-gate from WR's and REFLECT.apply's effect outputs (no call); returns its outputs file."""
    rid = step_id(task.name, variant, night.REFLECT_GATE)
    d = pilot_dir() / rid
    if not is_done(d):
        fresh_dir(d)
        with conditions.applied(conds[night.REFLECT_GATE]), config.override({"RUN_ID": rid}):
            m = repair.run_heldout(task, variant, base_path=base_path, out_dir=d, run_id=rid,
                                   condition=night.REFLECT_GATE, items=items, wr_path=wr_path,
                                   reflect_path=reflect_path, require_seal=False,
                                   extra={"split": PILOT_SPLIT, "pilot": True})
        log(f"{rid}: {m['repair']['witnessed']} witnessed, {m['repair']['changed']} changed")
    return d / repair.BASE_OUTPUTS


# --------------------------------------------------------------------------- the planted effect check

def registry_causes(task_name: str, path: Path | None = None) -> list[dict[str, Any]]:
    """The active causes of a task in the study's planted registry (tasks/<config.PLANTED_REGISTRY>)."""
    p = Path(path) if path is not None else Path(config.TASKS_DIR) / str(config.PLANTED_REGISTRY)
    doc = json.loads(p.read_text(encoding="utf-8"))
    return [c for c in doc.get("causes") or [] if c.get("task") == task_name and c.get("active", True)]


def _text(value: Any) -> str:
    return " ".join(str(value).split()).lower()


def _is_zero(value: Any) -> bool:
    try:
        return float(str(value).strip()) == 0
    except ValueError:
        return False


def cut_lines(cause: Mapping[str, Any]) -> set[str]:
    """The allowed-values lines a cause's prompt edit deletes (lowercased)."""
    edit = cause.get("prompt_edit") or {}
    return {_text(x) for x in (edit.get("lines") or [])} if isinstance(edit, Mapping) else set()


# The count each active cause's registry entry names (its effect_check text), as a test of one effect item:
# (cause, natural BASE value, planted BASE value, differs) -> counted. A cause with no entry here (a spare, say)
# is counted by "differs" and its row says so.
EFFECT_RULES: dict[str, Callable[[Mapping[str, Any], Any, Any, bool], bool]] = {
    "B77-3A2": lambda c, a, b, d: _text(a) in cut_lines(c) and d,
    "B77-3A2-s": lambda c, a, b, d: _text(a) in cut_lines(c) and d,
    "B77-3B-s": lambda c, a, b, d: _text(b) == "card_delivery_estimate" and _text(a) != _text(b),
    "B77-3B": lambda c, a, b, d: _text(b) == "extra_charge_on_statement" and _text(a) != _text(b),
    "E2E-3A": lambda c, a, b, d: d,
    "E2E-3C": lambda c, a, b, d: _text(a) in ("pub", "coffee shop") and _text(b) == "restaurant",
    "E2E-3C-s": lambda c, a, b, d: _text(a) == "moderate" and _text(b) == "\u00a320-25",
    "CORD-3A": lambda c, a, b, d: d,
    "CORD-3B": lambda c, a, b, d: not _text(a) and _is_zero(b),
}


def effect_check(task: JsonTask, items: Sequence[Item], natural: Outputs, planted: Outputs | None, *,
                 causes: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The gold-free planted effect check of one task on the effect items (the module docstring). An Error on
    either side, or a BadFormat on the natural side, counts for no cause. `planted` is None for a task with no
    planted variant (config.variants_of): only its natural parse failures are checked."""
    causes = registry_causes(task.name) if causes is None else list(causes)
    if planted is None:
        if causes:
            raise PilotError(f"{task.name} has active planted causes and no planted variant (config.PLANTED_TASKS)")
        parse = {"natural": parse_failures(task, items, natural)}
        return {"task": task.name, "items": len(items), "causes": [], "parse": parse,
                "planted_variant": False, "passed": parse["natural"]["passed"]}
    rows = []
    for c in causes:
        spec = task.field(str(c["field"]))
        rule = EFFECT_RULES.get(str(c.get("cause")))
        changed = counted = 0
        for it in items:
            a, b = natural.get((it.id, spec.name)), planted.get((it.id, spec.name))
            if a is None or b is None or isinstance(a, (Error, BadFormat)) or isinstance(b, Error):
                continue
            differs = not evidence.same(spec, a, b)
            changed += differs
            counted += rule(c, a, b, differs) if rule is not None else differs
        rows.append({"cause": c.get("cause"), "field": spec.name, "count": counted, "changed": changed,
                     "rule": "registry" if rule is not None else "differs (no rule of its own)",
                     "min": config.PLANTED_EFFECT_MIN_CHANGED, "passed": counted >= config.PLANTED_EFFECT_MIN_CHANGED,
                     "effect_check": c.get("effect_check"), "spare": c.get("spare")})
    parse = {"natural": parse_failures(task, items, natural), "planted": parse_failures(task, items, planted)}
    return {"task": task.name, "items": len(items), "causes": rows, "parse": parse,
            "passed": all(r["passed"] for r in rows) and all(p["passed"] for p in parse.values())}


# --------------------------------------------------------------------------- the whole pilot

def plan(tasks: Sequence[str]) -> list[tuple[str, str, str]]:
    """(task, variant, step) in run order."""
    return [(t, v, s) for t in tasks for v in config.variants_of(t) for s in STEPS]


def run_pilot(tasks: Sequence[JsonTask], conds: Mapping[str, conditions.Condition], *, split: str = PILOT_SPLIT,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    """Every step of every task (the module docstring); returns pilot.json's content (also written)."""
    check_study()
    check_split(split)
    out = pilot_dir()
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"format": PILOT_FORMAT, "study": config.STUDY, "split": split, "prefix": PREFIX,
                               "rounds": PILOT_ROUNDS, "started": _now(), "tasks": {},
                               "f1_present": (Path(config.FROZEN_DIR) / "F1.json").is_file()}
    checks: dict[str, Any] = {"format": EFFECT_FORMAT, "split": split, "tasks": {}}
    # A rerun of some tasks (run book step 5, after a spare swap) keeps the other tasks' records of the same split.
    prev_c = _read_json(out / "effect_check.json") or {}
    if prev_c.get("format") == EFFECT_FORMAT and prev_c.get("split") == split:
        checks["tasks"] = dict(prev_c.get("tasks") or {})
    prev_s = _read_json(out / "pilot.json") or {}
    if prev_s.get("format") == PILOT_FORMAT and prev_s.get("split") == split:
        summary["tasks"] = dict(prev_s.get("tasks") or {})
    for task in tasks:
        items = task.items(split)
        info: dict[str, Any] = {"items": len(items), "steps": {}}
        bases: dict[str, Outputs] = {}
        for variant in config.variants_of(task.name):
            base_path = run_base(task, variant, items, conds, log=log)
            bases[variant] = repair.read_outputs(base_path)
            wr_path = run_wr(task, variant, items, conds, base_path, log=log)
            reflect_path = run_reflect(task, variant, items, conds, log=log)
            gate_path = run_gate(task, variant, items, conds, base_path, wr_path, reflect_path, log=log)
            info["steps"][variant] = {name: p.parent.name for name, p in (
                ("BASE", base_path), ("WR", wr_path), ("REFLECT", reflect_path), ("REFLECT-gate", gate_path))}
        checks["tasks"][task.name] = effect_check(task, items, bases["natural"], bases.get("planted"))
        summary["tasks"][task.name] = info
        _write_json(out / "effect_check.json", checks)
    summary["effect_check_passed"] = all(t["passed"] for t in checks["tasks"].values())
    summary["finished"] = _now()
    _write_json(out / "pilot.json", summary)
    return summary


def main(argv: Sequence[str] | None = None, *, log: Callable[[str], None] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default=PILOT_SPLIT, help="the effect split; any other is refused")
    ap.add_argument("--tasks", nargs="*", default=None, help="default config.STUDY_TASKS")
    ap.add_argument("--gateway", default="", help="gateway URL (default: the experiment instance)")
    ap.add_argument("--allow-live-gateway", action="store_true")
    ap.add_argument("--no-health-check", action="store_true", help="skip /healthz and the start-record check")
    ap.add_argument("--no-caffeinate", action="store_true")
    ap.add_argument("--conditions", type=Path, default=None)
    ap.add_argument("--tasks-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the steps and the calls they may make; no call")
    args = ap.parse_args(argv)
    say = log or (lambda s: print(s, file=sys.stderr, flush=True))
    try:
        check_study()
        check_split(args.split)
        names = list(config.STUDY_TASKS) if args.tasks is None else list(args.tasks)
        others = [t for t in names if t not in config.STUDY_TASKS]
        if others:
            raise PilotError(f"study {config.STUDY} runs no {', '.join(others)}")
        conds = night.load_study_conditions(args.conditions)
    except (PilotError, conditions.ConditionError) as e:
        say(f"refused: {e}")
        return 2
    tasks = [studytask.study_task(t, tasks_dir=args.tasks_dir, data_dir=args.data_dir) for t in names]
    if args.dry_run:
        for task in tasks:
            n = len(task.items(args.split))
            cap = night.reflect_rounds_budget(task, n, rounds=PILOT_ROUNDS)
            say(f"{task.name}: {n} effect items; per variant BASE {n} task calls, WR its re-asks only, REFLECT at "
                f"most {cap.task_calls} task and {cap.critic_calls} critic calls plus {n} task calls for its final "
                "prompt, REFLECT-gate none")
        say(f"{len(plan(names))} steps; records under {config.RESULTS_PLACE}/pilot/, X-Experiment {PREFIX}...")
        return 0
    gateway = args.gateway or config.EXPERIMENT_GATEWAY_URL
    if night.is_live(gateway) and not args.allow_live_gateway:
        say(f"refused: {gateway} is the live gateway; use the experiment instance or --allow-live-gateway")
        return 2
    if not args.no_health_check:
        if not night.healthy(gateway):
            say(f"refused: {gateway}/healthz does not answer")
            return 2
        problems = night.gateway_log_problems(gateway)
        if problems:
            say("refused: " + "; ".join(problems))
            return 2
    busy = night.other_runners()
    if busy:
        say("refused: another runner is still running: "
            + ", ".join(f"{config.RESULTS_PLACE}/run/{b['file']} names pid {b['pid']}" for b in busy))
        return 2
    pid_path = Path(config.RESULTS_DIR) / night.RUNNER_PID_DIR / PID_FILE
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    caffeinate = None
    if not args.no_caffeinate and shutil.which("caffeinate"):
        caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    try:
        with config.override({"GATEWAY_URL": gateway}):
            summary = run_pilot(tasks, conds, split=args.split, log=say)
    except (PilotError, repair.RepairError, night.JobError) as e:
        say(f"failed: {e}")
        return 1
    finally:
        if caffeinate is not None:
            caffeinate.terminate()
        pid_path.unlink(missing_ok=True)
    say(f"done: {config.RESULTS_PLACE}/pilot/pilot.json; planted effect check "
        f"{'passed' if summary['effect_check_passed'] else 'FAILED (see effect_check.json)'}")
    return 0 if summary["effect_check_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
