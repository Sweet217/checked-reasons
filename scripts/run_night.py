#!/usr/bin/env python3
"""The night runner: one priority queue over blocks A0 to tier 3, resumable from the cache, every run sealed.

    uv run python -I scripts/run_night.py --preflight              # the checks before the night; runs nothing
    uv run python -I scripts/run_night.py --plan                   # the queue in order, with what is already done
    uv run python -I scripts/run_night.py                          # run until the queue is empty or 07:00
    uv run python -I scripts/run_night.py --tiers 1 --tasks e2e banking77
    uv run python -I scripts/run_night.py --d-tier2                # block D opens tier 2, after the dev opening
    uv run python -I scripts/run_night.py --only e2e.fold1.planted.CR e2e.fold1.planted.CR.heldout
    CR_STUDY=v2 uv run python -I scripts/run_night.py --blocks S A0 A1 H0    # v2's queue, night 1 only

The queue of study v1 (the default), in priority order (an overrun cuts from the end, never from A0 to C):

Main tier (tier 1)
  A0   scripts/run_task_passes.py: held-out BASE natural, BASE planted and PLACEBO natural; dev v0 and placebo on
       folds 1 and 2, both variants; the R0 task repeats. Then the fixed-prompt held-out runs (BASE natural, BASE
       planted, PLACEBO natural), answered from A0's cache, each in a run folder of its own so it can be sealed.
  A1   scripts/run_judges.py: folds 1 and 2, both variants, the critiques of v0 and of the placebo's changes, the
       second read once per fold, the R0 judge repeats.
  B    CR on every task, folds 1 and 2, natural and planted, each followed by its held-out run. Every CR run waits
       for A1, so the shared first pass (v0's outputs and critiques, the second read, the placebo's outputs and
       critiques) is answered from the cache and never enters CR's call log, which is REFLECT's budget.
  C    REFLECT on the same (task, fold, variant), each after its CR run, with the budget read from that CR run's
       lines in the call log, each followed by its held-out run.
  D    the six ablations, planted prompt, fold 1, e2e and banking77, with held-out subsamples. With --d-tier2 they
       open tier 2 instead (after the dev opening, and labeled so).
  then the dev stage seal and the dev opening (scripts/open_reference.py dev). The dev seal waits until every
  main-tier dev run of every task is sealed, or failed tonight; a queue narrowed by --tasks, --tiers or --only
  cannot seal the dev stage early.
Tier 2: ORACLE planted, fold 3 (its own first pass: A0.fold3, the task passes of v0 and the placebo, and A1.fold3,
  their critiques and the second read; then CR, which waits for A1.fold3, then REFLECT), the planted ablations of
  squad2 and cord, the natural ablations, ORACLE natural, CR-none, REFLECT-raw, CR-zerobreak, PLACEBO planted
  held-out, then CR-noveto, CR-nofloor and CR-goldflags.
Tier 3: J1.5, SELF8 (with a BASE held-out run on the same task model), J32, TT-repair (no runner in this
  repository: recorded as skipped).
At the end, whatever stopped the queue: the held-out stage seal, expecting every tier-1 held-out run of every
task (the pre-registered main tier, whatever part of the queue this invocation ran).

Study v2 (CR_STUDY=v2, config.STUDY) has a queue of its own (plan_v2), tier 1 only: folds 1 and 2 of
data/splits_v2.json, both variants, every task. Every path is v2's (config): the run folders, freezes, stage seals
and the queue under results/v2/, the call log results/v2/calls/v2.jsonl, the opening markers under reference/v2/.
In priority order:

  S    the smoke check (job smoke): scripts/run_task_passes.py --blocks smoke on v1's smoke ids (10 items x 3
       prompts x 4 tasks), then two checks, written to its run folder as smoke_check.json: the task role's parse
       failures over the whole smoke are at most config.PARSE_FAIL_MAX (the rule v1's smoke was held to), and
       every smoke answer is a line of the study's call log (an experiment gateway started with another CR_STUDY
       writes another log, and REFLECT's budget and the run seals read this one). A failed check fails the job;
       A0 and the fixed-prompt runs wait for it and every later job waits for them, so no dev or held-out call
       is made after a failed smoke.
  A0   the dev task passes of folds 1 and 2 (v0 and placebo, both variants) and the R0 task repeats, drawn from
       those passes (v1's A0 also held the held-out passes; v2 makes them in H0, after the first pass).
  A1   the judges on folds 1 and 2 with the R0 judge repeats, as in v1. A0 and A1 are the shared first pass.
  H0   the fixed-prompt held-out runs, BASE natural, BASE planted and PLACEBO natural of every task, each in a
       run folder of its own: the BASE and PLACEBO held-out passes.
  B    CR on every (task, fold, variant), each after A1.
  C    REFLECT on the same, each after its CR run, with the budget read from that CR run's lines in the call log
       and the floor of one round, as in v1.
  H    the held-out run of every B and C run, in that order, on the whole held-out split. A run whose final
       prompt is still v0 is answered from H0's cache, so only the runs whose prompt changed make held-out
       calls (each held-out job records prompt_changed in the queue).
  D    CR-floorK3 (v2 with K3's v1 floor rule) on the same, each after A1 and its CR run, then (block H again)
       the held-out run of every D run. The descriptive ablation comes last, so an overrun cuts from the end:
       the D runs are cut before anything from S to the held-out runs of B and C (the runs the confirmatory
       families read), as in v1.
  then the dev stage seal (it waits for every B, C and D run), the dev opening (reference/v2/dev_opened.json)
  and, at the end, the held-out stage seal (every H0 and H run). The held-out opening is made by hand
  (scripts/open_reference.py heldout). v2 has no room gate: every natural arm runs.

Study v3 (CR_STUDY=v3) tests Witnessed Repair (WR) and has a queue of its own (plan_v3), tier 1 only, for one night:
the tasks of config.STUDY_TASKS (e2e, banking77, cord; no squad2), folds 1 and 2 of data/splits_v3.json, each
variant a task has (config.variants_of: banking77 has no planted one; the planted prompt is v3's own,
tasks/v3/planted, loaded through studytask.study_task), and no placebo and no CR run anywhere. Every path is v3's (results/v3/, results/v3/calls/v3.jsonl, reference/v3/). In priority
order:

  S    the smoke check, as v2's, on v1's smoke ids with v0 natural and v0 planted only (no placebo pass).
  A0   the dev task passes of folds 1 and 2, v0 only, each variant a task has, and the R0 task repeats.
  A1   the critiques of those v0 outputs (no placebo, no second read, no R0 judge repeats): REFLECT's first round
       reads them from the cache.
  H0   BASE natural and BASE planted on the held-out split, each in a run folder of its own.
  H    WR's held-out run of every (task, variant) first (kind repair_fixed, fold-free, run id
       <task>.heldout.<variant>.WR: checked_reasons/repair.py on the sealed BASE run's outputs_heldout.jsonl,
       whose sha256 and seal it records), then REFLECT on every (task, fold, variant) with the "rounds" budget
       (config.REFLECT_BUDGET_ROUNDS times the worst case of one round, reflect_rounds_budget; no CR source),
       then the held-out run of every REFLECT run. REFLECT comes last, so an overrun cuts REFLECT, not WR.
  G    REFLECT-gate (kind reflectgate, derived, no call) on every (task, fold, variant): WR's witnessed cells
       take the REFLECT held-out run's value when it passes code and the witness no longer fires, else WR's;
       every other cell is BASE's. It reads the sealed REFLECT held-out, WR and BASE outputs.
  then the dev stage seal (every REFLECT dev run), the dev opening and the held-out stage seal (every H0, H and G
  held-out run). A held-out run of v3 is refused once the held-out stage is sealed or its gold is open. The v3
  conditions file may not override a place setting (config._PLACES, such as STUDY_TASKS and PLANTED_REGISTRY)
  or a path setting (PLANTED_PROMPTS, REPAIR_RELATIONS): the night refuses before it plans. Every check v2 makes
  before a call (the gateway's start record, here results/v3/run/gateway8100.json from
  scripts/gateway_experiment_v3.sh, and the analysis record) and every refusal of v1's options holds for v3 too.

--blocks runs only the jobs of some blocks (night 1 of docs/V2-RUNBOOK.md is --blocks S A0 A1 H0; night 2 runs the
whole queue and finds night 1's jobs done, so its queue holds every job's status); --blocks with no block name is
refused, and under v2 so is --only with no job id (each would run the whole queue, held-out seal included). --tiers
2 or 3 and --d-tier2 are v1's and are refused under v2, and so is --call-log: v2's call log is config.CALL_LOG, the
one the gateway's start record names. v2 reads no room gate result, even when one exists. Resuming, the stop time,
the job limit, an interrupt and the wait for another runner work as in v1.

The room gate (results/room_gate.json, frozen at F3) decides each task's natural arm: when it is closed, the
task's natural-prompt correction jobs stay in the queue as skipped ("no room at this model size") and no seal
expects them; its fixed-prompt held-out runs still run (answered from A0's cache).

Resuming: a job is done when its result exists (A0 and A1: a finished manifest covering the tasks; a run: its
seal; a stage seal or an opening: its file), whatever night wrote it, so running the script again continues where
the last one stopped, and every call made before is answered from the full-request cache. A run folder left by
an interrupted job is moved aside by the loop (never deleted). A failed job is recorded with its error and the
queue goes on; a job whose dependency did not finish is skipped. The queue state is written atomically to
results/night/<night>/queue.json (results/v2/night/<night>/ for v2) after every job; errors with their
tracebacks go to errors.log beside it.

Before any call: the freezes the selected jobs need are checked (v2's smoke, A0 and the fixed-prompt runs F1, A1 F2,
every loop and every corrected held-out run F3), the gateway must answer /healthz, and the live instance on port
8000 is refused unless --allow-live-gateway. Under v2 the experiment gateway must also have been started for v2: its
start record (results/v2/run/gateway8100.json, written by scripts/gateway_experiment.sh with CR_STUDY=v2) must name
a running gateway on the night's port that writes the study's call log, and the process listening on that port must
be the record's pid or a child of it (gateway_log_problems; skipped with the health check by --no-health-check).
Under v2 the analysis record (results/v2/frozen/analysis.json, scripts/make_figdata.py --record) must exist too, as
the preflight also checks: it is made after the freezes and refused once any v2 run exists, so a night without it
would leave the study with no record to analyze it by (analysis_record_problem; never skipped).
While a runner started by hand is alive (a pid file in the study's <results>/run/ other than the gateway's, naming a
process of this repository's scripts, such as A0's a0.pid), the night waits for it (or refuses with --no-wait): the
experiment gateway admits one call in flight per model, so two runners on the task model fail each other's calls. A0
counts as done when every held-out and dev pass of folds 1 and 2 ran under the current prompt of its task, with no
failed call a new attempt could change, and its R0 repeats exist (v2's A0: its dev passes and R0; v2's smoke: its
passes and a passed smoke_check.json); A0.fold3 the same for the dev passes of fold 3 (it makes no R0 repeats). A1
and A1.fold3 are done when their manifest is finished and covers their tasks and folds. The fold-3 jobs have run
folders of their own, so A0's and A1's manifests are never touched by them.

The stop time (default 07:00, the next one after the start) is checked before each job; a job that is running is
never cut.
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import apply, config, conditions, llm, loop, prompts, records, reflect, studytask  # noqa: E402
from checked_reasons.task import JsonTask  # noqa: E402
from checked_reasons.types import Error, Item, Outputs, encode_value, is_empty, key_str  # noqa: E402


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


seal = _script("seal")
freeze = _script("freeze")

TASKS = ("squad2", "e2e", "banking77", "cord")
VARIANTS = ("natural", "planted")
MAIN_FOLDS = ("fold1", "fold2")
MAIN_FOLDS_N = (1, 2)
TIER2_FOLD = "fold3"              # its first pass gets jobs of its own (A0.fold3, A1.fold3)
ABLATIONS = ("CR-noquote", "CR-norecur", "CR-nodisc", "CR-noreverify", "CR-nosplit", "CR-norevolt")
ABL_TASKS_MAIN = ("e2e", "banking77")            # the planted ablations of the main tier; the rest open tier 2
HELDOUT_SUBSAMPLE = {"squad2": 250, "e2e": 150, "banking77": 250, "cord": 150}   # ablation held-out subsamples
SUBSAMPLE_DEFAULT = 150
R0_CRITIC_CALLS = 100
R0_SECOND_CALLS = 50
STOP_AT = "07:00"
LIVE_PORT = 8000
LIVE_IDLE_MINUTES = 15            # the live gateway counts as idle when its call log has not changed for this long
MIN_FREE_BYTES = 1 << 30          # 1 GB for logs and caches
NIGHT_FORMAT = "checked-reasons/night/1"
HELDOUT_FORMAT = "checked-reasons/heldout/1"
LABEL_FILE = "night.json"
NO_ROOM = "no room at this model size (the room gate closed the natural arm)"

RUN_KINDS = ("fixed", "loop", "reflect", "oracle", "heldout", "repair_fixed", "reflectgate")
NEEDS = {"passes": "F1", "fixed": "F1", "judges": "F2", "loop": "F3", "reflect": "F3", "oracle": "F3",
         "heldout": "F3", "smoke": "F1", "repair_fixed": "F3", "reflectgate": "F3"}
DEV_KINDS = ("loop", "reflect", "oracle")                                   # the dev seal waits for these runs
HELDOUT_KINDS = ("heldout", "fixed", "repair_fixed", "reflectgate")         # the held-out seal expects these

# Study v2 (plan_v2)
V2_STUDIES = ("v2",)              # the studies whose queue is plan_v2's (tier 1 only, no room gate)
V2_TIERS = (1,)
V2_BLOCKS = ("S", "A0", "A1", "H0", "B", "C", "D", "H", "seal")
SMOKE_JOB = "smoke"               # the smoke check's job and run id
SMOKE_CHECK_FILE = "smoke_check.json"
SMOKE_FORMAT = "checked-reasons/smoke/1"
FLOOR_K3 = "CR-floorK3"           # v2 with K3's v1 floor rule (tasks/conditions_v2.json)

# Study v3 (plan_v3)
V3_STUDIES = ("v3",)              # the studies whose queue is plan_v3's (Witnessed Repair, one night)
V3_BLOCKS = ("S", "A0", "A1", "H0", "H", "G", "seal")
WR = "WR"                         # Witnessed Repair, the fixed default plan (kind repair_fixed, fold-free)
REFLECT_GATE = "REFLECT-gate"     # derived from REFLECT's and WR's held-out outputs (kind reflectgate)
# Path-like method settings of v3 that no condition may override (beside config._PLACES and the settings
# conditions.NOT_OVERRIDABLE already refuses): each names a file or folder of the study.
V3_FIXED_SETTINGS = ("PLANTED_PROMPTS", "REPAIR_RELATIONS")


class JobError(Exception):
    """A job that cannot run or did not finish (recorded; the queue goes on)."""


# --------------------------------------------------------------------------- jobs and the queue

@dataclass(frozen=True)
class Job:
    id: str                      # the run id for runs; a block name for the passes, seals and openings
    block: str                   # A0, A1, B, C, D, T2, T3, seal (v2 adds S, H0 and H)
    kind: str                    # passes, judges, fixed, loop, reflect, oracle, heldout, seal_dev, open_dev,
                                 # seal_heldout, test_time, smoke (v2)
    tier: int
    task: str = ""
    fold: str = ""               # passes, judges: "" for folds 1 and 2 (A0, A1), else the one fold covered
    variant: str = ""
    condition: str = ""
    version: str = ""            # fixed: v0 or placebo
    source: str = ""             # heldout: the dev run whose final prompt it runs; reflect, oracle: the CR run
    depends: tuple[str, ...] = ()
    after: str = ""              # "dev_opening": waits for the dev opening
    subsample: int = 0           # held-out runs: items used (0: the whole held-out split)
    tasks: tuple[str, ...] = ()  # passes, judges: the tasks covered
    passes: tuple[str, ...] = () # passes, smoke (v2): the run_task_passes blocks, r0 among them when the job makes
                                 # the R0 repeats (empty: v1's rule, see _pass_blocks)
    note: str = ""
    skip: str = ""               # why the job is planned but never run (a natural arm the room gate closed)
    no_placebo: bool = False     # passes, smoke, judges (v3): no placebo pass or critique
    no_second: bool = False      # judges (v3): critiques only (no second read, no R0 judge repeats)

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        return {k: v for k, v in d.items() if v not in ("", (), 0, [], None) or k in ("id", "tier")}


def dev_run_id(task: str, fold: str, variant: str, condition: str) -> str:
    return f"{task}.{fold}.{variant}.{condition}"


def fixed_run_id(task: str, variant: str, condition: str) -> str:
    return f"{task}.heldout.{variant}.{condition}"


def passes_job_id(fold: str) -> str:
    """The job of a fold's task passes: A0 for folds 1 and 2, A0.<fold> otherwise."""
    return "A0" if fold in MAIN_FOLDS else f"A0.{fold}"


def judges_job_id(fold: str) -> str:
    """The job of a fold's judge passes (the end of its shared first pass): A1 for folds 1 and 2, A1.<fold>
    otherwise. A CR run waits for it, so its call log, REFLECT's budget, never holds the shared first pass."""
    return "A1" if fold in MAIN_FOLDS else f"A1.{fold}"


def _kind_of(cond: conditions.Condition) -> str:
    return {"cr": "loop", "reflect": "reflect", "oracle": "oracle", "test_time": "test_time",
            "none": "fixed"}[cond.loop]


def is_v2() -> bool:
    """Whether the current study (config.STUDY, read at call time) is planned by plan_v2."""
    return config.STUDY in V2_STUDIES


def is_v3() -> bool:
    """Whether the current study (config.STUDY, read at call time) is planned by plan_v3."""
    return config.STUDY in V3_STUDIES


def after_v1() -> bool:
    """Whether the current study came after v1 (v2, v3): its night checks the gateway's start record and the
    analysis record, plans tier 1 only and reads its own call log. Plan dispatch reads is_v2() and is_v3()."""
    return config.STUDY != "v1"


def study_tasks() -> tuple[str, ...]:
    """The study's tasks: TASKS for v1 and v2 (config.STUDY_TASKS holds the same four), config.STUDY_TASKS for
    v3 (no squad2), read at call time."""
    return tuple(config.STUDY_TASKS) if is_v3() else TASKS


def runbook() -> str:
    """The study's run book, named in the refusals (docs/V2-RUNBOOK.md for v1 and v2)."""
    return f"docs/{config.STUDY.upper()}-RUNBOOK.md" if is_v3() else "docs/V2-RUNBOOK.md"


def place_override_problems(conds: Mapping[str, conditions.Condition]) -> list[str]:
    """Conditions that override a place setting (config._PLACES), a path setting (a config value that is a
    Path) or one of V3_FIXED_SETTINGS. conditions.NOT_OVERRIDABLE (a frozen file) predates STUDY_TASKS and
    PLANTED_REGISTRY, so a v3 night refuses them here, when it loads the conditions file (C13)."""
    fixed = set(config._PLACES) | set(V3_FIXED_SETTINGS)
    out = []
    for cid, c in conds.items():
        for name in c.overrides:
            if name in fixed or isinstance(getattr(config, name, None), Path):
                out.append(f"{cid} overrides {name}, which says where the study's files are")
    return out


def load_study_conditions(path: Path | None = None) -> dict[str, conditions.Condition]:
    """The study's conditions (conditions.load_conditions); under v3 a condition that overrides a place or path
    setting is refused (place_override_problems)."""
    conds = conditions.load_conditions(path)
    if is_v3():
        problems = place_override_problems(conds)
        if problems:
            raise conditions.ConditionError("; ".join(problems))
    return conds


def plan(conds: Mapping[str, conditions.Condition], *, tasks: Sequence[str] | None = None,
         tiers: Sequence[int] = (1, 2, 3), d_tier2: bool = False,
         natural_arm: Mapping[str, bool] | None = None) -> list[Job]:
    """Every job of the night in priority order (the held-out seal last). `tasks` defaults to TASKS.

    `natural_arm` is the room gate's verdict per task (read_natural_arm); a task whose natural arm is closed
    keeps every natural-prompt correction job in the queue with a skip reason (it is recorded, never run, and no
    seal expects it). Its fixed-prompt held-out runs stay: BASE natural is the clean reference of the planted
    causes, and they are answered from A0's cache.

    Under study v2 the queue is plan_v2's and under v3 plan_v3's (d_tier2 and tiers 2 and 3 add nothing to
    either)."""
    if is_v3():
        return plan_v3(conds, tasks=tasks, tiers=tiers, natural_arm=natural_arm)
    if is_v2():
        return plan_v2(conds, tasks=tasks, tiers=tiers, natural_arm=natural_arm)
    tasks = list(TASKS if tasks is None else tasks)
    tiers = set(tiers)
    jobs: list[Job] = []

    def need(cid: str) -> conditions.Condition:
        if cid not in conds:
            raise KeyError(f"condition {cid} is not in {config.CONDITIONS_FILE}")
        return conds[cid]

    def closed(task: str, variant: str) -> str:
        if variant == "natural" and natural_arm is not None and not natural_arm.get(task, True):
            return NO_ROOM
        return ""

    def pair(task: str, fold: str, variant: str, cid: str, *, tier: int, block: str, subsample: int = 0,
             after: str = "") -> None:
        c = need(cid)
        kind = _kind_of(c)
        rid = dev_run_id(task, fold, variant, cid)
        after = after or c.after
        skip = closed(task, variant)
        if kind == "test_time":
            jobs.append(Job(rid, block, kind, tier, task=task, fold=fold, variant=variant, condition=cid,
                            note="no runner in this repository", skip=skip))
            return
        depends: tuple[str, ...] = ()
        source = ""
        if kind in ("reflect", "oracle"):
            source = dev_run_id(task, fold, variant, "CR")
            depends = (source,)
        elif kind == "loop" and cid == "CR":
            depends = (judges_job_id(fold),)      # CR's calls are a budget: the first pass must be in the cache
        jobs.append(Job(rid, block, kind, tier, task=task, fold=fold, variant=variant, condition=cid,
                        source=source, depends=depends, after=after, skip=skip))
        jobs.append(Job(rid + ".heldout", block, "heldout", tier, task=task, fold=fold, variant=variant,
                        condition=cid, source=rid, depends=(rid,), after=after, subsample=subsample, skip=skip))

    def fixed(task: str, variant: str, cid: str, *, tier: int, block: str, version: str = "",
              run_id: str = "", subsample: int = 0) -> None:
        c = need(cid)
        version = version or c.version
        jobs.append(Job(run_id or fixed_run_id(task, variant, cid), block, "fixed", tier, task=task,
                        variant=variant, condition=cid, version=version, after=c.after, subsample=subsample))

    def ablations(block: str, tier: int, task_list: Iterable[str], variant: str, after: str = "") -> None:
        for task in task_list:
            for cid in ABLATIONS:
                pair(task, "fold1", variant, cid, tier=tier, block=block,
                     subsample=HELDOUT_SUBSAMPLE.get(task, SUBSAMPLE_DEFAULT), after=after)

    if 1 in tiers:
        jobs.append(Job("A0", "A0", "passes", 1, tasks=tuple(tasks), note="task passes, held-out and dev, R0"))
        for task in tasks:
            fixed(task, "natural", "BASE", tier=1, block="A0")
            fixed(task, "planted", "BASE", tier=1, block="A0")
            fixed(task, "natural", "PLACEBO", tier=1, block="A0")
        jobs.append(Job("A1", "A1", "judges", 1, tasks=tuple(tasks), depends=("A0",),
                        note="critiques of v0 and placebo, second reads, R0"))
        for fold in MAIN_FOLDS:
            for task in tasks:
                for variant in VARIANTS:
                    pair(task, fold, variant, "CR", tier=1, block="B")
        for fold in MAIN_FOLDS:
            for task in tasks:
                for variant in VARIANTS:
                    pair(task, fold, variant, "REFLECT", tier=1, block="C")
        if not d_tier2:
            ablations("D", 1, [t for t in ABL_TASKS_MAIN if t in tasks], "planted")
    if tiers & {1, 2}:
        jobs.append(Job("dev_seal", "seal", "seal_dev", 1, note="dev stage seal"))
        jobs.append(Job("dev_opening", "seal", "open_dev", 1, depends=("dev_seal",), note="dev gold opens"))
    if 2 in tiers:
        if d_tier2:
            ablations("D", 2, [t for t in ABL_TASKS_MAIN if t in tasks], "planted", after="dev_opening")
        for task in tasks:
            pair(task, "fold1", "planted", "ORACLE", tier=2, block="T2")
        # fold 3's shared first pass, as A0 and A1 make it for folds 1 and 2 (no held-out passes, no R0)
        a0_fold = passes_job_id(TIER2_FOLD)
        jobs.append(Job(a0_fold, "T2", "passes", 2, fold=TIER2_FOLD, tasks=tuple(tasks),
                        note=f"task passes of {TIER2_FOLD}, v0 and placebo"))
        jobs.append(Job(judges_job_id(TIER2_FOLD), "T2", "judges", 2, fold=TIER2_FOLD, tasks=tuple(tasks),
                        depends=(a0_fold,), note=f"critiques of v0 and placebo and the second read on {TIER2_FOLD}"))
        for task in tasks:
            for variant in VARIANTS:
                pair(task, TIER2_FOLD, variant, "CR", tier=2, block="T2")
        for task in tasks:
            for variant in VARIANTS:
                pair(task, TIER2_FOLD, variant, "REFLECT", tier=2, block="T2")
        ablations("T2", 2, [t for t in tasks if t not in ABL_TASKS_MAIN], "planted")
        ablations("T2", 2, tasks, "natural")
        for task in tasks:
            pair(task, "fold1", "natural", "ORACLE", tier=2, block="T2")
        for cid in ("CR-none", "REFLECT-raw", "CR-zerobreak"):
            for task in tasks:
                pair(task, "fold1", "planted", cid, tier=2, block="T2")
        for task in tasks:
            fixed(task, "planted", "PLACEBO", tier=2, block="T2")
        for cid in ("CR-noveto", "CR-nofloor"):
            for task in tasks:
                pair(task, "fold1", "planted", cid, tier=2, block="T2",
                     subsample=HELDOUT_SUBSAMPLE.get(task, SUBSAMPLE_DEFAULT))
        for task in tasks:
            pair(task, "fold1", "planted", "CR-goldflags", tier=2, block="T2")
    if 3 in tiers:
        for cid in ("J1.5", "SELF8", "J32"):
            for task in tasks:
                sub = HELDOUT_SUBSAMPLE.get(task, SUBSAMPLE_DEFAULT)
                if "TASK_MODEL" in need(cid).overrides:
                    # the same task model's own starting point, for the paired comparison
                    fixed(task, "planted", cid, tier=3, block="T3", version="v0",
                          run_id=fixed_run_id(task, "planted", f"BASE-{cid}"), subsample=sub)
                pair(task, "fold1", "planted", cid, tier=3, block="T3", subsample=sub)
        for task in tasks:
            pair(task, "fold1", "planted", "TT-repair", tier=3, block="T3")
    jobs.append(Job("heldout_seal", "seal", "seal_heldout", 0, note="held-out stage seal"))
    ids = [j.id for j in jobs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate job ids: {dup}")
    return jobs


def plan_v2(conds: Mapping[str, conditions.Condition], *, tasks: Sequence[str] | None = None,
            tiers: Sequence[int] = V2_TIERS, natural_arm: Mapping[str, bool] | None = None) -> list[Job]:
    """Study v2's queue in priority order (the module docstring): S, A0, A1, H0, B, C, then H for B and C (the
    held-out run of every CR and REFLECT run, in the same order), then D and H for D (the held-out run of every
    CR-floorK3 run), then the dev seal, the dev opening and the held-out seal. So an overrun cuts from the end:
    the descriptive CR-floorK3 runs come after every run the confirmatory families read, as v1's ablations did.
    Tier 1 only: tiers without 1 plan the held-out seal alone. Each dev and held-out job means what v1's means
    (the same runners and run ids); what differs is the order, the smoke check before any other call, and
    CR-floorK3 in place of v1's ablations, on both folds, both variants and every task, with the whole held-out
    split, waiting for A1 as CR does and for its CR run (the response cache has no run in its key, so a
    CR-floorK3 run made first would answer CR's calls up to its first different K3 decision from the cache, and
    those calls would be missing from CR's call log lines, which are REFLECT's budget). `natural_arm` closes
    natural arms as in plan() (v2 has no room gate, so main() passes None)."""
    tasks = list(TASKS if tasks is None else tasks)
    jobs: list[Job] = []
    heldout: dict[str, list[Job]] = {"B": [], "C": [], "D": []}

    def need(cid: str) -> conditions.Condition:
        if cid not in conds:
            raise KeyError(f"condition {cid} is not in {config.CONDITIONS_FILE}")
        return conds[cid]

    def closed(task: str, variant: str) -> str:
        if variant == "natural" and natural_arm is not None and not natural_arm.get(task, True):
            return NO_ROOM
        return ""

    def dev(task: str, fold: str, variant: str, cid: str, block: str) -> None:
        c = need(cid)
        kind = _kind_of(c)
        if kind not in ("loop", "reflect", "oracle"):
            raise ValueError(f"{cid} is a {kind} condition: the v2 queue runs dev runs only in blocks B to D")
        rid = dev_run_id(task, fold, variant, cid)
        skip = closed(task, variant)
        source = ""
        if kind in ("reflect", "oracle"):
            source = dev_run_id(task, fold, variant, "CR")
            depends: tuple[str, ...] = (source,)
        elif cid == FLOOR_K3:
            # its CR run too: the response cache has no run in its key, so a CR-floorK3 run made before its CR run
            # would answer CR's shared calls from the cache, and CR's call log lines (REFLECT's budget) would be
            # short
            depends = (judges_job_id(fold), dev_run_id(task, fold, variant, "CR"))
        else:
            depends = (judges_job_id(fold),)      # the first pass is in the cache, so no run makes it again
        jobs.append(Job(rid, block, kind, 1, task=task, fold=fold, variant=variant, condition=cid, source=source,
                        depends=depends, after=c.after, skip=skip))
        heldout[block].append(Job(rid + ".heldout", "H", "heldout", 1, task=task, fold=fold, variant=variant,
                                  condition=cid, source=rid, depends=(rid,), after=c.after, skip=skip))

    if 1 in set(tiers):
        jobs.append(Job(SMOKE_JOB, "S", "smoke", 1, tasks=tuple(tasks), passes=("smoke",),
                        note="smoke split, v0 natural, v0 planted, placebo natural; parse failures and the call log"))
        jobs.append(Job("A0", "A0", "passes", 1, tasks=tuple(tasks), passes=("dev", "r0"), depends=(SMOKE_JOB,),
                        note="task passes, dev folds 1 and 2, R0"))
        jobs.append(Job("A1", "A1", "judges", 1, tasks=tuple(tasks), depends=("A0",),
                        note="critiques of v0 and placebo, second reads, R0"))
        for task in tasks:
            for variant, cid in (("natural", "BASE"), ("planted", "BASE"), ("natural", "PLACEBO")):
                c = need(cid)
                jobs.append(Job(fixed_run_id(task, variant, cid), "H0", "fixed", 1, task=task, variant=variant,
                                condition=cid, version=c.version, depends=(SMOKE_JOB,), after=c.after))
        for blocks in ((("B", "CR"), ("C", "REFLECT")), (("D", FLOOR_K3),)):
            for block, cid in blocks:
                for fold in MAIN_FOLDS:
                    for task in tasks:
                        for variant in VARIANTS:
                            dev(task, fold, variant, cid, block)
            for block, _ in blocks:
                jobs.extend(heldout[block])     # the held-out runs of these dev runs, before the next blocks
        jobs.append(Job("dev_seal", "seal", "seal_dev", 1, note="dev stage seal"))
        jobs.append(Job("dev_opening", "seal", "open_dev", 1, depends=("dev_seal",), note="dev gold opens"))
    jobs.append(Job("heldout_seal", "seal", "seal_heldout", 0, note="held-out stage seal"))
    ids = [j.id for j in jobs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate job ids: {dup}")
    return jobs


def plan_v3(conds: Mapping[str, conditions.Condition], *, tasks: Sequence[str] | None = None,
            tiers: Sequence[int] = V2_TIERS, natural_arm: Mapping[str, bool] | None = None) -> list[Job]:
    """Study v3's queue in priority order (the module docstring): S, A0, A1, H0, then H (WR's held-out run of every
    (task, variant), REFLECT on every (task, fold, variant), the held-out run of every REFLECT run), then G
    (REFLECT-gate on every (task, fold, variant)), then the dev seal, the dev opening and the held-out seal. An
    overrun cuts from the end: REFLECT-gate first, then REFLECT's held-out and dev runs, never WR or BASE. Tier 1
    only, and only the tasks of config.STUDY_TASKS (a task outside them is refused). No job runs a placebo pass
    or a second read, and no job runs CR: REFLECT's budget is its own (the "rounds" budget), so it waits for A1
    only, and no REFLECT job waits for a WR job. WR waits for the BASE run of its variant, whose sealed
    outputs it repairs; REFLECT-gate waits for its REFLECT held-out run, WR and BASE. A task
    outside config.PLANTED_TASKS has no planted job (config.variants_of). `natural_arm` closes
    natural arms as in plan() (v3 has no room gate, so main() passes None)."""
    known = study_tasks()
    tasks = list(known if tasks is None else tasks)
    others = [t for t in tasks if t not in known]
    if others:
        raise ValueError(f"study {config.STUDY} runs no {', '.join(others)} (config.STUDY_TASKS: {', '.join(known)})")
    jobs: list[Job] = []

    def need(cid: str) -> conditions.Condition:
        if cid not in conds:
            raise KeyError(f"condition {cid} is not in {config.CONDITIONS_FILE}")
        return conds[cid]

    def closed(task: str, variant: str) -> str:
        if variant == "natural" and natural_arm is not None and not natural_arm.get(task, True):
            return NO_ROOM
        return ""

    base_c, refl_c, wr_c, gate_c = need("BASE"), need("REFLECT"), need(WR), need(REFLECT_GATE)
    if base_c.loop != "none" or refl_c.loop != "reflect":
        raise ValueError("v3's BASE must be a fixed-prompt condition and REFLECT a reflect condition")
    if wr_c.loop != "test_time" or dict(wr_c.overrides).get("REPAIR_SOURCE", "template") != "template":
        raise ValueError(f"{WR} must be a test_time condition with the template repair source")
    if gate_c.loop != "test_time" or dict(gate_c.overrides).get("REPAIR_SOURCE") != "reflect":
        raise ValueError(f"{REFLECT_GATE} must be a test_time condition with REPAIR_SOURCE 'reflect'")
    if 1 in set(tiers):
        jobs.append(Job(SMOKE_JOB, "S", "smoke", 1, tasks=tuple(tasks), passes=("smoke",), no_placebo=True,
                        note="smoke split, v0 natural and v0 planted (no placebo); parse failures and the call log"))
        jobs.append(Job("A0", "A0", "passes", 1, tasks=tuple(tasks), passes=("dev", "r0"), depends=(SMOKE_JOB,),
                        no_placebo=True, note="task passes of v0, dev folds 1 and 2, R0"))
        jobs.append(Job("A1", "A1", "judges", 1, tasks=tuple(tasks), depends=("A0",), no_placebo=True,
                        no_second=True, note="critiques of v0 only, read by REFLECT's first round"))
        for task in tasks:
            for variant in config.variants_of(task):
                jobs.append(Job(fixed_run_id(task, variant, "BASE"), "H0", "fixed", 1, task=task, variant=variant,
                                condition="BASE", version=base_c.version, depends=(SMOKE_JOB,), after=base_c.after))
        for task in tasks:
            for variant in config.variants_of(task):
                base = fixed_run_id(task, variant, "BASE")
                jobs.append(Job(fixed_run_id(task, variant, WR), "H", "repair_fixed", 1, task=task, variant=variant,
                                condition=WR, source=base, depends=(base,), after=wr_c.after,
                                skip=closed(task, variant)))
        reflect_dev: list[Job] = []
        for fold in MAIN_FOLDS:
            for task in tasks:
                for variant in config.variants_of(task):
                    reflect_dev.append(Job(dev_run_id(task, fold, variant, "REFLECT"), "H", "reflect", 1, task=task,
                                           fold=fold, variant=variant, condition="REFLECT",
                                           depends=(judges_job_id(fold),), after=refl_c.after,
                                           skip=closed(task, variant)))
        jobs.extend(reflect_dev)
        jobs.extend(Job(j.id + ".heldout", "H", "heldout", 1, task=j.task, fold=j.fold, variant=j.variant,
                        condition="REFLECT", source=j.id, depends=(j.id,), after=j.after, skip=j.skip)
                    for j in reflect_dev)
        for j in reflect_dev:
            refl = j.id + ".heldout"
            wr = fixed_run_id(j.task, j.variant, WR)
            base = fixed_run_id(j.task, j.variant, "BASE")
            jobs.append(Job(dev_run_id(j.task, j.fold, j.variant, REFLECT_GATE) + ".heldout", "G", "reflectgate", 1,
                            task=j.task, fold=j.fold, variant=j.variant, condition=REFLECT_GATE, source=refl,
                            depends=(refl, wr, base), after=gate_c.after, skip=j.skip))
        jobs.append(Job("dev_seal", "seal", "seal_dev", 1, note="dev stage seal"))
        jobs.append(Job("dev_opening", "seal", "open_dev", 1, depends=("dev_seal",), note="dev gold opens"))
    jobs.append(Job("heldout_seal", "seal", "seal_heldout", 0, note="held-out stage seal"))
    ids = [j.id for j in jobs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate job ids: {dup}")
    return jobs


def expected_heldout(jobs: Sequence[Job]) -> list[str]:
    """The pre-registered held-out runs: every tier-1 held-out run of the plan that is meant to run (BASE and the
    other fixed-prompt runs, the held-out runs of dev runs, and v3's WR and REFLECT-gate runs)."""
    return [j.id for j in jobs if j.tier == 1 and j.kind in HELDOUT_KINDS and not j.skip]


def main_tier_dev_runs(jobs: Sequence[Job]) -> list[str]:
    """The main tier's dev runs (tier-1 correction and reflection runs meant to run): the dev seal waits for them.
    v3's WR and REFLECT-gate are held-out runs and make no dev run."""
    return [j.id for j in jobs if j.tier == 1 and j.kind in DEV_KINDS and not j.skip]


def preregistered(conds: Mapping[str, conditions.Condition], *, tasks: Sequence[str] = (), d_tier2: bool = False,
                  natural_arm: Mapping[str, bool] | None = None) -> list[Job]:
    """The main tier as pre-registered: tier 1 over every task of the study (study_tasks(): TASKS for v1 and v2,
    config.STUDY_TASKS for v3) plus any other task named, whatever part of the queue this invocation runs, so a
    narrowed queue can never seal a stage on part of it."""
    known = study_tasks()
    names = list(known) + [t for t in tasks if t not in known]
    return plan(conds, tasks=names, tiers=(1,), d_tier2=d_tier2, natural_arm=natural_arm)


def read_natural_arm(path: Path | None = None) -> dict[str, bool] | None:
    """The room gate's natural-arm verdict per task (results/room_gate.json), or None before it exists (F3
    hashes that file, so a night that checks F3 always has it)."""
    from cr_eval import room_gate
    p = Path(path) if path is not None else room_gate.result_path()
    data = _read_json(p)
    if data is None:
        return None
    arm = data.get("natural_arm")
    if not isinstance(arm, dict):
        raise JobError(f"{p.name} holds no natural_arm verdicts")
    return {str(t): bool(v) for t, v in arm.items()}


def fold_seed(fold: str) -> int:
    n = int(fold.removeprefix("fold"))
    return int(config.FOLD_SEEDS[n - 1])


def subsample_items(task: JsonTask, items: Sequence[Item], n: int) -> list[Item]:
    """A seeded subsample of n items (file order kept); every item when n is 0 or covers them all."""
    if n <= 0 or n >= len(items):
        return list(items)

    def rank(i: Item) -> str:
        return hashlib.sha256(f"{config.SEED}:{task.name}:{i.id}".encode("utf-8")).hexdigest()

    keep = {i.id for i in sorted(items, key=rank)[:n]}
    return [i for i in items if i.id in keep]


# --------------------------------------------------------------------------- the night's context

@dataclass
class Night:
    night_id: str
    gateway: str
    conds: dict[str, conditions.Condition]
    tasks_dir: Path | None = None
    data_dir: Path | None = None
    call_log: Path | None = None
    allow_live: bool = False
    log: Callable[[str], None] = print
    freeze_problems: dict[str, list[str]] = field(default_factory=dict)
    # The pre-registered main tier (preregistered()): the held-out runs the held-out seal expects and the dev
    # runs the dev seal waits for. None: taken from the queue's own jobs (a caller that builds the queue itself).
    expect_heldout: list[str] | None = None
    main_dev: list[str] | None = None
    state: dict[str, Any] = field(default_factory=dict)      # the queue state while run_queue runs
    _tasks: dict[str, JsonTask] = field(default_factory=dict)

    @property
    def night_dir(self) -> Path:
        return Path(config.RESULTS_DIR) / "night" / self.night_id

    @property
    def runs_dir(self) -> Path:
        return Path(config.RUNS_DIR)

    def task(self, name: str) -> JsonTask:
        if name not in self._tasks:
            self._tasks[name] = studytask.study_task(name, tasks_dir=self.tasks_dir, data_dir=self.data_dir)
        return self._tasks[name]

    def log_path(self) -> Path | None:
        return self.call_log if self.call_log is not None else Path(config.CALL_LOG)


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


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def dev_opened() -> bool:
    from cr_eval import reference
    return reference.opened("dev")


# --------------------------------------------------------------------------- done or not

def _pass_blocks(job: Job) -> tuple[list[str], list[int]]:
    """(blocks, folds) of a task-pass job's passes (r0 left out): the job's own blocks when it names them (v2),
    on its one fold or folds 1 and 2; else held-out and dev of folds 1 and 2 for A0, the dev passes of its one
    fold otherwise."""
    folds = [int(job.fold.removeprefix("fold"))] if job.fold else list(MAIN_FOLDS_N)
    if job.passes:
        return [b for b in job.passes if b != "r0"], folds
    if job.fold:
        return ["dev"], folds
    return ["heldout", "dev"], folds


def _task_passes(job: Job) -> list[Any]:
    """The run_task_passes passes of a task-pass or smoke job (r0 adds none), without placebo passes when the job
    runs none (v3)."""
    mod = _script("run_task_passes")
    blocks, folds = _pass_blocks(job)
    if job.no_placebo:
        return mod.plan(blocks, list(job.tasks), folds, placebo=False)
    return mod.plan(blocks, list(job.tasks), folds)


def _wants_r0(job: Job) -> bool:
    """Whether a task-pass job makes the R0 task repeats: r0 among its blocks (v2), else A0 (no fold)."""
    return "r0" in job.passes if job.passes else not job.fold


def _judge_splits(job: Job) -> tuple[str, ...]:
    return (job.fold,) if job.fold else MAIN_FOLDS


def stale_passes(job: Job, night: Night) -> list[str]:
    """The passes of a task-pass job (A0: held-out and dev, folds 1 and 2; A0.fold3: the dev passes of fold 3; a v2
    job: the passes of its blocks, _pass_blocks) that are missing, ran under another prompt than the current
    version of their task (a spec changed after they ran), or hold failed calls. Each is listed with why."""
    rd = night.runs_dir
    m = _read_json(rd / job.id / "manifest.json") or {}
    done = {s.get("id"): s for s in m.get("passes") or () if isinstance(s, dict)}
    mod = _script("run_task_passes")
    out = []
    for p in _task_passes(job):
        s = done.get(p.id)
        if s is None:
            out.append(f"{p.id} (not run)")
            continue
        want = mod.version_of(night.task(p.task), p).prompt_sha8
        if s.get("prompt_sha8") != want:
            out.append(f"{p.id} (prompt {s.get('prompt_sha8')}, now {want})")
        elif int(s.get("errors") or 0):
            n = len(retryable_errors(rd / job.id / "passes" / f"{p.id}.jsonl"))
            if n:
                out.append(f"{p.id} ({n} failed calls to ask again)")
    return out


# Errors a second run of the same request gives again from the cache: an answer cut at max_tokens (after its one
# retry at double) is cached as it is. Every other failed call is not cached and is asked again.
SETTLED_ERRORS = ("length:",)


def retryable_errors(path: Path) -> list[str]:
    """Item ids of a pass file whose call failed in a way a new attempt may change (not a cut answer)."""
    out = []
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ["(pass file missing)"]
    for line in lines:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            out.append("(unreadable row)")
            continue
        err = row.get("error") or ""
        if err and not str(err).startswith(SETTLED_ERRORS):
            out.append(str(row.get("id")))
    return out


def is_done(job: Job, night: Night) -> bool:
    rd = night.runs_dir
    if job.kind == "passes":
        m = _read_json(rd / job.id / "manifest.json")
        return bool(m and m.get("finished") and (not _wants_r0(job) or "r0" in m) and not stale_passes(job, night))
    if job.kind == "smoke":
        m = _read_json(rd / job.id / "manifest.json")
        check = _read_json(rd / job.id / SMOKE_CHECK_FILE) or {}
        return bool(m and m.get("finished") and check.get("passed") is True and not stale_passes(job, night))
    if job.kind == "judges":
        m = _read_json(rd / job.id / "manifest.json")
        return bool(m and m.get("finished") and set(job.tasks) <= set(m.get("tasks") or ())
                    and set(_judge_splits(job)) <= set(m.get("splits") or ()))
    if job.kind in RUN_KINDS:
        return (rd / job.id / seal.SEAL_FILE).is_file()
    if job.kind == "seal_dev":
        return seal.stage_path("dev").is_file()
    if job.kind == "seal_heldout":
        return seal.stage_path("heldout").is_file()
    if job.kind == "open_dev":
        return dev_opened()
    return False


# --------------------------------------------------------------------------- the call log

def _log_records(path: Path | None) -> Iterable[dict[str, Any]]:
    log = seal.resolve_log(path)
    if log is None:
        return
    import gzip
    opener = gzip.open if log.name.endswith(".gz") else open
    with opener(log, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                return
            try:
                rec = json.loads(line.decode("utf-8", "replace"))
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                yield rec


def run_calls(run_id: str, *, task_model: str, call_log: Path | None, manifest: Mapping[str, Any] | None = None
              ) -> dict[str, Any]:
    """The calls one run made: task-model calls and the rest, from its answered lines (status 200) in the call
    log, a task answer cut at max_tokens and its retry counted as one call, as REFLECT counts its own
    (reflect.counted_lines); from the run manifest's new cache entries by model when the log holds none of its
    lines."""
    task_calls = other = 0
    mine = [reflect.slim_line(rec) for rec in _log_records(call_log) if seal.matches(rec.get("experiment"), run_id)]
    lines = len(mine)
    for rec in reflect.counted_lines(mine):
        model = rec.get("requested") or rec.get("served")
        if model == task_model:
            task_calls += 1
        else:
            other += 1
    if lines:
        return {"task_calls": task_calls, "critic_calls": other, "total": task_calls + other, "source": "call_log",
                "log_lines": lines}
    by_model = ((manifest or {}).get("calls") or {}).get("by_model") or {}
    t = int(by_model.get(task_model, 0))
    o = sum(int(v) for k, v in by_model.items() if k != task_model)
    return {"task_calls": t, "critic_calls": o, "total": t + o, "source": "manifest", "log_lines": 0}


def cr_budget(night: Night, cr_run: str) -> dict[str, Any]:
    manifest = _read_json(night.runs_dir / cr_run / "manifest.json")
    if manifest is None:
        raise JobError(f"the CR run {cr_run} has no manifest: its budget cannot be read")
    task_model = str((manifest.get("models") or {}).get("task") or config.TASK_MODEL)
    return run_calls(cr_run, task_model=task_model, call_log=night.log_path(), manifest=manifest)


# --------------------------------------------------------------------------- runners

def _label(job: Job, night: Night, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    data = {"format": NIGHT_FORMAT, "night": night.night_id, "job": job.to_dict(), "gateway": night.gateway,
            "after_dev_opening": dev_opened(), "labeled": _now()}
    data.update(extra or {})
    return data


def _seal(job: Job, night: Night, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Label a finished run folder with its place in the night, then seal it."""
    run_dir = night.runs_dir / job.id
    _write_json(run_dir / LABEL_FILE, _label(job, night, extra))
    s = seal.seal_run(run_dir, call_log=night.log_path(), experiment=job.id)
    return {"seal": {"final_prompt": s["final_prompt"]["sha256"][:12], "calls": s["call_log"].get("calls", 0)}}


def run_passes(job: Job, night: Night) -> dict[str, Any]:
    """Block A0, or the dev passes of one more fold (A0.fold3, in its own run folder, without R0), or the blocks a
    v2 job names (its smoke passes; its A0, the dev passes of folds 1 and 2 with R0). Passes already run under the
    current prompts are answered from the cache; the R0 repeats are made only when the run folder has none yet
    (they bypass the cache, so a second set would be new calls)."""
    mod = _script("run_task_passes")
    m = _read_json(night.runs_dir / job.id / "manifest.json") or {}
    blocks, folds = _pass_blocks(job)
    if _wants_r0(job) and "r0" not in m:
        blocks = blocks + ["r0"]
    argv = ["--blocks", *blocks, "--tasks", *job.tasks, "--folds", *(str(n) for n in folds), "--run-id",
            job.id, "--gateway", night.gateway, "--no-health-check"]
    if job.no_placebo:
        argv.append("--no-placebo")
    if night.allow_live:
        argv.append("--allow-live-gateway")
    if night.tasks_dir is not None:
        argv += ["--tasks-dir", str(night.tasks_dir)]
    if night.data_dir is not None:
        argv += ["--data-dir", str(night.data_dir)]
    rc = mod.main(argv, log=night.log)
    if rc != 0:
        raise JobError(f"run_task_passes exited with {rc}")
    stale = stale_passes(job, night)
    if stale:
        raise JobError(f"{len(stale)} {job.id} passes are still not done: {', '.join(stale[:5])}")
    return {}


def smoke_check(job: Job, night: Night) -> dict[str, Any]:
    """The smoke's checks, from its run folder and the study's call log (reads no gold): the task role's parse
    failures (failed calls and replies that are not JSON) over every smoke pass at most config.PARSE_FAIL_MAX,
    and every answer of a smoke pass (cached or not: a cached answer keeps the call id of the call that made it)
    a line of the call log answered by a model (status 200)."""
    rd = night.runs_dir / job.id
    m = _read_json(rd / "manifest.json") or {}
    want = [p.id for p in _task_passes(job)]
    by_id = {s.get("id"): s for s in m.get("passes") or () if isinstance(s, dict)}
    problems: list[str] = []
    missing_passes = [pid for pid in want if pid not in by_id]
    if missing_passes:
        problems.append(f"{len(missing_passes)} smoke passes did not run, first {missing_passes[0]}")
    done = [by_id[pid] for pid in want if pid in by_id]
    items = sum(int(s.get("items") or 0) for s in done)
    failed = sum(int(s.get("errors") or 0) + int(s.get("not_json") or 0) for s in done)
    share = failed / items if items else None
    if not items:
        problems.append("the smoke passes hold no item")
    elif share > config.PARSE_FAIL_MAX:
        problems.append(f"task parse failures {failed} of {items} ({share:.1%}), over {config.PARSE_FAIL_MAX:.0%}")
    answers: list[str] = []
    for pid in want:
        try:
            lines = (rd / "passes" / f"{pid}.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("call_id") and not row.get("error"):
                answers.append(str(row["call_id"]))
    log = night.log_path()
    logged = {str(rec.get("call_id")) for rec in _log_records(log)
              if rec.get("status") == reflect.CALL_LOG_ANSWERED and rec.get("call_id")}
    missing = [c for c in answers if c not in logged]
    if not answers:
        problems.append("no smoke answer to look up in the call log")
    elif missing:
        problems.append(f"{len(missing)} of {len(answers)} smoke answers are not in the call log {log} (start the "
                        f"experiment gateway with CR_STUDY={config.STUDY}; see {runbook()})")
    return {"format": SMOKE_FORMAT, "study": config.STUDY, "run": job.id, "passed": not problems,
            "problems": problems, "checked": _now(),
            "parse": {"passes": len(done), "items": items, "failed": failed,
                      "share": round(share, 4) if share is not None else None, "max": config.PARSE_FAIL_MAX},
            "call_log": {"path": str(log), "answers": len(answers), "found": len(answers) - len(missing),
                         "missing_first": missing[:5]},
            "smoke_changes": m.get("smoke_changes")}


def run_smoke(job: Job, night: Night) -> dict[str, Any]:
    """The smoke check (v2): the smoke passes (answered from the cache when they already ran), then smoke_check,
    written to the run folder. A failed check fails the job, so every job that waits for it is skipped."""
    run_passes(job, night)
    check = smoke_check(job, night)
    _write_json(night.runs_dir / job.id / SMOKE_CHECK_FILE, check)
    if not check["passed"]:
        raise JobError("smoke check failed: " + "; ".join(check["problems"]))
    return {"parse_fail_share": check["parse"]["share"], "answers_logged": check["call_log"]["found"]}


def run_judge_block(job: Job, night: Night) -> dict[str, Any]:
    """Block A1, or the judge passes of one more fold (A1.fold3, in its own run folder, without R0 repeats)."""
    mod = _script("run_judges")
    tasks = [night.task(t) for t in job.tasks]
    r0 = (0, 0) if job.fold or job.no_second else (R0_CRITIC_CALLS, R0_SECOND_CALLS)
    scope: dict[str, Any] = {}
    if job.no_placebo:
        scope["placebo"] = False            # v3 runs no placebo pass, so A0 made no placebo outputs to judge
    if job.no_second:
        scope["second_reads"] = False       # v3's A1: critiques only
    with config.override({"RUN_ID": job.id}):
        try:
            manifest = mod.run(tasks, splits=_judge_splits(job), run_id=job.id, task_calls="cached",
                               r0_critic_n=r0[0], r0_second_n=r0[1], log=night.log, **scope)
        except mod.MissingTaskCalls as e:
            raise JobError(f"task calls missing from the cache (run {passes_job_id(job.fold or MAIN_FOLDS[0])} "
                           f"first): {e}") from None
    return {"manifest_finished": manifest.get("finished")}


def _outputs_rows(task: JsonTask, items: Sequence[Item], outputs: Outputs) -> list[dict[str, Any]]:
    names = [f.name for f in task.fields]
    return [{"key": key_str((i.id, n)), "value": encode_value(outputs[(i.id, n)])}
            for i in items for n in names if (i.id, n) in outputs]


def _fresh_dir(job: Job, night: Night) -> Path:
    """The job's run folder, empty: one left by an interrupted attempt is renamed (never deleted), a sealed one
    refuses the job. The loop does the same for its own folders."""
    out = night.runs_dir / job.id
    if (out / seal.SEAL_FILE).exists():
        raise JobError(f"{job.id} is sealed")
    if out.exists() and any(out.iterdir()):
        n = 1
        while out.with_name(f"{out.name}.interrupted-{n}").exists():
            n += 1
        out.rename(out.with_name(f"{out.name}.interrupted-{n}"))
    out.mkdir(parents=True, exist_ok=True)
    return out


_heldout_dir = _fresh_dir


def _outputs_summary(task: JsonTask, outputs: Outputs) -> dict[str, Any]:
    return loop.outputs_summary(task, outputs)


def _write_heldout(job: Job, night: Night, task: JsonTask, items: Sequence[Item], outputs: Outputs,
                   prompt: Mapping[str, Any], *, source: Mapping[str, Any], started: str) -> None:
    out = night.runs_dir / job.id
    _write_json(out / "prompt_final.json", dict(prompt))
    records.append_jsonl(out / "outputs_heldout.jsonl", _outputs_rows(task, items, outputs))
    errors = sum(1 for v in outputs.values() if isinstance(v, Error))
    _write_json(out / "manifest.json", {
        "format": HELDOUT_FORMAT, "run_id": job.id, "task": task.name, "condition": job.condition,
        "variant": job.variant, "split": "heldout", "items": len(items),
        "items_sha256": hashlib.sha256("\n".join(i.id for i in items).encode("utf-8")).hexdigest(),
        "subsample": job.subsample, "source": dict(source), "prompt_sha8": prompt.get("prompt_sha8"),
        "config_sha256": conditions.config_sha256(), "overrides": dict(night.conds[job.condition].overrides),
        "task_model": task.task_model, "outputs": _outputs_summary(task, outputs), "errors": errors,
        "status": "finished", "started": started, "finished": _now(), "experiment": f"{job.id}/heldout",
    })


def run_fixed(job: Job, night: Night) -> dict[str, Any]:
    """BASE or PLACEBO (or a scope condition's own v0) on the held-out split."""
    task = night.task(job.task)
    cond = night.conds[job.condition]
    started = _now()
    with conditions.applied(cond), config.override({"RUN_ID": job.id}):
        version = prompts.v0(task, job.variant) if job.version == "v0" else prompts.placebo(task, job.variant)
        items = subsample_items(task, task.items("heldout"), job.subsample)
        _heldout_dir(job, night)
        outputs, _ = apply.run_version(task, version, items, experiment=f"{job.id}/heldout")
        _write_heldout(job, night, task, items, outputs, prompts.prompt_record(task, version),
                       source={"kind": "fixed", "version": job.version}, started=started)
    return _seal(job, night)


def _gold_flag_filter(task: JsonTask, items: Sequence[Item]) -> Callable:
    """Round-1 faults kept only where dev gold says the output is wrong (an outside judge, after the opening)."""
    from cr_eval import reference, score
    gold = reference.load_reference(task.name, [i.id for i in items], kind="dev")

    def keep(c) -> bool:
        g = gold.get(c.item_id)
        return g is not None and score.cell_right(task, c.field, c.value, g) is False

    return keep


def run_loop_job(job: Job, night: Night) -> dict[str, Any]:
    task = night.task(job.task)
    cond = night.conds[job.condition]
    items = task.items(job.fold)
    flag_filter = _gold_flag_filter(task, items) if cond.flag_filter == "dev_gold" else None
    with config.override({"RUN_ID": job.id}):
        res = loop.run(task, items=items, fold=job.fold, fold_seed=fold_seed(job.fold), run_id=job.id,
                       condition=cond.id, variant=job.variant, out_dir=night.runs_dir / job.id,
                       overrides=cond.overrides, flag_filter=flag_filter, log=night.log)
    info = {"rounds": res.rounds, "committed": res.committed, "stop_reason": res.stop_reason}
    info.update(_seal(job, night))
    return info


# What each runner does without being told: a condition setting equal to this needs no parameter.
BUILT_IN_SETTINGS = {"run_reflect": {"selection": True}, "run_oracle": {"failures": "gold", "selection": "gold"}}


def _call_with_settings(fn: Callable, kwargs: dict[str, Any], settings: Mapping[str, Any], what: str) -> Any:
    """Call fn with the condition's settings it takes as parameters. A setting it does not take refuses the job
    unless it is what fn does anyway (BUILT_IN_SETTINGS), since the condition would otherwise run as another."""
    params = inspect.signature(fn).parameters
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    built_in = BUILT_IN_SETTINGS.get(what, {})
    extra = {}
    for k, v in settings.items():
        if k in params or takes_any:
            extra[k] = v
        elif built_in.get(k) != v:
            raise JobError(f"{what} takes no {k!r} setting, so this condition cannot run as written")
    return fn(**kwargs, **extra)


def _final_system(res: Any, run_dir: Path) -> str:
    p = _read_json(run_dir / "prompt_final.json")
    if p and isinstance(p.get("system"), str) and p["system"]:
        return p["system"]
    text = getattr(res, "system_final", "") or ""
    if not text:
        raise JobError(f"{run_dir.name} left no final prompt")
    return text


def _finish_free_run(job: Job, night: Night, task: JsonTask, res: Any, extra: Mapping[str, Any]) -> dict[str, Any]:
    """Give a reflect or oracle run folder the files a seal needs, without replacing any the run wrote."""
    run_dir = night.runs_dir / job.id
    run_dir.mkdir(parents=True, exist_ok=True)
    system = _final_system(res, run_dir)
    if not (run_dir / "prompt_final.json").exists():
        _write_json(run_dir / "prompt_final.json", {
            "task": task.name, "variant": job.variant, "condition": job.condition, "prompt_sha8": llm.sha8(system),
            "system": system, "user_template": task.prompts[job.variant].user,
            "rounds": getattr(res, "rounds", None)})
    if not (run_dir / "manifest.json").exists():
        spent = getattr(res, "spent", None)
        _write_json(run_dir / "manifest.json", {
            "run_id": job.id, "task": task.name, "condition": job.condition, "fold": job.fold,
            "variant": job.variant, "status": "finished", "finished": _now(),
            "config_sha256": conditions.config_sha256(),
            "rounds": getattr(res, "rounds", None),
            "spent": dataclasses.asdict(spent) if dataclasses.is_dataclass(spent) else spent, **extra})
    info = {"rounds": getattr(res, "rounds", None)}
    info.update(_seal(job, night, extra))
    return info


def reflect_round_calls(task: JsonTask, n_items: int, *, selection: bool = True,
                        minibatches: int | None = None) -> reflect.Budget:
    """The most calls one REFLECT round can spend on a fold of `n_items`, as reflect.Reflector spends them:

    * refresh (rounds after the first): the stale items, every item outside the last accepted evaluation
      minibatch (at least min(REFLECT_EVAL_MIN_ITEMS, n) items ran there; without selection, none did), each
      run again (calls_per_item task calls) and every judged field re-judged (one critic call each);
    * one feedback and one edit call per candidate (REFLECT_MINIBATCHES candidates);
    * with selection, every candidate run on the evaluation minibatch and its changed outputs re-judged. The
      minibatch holds the items of the failures shown (at most REFLECT_MINIBATCHES x REFLECT_MINIBATCH_SIZE) and
      as many unflagged items, at least REFLECT_EVAL_MIN_ITEMS, at most n (Reflector.eval_order)."""
    n = int(n_items)
    if minibatches is None:
        minibatches = config.REFLECT_MINIBATCHES if selection else 1      # as Reflector chooses them
    mb = int(minibatches)
    cpi, judged = reflect.calls_per_item(task), reflect.judged_fields(task)
    if not selection:
        return reflect.Budget(critic_calls=n * judged + 2 * mb, task_calls=n * cpi)
    least = min(int(config.REFLECT_EVAL_MIN_ITEMS), n)
    shown = min(n, mb * int(config.REFLECT_MINIBATCH_SIZE))
    evals = min(n, max(int(config.REFLECT_EVAL_MIN_ITEMS), 2 * shown))
    stale = n - least
    return reflect.Budget(critic_calls=stale * judged + 2 * mb + mb * evals * judged,
                          task_calls=(stale + mb * evals) * cpi)


def reflect_rounds_budget(task: JsonTask, n_items: int, *, rounds: int | None = None, selection: bool = True,
                          minibatches: int | None = None) -> reflect.Budget:
    """REFLECT's "rounds" budget (config.REFLECT_BUDGET "rounds", v3): config.REFLECT_BUDGET_ROUNDS times the worst
    case of one round (reflect_round_calls), so a run of that many rounds never stops for want of budget. It
    reads no other run, so REFLECT needs no CR run before it."""
    r = int(config.REFLECT_BUDGET_ROUNDS if rounds is None else rounds)
    if r <= 0:
        raise JobError(f"REFLECT_BUDGET_ROUNDS is {r}: the rounds budget needs at least one round")
    one = reflect_round_calls(task, n_items, selection=selection, minibatches=minibatches)
    return reflect.Budget(critic_calls=r * one.critic_calls, task_calls=r * one.task_calls)


def run_reflect_job(job: Job, night: Night) -> dict[str, Any]:
    """REFLECT on one dev fold. Its budget (config.REFLECT_BUDGET): "matched" (v1, v2) reads the calls of its CR
    run (job.source) from the call log; "rounds" (v3) is reflect_rounds_budget, recorded with its caps and
    budget_from "rounds" in the manifest and night.json."""
    task = night.task(job.task)
    cond = night.conds[job.condition]
    mode = str(config.REFLECT_BUDGET)
    if mode == "rounds":
        items = task.items(job.fold)
        selection = bool(cond.settings.get("selection", True))
        budget = reflect_rounds_budget(task, len(items), selection=selection)
        one = reflect_round_calls(task, len(items), selection=selection)
        calls: dict[str, Any] = {"task_calls": budget.task_calls, "critic_calls": budget.critic_calls,
                                 "total": budget.total, "source": "rounds",
                                 "rounds": int(config.REFLECT_BUDGET_ROUNDS), "items": len(items),
                                 "per_round": {"task_calls": one.task_calls, "critic_calls": one.critic_calls}}
        budget_from = "rounds"
    elif mode == "matched":
        calls = cr_budget(night, job.source)
        budget = reflect.Budget(critic_calls=calls["critic_calls"], task_calls=calls["task_calls"])
        budget_from = job.source
    else:
        raise JobError(f"unknown REFLECT_BUDGET {mode!r} (matched or rounds)")
    out_dir = _fresh_dir(job, night)
    with conditions.applied(cond), config.override({"RUN_ID": job.id}):
        res = _call_with_settings(reflect.run_reflect, dict(
            task=task, items=task.items(job.fold), fold=job.fold, fold_seed=fold_seed(job.fold),
            variant=job.variant, budget=budget, run_id=job.id, out_dir=out_dir, call_log=night.log_path()),
            cond.settings, "run_reflect")
        return _finish_free_run(job, night, task, res, {"budget": calls, "budget_from": budget_from})


def run_oracle_job(job: Job, night: Night) -> dict[str, Any]:
    from cr_eval import oracle
    task = night.task(job.task)
    cond = night.conds[job.condition]
    calls = cr_budget(night, job.source)
    out_dir = _fresh_dir(job, night)
    with conditions.applied(cond), config.override({"RUN_ID": job.id}):
        res = _call_with_settings(oracle.run_oracle, dict(
            task=task, items=task.items(job.fold), fold=job.fold, fold_seed=fold_seed(job.fold),
            variant=job.variant, total_calls=calls["total"], run_id=job.id, out_dir=out_dir), cond.settings,
            "run_oracle")
        return _finish_free_run(job, night, task, res, {"budget": calls, "budget_from": job.source})


def system_outputs(task: JsonTask, system: str, items: Sequence[Item], variant: str, *, experiment: str,
                   prompt_sha8: str = "") -> Outputs:
    """Outputs of a free-text system prompt (a reflection's final prompt) with the task's user turn."""
    if task.layout != "joint":
        raise JobError(f"{task.name}: a free-text prompt is run on joint-layout tasks only")
    names = [f.name for f in task.fields]
    sha = prompt_sha8 or llm.sha8(system)
    out: Outputs = {}
    for item in items:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": task.user_text(item, variant)}]
        raw, _ = llm.chat("task", messages, model=task.task_model, max_tokens=task.max_tokens, prompt_version=sha,
                          experiment=experiment)
        values = task.parse(raw)
        for n in names:
            out[(item.id, n)] = values[n] if n in values else Error("the parsed reply holds no value for this field")
    return out


def run_heldout(job: Job, night: Night) -> dict[str, Any]:
    """A finished dev run's final prompt on the held-out split (or its subsample)."""
    task = night.task(job.task)
    cond = night.conds[job.condition]
    src_dir = night.runs_dir / job.source
    src_seal = src_dir / seal.SEAL_FILE
    if not src_seal.is_file():
        raise JobError(f"the dev run {job.source} is not sealed")
    source = {"run": job.source, "seal_sha256": seal.sha256_file(src_seal)}
    started = _now()
    with conditions.applied(cond), config.override({"RUN_ID": job.id}):
        items = subsample_items(task, task.items("heldout"), job.subsample)
        experiment = f"{job.id}/heldout"
        if (src_dir / "history.json").is_file():
            history = prompts.PromptHistory.load(src_dir / "history.json", task)
            head = history.head
            record = prompts.prompt_record(task, head)
            final = _read_json(src_dir / "prompt_final.json") or {}
            if final.get("prompt_sha8") and final["prompt_sha8"] != record["prompt_sha8"]:
                raise JobError(f"{job.source}: history.json does not render its prompt_final.json")
            _heldout_dir(job, night)
            outputs, _ = apply.run_version(task, head, items, experiment=experiment)
            source.update(kind="history", version=head.id)
            system = task.system_text(head)
        else:
            system = _final_system(None, src_dir)
            record = dict(_read_json(src_dir / "prompt_final.json") or {})
            record.update(task=task.name, variant=job.variant, system=system)
            record.setdefault("prompt_sha8", llm.sha8(system))
            record.setdefault("user_template", task.prompts[job.variant].user)
            _heldout_dir(job, night)
            outputs = system_outputs(task, system, items, job.variant, experiment=experiment,
                                     prompt_sha8=str(record["prompt_sha8"]))
            source.update(kind="system")
        _write_heldout(job, night, task, items, outputs, record, source=source, started=started)
        changed = system != task.system_text(prompts.v0(task, job.variant))
    # prompt_changed: the final prompt is not v0's; only such a run can make held-out calls (v0's are cached)
    return {**_seal(job, night), "prompt_changed": changed}


def heldout_closed() -> str:
    """Why no held-out run may be made now (empty when one may): the held-out stage is sealed, so the run could
    never be in the seal, or the held-out gold is open. Under v3 the queue refuses every held-out kind then."""
    if seal.stage_path("heldout").is_file():
        return "the held-out stage is sealed"
    from cr_eval import reference
    if reference.opened("heldout"):
        return "the held-out gold is open"
    return ""


def _sealed_outputs_path(night: Night, run_id: str, what: str) -> Path:
    """The outputs_heldout.jsonl of a sealed run of this night's runs folder (C6: a repair reads nothing else)."""
    run_dir = night.runs_dir / run_id
    if not (run_dir / seal.SEAL_FILE).is_file():
        raise JobError(f"the {what} run {run_id} is not sealed")
    return run_dir / "outputs_heldout.jsonl"


def _repair_info(manifest: Mapping[str, Any]) -> dict[str, Any]:
    rep = manifest.get("repair") or {}
    base = manifest.get("base") or {}
    return {"witnessed": rep.get("witnessed"), "changed": rep.get("changed"), "calls": rep.get("calls"),
            "base_sha256": str(base.get("sha256") or "")[:12]}


def run_repair_fixed_job(job: Job, night: Night) -> dict[str, Any]:
    """WR on the held-out split (fold-free): checked_reasons/repair.py with the fixed default plan on the sealed
    BASE run's outputs_heldout.jsonl (job.source), whose sha256 and seal hash the manifest records. Its re-asks
    are task calls under the experiment <run id>/heldout. A broken BASE equality raises before anything is
    written, so the run is never sealed."""
    from checked_reasons import repair
    closed = heldout_closed()
    if closed:
        raise JobError(f"{job.id} refused: {closed}")
    task = night.task(job.task)
    cond = night.conds[job.condition]
    base_path = _sealed_outputs_path(night, job.source, "BASE")
    started = _now()
    with conditions.applied(cond), config.override({"RUN_ID": job.id}):
        if config.REPAIR_SOURCE != "template":
            raise JobError(f"{job.condition} runs with REPAIR_SOURCE {config.REPAIR_SOURCE!r}, not 'template'")
        items = subsample_items(task, task.items("heldout"), job.subsample)
        out_dir = _fresh_dir(job, night)
        try:
            manifest = repair.run_heldout(task, job.variant, base_path=base_path, out_dir=out_dir, run_id=job.id,
                                          condition=job.condition, items=items, experiment=f"{job.id}/heldout",
                                          extra={"overrides": dict(cond.overrides), "subsample": job.subsample,
                                                 "night_started": started})
        except repair.RepairError as e:
            raise JobError(f"{job.id}: {e}") from None
    return {**_repair_info(manifest), **_seal(job, night)}


def run_reflectgate_job(job: Job, night: Night) -> dict[str, Any]:
    """REFLECT-gate on the held-out split: no call. On every cell WR witnesses on BASE, the value of the REFLECT
    held-out run (job.source) when it passes code and the witness no longer fires, else WR's; every other cell
    BASE's. Reads only sealed outputs: the REFLECT held-out run's, WR's and BASE's of the same variant."""
    from checked_reasons import repair
    closed = heldout_closed()
    if closed:
        raise JobError(f"{job.id} refused: {closed}")
    task = night.task(job.task)
    cond = night.conds[job.condition]
    base_path = _sealed_outputs_path(night, fixed_run_id(job.task, job.variant, "BASE"), "BASE")
    wr_path = _sealed_outputs_path(night, fixed_run_id(job.task, job.variant, WR), WR)
    reflect_path = _sealed_outputs_path(night, job.source, "REFLECT held-out")
    started = _now()
    with conditions.applied(cond), config.override({"RUN_ID": job.id}):
        if config.REPAIR_SOURCE != "reflect":
            raise JobError(f"{job.condition} runs with REPAIR_SOURCE {config.REPAIR_SOURCE!r}, not 'reflect'")
        items = subsample_items(task, task.items("heldout"), job.subsample)
        out_dir = _fresh_dir(job, night)
        try:
            manifest = repair.run_heldout(task, job.variant, base_path=base_path, out_dir=out_dir, run_id=job.id,
                                          condition=job.condition, items=items, wr_path=wr_path,
                                          reflect_path=reflect_path,
                                          extra={"overrides": dict(cond.overrides), "fold": job.fold,
                                                 "reflect_run": job.source, "subsample": job.subsample,
                                                 "night_started": started})
        except repair.RepairError as e:
            raise JobError(f"{job.id}: {e}") from None
    return {**_repair_info(manifest), **_seal(job, night)}


def _dev_runs(jobs: Sequence[Job], night: Night, upto: str) -> list[str]:
    """Sealed dev runs of the jobs before `upto` in the queue."""
    out = []
    for j in jobs:
        if j.id == upto:
            break
        if j.kind in DEV_KINDS and (night.runs_dir / j.id / seal.SEAL_FILE).is_file():
            out.append(j.id)
    return out


# A main-tier dev run with one of these statuses was attempted and will not seal tonight: the dev seal goes on
# without it (one failed run must not hold back the dev opening). Any other run not sealed holds the seal back.
ATTEMPTED = ("failed", "skipped")


def unfinished_main_tier(night: Night, jobs: Sequence[Job]) -> list[str]:
    """Main-tier dev runs that are neither sealed nor attempted and failed (or skipped for a failed dependency)
    in this night's queue: the dev seal waits for them."""
    main = night.main_dev if night.main_dev is not None else main_tier_dev_runs(jobs)
    jobs_state = night.state.get("jobs") or {}
    return [r for r in main if not (night.runs_dir / r / seal.SEAL_FILE).is_file()
            and (jobs_state.get(r) or {}).get("status") not in ATTEMPTED]


def run_seal_dev(job: Job, night: Night, jobs: Sequence[Job]) -> dict[str, Any]:
    pending = unfinished_main_tier(night, jobs)
    if pending:
        raise JobError(f"dev seal refused: {len(pending)} main-tier dev runs have not run yet (the main tier is "
                       f"not finished), first {', '.join(pending[:5])}")
    main = night.main_dev if night.main_dev is not None else []
    runs = sorted(set(_dev_runs(jobs, night, job.id))
                  | {r for r in main if (night.runs_dir / r / seal.SEAL_FILE).is_file()})
    try:
        s = seal.seal_stage("dev", runs, call_log=night.log_path())
    except seal.SealError as e:
        raise JobError(f"dev seal refused: {e}") from None
    return {"runs": len(s["runs"])}


def run_open_dev(job: Job, night: Night, jobs: Sequence[Job]) -> dict[str, Any]:
    mod = _script("open_reference")
    try:
        marker = mod.open_kind("dev", call_log=night.log_path())
    except mod.OpeningError as e:
        raise JobError(f"dev opening refused: {e}") from None
    return {"opened_at": marker.get("opened_at")}


def study_prefix() -> str:
    """The environment a command of another study needs ("CR_STUDY=v2 "), empty for v1."""
    return "" if config.STUDY == "v1" else f"CR_STUDY={config.STUDY} "


def run_seal_heldout(job: Job, night: Night, jobs: Sequence[Job]) -> dict[str, Any]:
    expect = night.expect_heldout if night.expect_heldout is not None else expected_heldout(jobs)
    runs = [j.id for j in jobs if j.kind in HELDOUT_KINDS
            and (night.runs_dir / j.id / seal.SEAL_FILE).is_file()]
    _write_json(night.night_dir / "heldout_expect.json", expect)
    try:
        s = seal.seal_stage("heldout", runs, expect=expect, call_log=night.log_path())
    except seal.SealError as e:
        raise JobError(f"held-out seal refused: {e}. When the missing runs are done: {study_prefix()}uv run "
                       f"python -I scripts/seal.py heldout --all --expect "
                       f"{(night.night_dir / 'heldout_expect.json').as_posix()}") from None
    return {"runs": len(s["runs"]), "expected": len(expect)}


RUNNERS: dict[str, Callable[[Job, Night], dict[str, Any]]] = {
    "passes": run_passes, "judges": run_judge_block, "fixed": run_fixed, "loop": run_loop_job,
    "reflect": run_reflect_job, "oracle": run_oracle_job, "heldout": run_heldout, "smoke": run_smoke,
    "repair_fixed": run_repair_fixed_job, "reflectgate": run_reflectgate_job,
}
STAGE_RUNNERS = {"seal_dev": run_seal_dev, "open_dev": run_open_dev, "seal_heldout": run_seal_heldout}


# --------------------------------------------------------------------------- the queue

def stop_time(text: str, now: _dt.datetime | None = None) -> _dt.datetime | None:
    """The next local HH:MM after `now` (None for "none")."""
    if text.lower() == "none":
        return None
    hh, mm = (int(x) for x in text.split(":"))
    now = now or _dt.datetime.now()
    t = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return t if t > now else t + _dt.timedelta(days=1)


def _state_path(night: Night) -> Path:
    return night.night_dir / "queue.json"


def load_state(night: Night) -> dict[str, Any]:
    data = _read_json(_state_path(night))
    if data and data.get("format") == NIGHT_FORMAT:
        return data
    return {"format": NIGHT_FORMAT, "night": night.night_id, "started": _now(), "jobs": {}, "order": []}


def save_state(night: Night, state: Mapping[str, Any]) -> None:
    _write_json(_state_path(night), state)


def _log_error(night: Night, job: Job, exc: BaseException) -> None:
    night.night_dir.mkdir(parents=True, exist_ok=True)
    with open(night.night_dir / "errors.log", "a", encoding="utf-8") as f:
        f.write(f"{_now()} {job.id}\n{''.join(traceback.format_exception(exc))}\n")


def run_queue(jobs: Sequence[Job], night: Night, *, stop_at: _dt.datetime | None = None,
              only: Sequence[str] | None = None, max_jobs: int | None = None, heldout_seal: bool = True,
              clock: Callable[[], _dt.datetime] = _dt.datetime.now) -> dict[str, Any]:
    """Run the queue in order; returns the state (also in results/night/<night>/queue.json)."""
    state = load_state(night)
    night.state = state
    state["order"] = [j.id for j in jobs]
    state["resumed"] = _now()
    by_id = {j.id: j for j in jobs}
    wanted = set(only) if only else None
    ran = 0
    stopped = ""

    def status(jid: str) -> str:
        return (state["jobs"].get(jid) or {}).get("status", "")

    for job in jobs:
        if job.kind == "seal_heldout":
            continue
        if wanted is not None and job.id not in wanted:
            continue
        st = state["jobs"].setdefault(job.id, {})
        st.update({"tier": job.tier, "block": job.block, "kind": job.kind})
        if is_done(job, night):
            if st.get("status") != "done":
                st.update(status="done", note="found done")
            continue
        if job.skip:
            if st.get("status") != "skipped":
                st.update(status="skipped", reason=job.skip)
                night.log(f"skip {job.id}: {job.skip}")
                save_state(night, state)
            continue
        if not stopped:
            if stop_at is not None and clock() >= stop_at:
                stopped = "the stop time passed"
            elif max_jobs is not None and ran >= max_jobs:
                stopped = "the job limit was reached"
            if stopped:
                night.log(f"queue stopped: {stopped}")
        if stopped:
            st.update(status="stopped", reason=stopped)
            continue
        missing = [d for d in job.depends if status(d) != "done" and not (d in by_id and is_done(by_id[d], night))]
        if missing:
            st.update(status="skipped", reason=f"needs {', '.join(missing)}")
            night.log(f"skip {job.id}: needs {', '.join(missing)}")
            save_state(night, state)
            continue
        if job.after == "dev_opening" and not dev_opened():
            st.update(status="skipped", reason="needs the dev opening")
            night.log(f"skip {job.id}: needs the dev opening")
            save_state(night, state)
            continue
        if job.kind == "test_time":
            st.update(status="skipped", reason=job.note or "no runner")
            save_state(night, state)
            continue
        closed = heldout_closed() if is_v3() and job.kind in HELDOUT_KINDS else ""
        if closed:
            st.update(status="failed", error=f"refused: {closed}; a held-out run made now could not be in the seal")
            night.log(f"fail {job.id}: {closed}")
            save_state(night, state)
            continue
        layer = NEEDS.get(job.kind)
        problems = night.freeze_problems.get(layer, []) if layer else []
        if problems:
            st.update(status="failed", error=f"{layer} check: " + "; ".join(problems[:5]))
            night.log(f"fail {job.id}: {layer} does not check")
            save_state(night, state)
            continue
        st.update(status="running", started=_now())
        st.pop("error", None)
        st.pop("reason", None)
        save_state(night, state)
        night.log(f"run  {job.id} ({job.block}, tier {job.tier})")
        t0 = time.perf_counter()
        try:
            if job.kind in STAGE_RUNNERS:
                info = STAGE_RUNNERS[job.kind](job, night, jobs)
            else:
                info = RUNNERS[job.kind](job, night)
        except KeyboardInterrupt:
            st.update(status="interrupted", finished=_now())
            save_state(night, state)
            raise
        except Exception as e:  # a failed job is recorded and the queue goes on
            st.update(status="failed", error=f"{type(e).__name__}: {e}", finished=_now(),
                      seconds=round(time.perf_counter() - t0, 1))
            _log_error(night, job, e)
            night.log(f"fail {job.id}: {type(e).__name__}: {e}")
        else:
            st.update(info)
            st.update(status="done", finished=_now(), seconds=round(time.perf_counter() - t0, 1))
            ran += 1
        save_state(night, state)

    seal_job = next((j for j in jobs if j.kind == "seal_heldout"), None)
    if seal_job is not None and heldout_seal and (wanted is None or seal_job.id in wanted):
        st = state["jobs"].setdefault(seal_job.id, {"tier": 0, "block": "seal", "kind": seal_job.kind})
        if is_done(seal_job, night):
            st.update(status="done", note="found done")
        else:
            try:
                info = run_seal_heldout(seal_job, night, jobs)
            except Exception as e:
                st.update(status="failed", error=f"{type(e).__name__}: {e}", finished=_now())
                _log_error(night, seal_job, e)
                night.log(f"fail {seal_job.id}: {e}")
            else:
                st.update(info)
                st.update(status="done", finished=_now())
                night.log(f"held-out seal written: {info['runs']} runs, {info['expected']} expected")
    state["stopped"] = _now()
    counts: dict[str, int] = {}
    for s in state["jobs"].values():
        counts[s.get("status", "")] = counts.get(s.get("status", ""), 0) + 1
    state["counts"] = dict(sorted(counts.items()))
    save_state(night, state)
    return state


# --------------------------------------------------------------------------- other runners

RUNNER_PID_DIR = "run"            # <results>/run/<name>.pid: a runner started by hand (A0 before the night)
SERVICE_PID_PREFIXES = ("gateway",)   # pid files of services the night needs running, never waited for
WAIT_POLL_S = 30
WAIT_LOG_EVERY_S = 300


def _pid_command(pid: int) -> str | None:
    """The command line of a live process, or None when there is no such process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else None


def other_runners(pid_dir: Path | None = None) -> list[dict[str, Any]]:
    """Runners of this repository still alive, read from <results>/run/*.pid (gateway pid files are services and are
    left out). A pid file whose process is gone, or whose pid now belongs to an unrelated program (no "scripts/"
    in its command line), does not count."""
    d = Path(pid_dir) if pid_dir is not None else Path(config.RESULTS_DIR) / RUNNER_PID_DIR
    found = []
    if not d.is_dir():
        return found
    for f in sorted(d.glob("*.pid")):
        if f.name.startswith(SERVICE_PID_PREFIXES):
            continue
        try:
            pid = int(f.read_text(encoding="utf-8").split()[0])
        except (OSError, ValueError, IndexError):
            continue
        if pid == os.getpid():
            continue
        cmd = _pid_command(pid)
        if cmd is None or (cmd and "scripts/" not in cmd):
            continue
        found.append({"file": f.name, "pid": pid, "command": cmd})
    return found


def wait_for_runners(night: Night, *, stop_at: _dt.datetime | None = None, pid_dir: Path | None = None,
                     poll_s: float = WAIT_POLL_S, clock: Callable[[], _dt.datetime] = _dt.datetime.now,
                     sleep: Callable[[float], None] | None = None) -> bool:
    """Wait until no other runner of this repository is alive (A0 started by hand shares the task model's single
    lane on the experiment gateway, and a second A0 would repeat its calls). False when the stop time passed first."""
    sleep = sleep or time.sleep
    last = 0.0
    while True:
        busy = other_runners(pid_dir)
        if not busy:
            return True
        if stop_at is not None and clock() >= stop_at:
            night.log("the stop time passed while waiting for: "
                      + ", ".join(f"{b['file']} (pid {b['pid']})" for b in busy))
            return False
        now = time.monotonic()
        if now - last >= WAIT_LOG_EVERY_S or not last:
            night.log("waiting for " + ", ".join(f"{b['file']} (pid {b['pid']}: {b['command'][:80]})" for b in busy)
                      + " to finish")
            last = now
        sleep(poll_s)


# --------------------------------------------------------------------------- preflight

def healthy(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_live(url: str) -> bool:
    u = urllib.parse.urlparse(url)
    return (u.port or (443 if u.scheme == "https" else 80)) == LIVE_PORT


def _get_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


GATEWAY_RECORD = "gateway8100.json"    # <results>/run/: written by scripts/gateway_experiment.sh for a study after v1


def _listener_pids(port: int) -> list[int] | None:
    """The pids of the processes listening on TCP `port` ([] when none), or None when lsof does not run."""
    exe = shutil.which("lsof") or ("/usr/sbin/lsof" if Path("/usr/sbin/lsof").is_file() else None)
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True,
                             timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode not in (0, 1):            # 1: no such listener
        return None
    return sorted({int(w) for w in out.stdout.split() if w.isdigit()})


def _parent_pid(pid: int) -> int | None:
    """The parent pid of a live process, or None when ps does not name one."""
    try:
        out = subprocess.run(["ps", "-o", "ppid=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return int(text) if out.returncode == 0 and text.isdigit() else None


def gateway_log_problems(gateway: str, *, run_dir: Path | None = None) -> list[str]:
    """Why the experiment gateway may not write this study's call log (empty when nothing says so), read before any
    call of a study after v1 (v2). scripts/gateway_experiment.sh started with CR_STUDY=v2 writes its start record,
    <results>/run/gateway8100.json (results/v2/run/ for v2): its pid (the gateway keeps it, since the script execs
    it), the study, the port and the call log it exported. The record must read, name this study, the port of
    `gateway` and config.CALL_LOG, and its pid must still be a running gateway whose command line ps can read.
    The process listening on the port (lsof) must be that pid or a child of it: the script execs `uv run`, whose
    python child serves the port, so a record whose pid was taken by another process after its gateway stopped
    is refused. A gateway started without CR_STUDY=v2 writes v1's log and no v2 record, so it is refused here,
    before the smoke's calls would have gone to v1's log. Reads files, the process table and the listening
    sockets only."""
    d = Path(run_dir) if run_dir is not None else Path(config.RESULTS_DIR) / RUNNER_PID_DIR
    path = d / GATEWAY_RECORD
    shown = f"{config.RESULTS_PLACE}/{RUNNER_PID_DIR}/{GATEWAY_RECORD}"
    start = (f"start it with CR_STUDY={config.STUDY} sh {freeze.gateway_script()} ({runbook()}"
             + (")" if is_v3() else ", step 4)"))
    if not path.is_file():
        return [f"no start record of the experiment gateway ({shown}): {start}"]
    rec = _read_json(path)
    if not isinstance(rec, dict):
        return [f"{shown} does not read: {start}"]
    problems = []
    if rec.get("study") != config.STUDY:
        problems.append(f"{shown} names study {rec.get('study')!r}, not {config.STUDY}")
    try:
        logged = Path(str(rec.get("call_log") or "")).resolve()
    except (OSError, RuntimeError):
        logged = None
    if not rec.get("call_log") or logged != Path(config.CALL_LOG).resolve():
        problems.append(f"the experiment gateway writes {rec.get('call_log')!r}, not this study's call log "
                        f"{config.CALL_LOG}: stop it and {start}")
    u = urllib.parse.urlparse(gateway)
    port = u.port or (443 if u.scheme == "https" else 80)
    if rec.get("port") != port:
        problems.append(f"{shown} is for port {rec.get('port')!r}, and the night's gateway is {gateway}")
    pid = rec.get("pid")
    cmd = _pid_command(pid) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None
    if cmd is None or (cmd and "gateway" not in cmd):
        problems.append(f"the gateway {shown} names (pid {pid!r}) is not running: whatever answers on port {port} "
                        f"was started otherwise; {start}")
    elif not cmd:
        problems.append(f"ps does not give the command line of pid {pid}, so the gateway {shown} names cannot be "
                        "checked")
    else:
        listeners = _listener_pids(port)
        if listeners is None:
            problems.append(f"lsof does not run, so the process listening on port {port} cannot be checked against "
                            f"the gateway {shown} names (pid {pid})")
        elif not any(p == pid or _parent_pid(p) == pid for p in listeners):
            who = f"pid {', '.join(map(str, listeners))}" if listeners else "nothing"
            problems.append(f"{who} listens on port {port}, not the gateway {shown} names (pid {pid}) or a child of "
                            f"it: the record is stale; stop whatever listens there and {start}")
    return problems


ANALYSIS_RECORD = "analysis.json"      # <results>/frozen/: the analysis record (scripts/make_figdata.py --record)


def analysis_record_problem() -> str | None:
    """Why a night of a study after v1 (v2) may not start for want of the analysis record (None when it is there).
    v2's record comes after its three freezes and before any run, and scripts/make_figdata.py --record refuses it
    once a run of the study exists, so a night without it could never be analyzed as pre-registered. The record
    passes when <results>/frozen/analysis.json reads as a JSON object that names this study and holds the copy of
    each freeze (freeze_contents). Reads one file."""
    rec = _read_json(Path(config.FROZEN_DIR) / ANALYSIS_RECORD)
    if isinstance(rec, dict) and rec.get("study") == config.STUDY and isinstance(rec.get("freeze_contents"), dict):
        return None
    return (f"no analysis record ({config.RESULTS_PLACE}/frozen/{ANALYSIS_RECORD}): make it before any run "
            f"({runbook()}" + (")" if is_v3() else ", step 3)"))


def live_log_path() -> Path:
    return Path(config.REPO_ROOT).parent / "gatewise" / "logs" / "calls.jsonl"


def preflight(night: Night, *, ollama_url: str = freeze.OLLAMA_URL, live_log: Path | None = None,
              probe: Callable[[Path], dict[str, Any]] | None = None, root: Path = ROOT,
              free_path: Path | None = None, now: float | None = None,
              pid_dir: Path | None = None) -> list[tuple[str, bool, str]]:
    """(check, passed, detail) for every check of the night's preflight. Reads only; starts nothing."""
    checks: list[tuple[str, bool, str]] = []
    busy = other_runners(pid_dir)
    checks.append(("no other runner", not busy,
                   "; ".join(f"{b['file']} names pid {b['pid']}, still running ({b['command'][:80]}); the night "
                             f"waits for it" for b in busy) or f"no live pid file in {config.RESULTS_PLACE}/run"))
    exe = shutil.which("caffeinate")
    checks.append(("caffeinate -i", exe is not None,
                   "the night starts caffeinate -i -w <pid>" if exe else "caffeinate is not on PATH"))
    checks.append(("experiment gateway not live", not is_live(night.gateway) or night.allow_live,
                   night.gateway))
    checks.append(("experiment gateway healthy", healthy(night.gateway), night.gateway.rstrip("/") + "/healthz"))
    if after_v1():
        problems = gateway_log_problems(night.gateway, run_dir=pid_dir)
        checks.append(("experiment gateway writes this study's call log", not problems,
                       "; ".join(problems) or f"{config.RESULTS_PLACE}/{RUNNER_PID_DIR}/{GATEWAY_RECORD}: "
                                               f"{config.CALL_LOG}"))
    live = Path(live_log) if live_log is not None else live_log_path()
    if live.exists():
        age = ((now or time.time()) - live.stat().st_mtime) / 60
        checks.append(("live gateway idle", age >= LIVE_IDLE_MINUTES,
                       f"its call log last changed {age:.0f} min ago (idle at {LIVE_IDLE_MINUTES} min)"))
    else:
        checks.append(("live gateway idle", True, f"no call log at {live}"))
    used = freeze.models_used()
    try:
        ps = _get_json(ollama_url.rstrip("/") + "/api/ps")
        loaded = sorted(str(m.get("name") or m.get("model")) for m in ps.get("models", []) if isinstance(m, dict))
        others = [m for m in loaded if m not in used]
        checks.append(("nothing else on Ollama", not others,
                       f"loaded: {', '.join(loaded) or 'none'}" + (f"; not ours: {', '.join(others)}" if others
                                                                    else "")))
    except Exception as e:
        checks.append(("nothing else on Ollama", False, f"{ollama_url}/api/ps: {type(e).__name__}: {e}"))
    probe = probe or freeze.Probe(ollama_url=ollama_url)
    try:
        envr = probe(root)
        problems = freeze.environment_problems(envr)
        checks.append(("model digests pinned", not problems, "; ".join(problems) or "Ollama version and digests"))
    except Exception as e:
        envr = None
        checks.append(("model digests pinned", False, f"probe failed: {type(e).__name__}: {e}"))
    for layer in ("F1", "F2", "F3"):
        try:
            problems = freeze.check(layer, root=root, frozen_dir=Path(config.FROZEN_DIR),
                                    probe=(lambda _r, e=envr: e) if (layer == "F1" and envr is not None) else None)
        except Exception as e:
            problems = [f"{type(e).__name__}: {e}"]
        checks.append((f"{layer} checks" + (" (with the environment: digests match F1)" if layer == "F1" else ""),
                       not problems, "; ".join(problems[:6]) + (" ..." if len(problems) > 6 else "")))
    if after_v1():
        problem = analysis_record_problem()
        checks.append(("the analysis record exists", problem is None,
                       problem or f"{config.RESULTS_PLACE}/frozen/{ANALYSIS_RECORD}"))
    target = free_path or Path(config.RESULTS_DIR)
    probe_dir = target if target.exists() else Path(config.REPO_ROOT)
    free = shutil.disk_usage(probe_dir).free
    checks.append(("at least 1 GB free", free >= MIN_FREE_BYTES, f"{free / 1e9:.1f} GB free at {probe_dir}"))
    return checks


def freeze_checks(layers: Iterable[str], *, root: Path = ROOT) -> dict[str, list[str]]:
    out = {}
    for layer in sorted(set(layers)):
        try:
            out[layer] = freeze.check(layer, root=root, frozen_dir=Path(config.FROZEN_DIR))
        except Exception as e:
            out[layer] = [f"{type(e).__name__}: {e}"]
    return out


# --------------------------------------------------------------------------- command line

def _plan_lines(jobs: Sequence[Job], night: Night) -> list[str]:
    lines = []
    for j in jobs:
        done = is_done(j, night)
        flag = "done" if done else ("skip" if j.kind == "test_time" or j.skip else "todo")
        extra = []
        if j.after:
            extra.append("after the dev opening")
        if j.subsample:
            extra.append(f"subsample {j.subsample}")
        if j.source and j.kind == "heldout":
            extra.append(f"prompt of {j.source}")
        if j.source and j.kind in ("reflect", "oracle"):
            extra.append(f"budget of {j.source}")
        if j.kind == "reflect" and not j.source and config.REFLECT_BUDGET == "rounds":
            extra.append(f"budget of {config.REFLECT_BUDGET_ROUNDS} rounds")
        if j.source and j.kind == "repair_fixed":
            extra.append(f"repairs {j.source}")
        if j.source and j.kind == "reflectgate":
            extra.append(f"values of {j.source}")
        if j.note:
            extra.append(j.note)
        if j.skip:
            extra.append(j.skip)
        lines.append(f"{flag:4s}  T{j.tier}  {j.block:4s}  {j.kind:12s}  {j.id}" + (f"  ({'; '.join(extra)})"
                                                                                    if extra else ""))
    return lines


def main(argv: Sequence[str] | None = None, *, log: Callable[[str], None] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", action="store_true", help="print the queue with what is done; run nothing")
    ap.add_argument("--preflight", action="store_true", help="run the night's checks; run nothing")
    ap.add_argument("--tiers", nargs="*", type=int, default=None, choices=[1, 2, 3],
                    help="default 1 2 3 (v1); study v2 plans tier 1 only")
    ap.add_argument("--tasks", nargs="*", default=None, help="default the study's tasks (study_tasks())")
    ap.add_argument("--d-tier2", action="store_true", help="block D opens tier 2 instead of ending the main tier")
    ap.add_argument("--only", nargs="*", default=None, help="run only these job ids (dependencies must be done)")
    ap.add_argument("--blocks", nargs="*", default=None,
                    help="run only the jobs of these blocks (v2: S A0 A1 H0 B C D H seal; v3: S A0 A1 H0 H G "
                         "seal), with any --only ids")
    ap.add_argument("--max-jobs", type=int, default=None, help="stop after this many jobs ran")
    ap.add_argument("--stop-at", default=STOP_AT, help="local HH:MM after which no job starts, or none")
    ap.add_argument("--night", default="", help="the night's name (default: today's date)")
    ap.add_argument("--gateway", default="", help="gateway URL (default: the experiment instance)")
    ap.add_argument("--allow-live-gateway", action="store_true")
    ap.add_argument("--no-health-check", action="store_true")
    ap.add_argument("--no-freeze-check", action="store_true", help="run without checking the freezes (recorded)")
    ap.add_argument("--no-caffeinate", action="store_true")
    ap.add_argument("--no-wait", action="store_true",
                    help="refuse to start while a runner named in <results>/run/*.pid is alive (default: wait for it)")
    ap.add_argument("--no-heldout-seal", action="store_true", help="leave the held-out seal for later")
    ap.add_argument("--call-log", type=Path, default=None, help=f"default {config.CALL_LOG}")
    ap.add_argument("--conditions", type=Path, default=None,
                    help="default the study's conditions file (tasks/conditions.json for v1, tasks/conditions_v2.json "
                         "for v2, tasks/conditions_v3.json for v3)")
    ap.add_argument("--tasks-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    say = log or (lambda s: print(s, file=sys.stderr, flush=True))
    if after_v1():
        if args.d_tier2 or (args.tiers is not None and set(args.tiers) - set(V2_TIERS)):
            say(f"refused: study {config.STUDY} plans tier 1 only (no --d-tier2, no --tiers 2 or 3)")
            return 2
        if args.call_log is not None:
            say(f"refused: study {config.STUDY} reads its own call log, {config.CALL_LOG} (no --call-log): the "
                "gateway's start record names it, and the seals, the smoke check and REFLECT's budget read it")
            return 2
        if args.only is not None and not args.only:
            say("refused: --only names no job")
            return 2
    if args.blocks is not None and not args.blocks:
        say("refused: --blocks names no block")
        return 2
    tiers = list(args.tiers) if args.tiers is not None else (list(V2_TIERS) if after_v1() else [1, 2, 3])
    if args.tasks is None:
        args.tasks = list(study_tasks())

    try:
        conds = load_study_conditions(args.conditions)
    except conditions.ConditionError as e:
        say(f"refused: {e}")
        return 2
    gateway = args.gateway or config.EXPERIMENT_GATEWAY_URL
    natural = None if after_v1() else read_natural_arm()   # v2 and v3 have no room gate: every natural arm runs
    if natural is None and "room" not in config.OPENINGS:
        say(f"study {config.STUDY} has no room gate: every natural arm is planned")
    elif natural is None:
        say("no room gate result yet: every natural arm is planned (F3 needs the result)")
    elif any(not v for v in natural.values()):
        say(f"room gate: natural arm closed for {', '.join(sorted(t for t, v in natural.items() if not v))}")
    try:
        prereg = preregistered(conds, tasks=args.tasks, d_tier2=args.d_tier2, natural_arm=natural)
    except ValueError as e:
        if not is_v3():
            raise
        say(f"refused: {e}")             # a task outside config.STUDY_TASKS, or a condition v3 cannot run
        return 2
    night = Night(night_id=args.night or time.strftime("%Y-%m-%d"), gateway=gateway, conds=conds,
                  tasks_dir=args.tasks_dir, data_dir=args.data_dir, call_log=args.call_log,
                  allow_live=args.allow_live_gateway, log=say, expect_heldout=expected_heldout(prereg),
                  main_dev=main_tier_dev_runs(prereg))
    jobs = plan(conds, tasks=args.tasks, tiers=tiers, d_tier2=args.d_tier2, natural_arm=natural)
    if args.blocks is not None:
        known = sorted({j.block for j in jobs})
        unknown = [b for b in args.blocks if b not in known]
        if unknown:
            say(f"refused: no block {', '.join(unknown)} in this queue (blocks: {', '.join(known)})")
            return 2
        args.only = list(dict.fromkeys(list(args.only or []) + [j.id for j in jobs if j.block in args.blocks]))

    if args.preflight:
        checks = preflight(night)
        for name, ok, detail in checks:
            say(f"{'ok  ' if ok else 'FAIL'}  {name}: {detail}")
        return 0 if all(ok for _, ok, _ in checks) else 1
    if args.plan:
        for line in _plan_lines(jobs, night):
            say(line)
        say(f"{len(jobs)} jobs; the held-out seal expects {len(night.expect_heldout or [])} tier-1 held-out runs "
            f"and the dev seal waits for {len(night.main_dev or [])} main-tier dev runs (all tasks)")
        return 0

    if is_live(gateway) and not args.allow_live_gateway:
        say(f"refused: {gateway} is the live gateway; use the experiment instance or --allow-live-gateway")
        return 2
    if not args.no_health_check and not healthy(gateway):
        say(f"refused: {gateway}/healthz does not answer")
        return 2
    stop_at = stop_time(args.stop_at)
    busy = other_runners()
    if busy and args.no_wait:
        say("refused: another runner is still running: "
            + ", ".join(f"{config.RESULTS_PLACE}/run/{b['file']} names pid {b['pid']}" for b in busy))
        return 2
    caffeinate = None
    if not args.no_caffeinate and shutil.which("caffeinate"):
        caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    try:
        if busy and not wait_for_runners(night, stop_at=stop_at):
            say("refused: the stop time passed before the other runner finished")
            return 2
        return _run_night(args, night, jobs, gateway, stop_at, say)
    finally:
        if caffeinate is not None:
            caffeinate.terminate()


def _run_night(args: argparse.Namespace, night: Night, jobs: list[Job], gateway: str,
               stop_at: _dt.datetime | None, say: Callable[[str], None]) -> int:
    if not args.no_health_check and not healthy(gateway):
        say(f"refused: {gateway}/healthz does not answer")
        return 2
    if after_v1() and not args.no_health_check:
        problems = gateway_log_problems(gateway)
        if problems:
            say("refused: " + "; ".join(problems))
            return 2
    if after_v1():
        problem = analysis_record_problem()
        if problem:
            say(f"refused: {problem}")
            return 2
    needed = {NEEDS[j.kind] for j in jobs if j.kind in NEEDS and not j.skip and (not args.only or j.id in args.only)
              and not is_done(j, night)}
    if args.no_freeze_check:
        night.freeze_problems = {}
        say("warning: the freezes are not checked (--no-freeze-check)")
    else:
        night.freeze_problems = freeze_checks(needed)    # outside the gateway override: the hash is the frozen one
        for layer, problems in sorted(night.freeze_problems.items()):
            if problems:
                say(f"{layer} does not check ({len(problems)} problems): {problems[0]}")
    say(f"night {night.night_id}: {len(jobs)} jobs, gateway {gateway}, "
        f"stop at {stop_at.strftime('%Y-%m-%d %H:%M') if stop_at else 'none'}")
    try:
        with config.override({"GATEWAY_URL": gateway}):
            state = run_queue(jobs, night, stop_at=stop_at, only=args.only, max_jobs=args.max_jobs,
                              heldout_seal=not args.no_heldout_seal)
            if args.no_freeze_check:
                state["freeze_check"] = "skipped"
                save_state(night, state)
    except KeyboardInterrupt:
        say("interrupted: the queue state is saved; run again to resume")
        return 130
    say(f"done: {state['counts']} (state in {_state_path(night)})")
    return 0 if not state["counts"].get("failed") else 1


if __name__ == "__main__":
    sys.exit(main())
