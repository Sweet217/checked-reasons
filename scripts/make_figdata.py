#!/usr/bin/env python3
"""The pre-registered analysis: every number of the results, from the sealed runs, into results/figdata/.

    uv run python -I scripts/make_figdata.py --check --out DIR      # gold-free outputs only, written to DIR
    uv run python -I scripts/make_figdata.py --record               # results/frozen/analysis.json, once
    uv run python -I scripts/make_figdata.py                        # after the held-out opening: results/figdata/
    uv run python -I scripts/make_figdata.py --deviation TEXT       # only if this script changed after the record
    add --dry-run to list what a mode would write (its checks run; nothing is written and no gold is read)
    add --root DIR to read another repository tree (default: this repository)

Inputs: the sealed run folders (results/runs/), the night queue (results/night/<night>/queue.json), the plan
rebuilt with scripts/run_night.py, the two stage seals, the planted registry, the room gate result, the call log,
the A0 and A1 manifests (R0) and the second reads of A1 (protected outputs). Gold is read only through
cr_eval.reference, which refuses before its opening.

Every statistic calls cr_eval.stats, cr_eval.score, cr_eval.audit or cr_eval.planted (all frozen at F3). This
script sums counts, takes plain means of a few per-run numbers, and formats values. It makes no model call and
opens no socket.

Modes:

* `--check --out DIR`: reads no gold; writes the gold-free outputs (coverage, runs, corrections without dev
  accounting, cost, calls without helped items, R0, room gate keys, the smallest significant differences) to
  DIR, never under results/.
* `--record`: writes results/frozen/analysis.json once, with this file's sha256, the freeze and stage-seal hashes,
  the hashes of the files a freeze lets change, the sha256 of notes/preregistration.md, and the queue's stop
  time. Refused once the held-out gold is open, when the record exists, when an audit file exists under
  results/scores/, when results/figdata/ exists, before both stage seals exist and the queue has stopped, when
  notes/preregistration.md does not exist, and when a frozen file outside reference/ no longer has its freeze
  hash.
* default: refused unless both dev and held-out gold are open, the record exists, names this file's sha256 and
  was made before the held-out opening (unless --deviation), the freeze and stage-seal hashes equal the record,
  every frozen code, task, data and settings file (not reference/) still has its freeze hash (the amendable
  ones their recorded hash, and notes/preregistration.md its recorded hash, unless --deviation), both stage
  seals verify, and the queue has stopped. Then writes results/figdata/ (once; with --deviation an earlier
  folder is moved aside, never deleted).

A run is used only when its queue status is done and its seal verifies; a held-out run must also be listed in
the held-out stage seal with its seal's sha256, and its manifest must name the sha256 of its dev run's seal.json,
whose own seal must verify. Every other run is left out and named with its problem; it is never repaired.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as _dt
import gzip
import importlib.util
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import conditions, config, evidence, loop, reflect  # noqa: E402
from checked_reasons import second as second_mod  # noqa: E402
from checked_reasons.records import read_jsonl  # noqa: E402
from checked_reasons.task import JsonTask  # noqa: E402
from checked_reasons.types import WORK_KINDS, Allowance, Effect  # noqa: E402
from cr_eval import audit, planted, reference, score, stats  # noqa: E402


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
night = _script("run_night")
score_all = _script("score_all")

NIGHT = "2026-12-28"
CALL_LOG_NAME = "night1.jsonl"              # the night's call log under results/calls/ (config.CALL_LOG)
FIGDATA = "figdata"
RECORD_FILE = "analysis.json"
RECORD_SHOWN = "results/frozen/analysis.json"
RECORD_FORMAT = "checked-reasons/analysis/1"
FIGDATA_FORMAT = "checked-reasons/figdata/1"
NOT_RUN = "not run"
NO_GOLD_MODE = "--check reads no gold; the default mode writes it"
VARIANTS = ("natural", "planted")
VTOK = {"natural": "NAT", "planted": "PLA"}
VSHORT = {"natural": "nat", "planted": "pla"}
MAIN_FOLDS = ("1", "2")
ALL_FOLDS = ("1", "2", "3")
FIXED_CONDITIONS = ("BASE", "PLACEBO", "BASE-SELF8")
CLUSTER_TASKS = ("squad2", "e2e")
CLUSTER_COMPS = ("CR_BASE", "CR_REFLECT", "REFLECT_BASE")
FIELD_ROW_TASKS = ("e2e", "cord")           # per-field score rows and the held-out attribution by field
SUBSET_TASK = "squad2"                      # has-answer and no-answer rows
TIER2_FOLD1 = ("CR-none", "REFLECT-raw", "CR-zerobreak", "CR-goldflags", "CR-noveto", "CR-nofloor", "J1.5", "J32")
BASE_ABLATIONS = ("CR-noreverify", "CR-nodisc")  # 14.B item 1: CR-x minus BASE on the subsample, descriptive
RECUR_ABLATION = "CR-norecur"               # 14.B item 2: its held-out attribution by field, descriptive
MINSIG_SHARES = (("D05", 5), ("D10", 10), ("D20", 20))   # 14.B item 3: discordant items, percent of n
MINSIG_ALPHA = 0.05                         # the two-sided sign test level of the smallest significant difference
MINSIG_NOTE = ("the difference at which the sign test first reaches the bar if that share of items changed by a "
               "whole item score each; it is a threshold, not power, and items that move by part of a score (e2e "
               "and cord cells, squad2 F1, items pooled over two folds) can reach the bar with a smaller mean "
               "difference")                # 14c.5 (decision u): its meaning wherever it is stated; values in points
ABL_CR_BASE = "ABL_CR_BASE"                 # 14c.3: CR minus BASE on the ablations' held-out subsample, descriptive
CR_ONLY_ROW = "CR+CR-only"                  # 14c.4: CR's own calls plus the shared first pass only CR reads
PREREG_FILE = "notes/preregistration.md"    # 14.B item 5: the record fixes its sha256
MCNEMAR_NOTE = ("descriptive, not a test (decision n): CR names a cause when a kept rule carries one of the "
                "cause's expected verdicts, written from CR's own closed verdict list, while REFLECT must name it "
                "in words, so the comparison favors CR; restoration, one gold-based measure for both, is the "
                "planted result")
OUTPUTS =("coverage", "paired", "scores", "planted", "funnel", "flag_precision", "ablations", "corrections",
           "runs", "cost", "calls_helped", "r0")
GOLD_FREE_OUTPUTS = ("coverage", "corrections", "runs", "cost", "calls_helped", "r0")
VALUE_FILES = ("values", "values_raw", "values_meta")
EFFECT_KEYS = ("drift", "protected", "sample_controls", "sample_control_breaks")
ALLOWANCE_KEYS = ("breaks_v0", "protected_v0")
assert set(EFFECT_KEYS) <= {f.name for f in dataclasses.fields(Effect)}
assert set(ALLOWANCE_KEYS) <= {f.name for f in dataclasses.fields(Allowance)}
KEY_OK = re.compile(r"R_[A-Z0-9_]+")
KINDS = ("points", "pct", "count", "p", "ratio", "claim", "hours", "rate", "text")


class Refused(Exception):
    """The analysis does not run: a check before any gold read failed, or an input does not parse."""


# --------------------------------------------------------------------------- small helpers

def sha256_file(path: Path) -> str:
    return reference.sha256_file(Path(path))


def sha256_or_none(path: Path) -> str | None:
    return sha256_file(path) if Path(path).is_file() else None


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def parse_time(text: Any) -> _dt.datetime | None:
    """A UTC time ("...Z", the seals and markers) or a local time with its offset ("...-0600", queue.json)."""
    if not isinstance(text, str) or not text:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S%z"):
        try:
            t = _dt.datetime.strptime(text, fmt)
        except ValueError:
            continue
        return t.replace(tzinfo=_dt.timezone.utc) if t.tzinfo is None else t
    return None


def script_sha256() -> str:
    return sha256_file(Path(__file__))


def results_dir() -> Path:
    return Path(config.RESULTS_DIR)


def runs_dir() -> Path:
    return Path(config.RUNS_DIR)


def figdata_dir() -> Path:
    return results_dir() / FIGDATA


def record_path() -> Path:
    return Path(config.FROZEN_DIR) / RECORD_FILE


def queue_path(night_id: str) -> Path:
    return results_dir() / "night" / night_id / "queue.json"


def scores_dir() -> Path:
    return results_dir() / "scores"


_ROOT_GIVEN = False


def seal_log() -> Path | None:
    """The call log the seal checks read: the path each seal recorded, or, under --root, that tree's own log (a
    recorded repository-relative path would otherwise point at this repository)."""
    return Path(config.CALL_LOG) if _ROOT_GIVEN else None


def tasks() -> tuple[str, ...]:
    return tuple(night.TASKS)


def fold_name(f: str) -> str:
    return f"fold{f}"


def share(k: int | None, n: int | None) -> float | None:
    return k / n if k is not None and n else None


def mean(xs: Sequence[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def root_settings(root: Path) -> dict[str, Path]:
    """config's path settings for another repository tree."""
    r = Path(root).resolve()
    res = r / "results"
    return {"TASKS_DIR": r / "tasks", "DATA_DIR": r / "data", "REFERENCE_DIR": r / "reference",
            "RESULTS_DIR": res, "RUNS_DIR": res / "runs", "FROZEN_DIR": res / "frozen", "CALLS_DIR": res / "calls",
            "CACHE_DIR": res / "cache", "CALL_LOG": res / "calls" / CALL_LOG_NAME}


@contextlib.contextmanager
def no_gold() -> Iterator[None]:
    """Gold reads refused for the block (the modes that read no gold), whatever calls them."""
    saved = (reference.load_reference, reference.load_opening)

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise Refused("this mode reads no gold")

    reference.load_reference, reference.load_opening = refuse, refuse
    try:
        yield
    finally:
        reference.load_reference, reference.load_opening = saved


# --------------------------------------------------------------------------- tokens of the value keys

def tok(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_").upper()


def task_tok(task: str) -> str:
    return tok(task)


def cond_tok(cond: str) -> str:
    """CR-none -> CRNONE, J1.5 -> J15, SELF8 -> SELF8."""
    return re.sub(r"[^A-Za-z0-9]", "", cond).upper()


def abl_tok(cond: str) -> str:
    """CR-noquote -> NOQUOTE."""
    return cond_tok(cond.removeprefix("CR-"))


def model_tok(model: str) -> str:
    """qwen3:8b -> QWEN3_8B, qwen2.5:1.5b -> QWEN25_15B."""
    return re.sub(r"[^A-Za-z0-9_]", "", str(model).replace(":", "_")).upper()


def cause_tok(cause: str) -> str:
    return tok(cause)


def group_tok(causes: Sequence[str]) -> str:
    """One token for causes that share a field: B77-D1 and B77-D6 -> B77_D1_D6."""
    parts = [str(c).split("-") for c in causes]
    out = list(parts[0])
    for p in parts[1:]:
        out += [p[-1]] if p[:-1] == parts[0][:-1] else p
    return tok("_".join(out))


# --------------------------------------------------------------------------- values.json (one display rule)

def display(raw: Any, kind: str) -> str:
    """The display string of one value (section 1.7): score points and shares as percent with one decimal, counts
    with thousands commas, p values to three significant digits, restoration and lift with two decimals."""
    if raw is None:
        return NOT_RUN
    if kind == "claim":
        return "yes" if raw else "no"
    if kind == "text":
        return str(raw)
    x = float(raw)
    if kind == "p":
        return "below 0.001" if x < 0.001 else f"{x:#.3g}"
    if kind in ("points", "pct"):
        s = f"{100 * x:.1f}"
    elif kind == "count":
        s = f"{int(round(x)):,}" if x.is_integer() else f"{x:,.1f}"
    elif kind == "ratio":
        s = f"{x:.2f}"
    elif kind == "hours":
        s = f"{x:.1f}"
    elif kind == "rate":
        s = f"{x:,.1f}"
    else:
        raise ValueError(f"unknown value kind {kind!r}")
    if s.startswith("-") and not s.strip("-0.,"):
        s = s[1:]                                     # no "-0.0"
    return s


class Values:
    """The keys of values.json with their raw value, kind and, for a key without inputs, the reason."""

    def __init__(self) -> None:
        self.raw: dict[str, Any] = {}
        self.kind: dict[str, str] = {}
        self.why: dict[str, str] = {}

    def put(self, key: str, raw: Any, kind: str, why: str | None = None) -> None:
        if not KEY_OK.fullmatch(key) or key.endswith("_TEXT"):
            raise ValueError(f"not a results key: {key!r}")
        if kind not in KINDS:
            raise ValueError(f"unknown value kind {kind!r}")
        self.kind[key] = kind
        self.raw[key] = raw
        if raw is None:
            self.why[key] = why or "its inputs were not reached"
        else:
            self.why.pop(key, None)

    def declare(self, key: str, kind: str, why: str) -> None:
        if key not in self.kind:
            self.put(key, None, kind, why)

    def k_of_n(self, base: str, k: int | None, n: int | None, why: str | None = None) -> None:
        """BASE_K, BASE_N and BASE_PCT of a share."""
        self.put(base + "_K", k, "count", why)
        self.put(base + "_N", n, "count", why)
        self.put(base + "_PCT", share(k, n), "pct", why or ("0 of 0" if n == 0 else None))

    def shown(self) -> dict[str, str]:
        return {k: display(self.raw[k], self.kind[k]) for k in sorted(self.raw)}

    def raw_map(self) -> dict[str, Any]:
        return {k: self.raw[k] for k in sorted(self.raw)}


# --------------------------------------------------------------------------- the context

@dataclass
class Ctx:
    gold: bool                                  # True in the default mode (dev and held-out gold are read)
    night_id: str
    deviation: str | None
    conds: dict[str, Any]
    jobs: list[Any]
    d_tier2: bool
    queue: dict[str, Any]
    natural: dict[str, bool] | None
    room: dict[str, Any] | None
    registry: dict[str, Any] | None
    dev_seal: dict[str, Any] | None
    heldout_seal: dict[str, Any] | None
    record_problems: list[str] = field(default_factory=list)
    by_id: dict[str, Any] = field(default_factory=dict)
    status: dict[str, dict[str, Any]] = field(default_factory=dict)
    problems: dict[str, str] = field(default_factory=dict)
    check_notes: list[str] = field(default_factory=list)   # --check: inputs the default mode leaves out of one row
    log_prefix: str | None = None
    _tasks: dict[str, JsonTask] = field(default_factory=dict)
    _verify: dict[str, list[str]] = field(default_factory=dict)
    _dev_gold: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_id = {j.id: j for j in self.jobs}

    def task(self, name: str) -> JsonTask:
        if name not in self._tasks:
            self._tasks[name] = JsonTask.load(name)
        return self._tasks[name]

    def planned(self, jid: str) -> bool:
        return jid in self.by_id

    def natural_open(self, task: str) -> bool:
        return self.natural is None or bool(self.natural.get(task, True))

    def verify(self, rid: str) -> list[str]:
        if rid not in self._verify:
            self._verify[rid] = seal.verify_run(rid, call_log=seal_log())
        return self._verify[rid]

    def usable(self, jid: str) -> bool:
        return bool((self.status.get(jid) or {}).get("usable")) and jid not in self.problems

    def why(self, jid: str) -> str | None:
        """None for a usable job, else "<job id>: <status>, <reason>"."""
        if jid not in self.by_id:
            return f"{jid}: not in the plan"
        row = self.status.get(jid) or {}
        if jid in self.problems:
            return f"{jid}: {row.get('status', 'done')}, {self.problems[jid]}"
        if row.get("usable"):
            return None
        detail = row.get("problem") or row.get("reason") or ""
        return f"{jid}: {row.get('status', 'absent')}" + (f", {detail}" if detail else "")

    def mark(self, jid: str, problem: str) -> None:
        """A run that checked but whose files do not read: left out from here on, never repaired."""
        self.problems.setdefault(jid, problem)

    def dev_ids(self, rid: str) -> list[str]:
        """The ids whose dev gold a dev run needs: its manifest's items and its critique rows' items (no gold)."""
        rd = runs_dir() / rid
        m = read_json(rd / "manifest.json") or {}
        ids = {str(i) for i in m.get("items") or []}
        if (rd / "critiques_round1.jsonl").is_file():
            ids |= {str(r["item_id"]) for r in audit.critique_rows(rd, 1)}
        return sorted(ids)

    def dev_gold(self, rid: str, task: JsonTask) -> dict[str, Any]:
        """Dev gold of a dev run's items and of its critique rows (as score_all.audit_run reads them)."""
        if rid not in self._dev_gold:
            self._dev_gold[rid] = reference.load_reference(task.name, self.dev_ids(rid), kind="dev")
        return self._dev_gold[rid]


def rebuild_plan(conds: Mapping[str, Any], queue: Mapping[str, Any]) -> tuple[list[Any], bool, dict | None]:
    """The plan whose job ids, in order, equal queue.json's order: with --d-tier2 first, then without."""
    order = list(queue.get("order") or [])
    try:
        natural = night.read_natural_arm()
    except Exception as e:  # a room gate file that does not read
        raise Refused(f"the room gate result does not read: {e}") from None
    for d_tier2 in (True, False):
        jobs = night.plan(conds, d_tier2=d_tier2, natural_arm=natural)
        if [j.id for j in jobs] == order:
            return jobs, d_tier2, natural
    raise Refused("queue.json's order matches neither the plan with --d-tier2 nor the plan without it")


def load_context(*, gold: bool, night_id: str, deviation: str | None = None,
                 record_problems: Sequence[str] = ()) -> Ctx:
    q = read_json(queue_path(night_id))
    if not isinstance(q, dict) or not isinstance(q.get("jobs"), dict):
        raise Refused(f"{queue_path(night_id).name} of night {night_id} does not read")
    try:
        conds = conditions.load_conditions()
    except Exception as e:
        raise Refused(f"tasks/conditions.json does not read: {e}") from None
    jobs, d_tier2, natural = rebuild_plan(conds, q)
    try:
        registry = planted.load_registry()
    except (OSError, ValueError, KeyError) as e:
        registry = None
        print(f"warning: the planted registry does not read: {e}", file=sys.stderr)
    room = read_json(results_dir() / "room_gate.json")
    ctx = Ctx(gold=gold, night_id=night_id, deviation=deviation, conds=conds, jobs=jobs, d_tier2=d_tier2, queue=q,
              natural=natural, room=room if isinstance(room, dict) else None, registry=registry,
              dev_seal=read_json(seal.stage_path("dev")), heldout_seal=read_json(seal.stage_path("heldout")),
              record_problems=list(record_problems))
    coverage_status(ctx)
    return ctx


# --------------------------------------------------------------------------- refusals and the record

NOT_HASHED_HERE = ("reference/",)               # gold files: the openings check them (data/ is hashed here)


def repo_root() -> Path:
    return Path(config.RESULTS_DIR).resolve().parent


def frozen_files() -> list[tuple[str, str, str, bool]]:
    """(freeze, path, sha256 at the freeze, amendable) of every code, task, data and settings file F1 to F3 hash
    ("files" and "provenance"), not the reference files, which the openings check. The freeze and seal hashes in
    the record are the bytes of F<n>.json only, so they do not show a frozen file that changed afterwards; this
    list does."""
    out = []
    for f in seal.FREEZES:
        doc = read_json(Path(config.FROZEN_DIR) / f"{f}.json") or {}
        amend = set(doc.get("amendable") or [])
        for group in ("files", "provenance"):
            for path, digest in sorted((doc.get(group) or {}).items()):
                if not str(path).startswith(NOT_HASHED_HERE):
                    out.append((f, str(path), str(digest), path in amend))
    return out


def frozen_problems() -> list[str]:
    """Frozen files (not amendable) whose bytes differ from their freeze, and settings that differ from the
    config hash F3 froze (the bootstrap resamples, the seed, the harm share and the restoration minimum)."""
    probs = [f"{path} differs from its {f} hash" for f, path, digest, amend in frozen_files()
             if not amend and sha256_or_none(repo_root() / path) != digest]
    s3 = (read_json(Path(config.FROZEN_DIR) / "F3.json") or {}).get("settings") or {}
    if s3.get("config_sha256"):
        now = config.sha256(exclude=tuple(s3.get("config_sha256_excludes") or ()))
        if now != s3["config_sha256"]:
            probs.append("the settings differ from the config hash F3 froze")
    return probs


def prereg_path() -> Path:
    return repo_root() / PREREG_FILE


def amendable_hashes() -> dict[str, str | None]:
    """The sha256 now of the files a freeze lets change (parse fixes), fixed by the record instead."""
    return {path: sha256_or_none(repo_root() / path) for _, path, _, amend in frozen_files() if amend}


def refuse_record(night_id: str) -> None:
    if reference.opened("heldout"):
        raise Refused("the held-out gold is open: the record must come before the held-out opening")
    if record_path().exists():
        raise Refused(f"{RECORD_SHOWN} exists: the analysis is recorded once")
    if scores_dir().is_dir() and any(scores_dir().glob("audit.*.json")):
        raise Refused("results/scores/ holds an audit file: the dev-gold analyses were seen before the record")
    if figdata_dir().exists():
        raise Refused("results/figdata/ exists: the analysis ran before the record")
    for stage in seal.STAGES:
        if not seal.stage_path(stage).is_file():
            raise Refused(f"the {stage} stage is not sealed: the record fixes both stage seals")
    q = read_json(queue_path(night_id))
    if not isinstance(q, dict) or not q.get("stopped"):
        raise Refused("the queue has not stopped: the record fixes its stop time")
    if not prereg_path().is_file():
        raise Refused(f"{PREREG_FILE} does not exist: the record fixes the pre-registration's sha256")
    fp = frozen_problems()
    if fp:
        raise Refused(f"frozen files changed after their freeze: {'; '.join(fp[:3])}")


def record_doc(night_id: str) -> dict[str, Any]:
    q = read_json(queue_path(night_id)) or {}
    return {"format": RECORD_FORMAT, "script": "scripts/make_figdata.py", "sha256": script_sha256(),
            "recorded_at": now_utc(), "freezes": seal.freeze_hashes(), "amendable": amendable_hashes(),
            "dev_seal": sha256_or_none(seal.stage_path("dev")),
            "heldout_seal": sha256_or_none(seal.stage_path("heldout")),
            "preregistration": {"path": PREREG_FILE, "sha256": sha256_or_none(prereg_path())},
            "scores_present": bool(scores_dir().is_dir() and any(scores_dir().glob("audit.*.json"))),
            "figdata_present": figdata_dir().exists(), "queue_stopped": q.get("stopped")}


def refuse_default(night_id: str, deviation: str | None) -> list[str]:
    """The checks of the default mode, in order; returns the record problems --deviation let through."""
    if not (reference.opened("dev") and reference.opened("heldout")):
        raise Refused("held-out gold is not open")
    rec = read_json(record_path())
    problems: list[str] = []
    if not isinstance(rec, dict):
        problems.append(f"{RECORD_SHOWN} does not exist")
    else:
        if rec.get("sha256") != script_sha256():
            problems.append("this script's sha256 is not the recorded one (it changed after the record)")
        marker = reference.read_marker("heldout") or {}
        recorded, opened_at = parse_time(rec.get("recorded_at")), parse_time(marker.get("opened_at"))
        if recorded is None or opened_at is None or not recorded < opened_at:
            problems.append("the record was not made before the held-out opening")
        changed = sorted(p for p, h in amendable_hashes().items() if (rec.get("amendable") or {}).get(p) != h)
        if changed:
            problems.append(f"files a freeze lets change differ from the record: {', '.join(changed[:3])}")
        pre = (rec.get("preregistration") or {}).get("sha256")
        if not pre:
            problems.append(f"the record holds no sha256 of {PREREG_FILE}")
        elif pre != sha256_or_none(prereg_path()):
            problems.append(f"{PREREG_FILE} differs from the record (it changed after the record)")
    if problems and not deviation:
        raise Refused("; ".join(problems))
    if isinstance(rec, dict):
        now = {"freezes": seal.freeze_hashes(), "dev_seal": sha256_or_none(seal.stage_path("dev")),
               "heldout_seal": sha256_or_none(seal.stage_path("heldout"))}
        diff = [f"freeze {k}" for k, v in now["freezes"].items() if (rec.get("freezes") or {}).get(k) != v]
        diff += [k for k in ("dev_seal", "heldout_seal") if rec.get(k) != now[k]]
        if diff:
            raise Refused(f"changed since the record: {', '.join(diff)}")
    fp = frozen_problems()
    if fp:
        raise Refused(f"frozen files changed after their freeze: {'; '.join(fp[:3])}")
    for stage in seal.STAGES:
        p = seal.verify_stage(stage, call_log=seal_log())
        if p:
            raise Refused(f"the {stage} stage seal does not verify: {'; '.join(p[:3])}")
    q = read_json(queue_path(night_id))
    if not isinstance(q, dict) or not q.get("stopped"):
        raise Refused("the queue is still going (queue.json has no stopped time)")
    if figdata_dir().exists() and not deviation:
        raise Refused("results/figdata/ exists: the analysis writes it once")
    return problems


# --------------------------------------------------------------------------- section 2: coverage

def _run_problem(ctx: Ctx, job: Any, hs_runs: Mapping[str, str]) -> str | None:
    probs = ctx.verify(job.id)
    if probs:
        return "; ".join(probs[:3])
    sp = runs_dir() / job.id / seal.SEAL_FILE
    if job.kind in ("heldout", "fixed"):
        if job.id not in hs_runs:
            return "not in the held-out stage seal"
        if hs_runs[job.id] != sha256_file(sp):
            return "its seal is not the one the held-out stage seal lists"
    if job.kind == "heldout":
        src = (read_json(runs_dir() / job.id / "manifest.json") or {}).get("source") or {}
        dev_seal = runs_dir() / job.source / seal.SEAL_FILE
        if not dev_seal.is_file():
            return f"its dev run {job.source} is not sealed"
        if src.get("seal_sha256") != sha256_file(dev_seal):
            return f"its manifest names another seal of its dev run {job.source}"
        dp = ctx.verify(job.source)
        if dp:
            return f"its dev run {job.source} does not check: {dp[0]}"
    return None


def coverage_status(ctx: Ctx) -> None:
    """Per planned job: its queue status and reason, and whether the analysis may use it (section 2.2)."""
    hs_runs = (ctx.heldout_seal or {}).get("runs") or {}
    qjobs = ctx.queue.get("jobs") or {}
    for j in ctx.jobs:
        st = qjobs.get(j.id)
        if st is None:
            status, reason = "absent", "the queue never reached it"
        else:
            status = str(st.get("status") or "absent")
            reason = st.get("reason") or st.get("error") or (j.skip or j.note if status == "skipped" else None)
        if j.kind == "test_time":
            # 2.2 item 4: TT-repair has no runner, so it reads skipped with that reason whatever the queue wrote
            # (the runner records the same when it reaches one; past the stop time the queue wrote "stopped")
            status, reason = "skipped", j.note or "no runner in this repository"
        problem, usable = None, False
        if status == "done":
            if j.kind in night.RUN_KINDS:
                problem = _run_problem(ctx, j, hs_runs)
                usable = problem is None
            else:
                usable = True
        ctx.status[j.id] = {"id": j.id, "tier": j.tier, "block": j.block, "kind": j.kind, "task": j.task or None,
                            "fold": j.fold or None, "variant": j.variant or None, "condition": j.condition or None,
                            "status": status, "reason": reason, "seconds": (st or {}).get("seconds"),
                            "usable": usable, "in_heldout_seal": j.id in hs_runs, "problem": problem}


def coverage_doc(ctx: Ctx, vals: Values) -> dict[str, Any]:
    rows, left = [], []
    for j in ctx.jobs:
        row = dict(ctx.status[j.id])
        if j.id in ctx.problems:
            row["usable"], row["problem"] = False, ctx.problems[j.id]
        rows.append(row)
        if not row["usable"]:
            left.append({"what": f"job {j.id}", "job": j.id, "status": row["status"],
                         "reason": row["problem"] or row["reason"]})
    by_tier: dict[str, dict[str, int]] = {}
    for t in ("1", "2", "3"):
        rs = [r for r in rows if str(r["tier"]) == t]
        c = {"planned": len(rs), "usable": sum(bool(r["usable"]) for r in rs)}
        for s in ("done", "stopped", "failed", "skipped", "absent", "interrupted"):
            c[s] = sum(r["status"] == s for r in rs)
        c["other"] = c["planned"] - sum(c[s] for s in ("done", "stopped", "failed", "skipped", "absent",
                                                         "interrupted"))
        by_tier[t] = c
        for k in ("planned", "done", "usable"):
            vals.put(f"R_JOBS_T{t}_{k.upper()}", c[k], "count")
    for s in ("stopped", "failed", "skipped", "absent"):
        vals.put(f"R_JOBS_{s.upper()}", sum(r["status"] == s for r in rows), "count")
    stopped = ctx.queue.get("stopped")
    vals.put("R_QUEUE_STOPPED_AT", stopped[11:16] if isinstance(stopped, str) and len(stopped) >= 16 else None,
             "text", "queue.json has no stopped time")
    summary = {"night": ctx.night_id, "started": ctx.queue.get("started"), "stopped": stopped,
               "resumed": ctx.queue.get("resumed"), "by_tier": by_tier}
    return {"rows": rows, "left_out": left, "summary": summary}


# --------------------------------------------------------------------------- section 3: held-out item scores

class Heldout:
    """Item and field scores of usable held-out runs, read once each (gold through cr_eval.reference)."""

    def __init__(self, ctx: Ctx) -> None:
        self.ctx = ctx
        self._data: dict[str, tuple[JsonTask, dict, dict]] = {}
        self._items: dict[str, dict[str, float]] = {}
        self._fields: dict[tuple[str, str], dict[str, float]] = {}

    def _load(self, rid: str) -> tuple[JsonTask, dict, dict] | None:
        if not self.ctx.gold or not self.ctx.usable(rid):
            return None
        if rid not in self._data:
            try:
                task = self.ctx.task(self.ctx.by_id[rid].task)
                outputs = score_all.read_outputs(runs_dir() / rid / score_all.HELDOUT_OUTPUTS)
                gold = reference.load_reference(task.name, list(outputs), kind="heldout")
            except (reference.NotOpened, KeyError, ValueError, OSError) as e:
                self.ctx.mark(rid, f"its held-out outputs do not read: {type(e).__name__}: {e}")
                return None
            self._data[rid] = (task, outputs, gold)
        return self._data[rid]

    def gold(self, rid: str) -> dict[str, Any] | None:
        d = self._load(rid)
        return d[2] if d else None

    def items(self, rid: str) -> dict[str, float] | None:
        if rid not in self._items:
            d = self._load(rid)
            if d is None:
                return None
            self._items[rid] = dict(score.score_run(d[0], d[1], d[2])["items"])
        return self._items[rid]

    def field(self, rid: str, name: str) -> dict[str, float] | None:
        if (rid, name) not in self._fields:
            d = self._load(rid)
            if d is None:
                return None
            self._fields[(rid, name)] = score.field_scores(d[0], d[1], d[2], name)
        return self._fields[(rid, name)]


# --------------------------------------------------------------------------- sections 4 and 5: comparisons

def run_id_of(cond: str, task: str, variant: str, fold: str) -> str:
    """The held-out run of a condition: fold-free for BASE, PLACEBO and BASE-SELF8, else the fold's dev run id
    plus ".heldout" (section 3.2)."""
    if cond in FIXED_CONDITIONS:
        return night.fixed_run_id(task, variant, cond)
    return night.dev_run_id(task, fold_name(fold), variant, cond) + ".heldout"


@dataclass(frozen=True)
class Comp:
    token: str
    a: str
    b: str
    shape: str                       # "folds" (1, 2 pooled, 3 apart), "fold1", "free" (fold-free)
    variants: tuple[str, ...]
    keys: bool = True                # written to values.json
    b_variant: str = ""              # BASE_PLA_NAT: b is BASE on the natural prompt

    def runs(self, task: str, variant: str, fold: str) -> tuple[str, str]:
        return run_id_of(self.a, task, variant, fold), run_id_of(self.b, task, self.b_variant or variant, fold)

    @property
    def labels(self) -> tuple[str, ...]:
        return {"folds": ALL_FOLDS, "fold1": ("1",), "free": ("pooled",)}[self.shape]

    @property
    def key_label(self) -> str:
        return {"folds": "pooled", "fold1": "1", "free": "pooled"}[self.shape]


def comparisons(ctx: Ctx) -> list[Comp]:
    """Every pair of section 3.3, a minus b."""
    out = [Comp("CR_BASE", "CR", "BASE", "folds", VARIANTS),
           Comp("REFLECT_BASE", "REFLECT", "BASE", "folds", VARIANTS),
           Comp("CR_REFLECT", "CR", "REFLECT", "folds", VARIANTS),
           Comp("PLACEBO_BASE", "PLACEBO", "BASE", "free", VARIANTS),
           Comp("ORACLE_BASE", "ORACLE", "BASE", "fold1", VARIANTS)]
    out += [Comp("CR_" + abl_tok(x), "CR", x, "fold1", VARIANTS) for x in night.ABLATIONS]
    for c in TIER2_FOLD1:
        out.append(Comp(cond_tok(c) + "_BASE", c, "BASE", "fold1", ("planted",)))
        out.append(Comp(cond_tok(c) + "_CR", c, "CR", "fold1", ("planted",), keys=False))
    out.append(Comp("SELF8_BASE", "SELF8", "BASE-SELF8", "fold1", ("planted",)))
    out.append(Comp("BASE_PLA_NAT", "BASE", "BASE", "free", ("planted",), b_variant="natural"))
    return [c for c in out if c.a in ctx.conds or c.a in FIXED_CONDITIONS]


def abl_base_comp(cond: str) -> Comp:
    """14.B item 1: an ablation minus BASE on the ablation's own held-out subsample (fold 1), paired as the
    tier-2 subsample conditions are. Descriptive: in no Holm family, no claim, and not in paired.json (its rows
    go into ablations.json)."""
    return Comp("ABL_" + abl_tok(cond) + "_BASE", cond, "BASE", "fold1", VARIANTS, keys=False)


def abl_cr_base_runs(ctx: Ctx, task: str, variant: str) -> tuple[str, str, list[str]] | None:
    """14c.3: the CR fold-1 held-out run the ablations are compared with, BASE, and the planned ablation held-out
    runs of the task and variant; None when CR, BASE or every ablation is not planned."""
    a, b = run_id_of("CR", task, variant, "1"), run_id_of("BASE", task, variant, "1")
    abl = [r for r in (run_id_of(x, task, variant, "1") for x in night.ABLATIONS) if ctx.planned(r)]
    return (a, b, abl) if ctx.planned(a) and ctx.planned(b) and abl else None


def abl_cr_base(ctx: Ctx, H: Heldout, task: str, variant: str) -> dict[str, Any] | None:
    """14c.3 (decision r): CR minus BASE on the items of the ablations' held-out subsample (the seeded subsample
    of night.subsample_items, the same for every ablation of a task), so that "CR-x hurts more items than CR" is
    read on the same items as CR-x minus BASE. CR is the fold-1 held-out run the ablations are compared with. The
    items are those the usable ablation runs scored; runs that do not read are named in items_left_out, and
    ablation runs that scored different item sets leave the row without numbers. Descriptive: no family, no
    claim, not in paired.json."""
    runs = abl_cr_base_runs(ctx, task, variant)
    if runs is None:
        return None
    a, b, abl = runs
    comp = Comp(ABL_CR_BASE, "CR", "BASE", "fold1", VARIANTS, keys=False)
    sub = max(int(ctx.by_id[r].subsample or 0) for r in abl)
    row = empty_row(task, variant, "1", comp, runs=(a, b), subsample=sub)
    row.update(items_from=[], items_left_out=[])
    reason = _join(ctx.why(a), ctx.why(b))
    if reason is None and not ctx.gold:
        reason = NO_GOLD_MODE
    if reason is None:
        sets = []
        for r in abl:
            got = H.items(r) if ctx.why(r) is None else None
            if got is None:
                row["items_left_out"].append(ctx.why(r) or f"{r}: its held-out outputs do not read")
            else:
                row["items_from"].append(r)
                sets.append(set(got))
        sa, sb = H.items(a), H.items(b)
        if sa is None or sb is None:
            reason = _join(ctx.why(a), ctx.why(b)) or "the CR or BASE held-out outputs do not read"
        elif not sets:
            reason = _join(*row["items_left_out"]) or "no ablation held-out run reads"
        elif any(x != sets[0] for x in sets):
            reason = f"the ablation held-out runs of {task} {variant} did not score one item set"
        else:
            ids = sets[0]
            s = stats.paired_summary({i: x for i, x in sb.items() if i in ids},
                                     {i: x for i, x in sa.items() if i in ids})
            if s["n"]:
                _fill(row, s)
            else:
                reason = "CR and BASE share no item of the subsample"
    row["reason"] = reason
    return {"rows": {"1": row}, "closed": variant == "natural" and not ctx.natural_open(task)}


def comp_planned(ctx: Ctx, comp: Comp, task: str, variant: str) -> dict[str, tuple[str, str]]:
    out = {}
    for f in comp.labels:
        a, b = comp.runs(task, variant, f)
        if ctx.planned(a) and ctx.planned(b):
            out[f] = (a, b)
    return out


def empty_row(task: str, variant: str, fold: str, comp: Comp, *, reason: str | None = None,
              runs: Sequence[str] = (), fold_free: bool = False, subsample: int = 0) -> dict[str, Any]:
    row = {"task": task, "variant": variant, "fold": fold, "a": comp.a, "b": comp.b, "n": 0, "mean_diff": None,
           "lo": None, "hi": None, "helped": None, "hurt": None, "unchanged": None, "only_base": None,
           "only_other": None, "sign_p": None, "p_holm": None, "p_holm8": None, "family": "descriptive",
           "fold_means": None, "helps": None, "no_harm": None, "beats": None, "cluster_lo": None,
           "cluster_hi": None, "cluster_claim_changed": None, "fold_free": fold_free, "subsample": subsample,
           "runs": list(runs), "reason": reason, "complete": False}
    if comp.b_variant:
        row["b_variant"] = comp.b_variant
    return row


def _fill(row: dict[str, Any], s: Mapping[str, Any]) -> dict[str, Any]:
    row.update({"n": s["n"], "mean_diff": s["mean_diff"], "lo": s["low"], "hi": s["high"], "helped": s["helped"],
                "hurt": s["hurt"], "unchanged": s["unchanged"], "only_base": s["only_base"],
                "only_other": s["only_other"], "sign_p": s["sign_p"], "complete": True})
    return row


def complete_test(r: Mapping[str, Any] | None) -> bool:
    """A row whose planned inputs are all there: a fold row with items; a pooled row with every planned fold; an
    across-task row with every open task complete. Only such a row enters a Holm family with its own p, carries
    a claim, or fills a values.json key. A partial row is still written, with its numbers and its reason."""
    return bool(r and r.get("n") and r.get("complete") and r.get("sign_p") is not None)


def _join(*reasons: str | None) -> str | None:
    rs = [r for r in reasons if r]
    return "; ".join(rs) if rs else None


def _cases(rows: Mapping[str, Mapping[str, Any]], folds: Sequence[str]) -> list[dict[str, int]]:
    """claim_no_harm cases of the given folds; a fold without data enters with n = 0 (which fails the claim)."""
    out = []
    for f in folds:
        r = rows.get(f) or {}
        out.append({"helped": int(r.get("helped") or 0), "hurt": int(r.get("hurt") or 0), "n": int(r.get("n") or 0)})
    return out


def task_comparison(ctx: Ctx, H: Heldout, comp: Comp, task: str, variant: str) -> dict[str, Any] | None:
    """Per-fold rows (4.1) and, for the fold comparisons, the pooled rows (4.2) of one task and variant."""
    planned = comp_planned(ctx, comp, task, variant)
    if not planned:
        return None
    closed = variant == "natural" and not ctx.natural_open(task)
    sub = max(int(ctx.by_id[x].subsample or 0) for pair in planned.values() for x in pair)
    free = comp.shape == "free"
    rows: dict[str, dict[str, Any]] = {}
    diffs: dict[str, dict[str, float]] = {}
    summ: dict[str, dict[str, Any]] = {}
    for f, (a, b) in planned.items():
        reason = _join(ctx.why(a), ctx.why(b))
        sa = sb = None
        if reason is None:
            sa, sb = H.items(a), H.items(b)
            reason = _join(ctx.why(a), ctx.why(b)) if sa is None or sb is None else None
        if reason is None and not ctx.gold:
            reason = NO_GOLD_MODE
        row = empty_row(task, variant, f, comp, reason=reason, runs=(a, b), fold_free=free, subsample=sub)
        if reason is None:
            s = stats.paired_summary(sb, sa)
            if s["n"]:
                _fill(row, s)
                summ[f] = s
                diffs[f] = stats.paired(sb, sa)["diffs"]
            else:
                row["reason"] = "the two runs share no item"
        rows[f] = row
    if comp.shape == "folds":
        for label, folds in (("pooled", MAIN_FOLDS), ("pooled_1_3", ALL_FOLDS)):
            row = empty_row(task, variant, label, comp, subsample=sub,
                            runs=[x for f in folds if f in planned for x in planned[f]])
            have = [f for f in folds if f in diffs]
            missing = [(rows.get(f) or {}).get("reason") or f"fold {f} not planned" for f in folds if f not in diffs]
            if not have:
                row["reason"] = _join(*missing) or "no fold"
                rows[label] = row
                continue
            pooled = stats.pool_folds({f: diffs[f] for f in have})
            cnt = stats.paired({i: 0.0 for i in pooled}, pooled)
            m, lo, hi = stats.bootstrap_mean(list(pooled.values()))
            row.update({"n": cnt["n"], "mean_diff": m, "lo": lo, "hi": hi, "helped": cnt["helped"],
                        "hurt": cnt["hurt"], "unchanged": cnt["unchanged"],
                        "only_base": sum(summ[f]["only_base"] for f in have),
                        "only_other": sum(summ[f]["only_other"] for f in have),
                        "sign_p": stats.sign_test(cnt["helped"], cnt["hurt"]),
                        "fold_means": [summ[f]["mean_diff"] if f in summ else None for f in folds],
                        "reason": _join(*missing), "complete": not missing})
            if label == "pooled":
                # a fold that is missing fails every claim: helps and no_harm read it as None and n = 0, and
                # beats, whose rule reads only the pooled bound, is not taken from one fold either
                if comp.token in ("CR_BASE", "REFLECT_BASE"):
                    row["helps"] = stats.claim_helps(lo, row["fold_means"])
                if comp.token == "CR_BASE":
                    row["no_harm"] = stats.claim_no_harm(_cases(rows, MAIN_FOLDS))
                if comp.token == "CR_REFLECT":
                    row["beats"] = stats.claim_beats(lo) if not missing else False
            diffs[label] = pooled
            rows[label] = row
    return {"rows": rows, "diffs": diffs, "summ": summ, "closed": closed, "planned": planned}


def all_comparison(ctx: Ctx, comp: Comp, variant: str, per: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Across tasks, equal weight, task-stratified (4.3): fold "pooled", "pooled_1_3" and "3" of the fold
    comparisons, fold "1" of the fold-1 comparisons, "pooled" of the fold-free ones."""
    labels = {"folds": ("pooled", "pooled_1_3", "3"), "fold1": ("1",), "free": ("pooled",)}[comp.shape]
    open_tasks = [t for t in tasks() if t in per and not per[t]["closed"]]
    closed = [t for t in tasks() if t in per and per[t]["closed"]]
    rows: dict[str, dict[str, Any]] = {}
    diffs: dict[str, dict[str, list[float]]] = {}
    for row_label in labels:
        sub = max([int(per[t]["rows"][row_label]["subsample"] or 0) for t in open_tasks if row_label in per[t]["rows"]] or [0])
        row = empty_row("ALL", variant, row_label, comp, fold_free=comp.shape == "free", subsample=sub)
        groups = {t: per[t]["diffs"][row_label] for t in open_tasks if per[t]["diffs"].get(row_label)}
        notes = [f"{t}: {(per[t]['rows'].get(row_label) or {}).get('reason') or 'not planned'}"
                 for t in open_tasks if t not in groups or not complete_test(per[t]["rows"].get(row_label))]
        notes += [f"{t}: the room gate closed its natural arm" for t in closed]
        row["reason"] = _join(*notes)
        row["runs"] = [x for t in groups for x in per[t]["rows"][row_label]["runs"]]
        if groups:
            point, lo, hi = stats.stratified_bootstrap_mean({t: list(d.values()) for t, d in groups.items()})
            trows = [per[t]["rows"][row_label] for t in groups]
            helped, hurt = sum(r["helped"] for r in trows), sum(r["hurt"] for r in trows)
            row.update({"n": sum(r["n"] for r in trows), "mean_diff": point, "lo": lo, "hi": hi, "helped": helped,
                        "hurt": hurt, "unchanged": sum(r["unchanged"] for r in trows),
                        "only_base": sum(r["only_base"] or 0 for r in trows),
                        "only_other": sum(r["only_other"] or 0 for r in trows),
                        "sign_p": stats.sign_test(helped, hurt),
                        # an equal-weight mean over some of the open tasks is not the across-task estimate
                        "complete": all(complete_test(per[t]["rows"].get(row_label)) for t in open_tasks)})
            if row_label == "pooled" and comp.shape == "folds":
                fm = []
                for f in MAIN_FOLDS:
                    ms = [(per[t]["rows"].get(f) or {}).get("mean_diff") for t in open_tasks]
                    fm.append(None if not ms or any(m is None for m in ms) else sum(ms) / len(ms))
                row["fold_means"] = fm
                if comp.token in ("CR_BASE", "REFLECT_BASE"):
                    row["helps"] = stats.claim_helps(lo, fm)
                if comp.token == "CR_BASE":
                    cases = [c for t in open_tasks for c in _cases(per[t]["rows"], MAIN_FOLDS)]
                    row["no_harm"] = stats.claim_no_harm(cases)
                if comp.token == "CR_REFLECT":
                    row["beats"] = stats.claim_beats(lo) if row["complete"] else False
            diffs[row_label] = {t: list(d.values()) for t, d in groups.items()}
        elif not ctx.gold and not notes:
            row["reason"] = NO_GOLD_MODE
        rows[row_label] = row
    return {"rows": rows, "diffs": diffs, "closed": False, "open": open_tasks, "closed_tasks": closed}


def apply_families(data: dict[tuple[str, str, str], dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Holm families of section 4.4, each in its fixed input order. A planned test without usable runs enters
    with p = 1 and is named; a natural test the room gate closed is not a planned test."""
    fam: dict[str, list[tuple[str, str, str, str]]] = {}
    for comp_tok, letter, tfam in (("CR_BASE", "P", "PT"), ("CR_REFLECT", "S", "ST")):
        for v in VARIANTS:
            d = data.get((comp_tok, "ALL", v))
            if d and d["open"]:
                fam.setdefault(letter, []).append((comp_tok, "ALL", v, "pooled"))
        for v in VARIANTS:
            for t in tasks():
                d = data.get((comp_tok, t, v))
                if d and not d["closed"]:
                    fam.setdefault(f"{tfam}.{VSHORT[v]}", []).append((comp_tok, t, v, "pooled"))
    for t in tasks():
        for v in VARIANTS:
            for x in night.ABLATIONS:
                d = data.get(("CR_" + abl_tok(x), t, v))
                if d and not d["closed"] and "1" in d["rows"]:
                    fam.setdefault(f"A.{t}.{v}", []).append(("CR_" + abl_tok(x), t, v, "1"))

    def row_of(key: tuple[str, str, str, str]) -> dict[str, Any]:
        return data[key[:3]]["rows"][key[3]]

    def p_in(r: Mapping[str, Any]) -> float:
        # a pooled test with a fold missing, or an across-task test with a task missing, is not the planned
        # test: it enters with p = 1 like a test that did not run (its own numbers stay in its row)
        return float(r["sign_p"]) if complete_test(r) else 1.0

    listing: dict[str, list[dict[str, Any]]] = {}
    for name, keys in fam.items():
        rows = [row_of(k) for k in keys]
        adj = stats.holm([p_in(r) for r in rows])
        listing[name] = []
        for r, a in zip(rows, adj):
            r["family"] = name
            missing = not complete_test(r)
            r["p_holm"] = None if missing else a
            if missing:
                r["reason"] = _join(r["reason"], f"enters family {name} with p = 1")
            listing[name].append({"task": r["task"], "variant": r["variant"], "a": r["a"], "b": r["b"],
                                  "fold": r["fold"], "p": p_in(r), "p_holm": a, "missing": missing})
    for comp_tok, tfam in (("CR_BASE", "PT"), ("CR_REFLECT", "ST")):
        keys = fam.get(f"{tfam}.nat", []) + fam.get(f"{tfam}.pla", [])
        rows = [row_of(k) for k in keys]
        for r, a in zip(rows, stats.holm([p_in(r) for r in rows]) if rows else []):
            r["p_holm8"] = a if complete_test(r) else None
    return listing


def cluster_map(ctx: Ctx, task: str, ids: Iterable[str]) -> dict[str, str]:
    """squad2: the article of each item (meta.article_index, else meta.article); e2e: the meaning representation,
    the canonical JSON of each item's held-out gold row. Read for held-out ids only, after the opening."""
    ids = sorted(set(ids))
    if not ids:
        return {}
    if task == "squad2":
        want, out = set(ids), {}
        with open(Path(config.DATA_DIR) / task / "items.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("id") in want:
                    meta = r.get("meta") or {}
                    c = meta.get("article_index", meta.get("article"))
                    out[r["id"]] = str(c) if c is not None else "item:" + r["id"]
        return {i: out.get(i, "item:" + i) for i in ids}
    gold = reference.load_reference(task, ids, kind="heldout")
    return {i: json.dumps(gold[i], sort_keys=True, ensure_ascii=False) for i in ids}


def cluster_check(ctx: Ctx, data: dict[tuple[str, str, str], dict[str, Any]],
                  why: dict[str, str] | None = None) -> dict[str, int | None]:
    """Section 4.6: the cluster-bootstrap interval of the pooled per-task rows of squad2 and e2e, and whether a
    claim reads differently with it. A task whose clusters do not read gets None, and its reason goes into `why`."""
    counts: dict[str, int | None] = {}
    for task in CLUSTER_TASKS:
        keys = [(c, task, v) for c in CLUSTER_COMPS for v in VARIANTS if (c, task, v) in data]
        ids = {i for k in keys for i in (data[k]["diffs"].get("pooled") or {})}
        if not ids:
            counts[task] = None
            continue
        try:
            cmap = cluster_map(ctx, task, ids)
        except (reference.NotOpened, OSError, KeyError, ValueError) as e:
            counts[task] = None
            if why is not None:
                why[task] = f"the clusters of {task} do not read: {type(e).__name__}: {e}"
            continue
        counts[task] = len(set(cmap.values()))
        for k in keys:
            d = data[k]["diffs"].get("pooled")
            row = data[k]["rows"]["pooled"]
            if not d or not complete_test(row):
                continue
            _, clo, chi = stats.cluster_bootstrap_mean(list(d.values()), [cmap[i] for i in d])
            row["cluster_lo"], row["cluster_hi"] = clo, chi
            if k[0] == "CR_REFLECT":
                row["cluster_claim_changed"] = stats.claim_beats(row["lo"]) != stats.claim_beats(clo)
            else:
                row["cluster_claim_changed"] = (stats.claim_helps(row["lo"], row["fold_means"])
                                                != stats.claim_helps(clo, row["fold_means"]))
    return counts


def compute_pairs(ctx: Ctx, H: Heldout, vals: Values) -> tuple[dict[str, Any], dict]:
    data: dict[tuple[str, str, str], dict[str, Any]] = {}
    out_rows: list[dict[str, Any]] = []
    comps = comparisons(ctx)
    for comp in comps:
        for v in comp.variants:
            per = {}
            for t in tasks():
                d = task_comparison(ctx, H, comp, t, v)
                if d is not None:
                    data[(comp.token, t, v)] = per[t] = d
            if per:
                data[(comp.token, "ALL", v)] = all_comparison(ctx, comp, v, per)
    families = apply_families(data) if ctx.gold else {}
    cluster_why: dict[str, str] = {}
    clusters = cluster_check(ctx, data, cluster_why) if ctx.gold else {t: None for t in CLUSTER_TASKS}
    for (token, t, v), d in data.items():
        out_rows += list(d["rows"].values())
    pair_values(ctx, vals, comps, data, clusters)
    for t, w in cluster_why.items():                     # a check that could not run is named, never half counted
        vals.put(f"R_{task_tok(t)}_CLUSTERS", None, "count", w)
    if cluster_why:
        vals.put("R_CLUSTER_CLAIMS_CHANGED", None, "count", _join(*cluster_why.values()))
    left = [{"what": f"paired {r['task']} {r['variant']} fold {r['fold']} {r['a']} - {r['b']}", "job": None,
             "status": "left out", "reason": r["reason"]} for r in out_rows if not r["n"]]
    for x in BASE_ABLATIONS:                                    # 14.B item 1, after every family and key
        comp = abl_base_comp(x)
        for v in comp.variants:
            for t in tasks():
                d = task_comparison(ctx, H, comp, t, v)
                if d is not None:
                    data[(comp.token, t, v)] = d
    for v in VARIANTS:                                          # 14c.3, descriptive, after every family and key
        for t in tasks():
            d = abl_cr_base(ctx, H, t, v)
            if d is not None:
                data[(ABL_CR_BASE, t, v)] = d
    return {"rows": out_rows, "left_out": left, "families": families}, data


def pair_key_combos(ctx: Ctx, comp: Comp) -> list[tuple[str, str]]:
    out = []
    for v in comp.variants:
        ts = [t for t in tasks() if comp_planned(ctx, comp, t, v)]
        if ts:
            out += [(t, v) for t in ts] + [("ALL", v)]
    return out


def pair_values(ctx: Ctx, vals: Values, comps: Sequence[Comp], data: Mapping, clusters: Mapping) -> None:
    for comp in comps:
        if not comp.keys:
            continue
        for t, v in pair_key_combos(ctx, comp):
            d = data.get((comp.token, t, v))
            row = (d or {}).get("rows", {}).get(comp.key_label)
            why = (row or {}).get("reason") or "not planned"
            have = complete_test(row)            # a partial row keeps its numbers in paired.json only
            base = f"R_{task_tok(t)}_{VTOK[v]}_{comp.token}"
            for suf, k in (("DIFF", "mean_diff"), ("LO", "lo"), ("HI", "hi")):
                vals.put(f"{base}_{suf}", row[k] if have else None, "points", why)
            for suf, k in (("HELPED", "helped"), ("HURT", "hurt"), ("N", "n")):
                vals.put(f"{base}_{suf}", row[k] if have else None, "count", why)
            if comp.token in ("CR_BASE", "CR_REFLECT"):
                vals.put(f"{base}_P", row["sign_p"] if have else None, "p", why)
                vals.put(f"{base}_PHOLM", row["p_holm"] if have else None, "p", why)
            if comp.token == "CR_BASE":
                vals.put(f"{base}_HELPS", row["helps"] if have else None, "claim", why)
                vals.put(f"{base}_NOHARM", row["no_harm"] if have else None, "claim", why)
            if comp.token == "CR_REFLECT":
                vals.put(f"{base}_BEATS", row["beats"] if have else None, "claim", why)
            if comp.token.startswith("CR_") and comp.b in night.ABLATIONS:
                vals.put(f"{base}_PHOLM", row["p_holm"] if have else None, "p", why)
            if comp.token in ("CR_BASE", "REFLECT_BASE"):
                who = comp.a
                hb = f"R_{task_tok(t)}_{VTOK[v]}_{who}_HURT"
                vals.k_of_n(hb, row["hurt"] if have else None, row["n"] if have else None, None if have else why)
            if comp.token in CLUSTER_COMPS and t in CLUSTER_TASKS:
                cwhy = why if not have else "no cluster interval"
                vals.put(f"{base}_CLO", row["cluster_lo"] if have else None, "points", cwhy)
                vals.put(f"{base}_CHI", row["cluster_hi"] if have else None, "points", cwhy)
            if comp.token == "CR_BASE" and t == "ALL":
                r3 = (d or {}).get("rows", {}).get("3")
                h3 = complete_test(r3)
                w3 = (r3 or {}).get("reason") or "fold 3 not planned"
                for suf, k in (("DIFF", "mean_diff"), ("LO", "lo"), ("HI", "hi")):
                    vals.put(f"{base}_F3_{suf}", r3[k] if h3 else None, "points", w3)
    for t in CLUSTER_TASKS:
        vals.put(f"R_{task_tok(t)}_CLUSTERS", clusters.get(t), "count",
                 NO_GOLD_MODE if not ctx.gold else "no pooled row to check")
    rows = [d["rows"]["pooled"] for (c, t, v), d in data.items()
            if c in CLUSTER_COMPS and t in CLUSTER_TASKS and "pooled" in d["rows"]]
    checked = [r for r in rows if r["cluster_claim_changed"] is not None]
    vals.put("R_CLUSTER_CLAIMS_CHANGED", sum(bool(r["cluster_claim_changed"]) for r in checked) if checked else None,
             "count", NO_GOLD_MODE if not ctx.gold else "no pooled row to check")
    pt = [d["rows"]["pooled"] for (c, t, v), d in data.items() if c == "CR_BASE" and t != "ALL"
          and str(d["rows"]["pooled"]["family"]).startswith("PT.")]
    both = [r for r in pt if r["p_holm"] is not None and r["p_holm8"] is not None]
    vals.put("R_PT_HOLM8_CHANGES", sum((r["p_holm"] < 0.05) != (r["p_holm8"] < 0.05) for r in both) if both else None,
             "count", NO_GOLD_MODE if not ctx.gold else "no per-task test")
    k = n = 0
    for (c, t, v), d in data.items():
        if c != "CR_BASE" or t == "ALL":
            continue
        r3, rp = d["rows"].get("3"), d["rows"].get("pooled")
        if complete_test(r3) and complete_test(rp):
            n += 1
            k += (r3["mean_diff"] > 0) - (r3["mean_diff"] < 0) == (rp["mean_diff"] > 0) - (rp["mean_diff"] < 0)
    why = NO_GOLD_MODE if not ctx.gold else "no task and variant has both fold 3 and the pooled folds"
    vals.put("R_F3_SAME_SIGN_K", k if n else None, "count", why)
    vals.put("R_F3_SAME_SIGN_N", n if n else None, "count", why)


# --------------------------------------------------------------------------- section 5.2: scores.json

def compute_scores(ctx: Ctx, H: Heldout, vals: Values) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    keyrows: dict[tuple[str, str, str], dict[str, Any]] = {}

    def score_set(task: str, variant: str, fold: str, cond: str, runs: Mapping[str, str],
                  fold_free: bool) -> dict[str, Any]:
        """The rows of one condition's held-out runs (one run, or folds 1 and 2 pooled); returns the main row."""
        base = {"task": task, "variant": variant, "fold": fold, "condition": cond, "field": None, "subset": None,
                "n": 0, "score": None, "lo": None, "hi": None, "fold_free": fold_free, "reason": None,
                "complete": False}
        usable = {f: r for f, r in runs.items() if H.items(r) is not None}
        missing = _join(*[ctx.why(r) or NO_GOLD_MODE for f, r in runs.items() if f not in usable])
        if not usable:
            # 2.3 and 5.2: the field and subset rows this condition should fill are written too, with the reason
            why = missing or NO_GOLD_MODE
            main_row = {**base, "reason": why}
            rows.append(main_row)
            if task in FIELD_ROW_TASKS:
                rows.extend({**base, "field": name, "reason": why} for name in ctx.task(task).field_names)
            if task == SUBSET_TASK:
                rows.extend({**base, "subset": subset, "reason": why} for subset in ("has_answer", "no_answer"))
            return main_row

        def one(values: Mapping[str, float], **extra: Any) -> dict[str, Any]:
            r = {**base, **extra, "reason": missing}
            if values:
                m, lo, hi = stats.bootstrap_mean(list(values.values()))
                # a pooled row with a fold missing is the score of the other fold, not the pooled score
                r.update({"n": len(values), "score": m, "lo": lo, "hi": hi, "complete": missing is None})
            else:
                r["reason"] = _join(r["reason"], "no item")
            rows.append(r)
            return r

        items = stats.pool_folds({f: H.items(r) for f, r in usable.items()})
        main = one(items)
        if task in FIELD_ROW_TASKS:
            for name in ctx.task(task).field_names:
                fs = {f: H.field(r, name) for f, r in usable.items()}
                one(stats.pool_folds({f: s for f, s in fs.items() if s is not None}), field=name)
        if task == SUBSET_TASK:
            gold: dict[str, Any] = {}
            for r in usable.values():
                gold.update(H.gold(r) or {})
            for subset, want in (("has_answer", True), ("no_answer", False)):
                one({i: s for i, s in items.items() if i in gold and score.has_answer(gold[i]) == want},
                    subset=subset)
        return main

    for task in tasks():
        for variant in VARIANTS:
            jobs = [j for j in ctx.jobs if j.task == task and j.variant == variant and j.kind in ("fixed", "heldout")]
            for j in jobs:
                if j.kind == "fixed":
                    cond = j.id.split(".", 3)[3]          # BASE, PLACEBO, BASE-SELF8 (the job's own condition is SELF8)
                    main = score_set(task, variant, "pooled", cond, {"pooled": j.id}, True)
                    keyrows.setdefault((task, variant, cond), main)
                else:
                    f = j.fold.removeprefix("fold")
                    main = score_set(task, variant, f, j.condition, {f: j.id}, False)
                    if j.condition == "ORACLE" and f == "1":
                        keyrows[(task, variant, "ORACLE")] = main
            for cond in ("CR", "REFLECT"):
                runs = {f: run_id_of(cond, task, variant, f) for f in MAIN_FOLDS}
                runs = {f: r for f, r in runs.items() if ctx.planned(r)}
                if runs:
                    keyrows[(task, variant, cond)] = score_set(task, variant, "pooled", cond, runs, False)
    for (task, variant, cond), r in keyrows.items():
        if cond in ("BASE", "PLACEBO", "CR", "REFLECT", "ORACLE"):
            vals.put(f"R_{task_tok(task)}_{VTOK[variant]}_{cond_tok(cond)}_SCORE",
                     r["score"] if r["complete"] else None, "points", r["reason"] or "no item")
    left = [{"what": f"scores {r['task']} {r['variant']} fold {r['fold']} {r['condition']}", "job": None,
             "status": "left out", "reason": r["reason"]} for r in rows if not r["n"] and r["field"] is None
            and r["subset"] is None]
    return {"rows": rows, "left_out": left}


# --------------------------------------------------------------------------- section 6: planted causes

def planted_judgments(ctx: Ctx) -> tuple[dict[tuple[str, str, str], Any], list[dict[str, Any]]]:
    """Section 6.1, no gold: the judgment of each planted cause in each planned dev run, or the reason it has none.
    The default mode and --check read the judgments through this one function."""
    reg = ctx.registry
    judgments: dict[tuple[str, str, str], Any] = {}
    left: list[dict[str, Any]] = []
    for c in list(reg["by_cause"].values()) if reg is not None else []:
        plan_ = [("CR", f) for f in ALL_FOLDS] + [("REFLECT", f) for f in ALL_FOLDS] + [("ORACLE", "1")]
        if not c.get("cr_may_act", True):
            plan_.append(("CR-nosplit", "1"))
        for cond, f in plan_:
            rid = night.dev_run_id(c["task"], fold_name(f), "planted", cond)
            if not ctx.planned(rid):
                continue
            why = ctx.why(rid)
            if why is None:
                try:
                    judgments[(c["cause"], cond, f)] = planted.judge_run(runs_dir() / rid, c, registry=reg,
                                                                         condition=cond)
                    continue
                except (FileNotFoundError, ValueError, KeyError) as e:
                    ctx.mark(rid, f"its planted judgment does not read: {type(e).__name__}: {e}")
                    why = ctx.why(rid)
            judgments[(c["cause"], cond, f)] = why
            left.append({"what": f"judgment of {c['cause']} in {rid}", "job": rid, "status": "left out",
                         "reason": why})
    return judgments, left


def compute_planted(ctx: Ctx, H: Heldout, vals: Values) -> dict[str, Any]:
    reg = ctx.registry
    if reg is None:
        return {"rows": [], "left_out": [{"what": "planted causes", "job": None, "status": "left out",
                                          "reason": "the planted registry does not read"}]}
    causes = list(reg["by_cause"].values())
    judgments, left = planted_judgments(ctx)

    def j_of(cause: str, cond: str, f: str) -> dict[str, Any] | None:
        j = judgments.get((cause, cond, f))
        return j if isinstance(j, dict) else None

    main = [c for c in causes if c.get("cr_may_act", True)]

    def rate(cond: str, folds: Sequence[str], key: str = "named") -> tuple[int, int]:
        k = n = 0
        for c in main:
            for f in folds:
                j = j_of(c["cause"], cond, f)
                if j is not None:
                    n += 1
                    k += bool(j.get(key))
        return k, n

    def mcnemar(scoped: bool) -> tuple[int, int, float | None]:
        b = cc = n = 0
        for c in main:
            for f in MAIN_FOLDS:
                jc, jr = j_of(c["cause"], "CR", f), j_of(c["cause"], "REFLECT", f)
                if jc is None or jr is None:
                    continue
                n += 1
                rn = bool(jr.get("named_scoped" if scoped else "named"))
                b += bool(jc["named"]) and not rn
                cc += rn and not bool(jc["named"])
        return b, cc, (stats.mcnemar_exact(b, cc) if n else None)

    rows: list[dict[str, Any]] = []
    summary_folds = {"CR": MAIN_FOLDS, "REFLECT": MAIN_FOLDS, "ORACLE": ("1",)}
    mc, mcs = mcnemar(False), mcnemar(True)
    for cond, folds in summary_folds.items():
        k, n = rate(cond, folds)
        lo, hi = stats.wilson(k, n) if n else (None, None)
        row = {"cause": "ALL", "condition": cond, "fold": "pooled" if len(folds) > 1 else folds[0], "named_k": k,
               "n": n, "wilson_lo": lo, "wilson_hi": hi, "reason": None if n else "no trial judged"}
        if cond in planted.TEXT_CONDITIONS:
            row["named_scoped_k"] = rate(cond, folds, "named_scoped")[0]
        if cond == "CR":
            row.update({"mcnemar_b": mc[0], "mcnemar_c": mc[1], "mcnemar_p": mc[2], "mcnemar_scoped_b": mcs[0],
                        "mcnemar_scoped_c": mcs[1], "mcnemar_scoped_p": mcs[2], "mcnemar_role": "descriptive",
                        "mcnemar_note": MCNEMAR_NOTE})
        rows.append(row)
        why = "no trial judged"
        base = f"R_PLANTED_{cond_tok(cond)}_NAMED"
        vals.put(base + "_K", k if n else None, "count", why)
        vals.put(base + "_N", n if n else None, "count", why)
        vals.put(base + "_LO", lo, "points", why)
        vals.put(base + "_HI", hi, "points", why)
        if cond in planted.TEXT_CONDITIONS:
            ks, ns = rate(cond, folds, "named_scoped")
            vals.put(f"R_PLANTED_{cond_tok(cond)}_SCOPED_K", ks if ns else None, "count", why)
            vals.put(f"R_PLANTED_{cond_tok(cond)}_SCOPED_N", ns if ns else None, "count", why)
    for stage in ("found", "proposed", "kept"):
        k, n = rate("CR", MAIN_FOLDS, stage)
        lo, hi = stats.wilson(k, n) if n else (None, None)          # 14c.2 (decision q)
        vals.put(f"R_PLANTED_CR_{stage.upper()}_K", k if n else None, "count", "no trial judged")
        vals.put(f"R_PLANTED_CR_{stage.upper()}_N", n if n else None, "count", "no trial judged")
        vals.put(f"R_PLANTED_CR_{stage.upper()}_LO", lo, "pct", "no trial judged")
        vals.put(f"R_PLANTED_CR_{stage.upper()}_HI", hi, "pct", "no trial judged")
    # 14.B item 4 (decision n): the McNemar counts and p are descriptive; no claim key, family or test reads them
    for name, (b, cc, p) in (("MCNEMAR", mc), ("MCNEMAR_SCOPED", mcs)):
        why = "no trial judged for both CR and REFLECT"
        vals.put(f"R_PLANTED_{name}_B", b if p is not None else None, "count", why)
        vals.put(f"R_PLANTED_{name}_C", cc if p is not None else None, "count", why)
        vals.put(f"R_PLANTED_{name}_P", p, "p", why)
    k3, n3 = rate("CR", ("3",))
    vals.put("R_PLANTED_CR_NAMED_F3_K", k3 if n3 else None, "count", "no fold-3 trial judged")
    vals.put("R_PLANTED_CR_NAMED_F3_N", n3 if n3 else None, "count", "no fold-3 trial judged")

    # restoration by group (a field shared by causes has one restoration)
    groups: dict[str, list[dict[str, Any]]] = {}
    for c in causes:
        groups.setdefault(f"{c['task']}.{c['field']}", []).append(c)
    plotted = 0
    for gname, members in groups.items():
        task, fld = members[0]["task"], members[0]["field"]
        ids = [c["cause"] for c in members]
        may = [c["cause"] for c in members if c.get("cr_may_act", True)]
        gtok = group_tok(may or ids)
        p_id, c_id = night.fixed_run_id(task, "planted", "BASE"), night.fixed_run_id(task, "natural", "BASE")
        planted_s, clean_s = H.field(p_id, fld), H.field(c_id, fld)
        base_why = _join(ctx.why(p_id), ctx.why(c_id))
        runs_plan = [("CR", "pooled", MAIN_FOLDS)] + [("CR", f, (f,)) for f in ALL_FOLDS]
        runs_plan += [("REFLECT", "pooled", MAIN_FOLDS)] + [("REFLECT", f, (f,)) for f in ALL_FOLDS]
        runs_plan += [("ORACLE", "1", ("1",))]
        if len(may) < len(ids):
            runs_plan += [("CR-nosplit", "1", ("1",))]
        rest: dict[tuple[str, str], dict[str, Any]] = {}
        for cond, label, folds in runs_plan:
            rids = {f: run_id_of(cond, task, "planted", f) for f in folds}
            rids = {f: r for f, r in rids.items() if ctx.planned(r)}
            if not rids:
                continue
            got = {f: H.field(r, fld) for f, r in rids.items()}
            why = _join(base_why, *[ctx.why(r) for f, r in rids.items() if got[f] is None])
            usable = {f: s for f, s in got.items() if s is not None}
            res = {"n": 0, "restoration": None, "low": None, "high": None, "undefined": 0, "damage": None}
            if usable and planted_s is not None and clean_s is not None:
                res = planted.restoration_interval(stats.pool_folds(usable), planted_s, clean_s)
                if res["n"] == 0:
                    why = _join(why, "no item scored under all three prompts")
                elif res["restoration"] is None:
                    why = _join(why, "the planted damage is below config.RESTORATION_MIN_DAMAGE")
            elif not ctx.gold:
                why = NO_GOLD_MODE
            # a pooled restoration with a fold missing is one fold's restoration: its row keeps it, its keys do not
            rest[(cond, label)] = {**res, "why": why,
                                   "complete": len(usable) == len(folds) and res["restoration"] is not None}
            for c in members:
                js = [j_of(c["cause"], cond, f) for f in folds]
                js_ok = [j for j in js if j is not None]
                text = cond in planted.TEXT_CONDITIONS

                def cnt(key: str) -> int | None:
                    vals_ = [j.get(key) for j in js_ok]
                    if any(v is None for v in vals_):
                        return None
                    return sum(bool(v) for v in vals_)

                rows.append({
                    "cause": c["cause"], "group": gname, "causes_in_group": ids, "task": task, "field": fld,
                    "kind": "+".join(c["kinds"]), "cr_may_act": bool(c.get("cr_may_act", True)),
                    "condition": cond, "fold": label, "damage": res["damage"], "restoration": res["restoration"],
                    "lo": res["low"], "hi": res["high"], "n": res["n"], "undefined": res["undefined"],
                    "trials": len(js_ok), "found_k": cnt("found"), "proposed_k": cnt("proposed"),
                    "kept_k": cnt("kept"), "named_k": cnt("named"),
                    "named_scoped_k": cnt("named_scoped") if text else None,
                    "stopped_by": {f: ("kept" if j["named"] else j.get("stopped_by"))
                                   for f, j in zip(folds, js) if j is not None},
                    "reason": why})
        for cond in ("CR", "REFLECT"):
            r = rest.get((cond, "pooled"))
            why = (r or {}).get("why") or "not planned"
            r = r if (r or {}).get("complete") else None
            vals.put(f"R_REST_{gtok}_{cond}", (r or {}).get("restoration"), "ratio", why)
            vals.put(f"R_REST_{gtok}_{cond}_LO", (r or {}).get("low"), "ratio", why)
            vals.put(f"R_REST_{gtok}_{cond}_HI", (r or {}).get("high"), "ratio", why)
        dmg = next((rest[(c_, "pooled")] for c_ in ("CR", "REFLECT") if (c_, "pooled") in rest
                    and rest[(c_, "pooled")]["damage"] is not None), None)
        vals.put(f"R_REST_{gtok}_DAMAGE", (dmg or {}).get("damage"), "points", base_why or "no item scored")
        if may and any((rest.get((c_, "pooled")) or {}).get("complete") for c_ in ("CR", "REFLECT")):
            plotted += 1
        for c in members:
            if c.get("cr_may_act", True):
                continue
            ct = cause_tok(c["cause"])
            for cond, suffix in (("CR-nosplit", "NOSPLIT"), ("ORACLE", "ORACLE")):
                r = rest.get((cond, "1"))
                why = (r or {}).get("why") or "not planned"
                vals.put(f"R_REST_{ct}_{suffix}", (r or {}).get("restoration"), "ratio", why)
                vals.put(f"R_REST_{ct}_{suffix}_LO", (r or {}).get("low"), "ratio", why)
                vals.put(f"R_REST_{ct}_{suffix}_HI", (r or {}).get("high"), "ratio", why)
    vals.put("R_REST_PLOTTED_N", plotted, "count")
    left += [{"what": f"restoration {r['group']} {r['condition']} fold {r['fold']}", "job": None,
              "status": "left out", "reason": r["reason"]} for r in rows
             if r.get("cause") != "ALL" and r.get("restoration") is None and r["cause"] == r["causes_in_group"][0]]
    return {"rows": rows, "left_out": left}


# --------------------------------------------------------------------------- section 7: funnel and flags

def main_cr_dev_runs(ctx: Ctx) -> list[Any]:
    return [j for j in ctx.jobs if j.kind == "loop" and j.condition == "CR" and j.tier == 1
            and j.fold in ("fold1", "fold2")]


def dev_seal_problem(ctx: Ctx, jid: str) -> str | None:
    """14c.6 (decision t): a main-tier dev run (tier 1, folds 1 and 2) whose dev gold an analysis reads (the
    funnel, flag precision, protected outputs, dev accounting, the strict reading's won and lost) must be listed
    in the dev stage seal; else it is left out of that analysis with this reason. The default mode has already
    checked that every listed run's seal still has the digest the dev seal records (seal.verify_stage). Later
    tiers ran after the dev opening, so no dev seal can list them; they are not checked here."""
    j = ctx.by_id.get(jid)
    if j is None or j.kind not in ("loop", "reflect", "oracle") or j.tier != 1 or j.fold not in night.MAIN_FOLDS:
        return None
    if not isinstance(ctx.dev_seal, Mapping):
        return f"{jid}: the dev stage is not sealed"
    if jid not in (ctx.dev_seal.get("runs") or {}):
        return f"{jid}: not in the dev stage seal"
    return None


def _counts(src: Mapping[str, Any]) -> tuple[int, int, int, int]:
    return int(src["flagged"]), int(src["flagged_wrong"]), int(src["population"]), int(src["population_wrong"])


def item_units(run_dir: Path, task: JsonTask, gold: Mapping[str, Any], total: Mapping[str, Any]
               ) -> list[dict[tuple[str, str, str], tuple[int, int, int, int]]]:
    """Each (run, item) unit's four counts per (group, name, set), from audit.flag_precision itself: the item's own
    call when it holds a flag of the group, else the run total minus the call that leaves the item out (a call
    with one item's gold reports no group the item never flagged)."""
    groups = [("verdict", v, s) for v in total["verdicts"] for s in ("all", "checked")]
    groups += [("kind", k, s) for k in total["kinds"] for s in ("all", "checked")]
    out = []
    for i in sorted(gold):
        one = audit.flag_precision(run_dir, {i: gold[i]}, task=task, resamples=1)
        if not one["items"]:
            continue
        rest = None
        u: dict[tuple[str, str, str], tuple[int, int, int, int]] = {}
        for g, name, s in groups:
            sect = "verdicts" if g == "verdict" else "kinds"
            mine = one[sect].get(name)
            if mine is not None:
                u[(g, name, s)] = _counts(mine[s])
                continue
            if rest is None:
                rest = audit.flag_precision(run_dir, {k: v for k, v in gold.items() if k != i}, task=task,
                                            resamples=1)
            t, r = _counts(total[sect][name][s]), rest[sect].get(name)
            rc = _counts(r[s]) if r is not None else (0, 0, 0, 0)
            u[(g, name, s)] = tuple(a - b for a, b in zip(t, rc))  # type: ignore[assignment]
        out.append(u)
    return out


PROTECTED_SETS = (("ok", "PROTECTED"), ("agree", "AGREE"))     # round-1 protected outputs: set -> key token


def agree_keys(ctx: Ctx, j: Any, task: JsonTask) -> tuple[set | None, str | None]:
    """The run's round-1 outputs the second read agreed with (AGREE), or None and why they are left out. The read
    is the fold's judge job's second/<task>.<fold>.jsonl: the loop made the same requests through the cache. It is
    used only when the agreement it gives the run's round-1 outputs (outputs_v0.jsonl) equals the counts the run's
    manifest records for round 1. No gold."""
    rd = runs_dir() / j.id
    m = read_json(rd / "manifest.json") or {}
    if not (m.get("second_read") or {}).get("on"):
        return None, f"{j.id}: the run made no second read"
    a1 = night.judges_job_id(j.fold)
    w = ctx.why(a1)
    if w is not None:
        return None, w
    path = runs_dir() / a1 / "second" / f"{j.task}.{j.fold}.jsonl"
    try:
        if not path.is_file():
            raise FileNotFoundError(f"{a1}: no second/{path.name}")
        agreement = second_mod.agreement(task, loop.load_outputs(rd / "outputs_v0.jsonl"), loop.load_outputs(path))
    except (OSError, KeyError, ValueError) as e:
        return None, f"{j.id}: its second read does not read: {type(e).__name__}: {e}"
    r1 = next((r for r in m.get("rounds") or [] if isinstance(r, Mapping) and r.get("round") == 1), {})
    got = second_mod.summary(agreement)
    if got != r1.get("agreement"):
        return None, (f"{j.id}: the second read of {a1} gives round 1 the agreement {got}, the manifest records "
                      f"{r1.get('agreement')}")
    return second_mod.protected(agreement), None


def protected_rows(ctx: Ctx, j: Any, task: JsonTask, rd: Path, gold: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One run's round-1 protected outputs against dev gold: those the critic passed ("ok", class ACC at the round-1
    base) and those the second read agreed with (AGREE). Right = not wrong as audit judges the round-1 critique rows
    for the funnel (same rows, same gold, same handling of Error outputs and outputs without gold). A set that does
    not read is a row with its reason; the run stays in the flag audit."""
    try:
        rows = audit.critique_rows(rd, 1)
        judged, _, _ = audit._judged(task, rows, gold)
    except (FileNotFoundError, KeyError, ValueError) as e:
        why = f"{j.id}: its round-1 critiques do not read: {type(e).__name__}: {e}"
        sets: dict[str, set | None] = {"ok": None, "agree": None}
        judged = []
    else:
        agree, why = agree_keys(ctx, j, task)
        sets = {"ok": {(str(r["item_id"]), str(r["field"])) for r in rows if r.get("status") == "ok"},
                "agree": agree}
    truth = {(str(r["item_id"]), str(r["field"])): r for r in judged}
    out = []
    for name, _ in PROTECTED_SETS:
        keys = sets[name]
        row = {"run": j.id, "task": j.task, "fold": j.fold, "variant": j.variant, "set": name, "outputs": None,
               "with_gold": None, "right": None, "reason": None if keys is not None else why}
        if keys is not None:
            g = [truth[k] for k in sorted(keys) if k in truth]
            row.update(outputs=len(keys), with_gold=len(g), right=sum(not r["wrong"] for r in g))
        out.append(row)
    return out


def protected_values(ctx: Ctx, vals: Values, per_run: Sequence[Mapping[str, Any]], why: str) -> list[dict[str, Any]]:
    """Per task and pooled over the tasks (ALL): k right of n with gold, summed over the runs, with stats.wilson."""
    out = []
    for name, token in PROTECTED_SETS:
        for t in list(tasks()) + ["ALL"]:
            rs = [r for r in per_run if r["set"] == name and t in ("ALL", r["task"])]
            got = [r for r in rs if r["reason"] is None]
            k, n = sum(r["right"] for r in got), sum(r["with_gold"] for r in got)
            lo, hi = stats.wilson(k, n) if n else (None, None)
            left = [r["reason"] for r in rs if r["reason"] is not None]
            reason = None if got else ("; ".join(left) if left else why if t == "ALL" or not ctx.gold
                                       else f"no main-tier CR dev run of {t} was usable")
            out.append({"set": name, "task": t, "k": k if got else None, "n": n if got else None,
                        "share": share(k, n) if got else None, "lo": lo, "hi": hi,
                        "outputs": sum(r["outputs"] for r in got) if got else None, "runs": [r["run"] for r in got],
                        "left_out": left, "reason": reason or (None if n else "0 of 0")})
            base = f"R_{token}_RIGHT" if t == "ALL" else f"R_{task_tok(t)}_{token}_RIGHT"
            vals.k_of_n(base, k if got else None, n if got else None, reason)
            vals.put(base + "_LO", lo, "pct", reason or "0 of 0")
            vals.put(base + "_HI", hi, "pct", reason or "0 of 0")
    return out


def compute_flags(ctx: Ctx, vals: Values) -> tuple[dict[str, Any], dict[str, Any]]:
    runs_used, left = [], []
    funnels, fps, units, prot_runs = [], [], [], []
    for j in main_cr_dev_runs(ctx):
        why = ctx.why(j.id) or dev_seal_problem(ctx, j.id)
        if why is None:
            try:
                task = ctx.task(j.task)
                rd = runs_dir() / j.id
                gold = ctx.dev_gold(j.id, task)
                fn = audit.funnel(rd, gold, task=task)
                fp = audit.flag_precision(rd, gold, task=task)
                us = item_units(rd, task, gold, fp)
            except (reference.NotOpened, FileNotFoundError, KeyError, ValueError) as e:
                ctx.mark(j.id, f"its flag audit does not read: {type(e).__name__}: {e}")
                why = ctx.why(j.id)
            else:
                runs_used.append(j.id)
                funnels.append(fn)
                fps.append(fp)
                units += us
                prot_runs += protected_rows(ctx, j, task, rd, gold)
                continue
        left.append({"what": f"flag audit of {j.id}", "job": j.id, "status": "left out", "reason": why})

    # the funnel (5.3 item 3)
    buckets = list(audit.FUNNEL_ORDER) + sorted({b for f in funnels for b in f["buckets"]} - set(audit.FUNNEL_ORDER))

    def pool(names: Sequence[str], label: str) -> dict[str, Any]:
        k = n = flags = 0
        csum = cw = 0.0
        for f in funnels:
            for b in names:
                x = f["buckets"].get(b)
                if x is None:
                    continue
                k += x["wrong"]
                n += x["with_gold"]
                flags += x["n"]
                if x["chance"] is not None and x["with_gold"]:
                    csum += x["chance"] * x["with_gold"]
                    cw += x["with_gold"]
        lo, hi = stats.wilson(k, n) if n else (None, None)
        return {"bucket": label, "k": k, "n": n, "flags": flags, "chance": csum / cw if cw else None,
                "chance_n": int(cw), "lo": lo, "hi": hi, "reason": None if n else "0 of 0"}

    frows = [pool([b], b) for b in buckets]
    stopped = pool([b for b in buckets if b != "kept"], "stopped_any")
    frows.append(stopped)
    per_run = [{"run": f["run"], "bucket": b, "k": x["wrong"], "n": x["with_gold"], "chance": x["chance"]}
               for f in funnels for b, x in f["buckets"].items()]
    totals = {"flags": sum(f["flags"] for f in funnels), "left_out_no_gold": sum(f["left_out_no_gold"] for f in funnels),
              "left_out_errors": sum(f["left_out_errors"] for f in funnels)}
    why = NO_GOLD_MODE if not ctx.gold else "no main-tier CR dev run was usable"
    have = bool(funnels)
    with_gold = sum(r["n"] for r in frows if r["bucket"] != "stopped_any")
    vals.put("R_FLAGS_N", totals["flags"] if have else None, "count", why)
    vals.put("R_FLAGS_WITH_GOLD", with_gold if have else None, "count", why)
    vals.put("R_FLAGS_NOGOLD", totals["flags"] - with_gold if have else None, "count", why)
    by_bucket = {r["bucket"]: r for r in frows}
    for b in list(audit.FUNNEL_ORDER) + ["stopped_any"]:
        r = by_bucket.get(b) or {"k": 0, "n": 0, "chance": None}
        name = "STOPPED" if b == "stopped_any" else tok(b)
        vals.put(f"R_FLAGS_{name}_K", r["k"] if have else None, "count", why)
        vals.put(f"R_FLAGS_{name}_N", r["n"] if have else None, "count", why)
        vals.put(f"R_FLAGS_{name}_PCT", share(r["k"], r["n"]) if have else None, "pct", why if not have else "0 of 0")
        if b != "stopped_any":
            vals.put(f"R_FLAGS_{name}_CHANCE_PCT", r["chance"] if have else None, "pct",
                     why if not have else "no chance line (0 of 0)")
    funnel_doc = {"rows": frows, "per_run": per_run, "totals": totals, "runs": runs_used, "left_out": left,
                  "protected": {"rows": protected_values(ctx, vals, prot_runs, why), "per_run": prot_runs}}

    # flag precision against chance
    names: list[tuple[str, str, str]] = []
    for v in [v for v in audit.verdicts.VERDICT_KEYS if any(v in fp["verdicts"] for fp in fps)]:
        kind = next(fp["verdicts"][v]["kind"] for fp in fps if v in fp["verdicts"])
        names.append(("verdict", v, kind))
    names += [("kind", k, k) for k in ("type", "support", "recovery") if any(k in fp["kinds"] for fp in fps)]
    prow = []
    zero = (0, 0, 0, 0)
    for g, name, kind in names:
        sect = "verdicts" if g == "verdict" else "kinds"
        for s in ("all", "checked"):
            tot = [sum(x) for x in zip(*[_counts(fp[sect][name][s]) for fp in fps if name in fp[sect]])]
            f_, fw, p_, pw = tot
            prec, chance = share(fw, f_), share(pw, p_)
            key = (g, name, s)

            def lift_of(us: Sequence[dict], key: tuple = key) -> float | None:
                a = b = c = d = 0
                for u in us:
                    x = u.get(key, zero)
                    a, b, c, d = a + x[0], b + x[1], c + x[2], d + x[3]
                if not a or not c or not d:
                    return None
                return (b / a) / (d / c)

            point, llo, lhi, undef = stats.bootstrap_statistic(units, lift_of)
            plo, phi = stats.wilson(fw, f_) if f_ else (None, None)
            clo, chi = stats.wilson(pw, p_) if p_ else (None, None)
            prow.append({"group": g, "name": name, "kind": kind, "set": s, "flagged": f_, "flagged_wrong": fw,
                         "precision": prec, "p_lo": plo, "p_hi": phi, "population": p_, "population_wrong": pw,
                         "chance": chance, "c_lo": clo, "c_hi": chi,
                         "lift": prec / chance if prec is not None and chance else None,
                         "lift_lo": llo, "lift_hi": lhi, "undefined": undef})
    by_kind = {(r["name"], r["set"]): r for r in prow if r["group"] == "kind"}
    for kind in ("type", "support", "recovery"):
        for s in ("all", "checked"):
            r = by_kind.get((kind, s))
            base = f"R_FLAGPREC_{tok(kind)}_{tok(s)}"
            w = why if not have else "no flag of this kind"
            vals.put(base + "_K", r["flagged_wrong"] if r else None, "count", w)
            vals.put(base + "_N", r["flagged"] if r else None, "count", w)
            vals.put(base + "_PCT", r["precision"] if r else None, "pct", w)
            vals.put(base + "_CHANCE_PCT", r["chance"] if r else None, "pct", w)
            vals.put(base + "_LIFT", r["lift"] if r else None, "ratio", w)
            vals.put(base + "_LIFT_LO", r["lift_lo"] if r else None, "ratio", w if not r else "lift undefined")
            vals.put(base + "_LIFT_HI", r["lift_hi"] if r else None, "ratio", w if not r else "lift undefined")
    return funnel_doc, {"rows": prow, "runs": runs_used, "units": len(units), "left_out": left}


# --------------------------------------------------------------------------- section 8: ablations

def kept_versions(run_dir: Path) -> list[dict[str, Any]]:
    """The committed versions of a loop run (history.json, after v0, with a rule id), as build.kept_corrections
    counts them."""
    h = read_json(Path(run_dir) / "history.json") or {}
    rules = h.get("rules") or {}
    out = []
    for v in h.get("versions") or []:
        rid = v.get("rule_id")
        if v.get("id") == "v0" or not rid:
            continue
        out.append({"version": v.get("id"), "rule_id": rid, "field": v.get("field"),
                    "verdict": (rules.get(rid) or {}).get("verdict") or str(rid).split("-")[0],
                    "effect": dict(v.get("effect") or {}), "round": v.get("round")})
    return out


def item_nets(run_dir: Path, task: JsonTask, gold: Mapping[str, Any], items: Sequence[str]) -> dict[str, int]:
    """Per dev item, won minus lost over every kept rule of the run (audit.dev_accounting on that item's gold)."""
    out = {}
    for i in items:
        t = audit.dev_accounting(run_dir, {i: gold[i]} if i in gold else {}, task=task)["totals"]
        out[i] = int(t["won"]) - int(t["lost"])
    return out


def compute_ablations(ctx: Ctx, vals: Values, data: Mapping) -> dict[str, Any]:
    rows, left = [], []
    per: dict[tuple[str, str, str], dict[str, Any]] = {}
    for t in tasks():
        for v in VARIANTS:
            for x in night.ABLATIONS:
                cr_id, x_id = (night.dev_run_id(t, "fold1", v, c) for c in ("CR", x))
                if not ctx.planned(x_id):
                    continue
                hrow = (data.get(("CR_" + abl_tok(x), t, v)) or {}).get("rows", {}).get("1")
                heldout = None if hrow is None else {k: hrow[k] for k in ("n", "mean_diff", "lo", "hi", "helped", "hurt",
                                                                         "sign_p", "p_holm", "family")}
                brow = ((data.get((abl_base_comp(x).token, t, v)) or {}).get("rows", {}).get("1")
                        if x in BASE_ABLATIONS else None)
                heldout_base = None if brow is None else {k: brow[k] for k in (
                    "a", "b", "n", "mean_diff", "lo", "hi", "helped", "hurt", "unchanged", "sign_p", "family",
                    "subsample", "runs", "reason", "complete")}
                crow = ((data.get((ABL_CR_BASE, t, v)) or {}).get("rows") or {}).get("1")     # 14c.3
                heldout_cr_base = None if crow is None else {k: crow[k] for k in (
                    "a", "b", "n", "mean_diff", "lo", "hi", "helped", "hurt", "unchanged", "sign_p", "family",
                    "subsample", "runs", "items_from", "items_left_out", "reason", "complete")}
                row = {"task": t, "variant": v, "condition": x, "fold": "1", "figure": False, "delta_net": None,
                       "lo": None, "hi": None, "n_items": 0, "won_x": None, "lost_x": None, "won_cr": None,
                       "lost_cr": None, "kept_x": None, "kept_cr": None, "heldout": heldout,
                       "heldout_base": heldout_base, "heldout_cr_base": heldout_cr_base, "reason": None}
                why = _join(ctx.why(cr_id), ctx.why(x_id))
                if why is None:
                    row["kept_x"] = len(kept_versions(runs_dir() / x_id))
                    row["kept_cr"] = len(kept_versions(runs_dir() / cr_id))
                    sealed_why = _join(dev_seal_problem(ctx, cr_id), dev_seal_problem(ctx, x_id))
                    if ctx.gold and sealed_why:
                        why = sealed_why
                    elif ctx.gold:
                        try:
                            task = ctx.task(t)
                            items = sorted({str(i) for r in (cr_id, x_id)
                                            for i in (read_json(runs_dir() / r / "manifest.json") or {}).get("items")
                                            or []})
                            g_cr, g_x = ctx.dev_gold(cr_id, task), ctx.dev_gold(x_id, task)
                            n_cr = item_nets(runs_dir() / cr_id, task, g_cr, items)
                            n_x = item_nets(runs_dir() / x_id, task, g_x, items)
                            a_cr = audit.dev_accounting(runs_dir() / cr_id, g_cr, task=task)["totals"]
                            a_x = audit.dev_accounting(runs_dir() / x_id, g_x, task=task)["totals"]
                        except (reference.NotOpened, FileNotFoundError, KeyError, ValueError) as e:
                            why = f"{x_id}: dev accounting does not read: {type(e).__name__}: {e}"
                        else:
                            deltas = [n_x[i] - n_cr[i] for i in items]
                            point, lo, hi, _ = stats.bootstrap_statistic(deltas, lambda us: float(sum(us)))
                            row.update({"delta_net": point, "lo": lo, "hi": hi, "n_items": len(items),
                                        "won_x": a_x["won"], "lost_x": a_x["lost"], "won_cr": a_cr["won"],
                                        "lost_cr": a_cr["lost"]})
                            per[(t, v, x)] = {"deltas": deltas, "row": row}
                    else:
                        why = NO_GOLD_MODE
                row["reason"] = why
                rows.append(row)
                if why:
                    left.append({"what": f"ablation {x} on {t} {v}", "job": x_id, "status": "left out",
                                 "reason": why})
    fig_tasks = tuple(night.ABL_TASKS_MAIN)
    for x in night.ABLATIONS:
        got = [per.get((t, "planted", x)) for t in fig_tasks]
        trows = [r for r in rows if r["condition"] == x and r["variant"] == "planted" and r["task"] in fig_tasks]
        row = {"task": "+".join(fig_tasks), "variant": "planted", "condition": x, "fold": "1", "figure": True,
               "delta_net": None, "lo": None, "hi": None, "n_items": 0, "won_x": None, "lost_x": None,
               "won_cr": None, "lost_cr": None, "kept_x": None, "kept_cr": None, "heldout": None,
               "heldout_base": None, "heldout_cr_base": None, "reason": None}
        missing = [r["reason"] or f"{r['task']}: no data" for r in trows if (r["task"], "planted", x) not in per]
        missing += [f"{t}: not planned" for t in fig_tasks if not any(r["task"] == t for r in trows)]
        if all(g is not None for g in got) and got:
            deltas = [d for g in got for d in g["deltas"]]
            point, lo, hi, _ = stats.bootstrap_statistic(deltas, lambda us: float(sum(us)))
            row.update({"delta_net": point, "lo": lo, "hi": hi, "n_items": len(deltas)})
            for k in ("won_x", "lost_x", "won_cr", "lost_cr", "kept_x", "kept_cr"):
                row[k] = sum(g["row"][k] for g in got)
        else:
            row["reason"] = _join(*missing) or "no data"
        rows.append(row)
        at = abl_tok(x)
        vals.put(f"R_ABL_{at}_DNET", row["delta_net"], "count", row["reason"])
        vals.put(f"R_ABL_{at}_DNET_LO", row["lo"], "count", row["reason"] or "interval undefined")
        vals.put(f"R_ABL_{at}_DNET_HI", row["hi"], "count", row["reason"] or "interval undefined")
        kx = [r["kept_x"] for r in trows]
        vals.put(f"R_ABL_{at}_KEPT", sum(kx) if kx and None not in kx else None, "count",
                 _join(*[r["reason"] for r in trows if r["kept_x"] is None]) or "not planned")
    crk = {}
    for t in fig_tasks:
        rid = night.dev_run_id(t, "fold1", "planted", "CR")
        if ctx.planned(rid) and ctx.why(rid) is None:
            crk[t] = len(kept_versions(runs_dir() / rid))
    vals.put("R_ABL_CR_KEPT", sum(crk.values()) if len(crk) == len(fig_tasks) else None, "count",
             "a CR fold-1 planted run of the figure tasks is not usable")
    fam = [r for r in rows if not r["figure"] and r["heldout"] and str(r["heldout"]["family"]).startswith("A.")]
    tested = [r for r in fam if r["heldout"]["n"]]
    # 2.3: with no family A test run, the two keys read "not run" and name the tests, never "0 of 0"
    if not ctx.gold:
        n_tests = n_below = None
        why_tests = NO_GOLD_MODE
    elif tested:
        n_tests = len(tested)
        n_below = sum(r["heldout"]["p_holm"] is not None and r["heldout"]["p_holm"] < 0.05 for r in tested)
        why_tests = None
    else:
        n_tests = n_below = None
        why_tests = _join(*[((data.get(("CR_" + abl_tok(r["condition"]), r["task"], r["variant"])) or {})
                             .get("rows", {}).get("1") or {}).get("reason")
                            or f"ablation {r['condition']} on {r['task']} {r['variant']}: no item" for r in fam]) \
            or "no family A test is planned"
    vals.put("R_ABL_TESTS_N", n_tests, "count", why_tests)
    vals.put("R_ABL_TESTS_BELOW05", n_below, "count", why_tests)
    for x in BASE_ABLATIONS:            # 14.B item 1: CR-x minus BASE, planted, fold-1 subsample; descriptive
        comp = abl_base_comp(x)
        for t in tasks():
            if not comp_planned(ctx, comp, t, "planted"):
                continue
            r = (data.get((comp.token, t, "planted")) or {}).get("rows", {}).get("1")
            have = complete_test(r)
            why = (r or {}).get("reason") or "no held-out comparison of the two runs"
            base = f"R_{task_tok(t)}_ABL_{abl_tok(x)}_BASE"
            for suf, k in (("DIFF", "mean_diff"), ("LO", "lo"), ("HI", "hi")):
                vals.put(f"{base}_{suf}", r[k] if have else None, "points", why)
            for suf, k in (("N", "n"), ("HELPED", "helped"), ("HURT", "hurt")):
                vals.put(f"{base}_{suf}", r[k] if have else None, "count", why)
    for t in tasks():                   # 14c.3: CR minus BASE on the same subsample items, planted, descriptive
        if abl_cr_base_runs(ctx, t, "planted") is None:
            continue
        r = ((data.get((ABL_CR_BASE, t, "planted")) or {}).get("rows") or {}).get("1")
        have = complete_test(r)
        why = (r or {}).get("reason") or "no held-out comparison of CR and BASE on the subsample"
        base = f"R_{task_tok(t)}_{ABL_CR_BASE}"
        for suf, k in (("DIFF", "mean_diff"), ("LO", "lo"), ("HI", "hi")):
            vals.put(f"{base}_{suf}", r[k] if have else None, "points", why)
        for suf, k in (("N", "n"), ("HELPED", "helped"), ("HURT", "hurt")):
            vals.put(f"{base}_{suf}", r[k] if have else None, "count", why)
    return {"rows": rows, "left_out": left}


# --------------------------------------------------------------------------- section 9: corrections and runs

def words(doc: Any) -> int | None:
    if not isinstance(doc, Mapping) or not isinstance(doc.get("system"), str):
        return None
    return evidence.word_count(doc["system"] + "\n" + str(doc.get("user_template") or ""))


def accepted(run_dir: Path) -> int:
    rj = read_json(Path(run_dir) / "reflect.json") or {}
    if isinstance(rj.get("accepted"), int):
        return int(rj["accepted"])
    return sum(1 for r in read_jsonl(Path(run_dir) / "reflect_rounds.jsonl") if r.get("decision") == "accepted")


def _int(x: Any) -> int | None:
    try:
        return None if x is None or isinstance(x, bool) else int(x)
    except (TypeError, ValueError):
        return None


def strict_records(run_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    """(rule id, staged version) -> what the kept staging's decision records hold: the strict counterfactual
    (types.Decision.strict_kept and strict_decided_by, one value per staging), the round and the record count. A
    value the records do not agree on, or that none holds, is None with "agree" false."""
    seen: dict[tuple[str, str], dict[str, set]] = {}
    count: dict[tuple[str, str], int] = {}
    for path in sorted(Path(run_dir).glob("decisions_round*.jsonl")):
        for d in read_jsonl(path):
            if not d.get("kept"):
                continue
            k = (str(d.get("rule_id")), str(d.get("staged_version")))
            a = seen.setdefault(k, {"strict_kept": set(), "strict_decided_by": set(), "round": set()})
            for x in a:
                a[x].add(d.get(x))
            count[k] = count.get(k, 0) + 1
    out = {}
    for k, a in seen.items():
        one: dict[str, Any] = {x: next(iter(v)) if len(v) == 1 else None for x, v in a.items()}
        one.update(records=count[k], agree=all(len(v) == 1 for v in a.values()))
        out[k] = one
    return out


def worklist_counts(run_dir: Path) -> dict[str, int]:
    """The run's worklist.jsonl entries by kind: every kind of types.WORK_KINDS, then any other kind found.
    FileNotFoundError when the file is missing (a finished loop always writes it)."""
    path = Path(run_dir) / "worklist.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"{Path(run_dir).name}: no worklist.jsonl")
    out = {k: 0 for k in WORK_KINDS}
    for w in read_jsonl(path):
        out[str(w.get("kind"))] = out.get(str(w.get("kind")), 0) + 1
    return out


def field_attribution(ctx: Ctx, H: Heldout, j: Any, task: JsonTask, kept: Sequence[Mapping[str, Any]]
                      ) -> dict[str, dict[str, Any]]:
    """9.4: per field, the paired field scores of a dev run's held-out run against BASE of the same variant, on
    the items the two share (a subsample run: its own items). Empty without gold or outside e2e and cord."""
    attr: dict[str, dict[str, Any]] = {}
    if not (ctx.gold and j.task in FIELD_ROW_TASKS):
        return attr
    ho, base = j.id + ".heldout", night.fixed_run_id(j.task, j.variant, "BASE")
    kept_fields = {k["field"] for k in kept}
    for name in task.field_names:
        a_s, b_s = H.field(ho, name), H.field(base, name)
        fr = {"run": ho, "field": name, "has_kept_rule": name in kept_fields, "tier": j.tier, "n": 0,
              "mean_diff": None, "lo": None, "hi": None, "helped": None, "hurt": None,
              "reason": _join(ctx.why(ho), ctx.why(base))}
        if a_s is not None and b_s is not None:
            s = stats.paired_summary(b_s, a_s)
            fr.update({"n": s["n"], "mean_diff": s["mean_diff"], "lo": s["low"], "hi": s["high"],
                       "helped": s["helped"], "hurt": s["hurt"], "reason": None if s["n"] else "no shared item"})
        attr[name] = fr
    return attr


def attribution_of(fr: Mapping[str, Any] | None, kept: Sequence[Mapping[str, Any]], k: Mapping[str, Any]
                   ) -> dict[str, Any] | None:
    """The field row of a kept rule; rules on one field share it (they are not split)."""
    if fr is None:
        return None
    return {"field": fr["field"], "n": fr["n"], "mean_diff": fr["mean_diff"], "lo": fr["lo"], "hi": fr["hi"],
            "helped": fr["helped"], "hurt": fr["hurt"],
            "shared_with": [o["version"] for o in kept if o["field"] == k["field"] and o["version"] != k["version"]]}


RECUR_FIELD_COUNTS = ("field_rows", "field_above0", "field_below0", "other_rows", "other_below0")


def recur_summary(ctx: Ctx, runs: Sequence[str], rows: Sequence[Mapping[str, Any]],
                  fields: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """14.B item 2, descriptive: CR-norecur's kept rules and whether their field's held-out difference against
    BASE clears 0 (lower bound above 0: it carries over), counted as R_ATTR_* counts CR's. A count without its
    inputs is None with the reason (no usable CR-norecur dev run, or no gold in --check), never 0 of 0."""
    if not runs:
        return {k: None for k in ("runs", "kept", "kept_field_tasks", *RECUR_FIELD_COUNTS)} | {
            "reason": f"no usable {RECUR_ABLATION} dev run"}
    out: dict[str, Any] = {"runs": len(runs), "kept": len(rows),
                           "kept_field_tasks": sum(r["task"] in FIELD_ROW_TASKS for r in rows)}
    if not ctx.gold:
        return out | {k: None for k in RECUR_FIELD_COUNTS} | {"reason": NO_GOLD_MODE}
    with_rows = [f for f in fields if f["n"]]
    fw = [f for f in with_rows if f["has_kept_rule"]]
    ow = [f for f in with_rows if not f["has_kept_rule"]]
    return out | {"field_rows": len(fw), "field_above0": sum(f["lo"] is not None and f["lo"] > 0 for f in fw),
                  "field_below0": sum(f["hi"] is not None and f["hi"] < 0 for f in fw),
                  "other_rows": len(ow), "other_below0": sum(f["hi"] is not None and f["hi"] < 0 for f in ow),
                  "reason": None}


def compute_runs(ctx: Ctx, H: Heldout, vals: Values, slim: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    run_rows, corr, fields_rows, left = [], [], [], []
    recur_rows: list[dict[str, Any]] = []
    recur_fields: list[dict[str, Any]] = []
    recur_runs: list[str] = []
    for j in [j for j in ctx.jobs if j.kind in ("loop", "reflect", "oracle")]:
        why = ctx.why(j.id)
        if why:
            left.append({"what": f"dev run {j.id}", "job": j.id, "status": ctx.status[j.id]["status"],
                         "reason": why})
            continue
        rd = runs_dir() / j.id
        m = read_json(rd / "manifest.json") or {}
        w0, wf = words(read_json(rd / "prompt_v0.json")), words(read_json(rd / "prompt_final.json"))
        kept = kept_versions(rd) if j.kind == "loop" else []
        if j.kind == "loop":
            n_kept, rounds, stop = len(kept), m.get("rounds_run"), m.get("stop_reason")
        else:
            rj = read_json(rd / "reflect.json") or {}
            n_kept, rounds, stop = accepted(rd), rj.get("rounds", m.get("rounds")), rj.get("stop")
        allowance = m.get("allowance") or {}
        tm = str((m.get("models") or {}).get("task") or ctx.task(j.task).task_model)
        calls = night.run_calls(j.id, task_model=tm, call_log=slim, manifest=m)
        wl, wl_why = None, None if j.kind == "loop" else "not a loop run"
        if j.kind == "loop":
            try:
                wl = worklist_counts(rd)
            except (FileNotFoundError, KeyError, ValueError) as e:
                wl_why = f"{j.id}: its worklist does not read: {type(e).__name__}: {e}"
                left.append({"what": f"worklist of {j.id}", "job": j.id, "status": "left out", "reason": wl_why})
        mw = m.get("worklist") if isinstance(m.get("worklist"), Mapping) else None
        run_rows.append({"run": j.id, "condition": j.condition, "task": j.task, "fold": j.fold, "variant": j.variant,
                         "tier": j.tier, "kept": n_kept, "rounds": rounds, "stop": stop, "words_v0": w0,
                         "words_final": wf, "growth_words": wf - w0 if w0 is not None and wf is not None else None,
                         "breaks_v0": allowance.get("breaks_v0"), "protected_v0": allowance.get("protected_v0"),
                         "calls": calls, "worklist": wl, "worklist_reason": wl_why, "worklist_manifest": mw,
                         "worklist_agrees": None if wl is None or mw is None else all(
                             (_int(mw.get(x)) or 0) == wl.get(x, 0) for x in set(mw) | set(wl))})
        if j.kind == "loop" and j.condition == RECUR_ABLATION:      # 14.B item 2, descriptive
            recur_runs.append(j.id)
            rattr = field_attribution(ctx, H, j, ctx.task(j.task), kept)
            recur_fields += [{**fr, "condition": j.condition} for fr in rattr.values()]
            recur_rows += [{"run": j.id, "condition": j.condition, "task": j.task, "fold": j.fold,
                            "variant": j.variant, "tier": j.tier, "version": k["version"], "rule_id": k["rule_id"],
                            "field": k["field"], "verdict": k["verdict"], "round": k["round"],
                            "attribution": attribution_of(rattr.get(k["field"]), kept, k)} for k in kept]
        if not (j.kind == "loop" and j.condition == "CR"):
            continue
        task = ctx.task(j.task)
        srec = strict_records(rd)
        acc, acc_why = None, NO_GOLD_MODE
        if ctx.gold:
            acc_why = dev_seal_problem(ctx, j.id)                   # 14c.6: listed in the dev seal, or left out
            if acc_why is None:
                try:
                    acc = audit.dev_accounting(rd, ctx.dev_gold(j.id, task), task=task)["rules"]
                except (reference.NotOpened, FileNotFoundError, KeyError, ValueError) as e:
                    acc_why = f"{j.id}: its dev accounting does not read: {type(e).__name__}: {e}"
            if acc_why is not None:
                left.append({"what": f"dev accounting of {j.id}", "job": j.id, "status": "left out",
                             "reason": acc_why})
        attr = field_attribution(ctx, H, j, task, kept)
        fields_rows += list(attr.values())
        for k in kept:
            e = k["effect"]
            a = (acc or {}).get(k["rule_id"]) or {}
            fr = attr.get(k["field"])
            sr = srec.get((str(k["rule_id"]), str(k["version"])))
            s_why = ("no kept decision record" if sr is None else "its decision records disagree" if not sr["agree"]
                     else "its decision records hold no strict decision" if sr["strict_kept"] is None else None)
            rnd = _int(k["round"]) if k["round"] is not None else _int((sr or {}).get("round"))
            corr.append({"run": j.id, "task": j.task, "fold": j.fold, "variant": j.variant, "tier": j.tier,
                         "version": k["version"], "rule_id": k["rule_id"], "field": k["field"], "verdict": k["verdict"],
                         "round": rnd, "strict_kept": None if s_why else bool(sr["strict_kept"]),
                         "strict_decided_by": None if s_why else sr["strict_decided_by"],
                         "strict_records": (sr or {}).get("records", 0), "strict_reason": s_why,
                         **{x: (int(a.get(x, 0)) if acc is not None else None)
                            for x in ("won", "lost", "neutral", "unchanged", "no_gold")},
                         "dev_reason": None if acc is not None else acc_why,
                         **{x: e.get(x) for x in EFFECT_KEYS},
                         "attribution": attribution_of(fr, kept, k)})

    def main_rows(cond: str) -> list[dict[str, Any]]:
        return [r for r in run_rows if r["condition"] == cond and r["tier"] == 1 and r["fold"] in ("fold1", "fold2")]

    cr = main_rows("CR")
    cr_runs = {r["run"] for r in cr}
    planned_cr = [j for j in main_cr_dev_runs(ctx)]
    why_cr = "no main-tier CR dev run was usable"
    kept_main = [c for c in corr if c["run"] in cr_runs]
    vals.put("R_CR_KEPT_N", len(kept_main) if cr else None, "count", why_cr)
    vals.put("R_CR_KEPT_NAT", sum(c["variant"] == "natural" for c in kept_main) if cr else None, "count", why_cr)
    vals.put("R_CR_KEPT_PLA", sum(c["variant"] == "planted" for c in kept_main) if cr else None, "count", why_cr)
    vals.put("R_CR_RUNS_WITH_KEPT_K", sum(r["kept"] > 0 for r in cr) if cr else None, "count", why_cr)
    vals.put("R_CR_RUNS_WITH_KEPT_N", len(cr) if cr else None, "count", why_cr)
    dev_why = _join(*dict.fromkeys(c["dev_reason"] for c in kept_main if c["dev_reason"]))
    for x in ("won", "lost", "neutral", "unchanged"):
        got = [c[x] for c in kept_main]
        ok = ctx.gold and cr and all(g is not None for g in got)
        vals.put(f"R_CR_DEV_{x.upper()}", sum(got) if ok else None, "count",
                 NO_GOLD_MODE if not ctx.gold else dev_why or why_cr)
    strict, rounds, work = strict_values(ctx, vals, cr, kept_main, why_cr)
    drift = (sum(int(c["drift"] or 0) for c in kept_main), sum(int(c["protected"] or 0) for c in kept_main))
    k3 = (sum(int(c["sample_control_breaks"] or 0) for c in kept_main),
          sum(int(c["sample_controls"] or 0) for c in kept_main))
    pb = (sum(int(r["breaks_v0"] or 0) for r in cr), sum(int(r["protected_v0"] or 0) for r in cr))
    vals.k_of_n("R_CR_DRIFT", drift[0] if cr else None, drift[1] if cr else None, None if cr else why_cr)
    vals.k_of_n("R_K3_CONTROL_BREAKS", k3[0] if cr else None, k3[1] if cr else None, None if cr else why_cr)
    vals.k_of_n("R_PLACEBO_BREAKS", pb[0] if cr else None, pb[1] if cr else None, None if cr else why_cr)
    for cond in ("CR", "REFLECT"):
        g = [r["growth_words"] for r in main_rows(cond) if r["growth_words"] is not None]
        w = f"no main-tier {cond} dev run was usable"
        vals.put(f"R_{cond}_GROWTH_MEAN_WORDS", mean(g), "count", w)
        vals.put(f"R_{cond}_GROWTH_MAX_WORDS", max(g) if g else None, "count", w)
    rf = main_rows("REFLECT")
    vals.put("R_REFLECT_ACCEPTED", sum(r["kept"] for r in rf) if rf else None, "count",
             "no main-tier REFLECT dev run was usable")
    main_fields = [f for f in fields_rows if f["tier"] == 1 and f["n"]]
    fw, ow = [f for f in main_fields if f["has_kept_rule"]], [f for f in main_fields if not f["has_kept_rule"]]
    aw = NO_GOLD_MODE if not ctx.gold else "no held-out field row"
    vals.put("R_ATTR_FIELD_ROWS", len(fw) if main_fields else None, "count", aw)
    vals.put("R_ATTR_FIELD_ABOVE0", sum(f["lo"] is not None and f["lo"] > 0 for f in fw) if main_fields else None,
             "count", aw)
    vals.put("R_ATTR_OTHER_ROWS", len(ow) if main_fields else None, "count", aw)
    vals.put("R_ATTR_OTHER_BELOW0", sum(f["hi"] is not None and f["hi"] < 0 for f in ow) if main_fields else None,
             "count", aw)
    for c in [c for c in ctx.conds.values() if c.tier in (2, 3)]:
        rs = [r for r in run_rows if r["condition"] == c.id]
        w = "no runner in this repository" if c.loop == "test_time" else f"no usable {c.id} dev run"
        vals.put(f"R_{cond_tok(c.id)}_KEPT", sum(r["kept"] for r in rs) if rs else None, "count", w)
        vals.put(f"R_{cond_tok(c.id)}_TASKS_K", len({r["task"] for r in rs}) if rs else None, "count", w)
    left_out_cr = [{"what": f"CR dev run {j.id}", "job": j.id, "status": ctx.status[j.id]["status"],
                    "reason": ctx.why(j.id)} for j in planned_cr if j.id not in cr_runs]
    summary = {"drift": _wilson(*drift) if cr else None, "k3_control_breaks": _wilson(*k3) if cr else None,
               "placebo_breaks": _wilson(*pb) if cr else None, "strict": strict, "kept_by_round": rounds,
               "worklist": work}
    recur = {"rows": recur_rows, "fields": recur_fields, "role": "descriptive",
             "summary": recur_summary(ctx, recur_runs, recur_rows, recur_fields)}
    return ({"rows": corr, "fields": fields_rows, "summary": summary, "norecur": recur, "left_out": left_out_cr},
            {"rows": run_rows, "left_out": left})


def strict_values(ctx: Ctx, vals: Values, cr: Sequence[Mapping[str, Any]], kept_main: Sequence[Mapping[str, Any]],
                  why_cr: str) -> tuple[dict | None, dict | None, dict | None]:
    """Over the main-tier CR runs: the kept corrections the strict counterfactual of their decision records would
    refuse, with their dev won and lost (audit.dev_accounting, as the corrections rows hold it); kept corrections
    per round; worklist entries per kind. The summaries of corrections.json."""
    unknown = [c for c in kept_main if c["strict_reason"]]
    w_s = why_cr if not cr else ("no strict decision for " + ", ".join(
        f"{c['run']} {c['version']} ({c['strict_reason']})" for c in unknown) if unknown else None)
    refused = [c for c in kept_main if c["strict_kept"] is False]
    ok = bool(cr) and not unknown
    vals.put("R_STRICT_KEPT_N", len(kept_main) if cr else None, "count", why_cr)
    vals.put("R_STRICT_REFUSE_K", len(refused) if ok else None, "count", w_s)
    sw = _wilson(len(refused), len(kept_main)) if ok else {"lo": None, "hi": None}     # 14c.2 (decision q)
    for suf in ("LO", "HI"):
        vals.put(f"R_STRICT_REFUSE_{suf}", sw[suf.lower()], "pct", w_s if not ok else "0 of 0")
    acc_ok = ok and ctx.gold and all(c[x] is not None for c in refused for x in ("won", "lost"))
    w_dev = _join(*dict.fromkeys(c["dev_reason"] for c in refused if c.get("dev_reason")))
    w_a = (NO_GOLD_MODE if not ctx.gold else
           w_s or w_dev or "the dev accounting of a refused correction's run does not read")
    for x in ("won", "lost"):
        vals.put(f"R_STRICT_REFUSED_{x.upper()}", sum(c[x] for c in refused) if acc_ok else None, "count", w_a)
    strict = None if not ok else {**_wilson(len(refused), len(kept_main)),
                                  "won": sum(c["won"] for c in refused) if acc_ok else None,
                                  "lost": sum(c["lost"] for c in refused) if acc_ok else None,
                                  "by_check": {b: sum(c["strict_decided_by"] == b for c in refused)
                                               for b in sorted({str(c["strict_decided_by"]) for c in refused})},
                                  "refused": [f"{c['run']} {c['version']}" for c in refused]}
    no_round = [c for c in kept_main if c["round"] is None]
    w_r = why_cr if not cr else ("no round for " + ", ".join(f"{c['run']} {c['version']}" for c in no_round)
                                 if no_round else None)
    seen = sorted(set(range(1, int(config.ROUNDS) + 1)) | {c["round"] for c in kept_main if c["round"] is not None})
    rounds = None if not cr or no_round else {str(r): sum(c["round"] == r for c in kept_main) for r in seen}
    for r in seen:
        vals.put(f"R_KEPT_ROUND{r}_N", rounds[str(r)] if rounds is not None else None, "count", w_r)
    no_work = [r for r in cr if r["worklist"] is None]
    w_w = why_cr if not cr else ("; ".join(r["worklist_reason"] for r in no_work) if no_work else None)
    work = None if not cr or no_work else {k: sum(int(r["worklist"].get(k, 0)) for r in cr)
                                           for k in dict.fromkeys(k for r in cr for k in r["worklist"])}
    for k in WORK_KINDS:
        vals.put(f"R_WORKLIST_{tok(k)}_N", work[k] if work is not None else None, "count", w_w)
    return strict, rounds, work


def _budget(doc: Any) -> reflect.Budget | None:
    """A recorded call count (critic_calls, task_calls, total_calls if any) as reflect.Budget; None if it does not
    read."""
    if not isinstance(doc, Mapping):
        return None
    try:
        t = doc.get("total_calls")
        return reflect.Budget(critic_calls=int(doc["critic_calls"]), task_calls=int(doc["task_calls"]),
                              total_calls=None if t is None else int(t))
    except (KeyError, TypeError, ValueError):
        return None


def _parts(b: reflect.Budget | None) -> dict[str, int] | None:
    """The two parts and the total; a one-limit count (total_calls set, as reflect.excess_over returns for one)
    has its total there, since Budget.total adds the parts only."""
    return None if b is None else {"task_calls": int(b.task_calls), "critic_calls": int(b.critic_calls),
                                   "total": int(b.total_calls) if b.total_calls is not None else b.total}


def reflect_budget(ctx: Ctx, vals: Values, run_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every REFLECT-loop dev run (REFLECT and REFLECT-raw, every fold): the calls it spent against the CR budget it
    was matched to. Budget: night.json "budget" (run_night.cr_budget, CR's calls from the call log). Spent, limit,
    floor_applied and the recorded excess: reflect.json. Excess: reflect.excess_over(spent, budget). No gold. The
    R_REFLECT_* keys count the REFLECT condition's runs. 14c.10 (decision w): over_total compares the two totals,
    task and critic calls together, since over_budget counts a run whose one part went over; total_excess is
    spent total minus budget total when positive. 14c.11 (decision x): zero_budget marks a run whose CR budget
    is 0 calls (CR made no call of its own), where only the floor of one round set REFLECT's limit."""
    by_run = {r["run"]: r for r in run_rows}
    rows, left = [], []
    for j in [j for j in ctx.jobs if j.kind == "reflect"]:
        row: dict[str, Any] = {"run": j.id, "condition": j.condition, "task": j.task, "fold": j.fold,
                               "variant": j.variant, "tier": j.tier, "budget_from": None, "budget": None,
                               "spent": None, "excess": None, "excess_recorded": None, "limit": None,
                               "floor_applied": None, "over_budget": None, "over_total": None,
                               "total_excess": None, "zero_budget": None, "budget_agrees": None,
                               "calls_log": None, "reason": ctx.why(j.id)}
        if row["reason"] is None:
            rd = runs_dir() / j.id
            nj, rj = read_json(rd / "night.json") or {}, read_json(rd / "reflect.json") or {}
            budget, spent = _budget(nj.get("budget")), _budget(rj.get("spent"))
            if budget is None:
                row["reason"] = f"{j.id}: its night.json records no budget"
            elif spent is None:
                row["reason"] = f"{j.id}: its reflect.json records no spent calls"
            else:
                ex = reflect.excess_over(spent, budget)
                fa = rj.get("floor_applied")
                b_tot, s_tot = _parts(budget)["total"], _parts(spent)["total"]      # type: ignore[index]
                row.update(budget_from=nj.get("budget_from"), budget=_parts(budget), spent=_parts(spent),
                           excess=_parts(ex), excess_recorded=_parts(_budget(rj.get("excess"))),
                           limit=_parts(_budget(rj.get("limit"))),
                           floor_applied=fa if isinstance(fa, bool) else None,
                           over_budget=_parts(ex)["total"] > 0,              # type: ignore[index]
                           over_total=s_tot > b_tot, total_excess=max(0, s_tot - b_tot), zero_budget=b_tot == 0,
                           budget_agrees=_parts(_budget(rj.get("budget"))) == _parts(budget),
                           calls_log=(by_run.get(j.id) or {}).get("calls"))
        if row["reason"] is not None:
            left.append({"what": f"budget of {j.id}", "job": j.id,
                         "status": (ctx.status.get(j.id) or {}).get("status", "absent"), "reason": row["reason"]})
        rows.append(row)
    mine = [r for r in rows if r["condition"] == "REFLECT" and r["reason"] is None]

    def keyed(prefix: str, rs: Sequence[Mapping[str, Any]], w: str) -> dict[str, Any] | None:
        """The four counts, and the Wilson interval of the over-budget share (14c.2), of one scope of runs."""
        floors = [r["floor_applied"] for r in rs]
        w_f = w if not rs else "a REFLECT run's reflect.json records no floor_applied"
        over = _wilson(sum(r["over_budget"] for r in rs), len(rs))
        vals.put(f"{prefix}_BUDGET_RUNS_N", len(rs) if rs else None, "count", w)
        vals.put(f"{prefix}_OVER_BUDGET_N", over["k"] if rs else None, "count", w)
        vals.put(f"{prefix}_OVER_BUDGET_LO", over["lo"], "pct", w)
        vals.put(f"{prefix}_OVER_BUDGET_HI", over["hi"], "pct", w)
        vals.put(f"{prefix}_EXCESS_CALLS", sum(r["excess"]["total"] for r in rs) if rs else None, "count", w)
        vals.put(f"{prefix}_FLOOR_N", sum(floors) if rs and None not in floors else None, "count", w_f)
        # 14c.10 and 14c.11 (decisions w and x)
        tot = _wilson(sum(r["over_total"] for r in rs), len(rs))
        zero = [r for r in rs if r["zero_budget"]]
        vals.put(f"{prefix}_OVER_TOTAL_N", tot["k"] if rs else None, "count", w)
        vals.put(f"{prefix}_OVER_TOTAL_LO", tot["lo"], "pct", w)
        vals.put(f"{prefix}_OVER_TOTAL_HI", tot["hi"], "pct", w)
        vals.put(f"{prefix}_TOTAL_EXCESS_CALLS", sum(r["total_excess"] for r in rs) if rs else None, "count", w)
        vals.put(f"{prefix}_ZERO_BUDGET_N", len(zero) if rs else None, "count", w)
        vals.put(f"{prefix}_ZERO_BUDGET_EXCESS_CALLS", sum(r["excess"]["total"] for r in zero) if rs else None,
                 "count", w)
        return None if not rs else {
            "runs": len(rs), "over_budget": over, "excess_calls": sum(r["excess"]["total"] for r in rs),
            "over_total": tot, "total_excess_calls": sum(r["total_excess"] for r in rs),
            "zero_budget": {"runs": [r["run"] for r in zero],
                            "excess_calls": sum(r["excess"]["total"] for r in zero)},
            "floor": _wilson(sum(floors), len(rs)) if None not in floors else None,
            "budget_disagrees": [r["run"] for r in rs if not r["budget_agrees"]]}

    # 14c.1 (decision p): all REFLECT runs (every fold and tier), and the main tier (tier 1, folds 1 and 2), the 16
    # runs the confirmatory CR - REFLECT rows read
    main = [r for r in mine if r["tier"] == 1 and r["fold"] in night.MAIN_FOLDS]
    summary = keyed("R_REFLECT", mine, "no REFLECT dev run's budget reads")
    main_summary = keyed("R_REFLECT_MAIN", main, "no main-tier REFLECT dev run's budget reads")
    if summary is not None:
        summary["main"] = main_summary
    return {"rows": rows, "left_out": left, "summary": summary}


def _wilson(k: int, n: int) -> dict[str, Any]:
    lo, hi = stats.wilson(k, n) if n else (None, None)
    return {"k": k, "n": n, "share": share(k, n), "lo": lo, "hi": hi}


# --------------------------------------------------------------------------- section 10: cost and calls

SLIM_KEYS = ("experiment", "status", "requested", "served", "prompt_id", "finish_reason", "messages_sha256", "call_id",
             "prompt_version")       # prompt_version: the task of a second-read call (14c.4)


def _log_lines(path: Path, n_bytes: int) -> Iterator[bytes]:
    opener = gzip.open if path.name.endswith(".gz") else open
    offset = 0
    with opener(path, "rb") as f:
        for line in f:
            if offset >= n_bytes or not line.endswith(b"\n"):
                return
            offset += len(line)
            yield line


def compute_cost(ctx: Ctx, vals: Values, tmp: Path) -> tuple[dict[str, Any], Path]:
    """Section 10.1 and 10.2 over the call log up to the held-out seal (its prefix hash checked). Also writes a
    slim copy of those lines (only the fields run_night.run_calls reads) for the call counts of 10.3."""
    slim = Path(tmp) / "calls.slim.jsonl"
    slim.write_text("", encoding="utf-8")
    cl = (ctx.heldout_seal or {}).get("call_log") or {}
    why = None
    log = seal.resolve_log(Path(config.CALL_LOG))
    if ctx.heldout_seal is None:
        why = "the held-out stage is not sealed"
    elif not cl.get("present"):
        why = "the held-out seal records no call log"
    elif log is None:
        why = "the call log is gone"
    elif seal.prefix_sha256(log, int(cl.get("log_bytes") or 0)) != cl.get("log_sha256"):
        why = "the call log up to the held-out seal was changed"
    night_ids = set(ctx.by_id)
    acc: dict[tuple[str, str], dict[str, Any]] = {}
    if why is None:
        ctx.log_prefix = cl.get("log_sha256")
        with open(slim, "w", encoding="utf-8") as out:
            for raw in _log_lines(log, int(cl["log_bytes"])):
                try:
                    rec = json.loads(raw.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue
                if not isinstance(rec, dict):
                    continue
                params = rec.get("params") if isinstance(rec.get("params"), dict) else {}
                out.write(json.dumps({**{k: rec.get(k) for k in SLIM_KEYS},
                                      "params": {"max_tokens": params.get("max_tokens")}}) + "\n")
                exp = rec.get("experiment")
                scope = "night" if isinstance(exp, str) and exp.split("/")[0] in night_ids else "other"
                ok = rec.get("status") == 200
                model = str((rec.get("served") if ok else rec.get("requested")) or rec.get("requested") or "unknown")
                a = acc.setdefault((scope, model if scope == "night" else "all"),
                                   {"calls": 0, "failed": {}, "prompt_tokens": 0, "completion_tokens": 0, "wall_s": 0.0})
                usage = rec.get("usage") if isinstance(rec.get("usage"), dict) else {}
                a["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                a["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                if ok:
                    a["calls"] += 1
                    a["wall_s"] += float(rec.get("latency_ms") or 0) / 1000.0
                else:
                    s = str(rec.get("status"))
                    a["failed"][s] = a["failed"].get(s, 0) + 1
    rows = []
    for (scope, model), a in sorted(acc.items(), key=lambda kv: (kv[0][0] != "night", kv[0][1])):
        rows.append({"model": model, "scope": scope, "calls": a["calls"], "failed": dict(sorted(a["failed"].items())),
                     "failed_total": sum(a["failed"].values()), "prompt_tokens": a["prompt_tokens"],
                     "completion_tokens": a["completion_tokens"], "wall_s": round(a["wall_s"], 3)})
    nrows = [r for r in rows if r["scope"] == "night"]
    have = why is None
    vals.put("R_COST_CALLS", sum(r["calls"] for r in nrows) if have else None, "count", why)
    vals.put("R_COST_FAILED", sum(r["failed_total"] for r in nrows) if have else None, "count", why)
    by_model = {r["model"]: r for r in nrows}
    for m in sorted({config.TASK_MODEL, config.CRITIC_MODEL, config.STRONG_CRITIC_MODEL} | set(by_model)):
        vals.put(f"R_COST_{model_tok(m)}_CALLS", (by_model[m]["calls"] if m in by_model else 0) if have else None,
                 "count", why)
    vals.put("R_COST_PROMPT_TOKENS", sum(r["prompt_tokens"] for r in nrows) if have else None, "count", why)
    vals.put("R_COST_COMPLETION_TOKENS", sum(r["completion_tokens"] for r in nrows) if have else None, "count", why)
    vals.put("R_COST_WALL_HOURS", sum(r["wall_s"] for r in nrows) / 3600 if have else None, "hours", why)
    t0, t1 = parse_time(ctx.queue.get("started")), parse_time(ctx.queue.get("stopped"))
    vals.put("R_NIGHT_HOURS", (t1 - t0).total_seconds() / 3600 if t0 and t1 else None, "hours",
             "queue.json has no started or stopped time")
    left = [] if have else [{"what": "the call log", "job": None, "status": "left out", "reason": why}]
    return {"rows": rows, "left_out": left, "night_wall_s": (t1 - t0).total_seconds() if t0 and t1 else None,
            "note": "gateway calls only: the client's full-request cache logs no hits"}, slim


def shared_prefixes(slim: Path) -> list[str]:
    """The shared first pass: A0's BASE and PLACEBO passes and A1's judge passes on folds 1 and 2, without R0 and
    without held-out passes, as experiment prefixes."""
    out: set[str] = set()
    with open(slim, encoding="utf-8") as f:
        for line in f:
            exp = (json.loads(line).get("experiment") or "") if line.strip() else ""
            parts = str(exp).split("/")
            if len(parts) < 3 or parts[0] not in ("A0", "A1") or "R0" in parts:
                continue
            if parts[2] not in tuple(fold_name(x) for x in MAIN_FOLDS):
                continue
            if parts[0] == "A0" and parts[1] not in ("BASE", "PLACEBO"):
                continue
            out.add("/".join(parts[:3]))
    return sorted(out)


def shared_stage(prefix: str) -> str | None:
    """14c.4 (decision s): the stage of a shared first-pass prefix, as its call-log label names it. "both": the
    part CR and REFLECT both read, v0's task outputs (A0 BASE) and their critiques (A1 BASE-<variant>).
    "cr_only": the part only CR reads, the placebo pass (A0 PLACEBO, A1 PLACEBO-<variant>) and the second read
    (A1 SECOND). None: a label that names no stage."""
    parts = prefix.split("/")
    job, label = parts[0], parts[1] if len(parts) > 1 else ""
    kind, _, variant = label.partition("-")
    if job == "A0" and not variant:
        return {"BASE": "both", "PLACEBO": "cr_only"}.get(kind)
    if job == "A1" and label == "SECOND":
        return "cr_only"
    if job == "A1" and variant in VARIANTS:
        return {"BASE": "both", "PLACEBO": "cr_only"}.get(kind)
    return None


def second_versions(ctx: Ctx, task: str) -> set[str]:
    """The prompt versions a second read of the task logs: llm.sha8 of each of its system texts, one per asked
    field group, grouped as second.read_item groups them."""
    t = ctx.task(task)
    asked = second_mod.asked_fields(t)
    groups = [[n] for n in asked] if t.layout == "per_field" else ([asked] if asked else [])
    return {second_mod.llm.sha8(second_mod.system_text(t, g)) for g in groups}


def shared_split(ctx: Ctx, slim: Path, prefixes: Sequence[str]) -> dict[str, Any]:
    """14c.4 (decision s): the shared first pass split by stage, and the CR-only calls charged to the CR runs that
    read them. Per prefix, the calls are night.run_calls' (as R_SHARED_FIRST_PASS_CALLS counts them). A CR-only
    call is charged to (task, fold, variant) when a row file of the shared pass records its call id (A0's
    passes/<task>.<fold>.<variant>.placebo.jsonl, A1's critiques/<task>.<fold>.<variant>.placebo.jsonl); a
    second-read call to (task, fold), both variants, when its prompt version is one of the task's second-read
    prompts. A call no row file records (such as a pass under an earlier prompt, whose outputs no run reads) is
    charged to no run and counted in unattributed. A second-read prompt version of more than one task charges
    nothing (attribution_reason names it). A row file counts only for its own job's prefixes (A0's passes for A0
    labels, A1's critiques for A1 labels), and a call id that more than one matching row file records names no one
    run, so it is charged to none. 14c.12 (decision y): a both-stage call is recorded when a v0 row file of its job,
    fold and (for A1) variant records its call id (A0's passes/<task>.<fold>.<variant>.v0.jsonl for A0 BASE, A1's
    critiques/<task>.<fold>.<variant>.v0.jsonl for A1 BASE-<variant>); the others are counted per prefix in
    unattributed_both. unattributed_both_calls and unattributed_cr_only_calls sum the two stages. Each is None,
    with unattributed_both_reason or unattributed_cr_only_reason, when its own inputs fail: a missing or unreadable
    row file of its stage, or a prefix of its stage whose counted lines differ from its call count; the CR-only
    count also needs the second-read prompts. A failure of one stage leaves the other's count as it is."""
    tm = config.TASK_MODEL
    by_prefix: dict[str, dict[str, Any]] = {}
    for p in prefixes:
        c = night.run_calls(p, task_model=tm, call_log=slim)
        by_prefix[p] = {"stage": shared_stage(p), "calls": int(c["total"]), "task_calls": int(c["task_calls"]),
                        "critic_calls": int(c["critic_calls"])}
    out: dict[str, Any] = {"by_prefix": by_prefix, "both": None, "cr_only": None, "reason": None,
                           "per_run": [], "unattributed": {}, "attribution_reason": None, "unattributed_both": {},
                           "unattributed_both_calls": None, "unattributed_cr_only_calls": None,
                           "unattributed_both_reason": None, "unattributed_cr_only_reason": None}

    def fail(*keys: str, why: str) -> dict[str, Any]:
        for k in keys:
            out[k] = why
        return out

    unknown = [p for p, x in by_prefix.items() if x["stage"] is None]
    if unknown:
        return fail("reason", "attribution_reason", "unattributed_both_reason", "unattributed_cr_only_reason",
                    why=f"the call log names no stage for {', '.join(unknown)}")
    out["both"] = sum(x["calls"] for x in by_prefix.values() if x["stage"] == "both")
    out["cr_only"] = sum(x["calls"] for x in by_prefix.values() if x["stage"] == "cr_only")
    jobs = sorted({night.passes_job_id(f) for f in night.MAIN_FOLDS}
                  | {night.judges_job_id(f) for f in night.MAIN_FOLDS})
    why = _join(*[ctx.why(j) for j in jobs])
    if why is not None:
        return fail("attribution_reason", "unattributed_both_reason", "unattributed_cr_only_reason", why=why)
    # row files of the shared pass: call id -> {(sub, task, fold, variant)}, sub naming the job's folder
    owner: dict[str, set[tuple[str, str, str, str]]] = {}                           # placebo files
    owner0: dict[str, set[tuple[str, str, str, str]]] = {}                          # v0 files
    files: dict[tuple[str, str, str], list[str]] = {}
    files0: list[str] = []
    for f in night.MAIN_FOLDS:
        for t in tasks():
            for v in VARIANTS:
                for kind, own_map in (("v0", owner0), ("placebo", owner)):
                    for job, sub in ((night.passes_job_id(f), "passes"), (night.judges_job_id(f), "critiques")):
                        path = runs_dir() / job / sub / f"{t}.{f}.{v}.{kind}.jsonl"
                        problem, rows = None, []
                        if not path.is_file():
                            problem = f"{job}/{sub}/{path.name} does not exist"
                        else:
                            try:
                                rows = read_jsonl(path)
                            except ValueError as e:
                                problem = f"{job}/{sub}/{path.name} does not read: {e}"
                        if problem is not None:
                            if kind == "v0":
                                files0.append(problem)
                            else:
                                files.setdefault((t, f, v), []).append(problem)
                            continue
                        for r in rows:
                            if r.get("call_id"):
                                own_map.setdefault(str(r["call_id"]), set()).add((sub, t, f, v))

    def matches(owners: set[tuple[str, str, str, str]] | None, prefix: str, kind: str) -> list[tuple[str, str, str]]:
        """The (task, fold, variant) of the row files of this prefix's job and fold that record the call: A0 labels
        name no variant (any), A1 labels name theirs."""
        job, label, fold = prefix.split("/")[:3]
        sub = {"A0": "passes", "A1": "critiques"}.get(job)
        variant = label.partition("-")[2]
        return sorted({(t, f, v) for s, t, f, v in owners or () if s == sub and f == fold
                       and label in (kind, f"{kind}-{v}") and (not variant or v == variant)})

    cr_only = [p for p, x in by_prefix.items() if x["stage"] == "cr_only"]
    both = [p for p, x in by_prefix.items() if x["stage"] == "both"]
    lines: dict[str, list[dict[str, Any]]] = {p: [] for p in cr_only + both}
    with open(slim, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            p = "/".join(str(rec.get("experiment") or "").split("/")[:3])
            if p in lines:
                lines[p].append(rec)
    # 14c.12 (decision y): the both stage, counted on its own inputs only
    both_problems = list(files0)
    for p in both:
        counted = reflect.counted_lines(lines[p])
        if len(counted) != by_prefix[p]["calls"]:
            both_problems.append(f"{p}: {len(counted)} counted lines against {by_prefix[p]['calls']} calls")
            continue
        for rec in counted:
            if not matches(owner0.get(str(rec.get("call_id"))), p, "BASE"):
                out["unattributed_both"][p] = out["unattributed_both"].get(p, 0) + 1
    if both_problems:
        out["unattributed_both_reason"] = _join(*both_problems)
    else:
        out["unattributed_both_calls"] = sum(out["unattributed_both"].values())
    try:
        versions = {t: second_versions(ctx, t) for t in tasks()}
    except (KeyError, ValueError, OSError) as e:
        return fail("attribution_reason", "unattributed_cr_only_reason",
                    why=f"the second-read prompts do not read: {type(e).__name__}: {e}")
    # a prompt version two tasks share would name no one task: nothing is charged rather than one task guessed
    twice = sorted({ver for t, vs in versions.items() for ver in vs
                    if any(ver in ws for u, ws in versions.items() if u != t)})
    if twice:
        return fail("attribution_reason", "unattributed_cr_only_reason",
                    why=f"a second-read prompt version belongs to more than one task: {', '.join(twice)}")
    second_of = {ver: t for t, vs in versions.items() for ver in vs}
    charged: dict[tuple[str, str, str], dict[str, int]] = {}
    second: dict[tuple[str, str], dict[str, int]] = {}
    for p in cr_only:
        counted = reflect.counted_lines(lines[p])
        if len(counted) != by_prefix[p]["calls"]:
            return fail("attribution_reason", "unattributed_cr_only_reason",
                        why=f"{p}: {len(counted)} counted lines against {by_prefix[p]['calls']} calls")
        _, label, fold = p.split("/")[:3]
        for rec in counted:
            part = "task_calls" if (rec.get("requested") or rec.get("served")) == tm else "critic_calls"
            to: dict[str, int] | None = None
            if label == "SECOND":
                t = second_of.get(str(rec.get("prompt_version")))
                if t is not None:
                    to = second.setdefault((t, fold), {})
            else:
                own = matches(owner.get(str(rec.get("call_id"))), p, "PLACEBO")
                if len(own) == 1:
                    to = charged.setdefault(own[0], {})
            if to is None:
                out["unattributed"][p] = out["unattributed"].get(p, 0) + 1
                continue
            to[part] = to.get(part, 0) + 1
    if files:
        out["unattributed_cr_only_reason"] = _join(*[x for k in sorted(files) for x in files[k]])
    else:
        out["unattributed_cr_only_calls"] = sum(out["unattributed"].values())

    def a0_other(t: str, f: str, v: str) -> list[str]:
        """An A0 placebo label names no variant, so whether a call id is in one file or two reads the other
        variant's A0 placebo file too: its problems belong to this run's reason as well."""
        return [x for w in VARIANTS if w != v for x in files.get((t, f, w), []) if x.startswith("A0/")]
    for f in night.MAIN_FOLDS:
        for t in tasks():
            sc = second.get((t, f)) or {}
            for v in VARIANTS:
                pc = charged.get((t, f, v)) or {}
                tc = int(pc.get("task_calls", 0)) + int(sc.get("task_calls", 0))
                cc = int(pc.get("critic_calls", 0)) + int(sc.get("critic_calls", 0))
                out["per_run"].append({"task": t, "fold": f, "variant": v, "task_calls": tc, "critic_calls": cc,
                                       "total": tc + cc, "second_read_calls": sum(sc.values()),
                                       "reason": _join(*files.get((t, f, v), []), *a0_other(t, f, v))})
    return out


def compute_calls_helped(ctx: Ctx, vals: Values, slim: Path, data: Mapping, cost_ok: bool) -> dict[str, Any]:
    rows, left = [], []
    cache: dict[str, dict[str, Any]] = {}

    def calls_of(rid: str) -> dict[str, Any]:
        if rid not in cache:
            m = read_json(runs_dir() / rid / "manifest.json") or {}
            tm = str((m.get("models") or {}).get("task") or ctx.task(ctx.by_id[rid].task).task_model)
            cache[rid] = night.run_calls(rid, task_model=tm, call_log=slim, manifest=m)
        return cache[rid]

    sums: dict[tuple[str, str], dict[str, Any]] = {}
    for cond, comp in (("CR", "CR_BASE"), ("REFLECT", "REFLECT_BASE")):
        for v in VARIANTS:
            calls_ok = helped_ok = True
            tot = {"calls": 0, "task_calls": 0, "critic_calls": 0, "helped": 0}
            notes, n_rows = [], 0
            for t in tasks():
                if v == "natural" and not ctx.natural_open(t):
                    continue
                rids = [night.dev_run_id(t, fold_name(f), v, cond) for f in MAIN_FOLDS]
                rids = [r for r in rids if ctx.planned(r)]
                if not rids:
                    continue
                why = _join(*[ctx.why(r) for r in rids]) or (None if cost_ok else "the call log is not usable")
                row = {"task": t, "variant": v, "condition": cond, "calls": None, "task_calls": None,
                       "critic_calls": None, "helped": None, "calls_per_helped": None, "reason": why}
                if why is None:
                    cs = [calls_of(r) for r in rids]
                    row.update({"calls": sum(c["total"] for c in cs), "task_calls": sum(c["task_calls"] for c in cs),
                                "critic_calls": sum(c["critic_calls"] for c in cs)})
                    frows = [((data.get((comp, t, v)) or {}).get("rows") or {}).get(f) for f in MAIN_FOLDS]
                    if ctx.gold and all(r and r["n"] for r in frows):
                        row["helped"] = sum(r["helped"] for r in frows)
                        row["calls_per_helped"] = row["calls"] / row["helped"] if row["helped"] else None
                        if not row["helped"]:
                            row["reason"] = "no helped item"
                    else:
                        row["reason"] = NO_GOLD_MODE if not ctx.gold else _join(
                            *[(r or {}).get("reason") or "no fold row" for r in frows if not (r and r["n"])])
                rows.append(row)
                n_rows += 1
                # the call sums need every task's calls; only the helped sum and the ratio need its helped count
                calls_ok = calls_ok and row["calls"] is not None
                helped_ok = helped_ok and row["helped"] is not None
                if row["calls"] is None or row["helped"] is None:
                    notes.append(f"{t}: {row['reason']}")
                if row["calls"] is not None:
                    for k in ("calls", "task_calls", "critic_calls"):
                        tot[k] += row[k]
                if row["helped"] is not None:
                    tot["helped"] += row["helped"]
            if not n_rows:
                calls_ok = helped_ok = False
                notes.append(f"no task row of {cond} {v} is planned")
            helped_ok = helped_ok and calls_ok
            arow = {"task": "ALL", "variant": v, "condition": cond, "calls": tot["calls"] if calls_ok else None,
                    "task_calls": tot["task_calls"] if calls_ok else None,
                    "critic_calls": tot["critic_calls"] if calls_ok else None,
                    "helped": tot["helped"] if helped_ok else None, "calls_per_helped": None,
                    "reason": _join(*notes)}
            if helped_ok:
                arow["calls_per_helped"] = tot["calls"] / tot["helped"] if tot["helped"] else None
                if not tot["helped"]:
                    arow["reason"] = "no helped item"
            rows.append(arow)
            sums[(cond, v)] = arow
            vals.put(f"R_ALL_{VTOK[v]}_{cond}_CALLS_PER_HELPED", arow["calls_per_helped"], "rate", arow["reason"])
    shared = split = None
    if cost_ok:
        split = shared_split(ctx, slim, shared_prefixes(slim))
        shared = sum(x["calls"] for x in split["by_prefix"].values())      # night.run_calls per prefix
    vals.put("R_SHARED_FIRST_PASS_CALLS", shared, "count", "the call log is not usable")
    w_split = "the call log is not usable" if split is None else split["reason"]
    vals.put("R_SHARED_BOTH_CALLS", (split or {}).get("both"), "count", w_split)
    vals.put("R_SHARED_CR_ONLY_CALLS", (split or {}).get("cr_only"), "count", w_split)
    for stage, key in (("both", "R_SHARED_BOTH_UNATTRIBUTED_CALLS"),                # 14c.12 (decision y)
                       ("cr_only", "R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS")):
        vals.put(key, (split or {}).get(f"unattributed_{stage}_calls"), "count",
                 w_split or (split or {}).get(f"unattributed_{stage}_reason"))
    rows += cr_only_rows(ctx, vals, rows, split)
    cr = [sums.get(("CR", v)) for v in VARIANTS]
    srow = {"task": "ALL", "variant": "both", "condition": "CR+shared", "calls": None, "task_calls": None,
            "critic_calls": None, "helped": None, "calls_per_helped": None, "reason": None}
    if shared is not None and all(r and r["calls"] is not None for r in cr):
        srow["calls"] = sum(r["calls"] for r in cr) + shared
    if srow["calls"] is not None and all(r["helped"] is not None for r in cr):
        srow["helped"] = sum(r["helped"] for r in cr)
        srow["calls_per_helped"] = srow["calls"] / srow["helped"] if srow["helped"] else None
        srow["reason"] = None if srow["helped"] else "no helped item"
    else:
        srow["reason"] = _join("the call log is not usable" if shared is None else None,
                               *[(r or {}).get("reason") for r in cr]) or "a CR row is missing"
    rows.append(srow)
    vals.put("R_ALL_CR_SHARED_CALLS_PER_HELPED", srow["calls_per_helped"], "rate", srow["reason"])
    left += [{"what": f"calls per helped item {r['task']} {r['variant']} {r['condition']}", "job": None,
              "status": "left out", "reason": r["reason"]} for r in rows if r["calls_per_helped"] is None]
    return {"rows": rows, "shared_first_pass_calls": shared, "shared_split": split, "left_out": left}


def cr_only_rows(ctx: Ctx, vals: Values, rows: Sequence[Mapping[str, Any]], split: Mapping[str, Any] | None
                 ) -> list[dict[str, Any]]:
    """14c.4: per task and variant, and ALL per variant, CR's own calls plus the CR-only shared calls charged to
    its runs of folds 1 and 2 (shared_split), over the same helped items as CR's row. A second read serves both
    variants of its task and fold, so it is in both variants' rows (not added across variants). Keys:
    R_<TASK>_<V>_CR_CRONLY_CALLS_PER_HELPED and R_ALL_<V>_CR_CRONLY_CALLS_PER_HELPED."""
    w_att = ("the call log is not usable" if split is None else split.get("attribution_reason"))
    per = {(r["task"], r["fold"], r["variant"]): r for r in (split or {}).get("per_run") or []}
    out: list[dict[str, Any]] = []
    for v in VARIANTS:
        crs = [r for r in rows if r["condition"] == "CR" and r["variant"] == v and r["task"] != "ALL"]
        tot = {"calls": 0, "task_calls": 0, "critic_calls": 0, "cronly_calls": 0, "helped": 0}
        calls_ok, helped_ok, notes = bool(crs), bool(crs), [] if crs else [f"no task row of CR {v} is planned"]
        for r in crs:
            t = r["task"]
            parts = [per.get((t, f, v)) for f in night.MAIN_FOLDS]
            why = w_att or _join(*[(x or {}).get("reason") or (None if x else f"{t} {f} {v}: no shared row")
                                   for x, f in zip(parts, night.MAIN_FOLDS)])
            row = {"task": t, "variant": v, "condition": CR_ONLY_ROW, "calls": None, "task_calls": None,
                   "critic_calls": None, "cronly_calls": None, "helped": r["helped"], "calls_per_helped": None,
                   "reason": why or (r["reason"] if r["calls"] is None else None)}
            if why is None and r["calls"] is not None:
                c = {k: sum(int(x[k]) for x in parts if x) for k in ("task_calls", "critic_calls", "total")}
                row.update(calls=r["calls"] + c["total"], task_calls=r["task_calls"] + c["task_calls"],
                           critic_calls=r["critic_calls"] + c["critic_calls"], cronly_calls=c["total"])
                if r["helped"] is None:
                    row["reason"] = r["reason"]
                elif r["helped"]:
                    row["calls_per_helped"] = row["calls"] / r["helped"]
                else:
                    row["reason"] = "no helped item"
            out.append(row)
            vals.put(f"R_{task_tok(t)}_{VTOK[v]}_CR_CRONLY_CALLS_PER_HELPED", row["calls_per_helped"], "rate",
                     row["reason"])
            calls_ok = calls_ok and row["calls"] is not None
            helped_ok = helped_ok and row["helped"] is not None
            if row["calls"] is None or row["helped"] is None:
                notes.append(f"{t}: {row['reason']}")
            if row["calls"] is not None:
                for k in ("calls", "task_calls", "critic_calls", "cronly_calls"):
                    tot[k] += row[k]
            if row["helped"] is not None:
                tot["helped"] += row["helped"]
        arow = {"task": "ALL", "variant": v, "condition": CR_ONLY_ROW,
                **{k: (tot[k] if calls_ok else None) for k in ("calls", "task_calls", "critic_calls", "cronly_calls")},
                "helped": tot["helped"] if helped_ok and calls_ok else None, "calls_per_helped": None,
                "reason": _join(*notes)}
        if arow["helped"] is not None:
            arow["calls_per_helped"] = arow["calls"] / arow["helped"] if arow["helped"] else None
            arow["reason"] = None if arow["helped"] else "no helped item"
        out.append(arow)
        vals.put(f"R_ALL_{VTOK[v]}_CR_CRONLY_CALLS_PER_HELPED", arow["calls_per_helped"], "rate", arow["reason"])
    return out


# --------------------------------------------------------------------------- sections 11 and 12: R0, room gate

def compute_r0(ctx: Ctx, vals: Values) -> dict[str, Any]:
    a0 = read_json(runs_dir() / "A0" / "manifest.json") or {}
    a1 = read_json(runs_dir() / "A1" / "manifest.json") or {}
    r0, rc, rs = a0.get("r0"), a1.get("r0_critic"), a1.get("r0_second")
    specs = []
    if isinstance(r0, dict):
        n = int(r0.get("calls") or 0) - int(r0.get("errors") or 0)
        specs.append(("task", "TASK", r0.get("flips_raw"), n, r0.get("errors"),
                      {"first_uncached": r0.get("first_uncached")}))
        specs.append(("task_parsed", "TASKPARSED", r0.get("flips_parsed"), n, r0.get("errors"), {}))
    if isinstance(rc, dict):
        specs.append(("critic", "CRITIC", rc.get("flips"), rc.get("repeats"), None,
                      {"flips_any_field": rc.get("flips_any_field"), "call_failed": rc.get("call_failed")}))
    if isinstance(rs, dict):
        specs.append(("second", "SECOND", rs.get("flips"), rs.get("repeats"), None,
                      {"call_failed": rs.get("call_failed")}))
    rows, left = [], []
    done = set()
    for role, key, k, n, errors, extra in specs:
        lo, hi = stats.wilson(int(k), int(n)) if n else (None, None)
        rows.append({"role": role, "k": k, "n": n, "lo": lo, "hi": hi, "errors": errors, "extra": extra})
        vals.k_of_n(f"R_R0_{key}", k, n)
        done.add(key)
    for role, key, src in (("task", "TASK", "A0 r0"), ("task_parsed", "TASKPARSED", "A0 r0"),
                           ("critic", "CRITIC", "A1 r0_critic"), ("second", "SECOND", "A1 r0_second")):
        if key not in done:
            why = f"the {src} record is missing"
            vals.k_of_n(f"R_R0_{key}", None, None, why)
            left.append({"what": f"R0 {role}", "job": src.split()[0], "status": "left out", "reason": why})
    return {"rows": rows, "left_out": left}


# --------------------------------------------------------------------------- 14.B item 3: smallest significant diff

def minsig_split(n: int, pct: int, alpha: float = MINSIG_ALPHA) -> dict[str, Any]:
    """For d = pct percent of n discordant items (rounded half up), the smallest helped count k, the rest of d
    hurt, whose two-sided stats.sign_test p is below `alpha`, and the difference (2k - d) / n it gives, in points
    (MINSIG_NOTE says what it means). `alpha` is MINSIG_ALPHA, the level before any adjustment, or for the Holm
    bar MINSIG_ALPHA divided by the family size."""
    d = (pct * n + 50) // 100
    k = next((k for k in range(d // 2 + 1, d + 1) if stats.sign_test(k, d - k) < alpha), None)
    return {"share_pct": pct, "alpha": alpha, "d": d, "k": k, "hurt": None if k is None else d - k,
            "p": None if k is None else stats.sign_test(k, d - k),
            "diff": None if k is None or not n else (2 * k - d) / n,
            "reason": None if k is not None else f"no split of {d} discordant items gives p below {alpha:.4g}"}


def family_size_of(ctx: Ctx, scope: str, task: str, variant: str) -> int:
    """14c.5: the size of the Holm family a smallest-difference row belongs to, as apply_families builds it from
    the plan: for the main scope, the per-task CR - BASE tests of the variant (one per task whose test is planned
    and whose natural arm the room gate left open: 4); for an ablation, the CR - CR-x tests of the task and
    variant (6). A planned test that did not run still counts (m does not shrink). A natural test the room gate
    closed is in no family: 0."""
    if variant == "natural" and not ctx.natural_open(task):
        return 0
    if scope == "main":
        comp = Comp("CR_BASE", "CR", "BASE", "folds", VARIANTS)
        return sum(1 for t in tasks() if comp_planned(ctx, comp, t, variant)
                   and not (variant == "natural" and not ctx.natural_open(t)))
    return sum(1 for x in night.ABLATIONS if ctx.planned(run_id_of("CR", task, variant, "1"))
               and ctx.planned(run_id_of(x, task, variant, "1")))


def compute_minsig(ctx: Ctx, vals: Values, data: Mapping) -> dict[str, Any]:
    """The smallest significant difference at the held-out n of each comparison: the main CR - BASE (folds 1 and
    2 pooled) and each ablation's CR - CR-x on the fold-1 subsample. It is MINSIG_NOTE: the difference at which
    the sign test first reaches the bar if that share of items changed by a whole item score each; a threshold,
    not power. Two bars: MINSIG_ALPHA before any adjustment (keys _D05, _D10, _D20) and MINSIG_ALPHA over the
    Holm family size, the bar the strongest test of its family must clear (keys with suffix _H). n is the number
    of items the two runs' held-out outputs share (no gold); in the default mode the paired row's n is set
    beside it. Keys: the planted variant (an ablation's key: its smallest n over the planted ablations of the
    task). Values are in points."""
    ids: dict[str, set[str] | None] = {}

    def ids_of(rid: str) -> set[str] | None:
        if rid not in ids:
            ids[rid] = None
            if ctx.usable(rid):
                try:
                    ids[rid] = set(score_all.read_outputs(runs_dir() / rid / score_all.HELDOUT_OUTPUTS))
                except (KeyError, ValueError, OSError) as e:
                    ctx.mark(rid, f"its held-out outputs do not read: {type(e).__name__}: {e}")
        return ids[rid]

    def shared(pairs: Sequence[tuple[str, str]]) -> tuple[int | None, str | None]:
        got: set[str] = set()
        for a, b in pairs:
            why = _join(ctx.why(a), ctx.why(b))
            if why is not None:
                return None, why
            ia, ib = ids_of(a), ids_of(b)
            if ia is None or ib is None:
                return None, _join(ctx.why(a), ctx.why(b)) or "its held-out outputs do not read"
            got |= ia & ib
        return len(got), None if got else "the runs share no held-out item"

    rows: list[dict[str, Any]] = []
    left: list[dict[str, Any]] = []

    def add(scope: str, task: str, variant: str, cond: str, n: int | None, why: str | None,
            paired_row: Mapping[str, Any] | None, runs: Sequence[str]) -> dict[str, Any]:
        pn = paired_row["n"] if complete_test(paired_row) else None
        m = family_size_of(ctx, scope, task, variant)
        row = {"scope": scope, "task": task, "variant": variant, "condition": cond, "n": n, "paired_n": pn,
               "n_agrees": None if pn is None or n is None else pn == n, "runs": list(runs), "reason": why,
               "splits": [minsig_split(n, pct) for _, pct in MINSIG_SHARES] if n else [],
               "holm_m": m, "holm_alpha": MINSIG_ALPHA / m if m else None,
               "splits_holm": [minsig_split(n, pct, MINSIG_ALPHA / m) for _, pct in MINSIG_SHARES]
               if n and m else []}
        rows.append(row)
        if n is None:
            left.append({"what": f"smallest significant difference, {scope} {cond} on {task} {variant}", "job": None,
                         "status": "left out", "reason": why})
        return row

    main = Comp("CR_BASE", "CR", "BASE", "folds", VARIANTS)
    for t in tasks():
        keyed: dict[str, dict[str, Any]] = {}
        abl_rows: list[dict[str, Any]] = []
        for v in VARIANTS:
            planned = comp_planned(ctx, main, t, v)
            pairs = [planned[f] for f in MAIN_FOLDS if f in planned]
            if len(pairs) < len(MAIN_FOLDS):
                n, why = None, f"CR - BASE on {t} {v}: a main fold is not planned"
            else:
                n, why = shared(pairs)
            prow = ((data.get(("CR_BASE", t, v)) or {}).get("rows") or {}).get("pooled")
            r = add("main", t, v, "CR", n, why, prow, [x for p in pairs for x in p])
            if v == "planted":
                keyed["main"] = r
            for x in night.ABLATIONS:
                a, b = run_id_of("CR", t, v, "1"), run_id_of(x, t, v, "1")
                if not (ctx.planned(a) and ctx.planned(b)):
                    continue
                n, why = shared([(a, b)])
                prow = ((data.get(("CR_" + abl_tok(x), t, v)) or {}).get("rows") or {}).get("1")
                r = add("ablation", t, v, x, n, why, prow, [a, b])
                if v == "planted":
                    abl_rows.append(r)
        got = [r for r in abl_rows if r["n"]]
        if got:
            keyed["ablation"] = min(got, key=lambda r: r["n"])
        for scope, prefix in (("main", f"R_MINSIG_{task_tok(t)}"), ("ablation", f"R_MINSIG_ABL_{task_tok(t)}")):
            r = keyed.get(scope)
            if r is None:
                why = (_join(*[x["reason"] for x in abl_rows]) or f"no planted ablation is planned on {t}"
                       if scope == "ablation" else f"CR - BASE on {t} planted is not planned")
            for field_, tail in (("splits", ""), ("splits_holm", "_H")):
                for (suf, _), sp in zip(MINSIG_SHARES, (r or {}).get(field_) or [None] * len(MINSIG_SHARES)):
                    w = why if r is None else (r["reason"] or (sp or {}).get("reason") or (
                        "no held-out item" if not r["n"] else "its Holm family is empty"))
                    vals.put(f"{prefix}_{suf}{tail}", (sp or {}).get("diff"), "points", w)
    return {"rows": rows, "left_out": left, "alpha": MINSIG_ALPHA,
            "shares_pct": [pct for _, pct in MINSIG_SHARES], "unit": "points", "reading": MINSIG_NOTE}


def room_values(ctx: Ctx, vals: Values) -> None:
    res = (ctx.room or {}).get("tasks") or {}
    open_k = 0
    for t in tasks():
        r = res.get(t)
        why = "results/room_gate.json holds no result for this task"
        base = f"R_ROOM_{task_tok(t)}"
        vals.put(base + "_ERRORS", (r or {}).get("errors"), "count", why)
        vals.put(base + "_N", (r or {}).get("n"), "count", why)
        vals.put(base + "_PCT", (r or {}).get("share"), "pct", why)
        vals.put(base + "_THRESHOLD_PCT", (r or {}).get("threshold"), "pct", why)
        vals.put(base + "_OPEN", (r or {}).get("passes"), "claim", why)
        open_k += bool((r or {}).get("passes"))
    vals.put("R_ROOM_OPEN_K", open_k if res else None, "count", "results/room_gate.json does not read")


# --------------------------------------------------------------------------- the skeleton of values.json

def declare_skeleton(ctx: Ctx, vals: Values, why: str) -> None:
    """Every key the analysis writes, declared "not run" until a section fills it (section 13)."""
    for comp in comparisons(ctx):
        if not comp.keys:
            continue
        for t, v in pair_key_combos(ctx, comp):
            base = f"R_{task_tok(t)}_{VTOK[v]}_{comp.token}"
            for suf in ("DIFF", "LO", "HI"):
                vals.declare(f"{base}_{suf}", "points", why)
            for suf in ("HELPED", "HURT", "N"):
                vals.declare(f"{base}_{suf}", "count", why)
            if comp.token in ("CR_BASE", "CR_REFLECT") or comp.b in night.ABLATIONS:
                vals.declare(f"{base}_PHOLM", "p", why)
            if comp.token in ("CR_BASE", "CR_REFLECT"):
                vals.declare(f"{base}_P", "p", why)
            if comp.token == "CR_BASE":
                vals.declare(f"{base}_HELPS", "claim", why)
                vals.declare(f"{base}_NOHARM", "claim", why)
            if comp.token == "CR_REFLECT":
                vals.declare(f"{base}_BEATS", "claim", why)
            if comp.token in ("CR_BASE", "REFLECT_BASE"):
                hb = f"R_{task_tok(t)}_{VTOK[v]}_{comp.a}_HURT"
                vals.declare(hb + "_K", "count", why)
                vals.declare(hb + "_N", "count", why)
                vals.declare(hb + "_PCT", "pct", why)
            if comp.token in CLUSTER_COMPS and t in CLUSTER_TASKS:
                vals.declare(f"{base}_CLO", "points", why)
                vals.declare(f"{base}_CHI", "points", why)
            if comp.token == "CR_BASE" and t == "ALL":
                for suf in ("DIFF", "LO", "HI"):
                    vals.declare(f"{base}_F3_{suf}", "points", why)
    for t in tasks():
        for v in VARIANTS:
            for cond in ("BASE", "PLACEBO", "CR", "REFLECT", "ORACLE"):
                if any(j.task == t and j.variant == v and j.condition == cond and j.kind in ("fixed", "heldout")
                       for j in ctx.jobs):
                    vals.declare(f"R_{task_tok(t)}_{VTOK[v]}_{cond_tok(cond)}_SCORE", "points", why)
    for k in ("R_SQUAD2_CLUSTERS", "R_E2E_CLUSTERS", "R_CLUSTER_CLAIMS_CHANGED", "R_PT_HOLM8_CHANGES",
              "R_F3_SAME_SIGN_K", "R_F3_SAME_SIGN_N", "R_FLAGS_N", "R_FLAGS_WITH_GOLD", "R_FLAGS_NOGOLD",
              "R_REST_PLOTTED_N", "R_ABL_CR_KEPT", "R_ABL_TESTS_N", "R_ABL_TESTS_BELOW05", "R_SHARED_FIRST_PASS_CALLS",
              "R_PLANTED_CR_NAMED_F3_K", "R_PLANTED_CR_NAMED_F3_N"):
        vals.declare(k, "count", why)
    for b in list(audit.FUNNEL_ORDER) + ["stopped_any"]:
        name = "STOPPED" if b == "stopped_any" else tok(b)
        vals.declare(f"R_FLAGS_{name}_K", "count", why)
        vals.declare(f"R_FLAGS_{name}_N", "count", why)
        vals.declare(f"R_FLAGS_{name}_PCT", "pct", why)
        if b != "stopped_any":
            vals.declare(f"R_FLAGS_{name}_CHANCE_PCT", "pct", why)
    for kind in ("TYPE", "SUPPORT", "RECOVERY"):
        for s in ("ALL", "CHECKED"):
            base = f"R_FLAGPREC_{kind}_{s}"
            for suf, k in (("K", "count"), ("N", "count"), ("PCT", "pct"), ("CHANCE_PCT", "pct"), ("LIFT", "ratio"),
                           ("LIFT_LO", "ratio"), ("LIFT_HI", "ratio")):
                vals.declare(f"{base}_{suf}", k, why)
    for cond in ("CR", "REFLECT", "ORACLE"):
        for suf, k in (("K", "count"), ("N", "count"), ("LO", "points"), ("HI", "points")):
            vals.declare(f"R_PLANTED_{cond}_NAMED_{suf}", k, why)
    for cond in ("REFLECT", "ORACLE"):
        vals.declare(f"R_PLANTED_{cond}_SCOPED_K", "count", why)
        vals.declare(f"R_PLANTED_{cond}_SCOPED_N", "count", why)
    for stage in ("FOUND", "PROPOSED", "KEPT"):
        vals.declare(f"R_PLANTED_CR_{stage}_K", "count", why)
        vals.declare(f"R_PLANTED_CR_{stage}_N", "count", why)
        vals.declare(f"R_PLANTED_CR_{stage}_LO", "pct", why)
        vals.declare(f"R_PLANTED_CR_{stage}_HI", "pct", why)
    for name in ("MCNEMAR", "MCNEMAR_SCOPED"):
        vals.declare(f"R_PLANTED_{name}_B", "count", why)
        vals.declare(f"R_PLANTED_{name}_C", "count", why)
        vals.declare(f"R_PLANTED_{name}_P", "p", why)
    if ctx.registry is not None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for c in ctx.registry["by_cause"].values():
            groups.setdefault(f"{c['task']}.{c['field']}", []).append(c)
        for members in groups.values():
            may = [c["cause"] for c in members if c.get("cr_may_act", True)]
            gtok = group_tok(may or [c["cause"] for c in members])
            for cond in ("CR", "REFLECT"):
                for suf in ("", "_LO", "_HI"):
                    vals.declare(f"R_REST_{gtok}_{cond}{suf}", "ratio", why)
            vals.declare(f"R_REST_{gtok}_DAMAGE", "points", why)
            for c in members:
                if not c.get("cr_may_act", True):
                    for name in ("NOSPLIT", "ORACLE"):
                        for suf in ("", "_LO", "_HI"):
                            vals.declare(f"R_REST_{cause_tok(c['cause'])}_{name}{suf}", "ratio", why)
    for x in night.ABLATIONS:
        at = abl_tok(x)
        for suf in ("DNET", "DNET_LO", "DNET_HI", "KEPT"):
            vals.declare(f"R_ABL_{at}_{suf}", "count", why)
    for c in [c for c in ctx.conds.values() if c.tier in (2, 3)]:
        vals.declare(f"R_{cond_tok(c.id)}_KEPT", "count", why)
        vals.declare(f"R_{cond_tok(c.id)}_TASKS_K", "count", why)
    for k in ("R_CR_KEPT_N", "R_CR_KEPT_NAT", "R_CR_KEPT_PLA", "R_CR_RUNS_WITH_KEPT_K", "R_CR_RUNS_WITH_KEPT_N",
              "R_CR_DEV_WON", "R_CR_DEV_LOST", "R_CR_DEV_NEUTRAL", "R_CR_DEV_UNCHANGED", "R_REFLECT_ACCEPTED",
              "R_ATTR_FIELD_ROWS", "R_ATTR_FIELD_ABOVE0", "R_ATTR_OTHER_ROWS", "R_ATTR_OTHER_BELOW0",
              "R_CR_GROWTH_MEAN_WORDS", "R_CR_GROWTH_MAX_WORDS", "R_REFLECT_GROWTH_MEAN_WORDS",
              "R_REFLECT_GROWTH_MAX_WORDS", "R_COST_CALLS", "R_COST_FAILED", "R_COST_PROMPT_TOKENS",
              "R_COST_COMPLETION_TOKENS", "R_JOBS_STOPPED", "R_JOBS_FAILED", "R_JOBS_SKIPPED", "R_JOBS_ABSENT",
              "R_ROOM_OPEN_K"):
        vals.declare(k, "count", why)
    for base in ("R_CR_DRIFT", "R_K3_CONTROL_BREAKS", "R_PLACEBO_BREAKS", "R_R0_TASK", "R_R0_TASKPARSED",
                 "R_R0_CRITIC", "R_R0_SECOND"):
        vals.declare(base + "_K", "count", why)
        vals.declare(base + "_N", "count", why)
        vals.declare(base + "_PCT", "pct", why)
    for m in (config.TASK_MODEL, config.CRITIC_MODEL, config.STRONG_CRITIC_MODEL):
        vals.declare(f"R_COST_{model_tok(m)}_CALLS", "count", why)
    for k in ("R_COST_WALL_HOURS", "R_NIGHT_HOURS"):
        vals.declare(k, "hours", why)
    for v in VARIANTS:
        for cond in ("CR", "REFLECT"):
            vals.declare(f"R_ALL_{VTOK[v]}_{cond}_CALLS_PER_HELPED", "rate", why)
    vals.declare("R_ALL_CR_SHARED_CALLS_PER_HELPED", "rate", why)
    for k in ("R_SHARED_BOTH_CALLS", "R_SHARED_CR_ONLY_CALLS",                       # 14c.4
              "R_SHARED_BOTH_UNATTRIBUTED_CALLS", "R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS"):  # 14c.12
        vals.declare(k, "count", why)
    for v in VARIANTS:
        vals.declare(f"R_ALL_{VTOK[v]}_CR_CRONLY_CALLS_PER_HELPED", "rate", why)
        for t in tasks():
            if (v == "natural" and not ctx.natural_open(t)) or not any(
                    ctx.planned(night.dev_run_id(t, fold_name(f), v, "CR")) for f in MAIN_FOLDS):
                continue
            vals.declare(f"R_{task_tok(t)}_{VTOK[v]}_CR_CRONLY_CALLS_PER_HELPED", "rate", why)
    for t in ("1", "2", "3"):
        for k in ("PLANNED", "DONE", "USABLE"):
            vals.declare(f"R_JOBS_T{t}_{k}", "count", why)
    vals.declare("R_QUEUE_STOPPED_AT", "text", why)
    for k in ("R_REFLECT_BUDGET_RUNS_N", "R_REFLECT_OVER_BUDGET_N", "R_REFLECT_EXCESS_CALLS", "R_REFLECT_FLOOR_N",
              "R_REFLECT_MAIN_BUDGET_RUNS_N", "R_REFLECT_MAIN_OVER_BUDGET_N", "R_REFLECT_MAIN_EXCESS_CALLS",
              "R_REFLECT_MAIN_FLOOR_N", "R_STRICT_KEPT_N", "R_STRICT_REFUSE_K", "R_STRICT_REFUSED_WON",
              "R_STRICT_REFUSED_LOST"):
        vals.declare(k, "count", why)
    for prefix in ("R_REFLECT", "R_REFLECT_MAIN"):                                  # 14c.10 and 14c.11
        for k in ("OVER_TOTAL_N", "TOTAL_EXCESS_CALLS", "ZERO_BUDGET_N", "ZERO_BUDGET_EXCESS_CALLS"):
            vals.declare(f"{prefix}_{k}", "count", why)
    for base in ("R_REFLECT_OVER_BUDGET", "R_REFLECT_MAIN_OVER_BUDGET", "R_STRICT_REFUSE",   # 14c.2
                 "R_REFLECT_OVER_TOTAL", "R_REFLECT_MAIN_OVER_TOTAL"):                    # 14c.10
        vals.declare(base + "_LO", "pct", why)
        vals.declare(base + "_HI", "pct", why)
    for kind in WORK_KINDS:
        vals.declare(f"R_WORKLIST_{tok(kind)}_N", "count", why)
    for r in range(1, int(config.ROUNDS) + 1):
        vals.declare(f"R_KEPT_ROUND{r}_N", "count", why)
    for _, token in PROTECTED_SETS:
        for t in list(tasks()) + ["ALL"]:
            base = f"R_{token}_RIGHT" if t == "ALL" else f"R_{task_tok(t)}_{token}_RIGHT"
            for suf, kind in (("K", "count"), ("N", "count"), ("PCT", "pct"), ("LO", "pct"), ("HI", "pct")):
                vals.declare(f"{base}_{suf}", kind, why)
    for t in tasks():
        base = f"R_ROOM_{task_tok(t)}"
        for suf, k in (("ERRORS", "count"), ("N", "count"), ("PCT", "pct"), ("THRESHOLD_PCT", "pct"),
                       ("OPEN", "claim")):
            vals.declare(f"{base}_{suf}", k, why)
    for x in BASE_ABLATIONS:
        for t in tasks():
            if comp_planned(ctx, abl_base_comp(x), t, "planted"):
                base = f"R_{task_tok(t)}_ABL_{abl_tok(x)}_BASE"
                for suf, k in (("DIFF", "points"), ("LO", "points"), ("HI", "points"), ("N", "count"),
                               ("HELPED", "count"), ("HURT", "count")):
                    vals.declare(f"{base}_{suf}", k, why)
    for t in tasks():
        if abl_cr_base_runs(ctx, t, "planted") is not None:                            # 14c.3
            base = f"R_{task_tok(t)}_{ABL_CR_BASE}"
            for suf, k in (("DIFF", "points"), ("LO", "points"), ("HI", "points"), ("N", "count"),
                           ("HELPED", "count"), ("HURT", "count")):
                vals.declare(f"{base}_{suf}", k, why)
    for t in tasks():
        for prefix in (f"R_MINSIG_{task_tok(t)}", f"R_MINSIG_ABL_{task_tok(t)}"):
            for suf, _ in MINSIG_SHARES:
                vals.declare(f"{prefix}_{suf}", "points", why)
                vals.declare(f"{prefix}_{suf}_H", "points", why)                      # 14c.5


# --------------------------------------------------------------------------- running a mode

def header(ctx: Ctx, name: str) -> dict[str, Any]:
    h = {"format": FIGDATA_FORMAT, "name": name, "made_at": now_utc(), "script_sha256": script_sha256(),
         "record": RECORD_SHOWN, "deviation": ctx.deviation, "mode": "default" if ctx.gold else "check",
         "plan": {"d_tier2": ctx.d_tier2, "jobs": len(ctx.jobs)},
         "inputs": {"heldout_seal": sha256_or_none(seal.stage_path("heldout")),
                    "dev_seal": sha256_or_none(seal.stage_path("dev")),
                    "queue": sha256_or_none(queue_path(ctx.night_id)),
                    "registry": sha256_or_none(planted.registry_path()), "call_log_prefix": ctx.log_prefix}}
    if ctx.deviation:
        h["record_problems"] = list(ctx.record_problems)
    return h


def output_names(gold: bool) -> list[str]:
    return list(OUTPUTS if gold else GOLD_FREE_OUTPUTS) + list(VALUE_FILES)


def analyse(ctx: Ctx) -> dict[str, dict[str, Any]]:
    """Every output of the mode, in memory: name -> document."""
    vals = Values()
    declare_skeleton(ctx, vals, "its inputs were not reached" if ctx.gold else NO_GOLD_MODE)
    H = Heldout(ctx)
    docs: dict[str, dict[str, Any]] = {}
    paired_doc, data = compute_pairs(ctx, H, vals) if ctx.gold else ({}, {})
    if not ctx.gold:
        check_inputs(ctx)
    if ctx.gold:
        docs["paired"] = paired_doc
        docs["scores"] = compute_scores(ctx, H, vals)
        docs["planted"] = compute_planted(ctx, H, vals)
        docs["funnel"], docs["flag_precision"] = compute_flags(ctx, vals)
        docs["ablations"] = compute_ablations(ctx, vals, data)
    with tempfile.TemporaryDirectory(prefix="cr_figdata_") as tmp:
        docs["cost"], slim = compute_cost(ctx, vals, Path(tmp))
        cost_ok = not docs["cost"]["left_out"]
        docs["calls_helped"] = compute_calls_helped(ctx, vals, slim, data, cost_ok)
        docs["corrections"], docs["runs"] = compute_runs(ctx, H, vals, slim)
        docs["runs"]["reflect_budget"] = reflect_budget(ctx, vals, docs["runs"]["rows"])
    docs["r0"] = compute_r0(ctx, vals)
    room_values(ctx, vals)
    minsig = compute_minsig(ctx, vals, data)
    docs["coverage"] = coverage_doc(ctx, vals)
    docs["coverage"]["minsig"] = minsig
    out: dict[str, dict[str, Any]] = {}
    for name in [n for n in OUTPUTS if n in docs]:
        d = dict(docs[name])
        h = header(ctx, name)
        h["left_out"] = d.pop("left_out", [])
        h["rows"] = d.pop("rows", [])
        h.update(d)
        out[name] = h
    meta = header(ctx, "values_meta")
    meta["left_out"] = {k: vals.why[k] for k in sorted(vals.why)}
    meta["kinds"] = {k: vals.kind[k] for k in sorted(vals.kind)}
    out["values"] = vals.shown()
    out["values_raw"] = vals.raw_map()
    out["values_meta"] = meta
    return out


def check_inputs(ctx: Ctx) -> None:
    """--check only (1.2: it proves every input parses): the gold-free reads the default mode makes after the
    opening, through the same readers and with the same handling. Where the default mode would leave the run out,
    the run is marked; where it would leave out one row only (dev accounting), a note names it. Both are printed
    as warnings. Any other error stops the check, as it would stop the default mode."""
    planted_judgments(ctx)                                              # 6.1
    for j in main_cr_dev_runs(ctx):                                     # 7.1
        if ctx.why(j.id) is not None:
            continue
        sealed_why = dev_seal_problem(ctx, j.id)                        # 14c.6
        if sealed_why is not None:
            ctx.check_notes.append(f"{sealed_why}: the default mode leaves it out of the dev-gold analyses")
        try:
            rd = runs_dir() / j.id
            audit.task_of(rd, ctx.task(j.task))
            rows = audit.critique_rows(rd, 1)
            audit.tag_flags(rd, [r for r in rows if r.get("status") in audit.FLAG_STATUSES], round=1)
            ctx.dev_ids(j.id)
        except (FileNotFoundError, KeyError, ValueError) as e:
            ctx.mark(j.id, f"its flag audit does not read: {type(e).__name__}: {e}")
            continue
        _, w = agree_keys(ctx, j, ctx.task(j.task))                    # 14.A item 4, the AGREE side
        if w is not None:
            ctx.check_notes.append(f"{j.id}: its AGREE outputs are left out of the protected rows: {w}")
    accounted: set[str] = set()                                         # 8.1 and 9.1
    for t in tasks():
        for v in VARIANTS:
            for x in night.ABLATIONS:
                pair = [night.dev_run_id(t, "fold1", v, c) for c in ("CR", x)]
                if ctx.planned(pair[1]) and all(ctx.why(r) is None for r in pair):
                    accounted.update(pair)
    accounted.update(j.id for j in ctx.jobs if j.kind == "loop" and j.condition == "CR" and ctx.why(j.id) is None)
    for r in sorted(accounted):
        kept_versions(runs_dir() / r)
        try:
            ctx.dev_ids(r)
        except (FileNotFoundError, KeyError, ValueError) as e:
            ctx.check_notes.append(f"{r}: its dev accounting does not read: {type(e).__name__}: {e}")
    for j in ctx.jobs:                                                  # 3.1, the outputs only
        if j.kind in ("heldout", "fixed") and ctx.why(j.id) is None:
            try:
                ctx.task(j.task)
                score_all.read_outputs(runs_dir() / j.id / score_all.HELDOUT_OUTPUTS)
            except (KeyError, ValueError, OSError) as e:
                ctx.mark(j.id, f"its held-out outputs do not read: {type(e).__name__}: {e}")


def _dump(path: Path, doc: Any) -> None:
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write_outputs(out: Mapping[str, Any], target: Path, *, replace: bool) -> list[Path]:
    """Write every output into `target` (results/figdata: through a sibling folder renamed into place)."""
    target = Path(target)
    if not replace:
        target.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, doc in out.items():
            _dump(target / f"{name}.json", doc)
            paths.append(target / f"{name}.json")
        return paths
    tmp = target.with_name(f"{target.name}.partial-{os.getpid()}")
    tmp.mkdir(parents=True)
    for name, doc in out.items():
        _dump(tmp / f"{name}.json", doc)
    if target.exists():
        n = 1
        while target.with_name(f"{target.name}.replaced-{n}").exists():
            n += 1
        target.rename(target.with_name(f"{target.name}.replaced-{n}"))
    os.replace(tmp, target)
    return [target / f"{name}.json" for name in out]


def _inside(path: Path, base: Path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(base).resolve())
        return True
    except ValueError:
        return False


def run(args: argparse.Namespace) -> int:
    if args.check:
        if args.out is None:
            raise Refused("--check needs --out DIR")
        if _inside(args.out, results_dir()):
            raise Refused(f"--check writes nothing under results/ (not {args.out})")
        with no_gold():
            ctx = load_context(gold=False, night_id=args.night)
            files = [Path(args.out) / f"{n}.json" for n in output_names(False)]
            if args.dry_run:
                return _list(files, ctx)
            out = analyse(ctx)
        for jid, problem in sorted(ctx.problems.items()):
            print(f"warning: {jid} is left out: {problem}", file=sys.stderr)
        for note in ctx.check_notes:
            print(f"warning: {note}", file=sys.stderr)
        for p in write_outputs(out, Path(args.out), replace=False):
            print(f"wrote {p}")
        return 0
    if args.record:
        with no_gold():
            refuse_record(args.night)
            doc = record_doc(args.night)
        if args.dry_run:
            print(f"would write {record_path()}:\n{json.dumps(doc, indent=1)}")
            return 0
        record_path().parent.mkdir(parents=True, exist_ok=True)
        tmp = record_path().with_name(RECORD_FILE + ".partial")
        _dump(tmp, doc)
        os.replace(tmp, record_path())
        print(f"wrote {record_path()} (script sha256 {doc['sha256'][:12]})")
        return 0
    problems = refuse_default(args.night, args.deviation)
    if args.dry_run:
        with no_gold():
            ctx = load_context(gold=True, night_id=args.night, deviation=args.deviation, record_problems=problems)
            return _list([figdata_dir() / f"{n}.json" for n in output_names(True)], ctx)
    ctx = load_context(gold=True, night_id=args.night, deviation=args.deviation, record_problems=problems)
    if ctx.deviation:
        print(f"deviation: {ctx.deviation}", file=sys.stderr)
    out = analyse(ctx)
    for p in write_outputs(out, figdata_dir(), replace=True):
        print(f"wrote {p}")
    return 0


def _list(files: Sequence[Path], ctx: Ctx) -> int:
    vals = Values()
    declare_skeleton(ctx, vals, "dry run")
    for p in files:
        print(f"would write {p}")
    print(f"values.json: at least {len(vals.raw)} keys")
    for k in sorted(vals.raw):
        print(f"  {k}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="gold-free outputs only, written to --out")
    mode.add_argument("--record", action="store_true", help=f"write {RECORD_SHOWN} once, before the opening")
    ap.add_argument("--out", type=Path, default=None, help="--check: the folder to write (never under results/)")
    ap.add_argument("--deviation", default=None, help="the default mode after the script changed: why")
    ap.add_argument("--dry-run", action="store_true", help="list what the mode would write; write nothing")
    ap.add_argument("--root", type=Path, default=None, help="the repository tree to read (default: this one)")
    ap.add_argument("--night", default=NIGHT, help=f"the night of the queue (default {NIGHT})")
    args = ap.parse_args(argv)
    if args.deviation is not None and (args.check or args.record):
        ap.error("--deviation belongs to the default mode")
    global _ROOT_GIVEN
    settings = root_settings(args.root) if args.root is not None else {}
    _ROOT_GIVEN = args.root is not None
    try:
        with config.override(settings):
            return run(args)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
