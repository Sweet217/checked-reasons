"""Seals: proof that a run, and then a whole stage of the night, was finished before any gold was opened.

Every path is the current study's (config.STUDY, the environment variable CR_STUDY, read at call time): v1 seals
under results/ with the call log results/calls/night1.jsonl, v2 under results/v2/ with results/v2/calls/v2.jsonl.

A run seal (`<results>/runs/<run_id>/seal.json`, written once) records:

* the final prompt's sha256 (prompt_final.json, or prompt_v0.json for a run that corrects nothing);
* the config hash the run used (manifest.json's `config_sha256` when the run wrote one, else the caller's, else
  the current process's without the run id and the gateway address, as F3 hashes it, with its source named);
* the sha256 of every other file in the run folder, so nothing can be added, changed or removed later (a
  `.DS_Store` that the file browser leaves when the folder is opened is not a run file);
* the call-log range: the run's lines in the gateway call log (matched by X-Experiment, `run_id` or
  `run_id/...`), their first and last line numbers, times and call ids, their status counts, and the byte length
  and sha256 of the whole log up to the moment of the seal. The log is append-only, so that prefix hash still
  checks after more calls are made and after the log is compressed;
* the hashes of the freezes that existed.

A stage seal (`<results>/frozen/dev_seal.json` or `heldout_seal.json`, written once) lists the sealed runs of the
stage by run id (a run folder given instead must sit in the runs folder) with the sha256 of each run's seal.json,
after checking every one of them; with `--expect` it also refuses
while any expected run (a pre-registered queue) is missing or unsealed. The openings (scripts/open_reference.py)
call verify_stage() and freeze.check(..., prefixes=("reference/", the study's splits file)) before any gold is
read.

    uv run python scripts/seal.py run <run_id> [--experiment PREFIX] [--config-sha SHA]
    uv run python scripts/seal.py verify <run_id>
    uv run python scripts/seal.py dev <run_id> ... | --all [--expect runs.json]
    uv run python scripts/seal.py heldout <run_id> ... | --all [--expect runs.json]
    uv run python scripts/seal.py status
    CR_STUDY=v2 uv run python scripts/seal.py status                 # v2's runs and stage seals
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config  # noqa: E402

SEAL_FILE = "seal.json"
STAGES = ("dev", "heldout")
FREEZES = ("F1", "F2", "F3")
FINAL_PROMPTS = ("prompt_final.json", "prompt_v0.json")
IGNORED_NAMES = frozenset({".DS_Store"})   # written by the file browser when a folder is opened, never by a run
CONFIG_HASH_EXCLUDE = ("RUN_ID", "GATEWAY_URL")   # as in freeze.py: the process hash is comparable with F3's


class SealError(Exception):
    """A seal cannot be written or does not check."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _shown(path: Path) -> str:
    """Repo-relative or ~-relative, never with a user name."""
    p = Path(path)
    for base, prefix in ((ROOT.resolve(), ""), (Path.home().resolve(), "~/")):
        try:
            return prefix + p.resolve().relative_to(base).as_posix()
        except ValueError:
            continue
    return p.as_posix()


# --------------------------------------------------------------------------- the call log

def resolve_log(path: Path | None = None) -> Path | None:
    """The call log, or its compressed copy once the night is over; None when neither exists."""
    p = Path(path) if path is not None else Path(config.CALL_LOG)
    if p.is_file():
        return p
    gz = p.with_name(p.name + ".gz")
    if gz.is_file():
        return gz
    if p.suffix == ".gz" and p.with_suffix("").is_file():
        return p.with_suffix("")
    return None


def _open_log(path: Path):
    return gzip.open(path, "rb") if path.name.endswith(".gz") else open(path, "rb")


def _lines(path: Path) -> Iterator[tuple[int, int, bytes]]:
    """(line number from 1, byte offset in the uncompressed log, raw line) of every complete line."""
    offset = 0
    with _open_log(path) as f:
        for n, line in enumerate(f, start=1):
            if not line.endswith(b"\n"):
                return            # a line the gateway is still writing
            yield n, offset, line
            offset += len(line)


def prefix_sha256(path: Path, n_bytes: int) -> str | None:
    """sha256 of the first n_bytes of the uncompressed log, or None when the log is shorter."""
    h = hashlib.sha256()
    left = n_bytes
    with _open_log(path) as f:
        while left > 0:
            chunk = f.read(min(1 << 20, left))
            if not chunk:
                return None
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def matches(experiment: Any, prefix: str) -> bool:
    return isinstance(experiment, str) and (experiment == prefix or experiment.startswith(prefix + "/"))


def call_log_range(path: Path | None, prefix: str) -> dict[str, Any]:
    """The lines of one run in the call log, and the log's length and hash at this moment."""
    log = resolve_log(path)
    shown = _shown(Path(path) if path is not None else Path(config.CALL_LOG))
    if log is None:
        return {"path": shown, "present": False, "experiment_prefix": prefix, "calls": 0}
    calls = 0
    first: dict[str, Any] | None = None
    last: dict[str, Any] | None = None
    statuses: dict[str, int] = {}
    end = 0
    for n, offset, raw in _lines(log):
        end = offset + len(raw)
        try:
            rec = json.loads(raw.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict) or not matches(rec.get("experiment"), prefix):
            continue
        calls += 1
        point = {"line": n, "offset": offset, "ts": rec.get("ts"), "call_id": rec.get("call_id")}
        first = first or point
        last = point
        key = str(rec.get("status"))
        statuses[key] = statuses.get(key, 0) + 1
    return {
        "path": shown, "present": True, "experiment_prefix": prefix, "calls": calls,
        "first": first, "last": last, "statuses": dict(sorted(statuses.items())),
        "log_bytes": end, "log_sha256": prefix_sha256(log, end),
    }


# --------------------------------------------------------------------------- run seals

def run_dir_of(run: str | Path, runs_dir: Path | None = None) -> Path:
    p = Path(run)
    if p.is_dir():
        return p
    return Path(runs_dir if runs_dir is not None else config.RUNS_DIR) / str(run)


def run_files(run_dir: Path) -> dict[str, str]:
    out = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file() and p.name != SEAL_FILE and p.name not in IGNORED_NAMES \
                and not p.name.endswith((".tmp", ".partial")):
            out[p.relative_to(run_dir).as_posix()] = sha256_file(p)
    return out


def freeze_hashes(frozen_dir: Path | None = None) -> dict[str, str | None]:
    d = Path(frozen_dir if frozen_dir is not None else config.FROZEN_DIR)
    return {f: (sha256_file(d / f"{f}.json") if (d / f"{f}.json").is_file() else None) for f in FREEZES}


def seal_run(run: str | Path, *, call_log: Path | None = None, experiment: str | None = None,
             config_sha256: str | None = None, frozen_dir: Path | None = None,
             runs_dir: Path | None = None) -> dict[str, Any]:
    """Write `seal.json` in a finished run's folder (once) and return it."""
    run_dir = run_dir_of(run, runs_dir)
    if not run_dir.is_dir():
        raise SealError(f"no run folder {_shown(run_dir)}")
    target = run_dir / SEAL_FILE
    if target.exists():
        raise SealError(f"{_shown(target)} exists: a run is sealed once")
    prompt = next((run_dir / n for n in FINAL_PROMPTS if (run_dir / n).is_file()), None)
    if prompt is None:
        raise SealError(f"{_shown(run_dir)} has no {' or '.join(FINAL_PROMPTS)}: the run did not finish")
    manifest: dict[str, Any] = {}
    if (run_dir / "manifest.json").is_file():
        try:
            manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SealError(f"manifest.json is not JSON: {e}") from None
    if isinstance(manifest.get("config_sha256"), str):
        cfg, source = manifest["config_sha256"], "manifest"
    elif config_sha256:
        cfg, source = config_sha256, "caller"
    else:
        cfg, source = config.sha256(exclude=CONFIG_HASH_EXCLUDE), "process"
    run_id = str(manifest.get("run_id") or run_dir.name)
    seal = {
        "run_id": run_id,
        "sealed_at": now_utc(),
        "final_prompt": {"file": prompt.name, "sha256": sha256_file(prompt)},
        "config_sha256": cfg,
        "config_source": source,
        "files": run_files(run_dir),
        "call_log": call_log_range(call_log, experiment or run_id),
        "freezes": freeze_hashes(frozen_dir),
    }
    tmp = run_dir / (SEAL_FILE + ".tmp")
    tmp.write_text(json.dumps(seal, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return seal


def verify_run(run: str | Path, *, call_log: Path | None = None, runs_dir: Path | None = None) -> list[str]:
    """Problems with a run's seal: missing, files changed, added or removed, the call log rewritten."""
    run_dir = run_dir_of(run, runs_dir)
    target = run_dir / SEAL_FILE
    if not target.is_file():
        return [f"{run_dir.name}: not sealed"]
    try:
        seal = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [f"{run_dir.name}: seal.json is not JSON"]
    problems = []
    now = run_files(run_dir)
    old = seal.get("files") or {}
    for rel in sorted(set(old) | set(now)):
        if rel not in now:
            problems.append(f"{run_dir.name}: removed after the seal: {rel}")
        elif rel not in old:
            problems.append(f"{run_dir.name}: added after the seal: {rel}")
        elif old[rel] != now[rel]:
            problems.append(f"{run_dir.name}: changed after the seal: {rel}")
    fp = seal.get("final_prompt") or {}
    if fp.get("file") and old.get(fp["file"]) != fp.get("sha256"):
        problems.append(f"{run_dir.name}: the final prompt hash does not match its file entry")
    rng = seal.get("call_log") or {}
    if rng.get("present"):
        log = resolve_log(call_log if call_log is not None else _log_from_shown(rng.get("path")))
        if log is None:
            problems.append(f"{run_dir.name}: the call log {rng.get('path')} is gone")
        elif prefix_sha256(log, int(rng.get("log_bytes") or 0)) != rng.get("log_sha256"):
            problems.append(f"{run_dir.name}: the call log up to the seal was changed")
    return problems


def _log_from_shown(shown: Any) -> Path | None:
    if not isinstance(shown, str) or not shown:
        return None
    if shown.startswith("~/"):
        return Path.home() / shown[2:]
    p = Path(shown)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------------------- stage seals

def stage_path(stage: str, frozen_dir: Path | None = None) -> Path:
    if stage not in STAGES:
        raise SealError(f"unknown stage {stage!r} (one of {', '.join(STAGES)})")
    return Path(frozen_dir if frozen_dir is not None else config.FROZEN_DIR) / f"{stage}_seal.json"


def run_id_of(run: str | Path, runs_dir: Path) -> str:
    """The run id a stage seal records for a run id or a run folder. A folder must sit in the runs folder, so the
    stage seal can find it again by id (and never records a path with a user name in it)."""
    p = Path(run)
    if not (p.is_absolute() or len(p.parts) > 1) or not p.is_dir():
        return str(run)                  # a bare name is a run id
    if p.resolve().parent != Path(runs_dir).resolve():
        raise SealError(f"{_shown(p)} is not in the runs folder {_shown(Path(runs_dir))}")
    return p.name


def sealed_runs(runs_dir: Path | None = None) -> list[str]:
    d = Path(runs_dir if runs_dir is not None else config.RUNS_DIR)
    return sorted(p.parent.name for p in d.glob(f"*/{SEAL_FILE}")) if d.is_dir() else []


def read_expect(path: Path) -> list[str]:
    """Expected run ids: a JSON list, or one id per line."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not isinstance(data, list) or not all(isinstance(x, str) for x in data):
        raise SealError("--expect must hold a JSON list of run ids")
    return data


def seal_stage(stage: str, runs: Sequence[str], *, expect: Sequence[str] = (), runs_dir: Path | None = None,
               frozen_dir: Path | None = None, call_log: Path | None = None) -> dict[str, Any]:
    """Write the stage seal (once), after every listed and expected run checks."""
    target = stage_path(stage, frozen_dir)
    if target.exists():
        raise SealError(f"{_shown(target)} exists: a stage is sealed once")
    rd = Path(runs_dir if runs_dir is not None else config.RUNS_DIR)
    runs = sorted({run_id_of(r, rd) for r in runs} | {run_id_of(r, rd) for r in expect})
    if not runs:
        raise SealError("no runs to seal")
    problems = []
    for r in runs:
        problems += verify_run(r, call_log=call_log, runs_dir=rd)
    if problems:
        raise SealError("refused:\n  " + "\n  ".join(problems))
    log = resolve_log(call_log)
    log_bytes = 0
    if log is not None:
        for _, offset, raw in _lines(log):
            log_bytes = offset + len(raw)
    seal = {
        "stage": stage,
        "sealed_at": now_utc(),
        "runs": {r: sha256_file(run_dir_of(r, rd) / SEAL_FILE) for r in runs},
        "expected": sorted({run_id_of(r, rd) for r in expect}),
        "freezes": freeze_hashes(frozen_dir),
        "call_log": {"path": _shown(Path(call_log) if call_log is not None else Path(config.CALL_LOG)),
                     "present": log is not None, "log_bytes": log_bytes,
                     "log_sha256": prefix_sha256(log, log_bytes) if log is not None else None},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(seal, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return seal


def verify_stage(stage: str, *, runs_dir: Path | None = None, frozen_dir: Path | None = None,
                 call_log: Path | None = None) -> list[str]:
    """Problems with a stage seal: missing, a run's seal changed, a run no longer checks, the log rewritten."""
    target = stage_path(stage, frozen_dir)
    if not target.is_file():
        return [f"{stage} is not sealed"]
    try:
        seal = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return [f"the {stage} seal is not JSON"]
    problems = []
    rd = Path(runs_dir if runs_dir is not None else config.RUNS_DIR)
    for r, digest in sorted((seal.get("runs") or {}).items()):
        sp = run_dir_of(r, rd) / SEAL_FILE
        if not sp.is_file():
            problems.append(f"{r}: its seal is gone")
            continue
        if sha256_file(sp) != digest:
            problems.append(f"{r}: its seal changed after the {stage} seal")
        problems += verify_run(r, call_log=call_log, runs_dir=rd)
    cl = seal.get("call_log") or {}
    if cl.get("present"):
        log = resolve_log(call_log if call_log is not None else _log_from_shown(cl.get("path")))
        if log is None:
            problems.append(f"the call log {cl.get('path')} is gone")
        elif prefix_sha256(log, int(cl.get("log_bytes") or 0)) != cl.get("log_sha256"):
            problems.append("the call log up to the stage seal was changed")
    return problems


# --------------------------------------------------------------------------- command line

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Seal runs and stages, or check their seals.")
    ap.add_argument("command", help="run, verify, dev, heldout or status")
    ap.add_argument("runs", nargs="*", help="run ids (or run folders)")
    ap.add_argument("--all", action="store_true", help="dev, heldout: every sealed run in the runs folder")
    ap.add_argument("--expect", type=Path, default=None, help="dev, heldout: run ids that must be sealed")
    ap.add_argument("--experiment", default=None, help="run: X-Experiment prefix (default: the run id)")
    ap.add_argument("--config-sha", default=None, help="run: config hash when manifest.json has none")
    ap.add_argument("--call-log", type=Path, default=None)
    ap.add_argument("--runs-dir", type=Path, default=None)
    ap.add_argument("--frozen-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        if a.command == "run":
            if len(a.runs) != 1:
                ap.error("run takes one run id")
            s = seal_run(a.runs[0], call_log=a.call_log, experiment=a.experiment, config_sha256=a.config_sha,
                         frozen_dir=a.frozen_dir, runs_dir=a.runs_dir)
            print(f"sealed {s['run_id']}: {s['call_log'].get('calls', 0)} logged calls, "
                  f"{len(s['files'])} files")
            return 0
        if a.command == "verify":
            runs = a.runs or sealed_runs(a.runs_dir)
            bad = 0
            for r in runs:
                problems = verify_run(r, call_log=a.call_log, runs_dir=a.runs_dir)
                print(f"{r}: {'ok' if not problems else 'FAILED'}")
                for p in problems:
                    print(f"  {p}")
                bad += bool(problems)
            return 1 if bad else 0
        if a.command in STAGES:
            runs = list(a.runs) + (sealed_runs(a.runs_dir) if a.all else [])
            expect = read_expect(a.expect) if a.expect else []
            s = seal_stage(a.command, runs, expect=expect, runs_dir=a.runs_dir, frozen_dir=a.frozen_dir,
                           call_log=a.call_log)
            print(f"sealed the {a.command} stage: {len(s['runs'])} runs")
            return 0
        if a.command == "status":
            for r in sealed_runs(a.runs_dir):
                problems = verify_run(r, call_log=a.call_log, runs_dir=a.runs_dir)
                print(f"{r}: {'ok' if not problems else 'FAILED (' + str(len(problems)) + ')'}")
            for st in STAGES:
                problems = verify_stage(st, runs_dir=a.runs_dir, frozen_dir=a.frozen_dir, call_log=a.call_log)
                print(f"{st} stage: {'sealed' if not problems else '; '.join(problems)}")
            return 0
        ap.error(f"unknown command {a.command!r}")
    except SealError as e:
        print(str(e), file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
