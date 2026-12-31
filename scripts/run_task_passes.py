"""Task-model passes that need only the frozen task layer: block A0, plus the smoke and room passes before it.

    uv run python -I scripts/run_task_passes.py --blocks smoke              # 10 items x 3 prompts x 4 tasks
    uv run python -I scripts/run_task_passes.py --blocks room               # 40 items, base prompt (room gate)
    uv run python -I scripts/run_task_passes.py                             # A0: heldout, dev, r0
    uv run python -I scripts/run_task_passes.py --blocks dev --folds 3      # fold 3 (tier 2)
    uv run python -I scripts/run_task_passes.py --dry-run                   # list the passes and their calls
    CR_STUDY=v3 uv run python -I scripts/run_task_passes.py --blocks smoke --no-placebo   # v3: no placebo pass

A pass is one prompt version run on one split of one task: (task, split, variant, version), where version is v0
(BASE) or the placebo version (PLACEBO). Blocks, in the order they run:

    smoke    every task: smoke split, v0 natural, v0 planted, placebo natural
    room     every task: room split, v0 natural (its gold opens only for the room gate)
    heldout  every task: held-out split, v0 natural, v0 planted, placebo natural
    dev      every task and fold (1 and 2 unless --folds): v0 and placebo, natural and planted
    r0       R0_CALLS of this run's task requests again, uncached, in a seeded order that mixes tasks so each
             repeat follows a different prompt than the original did; flips are counted against the cached answer

--no-placebo leaves out every placebo pass (study v3 runs none). The tasks default to the study's
(config.STUDY_TASKS: squad2, e2e, banking77 and cord for v1 and v2; e2e, banking77 and cord for v3), and each is
loaded through studytask.study_task, so a study with planted prompts of its own (v3) runs them.

Every call goes through llm.chat (role "task", the task model, the task's max_tokens, seed config.SEED), so it is
cached by the full request: a pass run again costs no call, and the loop later reads the same answers. Outputs go
to config.RUNS_DIR / <run id> / passes / <pass id>.jsonl (one row per item: id, parsed values, raw reply, call
meta) with a manifest.json and, for r0, r0_task.jsonl. A later invocation with the same run id (fold 3 after A0)
adds its passes to the manifest and its history; it never erases what an earlier one recorded. Nothing here reads
gold or the specs' evaluation keys.

The gateway defaults to the experiment instance (config.EXPERIMENT_GATEWAY_URL); the live instance on port 8000
is refused unless --allow-live-gateway is given, since a call there during the night would reload the model.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from checked_reasons import config, evidence, llm, prompts, studytask
from checked_reasons.task import JsonTask
from checked_reasons.types import BadFormat, Error, PromptVersion, decode_value, encode_value

TASKS = ("squad2", "e2e", "banking77", "cord")       # v1's and v2's; the default is config.STUDY_TASKS
BLOCKS = ("smoke", "room", "heldout", "dev", "r0")
DEFAULT_BLOCKS = ("heldout", "dev", "r0")          # A0
MAIN_FOLDS = (1, 2)
R0_CALLS = 100                                      # task-model repeats of R0
LIVE_PORT = 8000
NOT_JSON = "reply is not JSON"


@dataclass(frozen=True)
class Pass:
    task: str
    split: str
    variant: str          # natural or planted
    version: str          # v0 or placebo
    block: str

    @property
    def id(self) -> str:
        return f"{self.task}.{self.split}.{self.variant}.{self.version}"

    @property
    def condition(self) -> str:
        return "BASE" if self.version == "v0" else "PLACEBO"


def plan(blocks: Sequence[str], tasks: Sequence[str], folds: Sequence[int], *, placebo: bool = True) -> list[Pass]:
    """The passes of the chosen blocks, in run order (r0 adds no pass). Without `placebo`, no placebo pass. A task
    of the study with no planted variant gets no planted pass (config.variants_of)."""
    out: list[Pass] = []
    for block in blocks:
        if block not in BLOCKS:
            raise ValueError(f"unknown block {block!r} (blocks: {BLOCKS})")
        if block in ("smoke", "heldout"):
            split = "smoke" if block == "smoke" else "heldout"
            for variant, version in (("natural", "v0"), ("planted", "v0"), ("natural", "placebo")):
                if version == "placebo" and not placebo:
                    continue
                out += [Pass(t, split, variant, version, block) for t in tasks if variant in config.variants_of(t)]
        elif block == "room":
            out += [Pass(t, "room", "natural", "v0", block) for t in tasks]
        elif block == "dev":
            for fold in folds:
                for t in tasks:
                    for variant in config.variants_of(t):
                        for version in ("v0", "placebo") if placebo else ("v0",):
                            out.append(Pass(t, f"fold{fold}", variant, version, block))
    return out


def version_of(task: JsonTask, p: Pass) -> PromptVersion:
    return prompts.v0(task, p.variant) if p.version == "v0" else prompts.placebo(task, p.variant)


def call(task: JsonTask, version: PromptVersion, item, *, experiment: str, use_cache: bool = True):
    messages = task.render(version, item)
    return llm.chat("task", messages, model=task.task_model, max_tokens=task.max_tokens, seed=int(config.SEED),
                    prompt_version=version.prompt_sha8, experiment=experiment, use_cache=use_cache)


def _raw_json(raw: Any) -> Any:
    return {"error": str(raw)} if isinstance(raw, Error) else raw


def run_pass(task: JsonTask, p: Pass, run_id: str, out_dir: Path, *, log=print) -> dict[str, Any]:
    """Run one pass; write its rows; return its summary."""
    version = version_of(task, p)
    items = task.items(p.split)
    experiment = f"{run_id}/{p.condition}/{p.split}"
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    errors = not_json = cached = 0
    bad = {f.name: 0 for f in task.fields}
    for item in items:
        raw, meta = call(task, version, item, experiment=experiment)
        values = task.parse(raw)
        if isinstance(raw, Error):
            errors += 1
        elif all(isinstance(v, BadFormat) and v.witness == NOT_JSON for v in values.values()):
            not_json += 1
        for name, v in values.items():
            if isinstance(v, BadFormat):
                bad[name] += 1
        cached += 1 if meta.cached else 0
        rows.append({"id": item.id, "values": {k: encode_value(v) for k, v in values.items()},
                     "raw": _raw_json(raw), "call_id": meta.call_id, "cached": meta.cached,
                     "latency_ms": round(meta.latency_ms, 1), "served_model": meta.served_model,
                     "request_sha": meta.request_sha, "error": meta.error})
    path = out_dir / "passes" / f"{p.id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    partial.replace(path)
    n = len(rows)
    summary = {**asdict(p), "id": p.id, "condition": p.condition, "items": n, "errors": errors,
               "not_json": not_json, "parse_fail_share": round((errors + not_json) / n, 4) if n else 0.0,
               "bad_format": bad, "cached": cached, "seconds": round(time.perf_counter() - t0, 2),
               "prompt_sha8": version.prompt_sha8, "file": str(path)}
    flag = " PARSE FAILURES OVER LIMIT" if n and (errors + not_json) / n > config.PARSE_FAIL_MAX else ""
    log(f"{p.id}: {n} items, {errors} errors, {not_json} not JSON, {cached} cached, "
        f"{summary['seconds']} s{flag}")
    return summary


def changed_fields(task: JsonTask, a: Path, b: Path) -> dict[str, int]:
    """Per field, the number of items whose values differ between two pass files (typed comparison). A failed
    call on either side is not a change (errors are counted in the pass summaries), so a planted prompt is never
    credited with an effect that is only an error."""
    def load(path: Path) -> dict[str, dict]:
        with open(path, encoding="utf-8") as fh:
            return {r["id"]: r["values"] for r in (json.loads(line) for line in fh if line.strip())}
    va, vb = load(a), load(b)
    out = {f.name: 0 for f in task.fields}
    for item_id in va.keys() & vb.keys():
        for f in task.fields:
            x, y = decode_value(va[item_id][f.name]), decode_value(vb[item_id][f.name])
            if isinstance(x, Error) or isinstance(y, Error):
                continue
            if not evidence.same(f, x, y):
                out[f.name] += 1
    return out


def r0(tasks: dict[str, JsonTask], passes: Sequence[Pass], run_id: str, out_dir: Path, *, calls: int,
       log=print) -> dict[str, Any]:
    """R0: repeat `calls` of the passes' requests uncached, in a seeded order that mixes tasks and prompts."""
    rng = random.Random(int(config.SEED))
    pool: list[tuple[Pass, str]] = []
    for p in passes:
        for item in tasks[p.task].items(p.split):
            pool.append((p, item.id))
    if not pool:
        return {"calls": 0}
    by_task: dict[str, list[tuple[Pass, str]]] = {}
    for entry in pool:
        by_task.setdefault(entry[0].task, []).append(entry)
    per_task = max(1, calls // len(by_task))
    chosen: list[tuple[Pass, str]] = []
    for t in sorted(by_task):
        entries = by_task[t]
        chosen += rng.sample(entries, min(per_task, len(entries)))
    chosen = chosen[:calls]
    rng.shuffle(chosen)
    rows = []
    flips_raw = flips_parsed = errors = first_uncached = 0
    for p, item_id in chosen:
        task = tasks[p.task]
        version = version_of(task, p)
        item = task.item(item_id)
        exp = f"{run_id}/R0/{p.split}"
        first, first_meta = call(task, version, item, experiment=exp, use_cache=True)
        # The original should be the pass's cached answer. When it is not (the pass never ran, or its call
        # failed), it is made here, right before its repeat, under the same prefix-cache state: counted apart.
        first_uncached += 0 if first_meta.cached else 1
        again, meta = call(task, version, item, experiment=exp, use_cache=False)
        if isinstance(first, Error) or isinstance(again, Error):
            errors += 1
            same_raw = same_parsed = None
        else:
            same_raw = first == again
            a, b = task.parse(first), task.parse(again)
            same_parsed = all(evidence.same(f, a[f.name], b[f.name]) for f in task.fields)
            flips_raw += 0 if same_raw else 1
            flips_parsed += 0 if same_parsed else 1
        rows.append({"pass": p.id, "id": item_id, "same_raw": same_raw, "same_parsed": same_parsed,
                     "first_cached": first_meta.cached, "first": _raw_json(first), "again": _raw_json(again),
                     "call_id": meta.call_id})
    path = out_dir / "r0_task.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {"calls": len(rows), "errors": errors, "flips_raw": flips_raw, "flips_parsed": flips_parsed,
               "first_uncached": first_uncached, "file": str(path)}
    log(f"r0: {len(rows)} repeats, {flips_raw} raw flips, {flips_parsed} parsed flips, {errors} errors"
        + (f"; {first_uncached} originals were not cached (run the passes first)" if first_uncached else ""))
    return summary


def healthy(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_live(url: str) -> bool:
    u = urllib.parse.urlparse(url)
    return (u.port or (443 if u.scheme == "https" else 80)) == LIVE_PORT


def main(argv: Sequence[str] | None = None, *, log=print) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--blocks", nargs="*", default=list(DEFAULT_BLOCKS), choices=BLOCKS)
    ap.add_argument("--tasks", nargs="*", default=list(config.STUDY_TASKS))
    ap.add_argument("--folds", nargs="*", type=int, default=list(MAIN_FOLDS))
    ap.add_argument("--no-placebo", action="store_true", help="run no placebo pass (study v3)")
    ap.add_argument("--run-id", default="")
    ap.add_argument("--r0-calls", type=int, default=R0_CALLS)
    ap.add_argument("--gateway", default="", help="gateway URL (default: the experiment instance)")
    ap.add_argument("--allow-live-gateway", action="store_true")
    ap.add_argument("--no-health-check", action="store_true")
    ap.add_argument("--tasks-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the passes and the calls they need")
    args = ap.parse_args(argv)

    blocks = list(dict.fromkeys(args.blocks))
    run_id = args.run_id or ("A0" if set(blocks) <= set(DEFAULT_BLOCKS) else "-".join(blocks))
    tasks = {t: studytask.study_task(t, tasks_dir=args.tasks_dir, data_dir=args.data_dir) for t in args.tasks}
    placebo = not args.no_placebo
    passes = plan(blocks, list(tasks), args.folds, placebo=placebo)
    n_calls = sum(len(tasks[p.task].items(p.split)) for p in passes)
    r0_calls = args.r0_calls if "r0" in blocks else 0
    if args.dry_run:
        for p in passes:
            log(f"{p.block:8s} {p.id}: {len(tasks[p.task].items(p.split))} calls")
        log(f"total: {len(passes)} passes, {n_calls} task calls" + (f", plus {r0_calls} R0 repeats" if r0_calls
                                                                    else ""))
        return 0

    gateway = args.gateway or config.EXPERIMENT_GATEWAY_URL
    if is_live(gateway) and not args.allow_live_gateway:
        log(f"refused: {gateway} is the live gateway; use the experiment instance or --allow-live-gateway")
        return 2
    if not args.no_health_check and not healthy(gateway):
        log(f"refused: {gateway}/healthz does not answer")
        return 2

    out_dir = Path(config.RUNS_DIR) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    previous = _read_manifest(out_dir)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    invocation: dict[str, Any] = {"started": started, "blocks": blocks, "tasks": list(tasks),
                                  "folds": list(args.folds), "gateway": gateway, "config_sha256": config.sha256(),
                                  "planned_calls": n_calls + r0_calls}
    if not placebo:
        invocation["placebo"] = False
    if previous and previous.get("config_sha256") != invocation["config_sha256"]:
        log(f"warning: {out_dir} holds passes run under other settings (config_sha256 "
            f"{previous.get('config_sha256')}); this invocation's passes are added beside them")
    done: dict[str, dict[str, Any]] = {s["id"]: s for s in previous.get("passes", [])}
    # Top-level fields describe the latest invocation; `passes` holds every pass of this run directory (a pass run
    # again replaces its summary), and `invocations` the history, so a later block never erases an earlier one.
    manifest: dict[str, Any] = {
        **{k: previous[k] for k in ("smoke_changes", "r0") if k in previous},
        "run_id": run_id, "blocks": blocks, "tasks": list(tasks), "folds": list(args.folds),
        "gateway": gateway, "task_model": {t: tasks[t].task_model for t in tasks},
        "max_tokens": {t: tasks[t].max_tokens for t in tasks}, "seed": int(config.SEED),
        "config_sha256": invocation["config_sha256"], "started": started,
        "planned_calls": n_calls + r0_calls, "passes": list(done.values()),
        "invocations": list(previous.get("invocations", [])) + [invocation],
    }
    ran: list[dict[str, Any]] = []
    with config.override({"GATEWAY_URL": gateway, "RUN_ID": run_id}):
        for p in passes:
            summary = run_pass(tasks[p.task], p, run_id, out_dir, log=log)
            ran.append(summary)
            done[p.id] = summary
            manifest["passes"] = list(done.values())
            _write_manifest(out_dir, manifest)
        if "smoke" in blocks:
            manifest["smoke_changes"] = dict(manifest.get("smoke_changes") or {})
            for t, task in tasks.items():
                base = out_dir / "passes" / f"{t}.smoke.natural.v0.jsonl"
                planted = out_dir / "passes" / f"{t}.smoke.planted.v0.jsonl"
                if base.exists() and planted.exists():
                    ch = changed_fields(task, base, planted)
                    manifest["smoke_changes"][t] = ch
                    log(f"{t}: smoke items whose value changed, planted vs natural prompt: {ch}")
        if "r0" in blocks:
            manifest["r0"] = r0(tasks, passes or plan(["heldout", "dev"], list(tasks), args.folds, placebo=placebo),
                                run_id, out_dir, calls=r0_calls, log=log)
    manifest["finished"] = invocation["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    _write_manifest(out_dir, manifest)
    over = [s["id"] for s in ran if s["parse_fail_share"] > config.PARSE_FAIL_MAX]
    log(f"done: {len(ran)} passes in {out_dir}" + (f"; parse failures over "
                                                   f"{config.PARSE_FAIL_MAX:.0%}: {over}" if over else ""))
    return 0


def _read_manifest(out_dir: Path) -> dict[str, Any]:
    """The run directory's manifest.json, or {} when there is none. A manifest that does not read stops the run
    (it would otherwise be overwritten)."""
    path = out_dir / "manifest.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("passes", []), list):
        raise ValueError(f"{path} is not a manifest of this runner")
    return data


def _write_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    path = out_dir / "manifest.json"
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


if __name__ == "__main__":
    sys.exit(main())
