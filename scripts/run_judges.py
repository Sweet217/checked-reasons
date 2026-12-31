#!/usr/bin/env python3
"""Block A1: the judges' passes over the dev folds, before any loop runs.

    uv run python -I scripts/run_judges.py                                   # A1: folds 1 and 2, every task
    uv run python -I scripts/run_judges.py --splits smoke --run-id judge-smoke --task-calls allow
                                                     # A0's smoke block has no planted placebo pass
    uv run python -I scripts/run_judges.py --r0-critic 100 --r0-second 50    # with the R0 judge repeats
    uv run python -I scripts/run_judges.py --dry-run                         # list the passes
    CR_STUDY=v3 uv run python -I scripts/run_judges.py --no-placebo --no-second   # v3's A1: critiques only

The tasks default to the study's (config.STUDY_TASKS), each loaded through studytask.study_task, so a study with
planted prompts of its own (v3) judges the outputs of those prompts.

For each task, split and prompt variant (natural, planted):

  1. the outputs of v0 and of the placebo version, read through the response cache. Block A0 made those task
     calls; by default a task request missing from the cache stops the script before any judge call
     (--task-calls allow makes it instead);
  2. the round-1 critique of every v0 output, with peers from these v0 outputs;
  3. the critique of every placebo output that differs from its v0 output (the same peers), for the break
     allowance.

Once per (task, split): the second read of every item, shared by both variants, with the agreement classes of each
variant's v0 outputs.

R0 (optional): uncached repeats of a seeded sample of this run's critic calls and second-read calls, in shuffled
order so each repeat follows a different prompt than the original did; each is compared with the cached answer. A
repeat neither reads nor writes the response cache, so the answer the method uses stays the cached one.

Every judge request is cached by its full request, so a loop that later runs on the same fold and variant finds
these answers and pays nothing for them.

Writes config.RUNS_DIR / <run id> /:

  critiques/<task>.<split>.<variant>.v0.jsonl        one row per judged output (key, the typed critique with its
                                                     value, checked, and why a fault is unchecked)
  critiques/<task>.<split>.<variant>.placebo.jsonl   the placebo outputs that changed
  second/<task>.<split>.jsonl                        the second read's values (key, value)
  r0_critic.jsonl, r0_second.jsonl                   the repeats and whether each flipped
  manifest.json   per pass: outputs, errors, critiques by status, settling side and verdict, checked faults,
                  unchecked faults by reason, unparsed share, quote-found share of critic faults, new cache entries
                  (the calls made) and seconds; per split: the second read's counts and agreement classes; R0
                  flip counts; the verdict-question and critic-prompt hashes

The gateway defaults to the experiment instance (config.EXPERIMENT_GATEWAY_URL); the live instance on port 8000 is
refused unless --allow-live-gateway is given.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from checked_reasons import cache, config, critic, evidence, llm, prompts, second, studytask, verdicts
from checked_reasons.types import (
    VARIANTS,
    Critique,
    Error,
    Item,
    Key,
    Outputs,
    PromptVersion,
    Task,
    encode_value,
    key_str,
    to_jsonable,
)

TASKS = ("squad2", "e2e", "banking77", "cord")       # v1's and v2's; the default is config.STUDY_TASKS
MAIN_SPLITS = ("fold1", "fold2")
DEFAULT_RUN_ID = "A1"
LIVE_PORT = 8000
VERSIONS = ("v0", "placebo")


class MissingTaskCalls(RuntimeError):
    """Task-model requests that block A0 should have made are not in the response cache."""

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = list(missing)
        head = "; ".join(self.missing[:10])
        more = f" (and {len(self.missing) - 10} more)" if len(self.missing) > 10 else ""
        super().__init__(f"{len(self.missing)} task calls are not in the cache: {head}{more}")


# --------------------------------------------------------------------------- task outputs (through the cache)

def _task_requests(task: Task, version: PromptVersion, item: Item) -> list[tuple[list[str], list[dict]]]:
    """(fields, messages) of the task calls of one item: one call in the joint layout, one per field otherwise."""
    names = [f.name for f in task.fields]
    if task.layout == "per_field":
        return [([n], task.render(version, item, [n])) for n in names]
    return [(names, task.render(version, item))]


def _cut_at_max_tokens(answer: Mapping[str, Any] | None) -> bool:
    """True when a cached answer ended with finish_reason "length" (the client then retries at a larger budget)."""
    choices = (answer or {}).get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    return str(choices[0].get("finish_reason") or "") == "length"


def missing_task_calls(task: Task, version: PromptVersion, items: Sequence[Item]) -> list[str]:
    """'<task>/<version>/<variant>/<item>' for every task request of these items the response cache lacks. A
    cached answer cut at max_tokens also needs its retry at config.LENGTH_RETRY_FACTOR times the budget (the
    request llm.chat makes next); a missing retry is listed with the suffix ' (length retry)'."""
    store = cache.default_cache()
    out = []
    for item in items:
        for names, messages in _task_requests(task, version, item):
            body = llm.request_body(task.task_model, messages, max_tokens=task.max_tokens, seed=int(config.SEED))
            where = (f"{task.name}/{version.id}/{version.variant}/{item.id}"
                     + ("" if len(names) > 1 else f"/{names[0]}"))
            hit = store.get(body)
            if hit is None:
                out.append(where)
            elif _cut_at_max_tokens(hit):
                retry = dict(body, max_tokens=int(body["max_tokens"] * config.LENGTH_RETRY_FACTOR))
                if retry not in store:
                    out.append(where + " (length retry)")
    return out


def task_outputs(task: Task, version: PromptVersion, items: Sequence[Item], *, experiment: str = "") -> Outputs:
    """The outputs of one version on these items, keyed (item id, field), in item and field order."""
    out: Outputs = {}
    sha = version.prompt_sha8 or prompts.prompt_sha8(task, version)
    for item in items:
        for names, messages in _task_requests(task, version, item):
            raw, _ = llm.chat("task", messages, model=task.task_model, max_tokens=task.max_tokens,
                              seed=int(config.SEED), prompt_version=sha, experiment=experiment)
            parsed = task.parse(raw, names)
            for n in names:
                out[(item.id, n)] = parsed.get(n, Error("no value parsed"))
    return out


def changed_keys(task: Task, base: Outputs, other: Outputs) -> list[Key]:
    """Keys whose value in `other` differs from `base` by the typed comparison. An Error on either side is not a
    change (a failed call says nothing about the prompt)."""
    out = []
    for key, value in other.items():
        old = base.get(key)
        if old is None or isinstance(old, Error) or isinstance(value, Error):
            continue
        if not evidence.same(task.field(key[1]), old, value):
            out.append(key)
    return out


# --------------------------------------------------------------------------- summaries and files

def critique_summary(critiques: Mapping[Key, Critique], outputs: Outputs, keys: Iterable[Key] | None = None
                     ) -> dict[str, Any]:
    """Counts of one critique pass (the judge smoke reads its quote-found and unparsed shares here)."""
    wanted = list(keys) if keys is not None else list(outputs)
    cs = list(critiques.values())
    judged = [c for c in cs if c.settled_by == "critic"]
    critic_faults = [c for c in judged if c.status == "fault"]
    unparsed = [c for c in judged if c.status == "unparsed"]
    reasons = Counter(critic.unchecked_reason(c) for c in cs)
    reasons.pop("", None)
    return {
        "outputs": len(wanted),
        "errors_skipped": sum(1 for k in wanted if isinstance(outputs.get(k), Error)),
        "critiques": len(cs),
        "status": dict(Counter(c.status for c in cs)),
        "settled_by": dict(Counter(c.settled_by for c in cs)),
        "fault_verdicts": dict(Counter(c.verdict for c in cs if c.status == "fault")),
        "checked_faults": sum(1 for c in cs if c.checked),
        "checked_by_verdict": dict(Counter(c.verdict for c in cs if c.checked)),
        "unchecked": dict(reasons),
        "critic_judged": len(judged),
        "call_failed": sum(1 for c in judged if critic.call_failed(c)),
        "unparsed_share": round(len(unparsed) / len(judged), 4) if judged else None,
        "quote_found_share": (round(sum(1 for c in critic_faults if c.found_in_window) / len(critic_faults), 4)
                              if critic_faults else None),
    }


def critique_rows(critiques: Mapping[Key, Critique]) -> list[dict]:
    rows = []
    for k, c in critiques.items():
        row: dict[str, Any] = {"key": key_str(k)}
        row.update(to_jsonable(c))
        row["checked"] = c.checked
        row["unchecked"] = critic.unchecked_reason(c)
        rows.append(row)
    return rows


def value_rows(outputs: Outputs) -> list[dict]:
    return [{"key": key_str(k), "value": encode_value(v)} for k, v in outputs.items()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows as JSON lines. The file is rewritten: every pass can be rebuilt from the cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    n = 0
    with open(partial, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(to_jsonable(row), ensure_ascii=False) + "\n")
            n += 1
    partial.replace(path)
    return n


def write_manifest(out_dir: Path, manifest: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(to_jsonable(manifest), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    partial.replace(path)


# --------------------------------------------------------------------------- one pass

@dataclass
class JudgedPass:
    """What one (task, split, variant, version) pass judged, kept for the R0 sample and the agreement classes."""

    task: Task
    split: str
    variant: str
    version: str
    items: dict[str, Item]
    outputs: Outputs
    peers: dict[str, list[str]]
    critiques: dict[Key, Critique]


def _experiment(run_id: str, version: str, variant: str, split: str) -> str:
    return f"{run_id}/{'BASE' if version == 'v0' else 'PLACEBO'}-{variant}/{split}"


def judge_variant(task: Task, split: str, variant: str, items: Sequence[Item], out_dir: Path, *, run_id: str,
                  placebo: bool = True, critic_model: str | None = None,
                  log: Callable[[str], None] = lambda s: None) -> tuple[dict[str, Any], list[JudgedPass]]:
    """Steps 1 to 3 for one (task, split, variant): (its manifest entry, the passes judged)."""
    store = cache.default_cache()
    entry: dict[str, Any] = {}
    passes: list[JudgedPass] = []

    def progress(n: int, total: int, c: Critique) -> None:
        if n == total or n % 200 == 0:
            log(f"  {task.name} {split} {variant}: {n}/{total} critiques")

    v0_outputs = task_outputs(task, prompts.v0(task, variant), items,
                              experiment=_experiment(run_id, "v0", variant, split))
    peers = critic.peers_for(task, v0_outputs)
    entry["peers"] = peers
    by_id = {it.id: it for it in items}
    for version in VERSIONS if placebo else VERSIONS[:1]:
        experiment = _experiment(run_id, version, variant, split)
        if version == "v0":
            outputs, keys = v0_outputs, None
        else:
            outputs = task_outputs(task, prompts.placebo(task, variant), items, experiment=experiment)
            keys = changed_keys(task, v0_outputs, outputs)
        before, t0 = len(store), time.perf_counter()
        crits = critic.critique_outputs(task, items, outputs, peers=peers, keys=keys, model=critic_model,
                                        experiment=experiment, progress=progress)
        write_jsonl(out_dir / "critiques" / f"{task.name}.{split}.{variant}.{version}.jsonl", critique_rows(crits))
        s = critique_summary(crits, outputs, keys)
        if keys is not None:
            s["changed_outputs"] = len(keys)
        s["new_cache_entries"] = len(store) - before
        s["seconds"] = round(time.perf_counter() - t0, 3)
        entry[version] = s
        passes.append(JudgedPass(task, split, variant, version, by_id, outputs, peers, crits))
    return entry, passes


def read_split(task: Task, split: str, items: Sequence[Item], out_dir: Path, *, run_id: str,
               passes: Sequence[JudgedPass] = ()) -> dict[str, Any]:
    """The second read of one (task, split), with the agreement classes of each variant's v0 outputs."""
    store = cache.default_cache()
    before, t0 = len(store), time.perf_counter()
    reads: list[second.SecondRead] = []
    values = second.second_read_fold(task, items, experiment=f"{run_id}/SECOND/{split}", reads=reads)
    write_jsonl(out_dir / "second" / f"{task.name}.{split}.jsonl", value_rows(values))
    out: dict[str, Any] = {"read": second.read_summary(reads), "new_cache_entries": len(store) - before,
                           "seconds": round(time.perf_counter() - t0, 3)}
    for p in passes:
        if p.task is task and p.split == split and p.version == "v0":
            out[f"agreement_{p.variant}"] = second.summary(second.agreement(task, p.outputs, values))
    return out


# --------------------------------------------------------------------------- R0 repeats

def _brief(c: Critique) -> dict[str, Any]:
    return {"status": c.status, "verdict": c.verdict, "quote": c.quote, "should_be": c.should_be,
            "other_field": c.other_field, "checked": c.checked, "call_id": c.call_id}


def r0_critic(passes: Sequence[JudgedPass], n: int, out_dir: Path, *, run_id: str,
              critic_model: str | None = None) -> dict[str, Any]:
    """Uncached repeats of n seeded critic calls of this run (shuffled order). A flip is a different status or
    verdict; flips_any_field also counts a different quote or claim."""
    pool = [(p, k, c) for p in passes for k, c in p.critiques.items()
            if c.settled_by == "critic" and not critic.call_failed(c)]
    rng = random.Random(config.SEED)
    sample = rng.sample(pool, min(n, len(pool)))
    rng.shuffle(sample)
    rows, flips, any_flips, failed = [], 0, 0, 0
    for p, key, first in sample:
        again = critic.critique(p.task, p.items[key[0]], p.task.field(key[1]), p.outputs[key],
                                peers=p.peers.get(key[1], ()), model=critic_model,
                                experiment=f"{run_id}/R0/{p.split}", use_cache=False)
        a, b = _brief(first), _brief(again)
        flip = (a["status"], a["verdict"]) != (b["status"], b["verdict"])
        flip_any = any(a[x] != b[x] for x in ("status", "verdict", "quote", "should_be", "other_field"))
        failed += critic.call_failed(again)
        flips += flip
        any_flips += flip_any
        rows.append({"task": p.task.name, "split": p.split, "variant": p.variant, "version": p.version,
                     "key": key_str(key), "first": a, "repeat": b, "flip": flip, "flip_any": flip_any})
    write_jsonl(out_dir / "r0_critic.jsonl", rows)
    return {"repeats": len(rows), "flips": flips, "flips_any_field": any_flips, "call_failed": failed}


def _second_request(task: Task, item: Item) -> tuple[list[dict], dict[str, Any]] | None:
    """(messages, llm.chat keywords) of the first second-read call of one item, exactly as second.read_item
    makes it; None when the second read asks no field."""
    asked = second.asked_fields(task)
    if not asked:
        return None
    names = asked[:1] if task.layout == "per_field" else asked
    system, user = second.build_prompt(task, item, names)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    kw = dict(model=config.SECOND_MODEL, max_tokens=int(config.SECOND_MAX_TOKENS or task.max_tokens),
              prompt_version=llm.sha8(system))
    return messages, kw


def r0_second(passes: Sequence[JudgedPass], n: int, out_dir: Path, *, run_id: str) -> dict[str, Any]:
    """Uncached repeats of n seeded second-read calls of this run (shuffled order). A flip is a different parse of
    any asked field. Only calls whose first answer is in the response cache are repeated (a second read that
    failed, or one config.SECOND_ANSWER switched off, has no answer to compare with, and repeating it would pay
    for the original as well)."""
    store = cache.default_cache()
    seen: set[tuple[str, str, str]] = set()
    pool: list[tuple[Task, str, Item, list[dict], dict[str, Any]]] = []
    for p in passes:
        for item in p.items.values():
            mark = (p.task.name, p.split, item.id)
            if mark in seen:
                continue
            seen.add(mark)
            req = _second_request(p.task, item)
            if req is None:
                continue
            messages, kw = req
            body = llm.request_body(kw["model"], messages, max_tokens=kw["max_tokens"])
            if body in store:
                pool.append((p.task, p.split, item, messages, kw))
    rng = random.Random(config.SEED)
    sample = rng.sample(pool, min(n, len(pool)))
    rng.shuffle(sample)
    rows, flips, failed = [], 0, 0
    for task, split, item, messages, kw in sample:
        names = second.asked_fields(task)
        names = names[:1] if task.layout == "per_field" else names
        kw = dict(kw, experiment=f"{run_id}/R0/{split}")
        first, _ = llm.chat(second.ROLE, messages, **kw)
        again, meta = llm.chat(second.ROLE, messages, use_cache=False, **kw)
        a = {k: encode_value(v) for k, v in task.parse(first, names).items()}
        b = {k: encode_value(v) for k, v in task.parse(again, names).items()}
        failed += isinstance(again, Error)
        flip = a != b
        flips += flip
        rows.append({"task": task.name, "split": split, "item_id": item.id, "first": a, "repeat": b,
                     "flip": flip, "call_id": meta.call_id})
    write_jsonl(out_dir / "r0_second.jsonl", rows)
    return {"repeats": len(rows), "flips": flips, "call_failed": failed}


# --------------------------------------------------------------------------- the block

def plan(tasks: Sequence[Task], splits: Sequence[str], variants: Sequence[str] = VARIANTS
         ) -> list[tuple[Task, str, list[Item], list[str]]]:
    """(task, split, items, variants) in run order."""
    out = []
    for task in tasks:
        for split in splits:
            out.append((task, split, list(task.items(split)), [v for v in variants if v in task.prompts]))
    return out


def run(tasks: Sequence[Task], *, splits: Sequence[str] = MAIN_SPLITS, variants: Sequence[str] = VARIANTS,
        run_id: str = DEFAULT_RUN_ID, out_dir: Path | None = None, task_calls: str = "cached",
        placebo: bool = True, second_reads: bool = True, r0_critic_n: int = 0, r0_second_n: int = 0,
        critic_model: str | None = None, log: Callable[[str], None] = lambda s: None) -> dict[str, Any]:
    """Run block A1 and write its files; returns the manifest (also written as manifest.json)."""
    out_dir = Path(out_dir) if out_dir is not None else Path(config.RUNS_DIR) / run_id
    todo = plan(tasks, splits, variants)
    if task_calls == "cached":
        missing: list[str] = []
        for task, split, items, vs in todo:
            for variant in vs:
                missing += missing_task_calls(task, prompts.v0(task, variant), items)
                if placebo:
                    missing += missing_task_calls(task, prompts.placebo(task, variant), items)
        if missing:
            raise MissingTaskCalls(missing)
    elif task_calls != "allow":
        raise ValueError(f"task_calls must be 'cached' or 'allow', not {task_calls!r}")

    manifest: dict[str, Any] = {
        "run_id": run_id, "block": "A1", "tasks": [t.name for t in tasks], "splits": list(splits),
        "variants": list(variants), "critic_model": critic_model or config.CRITIC_MODEL,
        "second_model": config.SECOND_MODEL, "seed": int(config.SEED), "config_sha256": config.sha256(),
        "verdict_question_sha256": verdicts.question_sha256(), "critic_prompt_sha256": critic.prompt_sha256(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "passes": {},
    }
    passes: list[JudgedPass] = []
    for task, split, items, vs in todo:
        node = manifest["passes"].setdefault(task.name, {}).setdefault(split, {"items": len(items)})
        for variant in vs:
            log(f"{task.name} {split} {variant}: {len(items)} items")
            node[variant], judged = judge_variant(task, split, variant, items, out_dir, run_id=run_id,
                                                  placebo=placebo, critic_model=critic_model, log=log)
            passes += judged
            write_manifest(out_dir, manifest)
        if second_reads:
            log(f"{task.name} {split}: second read")
            node["second"] = read_split(task, split, items, out_dir, run_id=run_id, passes=passes)
            write_manifest(out_dir, manifest)
    if r0_critic_n > 0:
        log(f"R0: {r0_critic_n} critic repeats")
        manifest["r0_critic"] = r0_critic(passes, r0_critic_n, out_dir, run_id=run_id, critic_model=critic_model)
    if r0_second_n > 0 and second_reads:
        log(f"R0: {r0_second_n} second-read repeats")
        manifest["r0_second"] = r0_second(passes, r0_second_n, out_dir, run_id=run_id)
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_manifest(out_dir, manifest)
    return manifest


def healthy(url: str, timeout: float = 5.0) -> bool:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/healthz", timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_live(url: str) -> bool:
    u = urllib.parse.urlparse(url)
    return (u.port or (443 if u.scheme == "https" else 80)) == LIVE_PORT


def main(argv: Sequence[str] | None = None, *, log: Callable[[str], None] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="*", default=list(config.STUDY_TASKS))
    ap.add_argument("--splits", nargs="*", default=list(MAIN_SPLITS), help="split names (default: fold1 fold2)")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--task-calls", choices=("cached", "allow"), default="cached",
                    help="cached: stop when a task call is not in the cache; allow: make it")
    ap.add_argument("--no-placebo", action="store_true", help="skip the placebo outputs and their critiques")
    ap.add_argument("--no-second", action="store_true", help="skip the second read")
    ap.add_argument("--r0-critic", type=int, default=0, help="uncached critic repeats (R0)")
    ap.add_argument("--r0-second", type=int, default=0, help="uncached second-read repeats (R0)")
    ap.add_argument("--critic-model", default=None)
    ap.add_argument("--gateway", default="", help="gateway URL (default: the experiment instance)")
    ap.add_argument("--allow-live-gateway", action="store_true")
    ap.add_argument("--no-health-check", action="store_true")
    ap.add_argument("--tasks-dir", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="list the passes and their outputs")
    args = ap.parse_args(argv)
    say = log or (lambda s: print(s, file=sys.stderr, flush=True))

    tasks = [studytask.study_task(t, tasks_dir=args.tasks_dir, data_dir=args.data_dir) for t in args.tasks]
    todo = plan(tasks, args.splits, args.variants)
    if args.dry_run:
        for task, split, items, vs in todo:
            say(f"{task.name}.{split}: {len(items)} items x {len(task.fields)} fields, variants {', '.join(vs)}")
        say(f"total: {sum(len(vs) for *_, vs in todo)} variant passes, "
            f"{sum(len(items) * len(t.fields) * len(vs) for t, _, items, vs in todo)} v0 outputs to judge")
        return 0

    gateway = args.gateway or config.EXPERIMENT_GATEWAY_URL
    if is_live(gateway) and not args.allow_live_gateway:
        say(f"refused: {gateway} is the live gateway; use the experiment instance or --allow-live-gateway")
        return 2
    if not args.no_health_check and not healthy(gateway):
        say(f"refused: {gateway}/healthz does not answer")
        return 2
    with config.override({"GATEWAY_URL": gateway, "RUN_ID": args.run_id}):
        try:
            manifest = run(tasks, splits=args.splits, variants=args.variants, run_id=args.run_id,
                           task_calls=args.task_calls, placebo=not args.no_placebo,
                           second_reads=not args.no_second, r0_critic_n=args.r0_critic,
                           r0_second_n=args.r0_second, critic_model=args.critic_model, log=say)
        except MissingTaskCalls as e:
            say(f"refused: {e}. Run block A0 first, or pass --task-calls allow.")
            return 2
    say(f"done: {Path(config.RUNS_DIR) / args.run_id / 'manifest.json'} "
        f"({len(manifest['passes'])} tasks, {len(args.splits)} splits)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
