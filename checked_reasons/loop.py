"""Rounds, the stop rule and run artifacts.

One run corrects the prompt of one (task, fold, variant) under one condition. Before the first round:

* the outputs of v0 on every item of the fold (task calls, cached by their full request);
* the peers of the critic, taken from these v0 outputs and fixed for the run;
* the second read, once per (task, fold) and shared by every variant and condition (computed here through the
  cache when the caller passes none; nothing when config.SECOND_ANSWER is off);
* the break allowance of the (task, fold, variant), measured on the placebo version against v0 with the round
  machinery, when the caller passes none (apply.measure_allowance). It follows config.BREAK_ALLOWANCE, so a
  strict condition reads it as zero.

Per round, in this order:

1. the outputs of the current version for every item (cached, except requests that failed before);
2. and 4. the code checks and the critique of every output (critic.critique_outputs: code first, then one critic
   call per output code did not settle, grouped so the field-constant prefix is reused; unchanged outputs hit the
   cache);
3. the agreement classes of the current outputs against the fixed second read;
5. to 9. the candidate rules in staging order (induce.candidates: clusters, eligibility, pattern, revolt guard,
   confirmation), with the worklist entries of what may not act;
10. staging, one field at a time, largest cluster first, each against the latest committed version
    (apply.stage: stale refresh, K1 to K9, the strict counterfactual). A kept staging is committed at once, so
    the next candidate is staged on top of it; its fresh judgments (and, for outputs it called unchanged whose
    text differs, the old judgment carried to the new text) and the new agreement classes replace the old ones
    for the rest of the round. A candidate the history would not stage (the same text refused before on the
    same block, a text the field already holds) is skipped and recorded.

Stop when a round commits no version, when no candidate is left, or after config.ROUNDS rounds. One exception
keeps the stop rule honest: a round whose only obstacle was a failed call (a staging refused for "errors", which
is never a final refusal) does not stop the run, since the next round may stage the same correction again. An
answer cut at max_tokens does not count here, as in the night's pass checks: it is cached as the answer to its
request, and a judgment request holds the value, not the prompt, so staging the same correction again gets the
same cut judgment back for every value that comes back the same (a task reply cut even at the doubled budget is
taken as one the model gives again). A round whose failed calls were all cut answers stops as any other.

Artifacts, in `config.RUNS_DIR / run_id` (or `out_dir`):

    manifest.json           run identity, settings and their hash, the allowance, a summary per round, the stop
                            reason, the calls this process made (new cache entries, by model), the prompt hashes
    prompt_v0.json          the starting prompt (prompts.prompt_record)
    prompt_final.json       the head of the history at the end
    history.json            the version chain with refusals (prompts.PromptHistory.save)
    candidates.jsonl        every candidate rule of every round, with its outcome per field
    critiques_roundN.jsonl  every judgment of round N, with "checked" (the quote and claim test) and "acts" (it
                            could become a rule member under this run's settings and flag filter)
    decisions_roundN.jsonl  one record per staged output that was FLAG or changed (records.write_decisions)
    outputs_v0.jsonl        every output of v0
    outputs_vN.jsonl        the outputs a committed version changed, each with its parent version
    worklist.jsonl          what the method recorded and did not act on

A request that failed is not cached, so a later round asks it again and may now get an answer for an output of
the same version. Such a row is appended to that version's outputs file with "refreshed" set to the round, so
the files always add up to the run's outputs (final_outputs).

The manifest's config hash (config_sha256 here) leaves out the run id and the gateway address, as the freezes and
the seals do, so a run's hash compares with F3's whichever gateway instance answered.

The seal (seal.json) is written afterwards by scripts/seal.py, never by the loop. A folder that already holds a
seal is never written to; one left by an interrupted run is moved aside (renamed, never deleted) and the run starts
again from v0, which costs nothing for every request the cache already holds.

The loop never reads gold. `flag_filter` exists for one evaluation condition (round-1 flags kept only where an
outside judge says the output is wrong); it is supplied by a script, never by this package, and it only changes
which round-1 faults may become rules: a withdrawn fault is shown to induction as an "ok" judgment.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import apply, cache, config, critic, induce, instruct, prompts, records, verdicts, verify
from . import second as second_mod
from .conditions import CONFIG_HASH_EXCLUDE, config_sha256
from .types import (
    Allowance,
    BadFormat,
    Critique,
    Error,
    Item,
    Key,
    Outputs,
    Rule,
    Task,
    WorkItem,
    decode_value,
    encode_value,
    is_empty,
    key_str,
    parse_key,
    to_jsonable,
)

MANIFEST_FORMAT = "checked-reasons/run/1"
SEAL_FILE = "seal.json"

# Stop reasons written to the manifest.
STOP_NO_CANDIDATES = "no_candidates"
STOP_NO_COMMIT = "no_commit"
STOP_ROUNDS = "rounds"

# What a candidate the history would not stage becomes in the worklist (as induce.py maps the same reasons).
_BLOCKED_KIND = {"refused_before": "refused", "same_text": "persists_under_rule",
                 "same_verdict_detail": "persists_under_rule"}


class RunError(Exception):
    """A run that cannot start (a sealed folder, duplicate item ids, an unknown variant)."""


@dataclass
class RunResult:
    """What one run of the loop left behind."""

    run_id: str
    task: str
    condition: str
    fold: str
    variant: str
    history: object = None                       # prompts.PromptHistory
    outputs: Outputs = field(default_factory=dict)
    worklist: list[WorkItem] = field(default_factory=list)
    rounds: int = 0
    committed: int = 0
    out_dir: Path | None = None
    stop_reason: str = ""
    allowance: Allowance | None = None
    v0_outputs: Outputs = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- small helpers

def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _settings() -> dict[str, Any]:
    """Every setting the run used except the folders (they say where this machine keeps files, nothing more)."""
    return {k: v for k, v in config.as_dict().items() if not isinstance(getattr(config, k), Path)}


def _write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (a partial file, then a rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(to_jsonable(data), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _output_rows(outputs: Outputs, keys: Sequence[Key], *, version: str, parent: str | None,
                 refreshed: int = 0) -> list[dict]:
    rows = []
    for k in keys:
        row: dict[str, Any] = {"key": key_str(k), "value": encode_value(outputs[k]), "version": version,
                               "parent": parent}
        if refreshed:
            row["refreshed"] = refreshed
        rows.append(row)
    return rows


def _changed_keys(task: Task, items: Sequence[Item], before: Outputs, after: Outputs) -> list[Key]:
    """Keys whose stored value differs between two output maps (a key new in `after` counts as changed)."""
    return [k for k in _ordered_keys(task, items, after)
            if k not in before or encode_value(before[k]) != encode_value(after[k])]


def _critique_rows(critiques: Mapping[Key, Critique], task: Task | None = None,
                   seen: Mapping[Key, Critique] | None = None) -> list[dict]:
    """One row per judgment: the critique, "checked" (types.Critique.checked, the quote and claim test) and
    "acts" (whether the fault could become a rule member in this run: induce.acts under the run's settings, read
    on the judgment induction saw, so a fault the flag filter withdrew does not act)."""
    rows = []
    for k, c in critiques.items():
        row: dict[str, Any] = {"key": key_str(k)}
        row.update(to_jsonable(c))
        row["checked"] = c.checked
        row["acts"] = induce.acts((seen or critiques).get(k, c), task)
        rows.append(row)
    return rows


def _ordered_keys(task: Task, items: Sequence[Item], outputs: Outputs) -> list[Key]:
    names = [f.name for f in task.fields]
    return [(i.id, n) for i in items for n in names if (i.id, n) in outputs]


def outputs_summary(task: Task, outputs: Outputs) -> dict[str, Any]:
    """Filled, empty, failed and bad-format outputs, per field and in all."""
    by_field: dict[str, dict[str, int]] = {}
    for (item_id, name), v in outputs.items():
        d = by_field.setdefault(name, {"filled": 0, "empty": 0, "errors": 0, "bad_format": 0})
        if isinstance(v, Error):
            d["errors"] += 1
        elif is_empty(v):
            d["empty"] += 1
        else:
            d["filled"] += 1
            if isinstance(v, BadFormat):
                d["bad_format"] += 1
    total = {k: sum(d[k] for d in by_field.values()) for k in ("filled", "empty", "errors", "bad_format")}
    order = {f.name: i for i, f in enumerate(task.fields)}
    return {"total": total, "by_field": dict(sorted(by_field.items(), key=lambda kv: order.get(kv[0], 99)))}


def critiques_summary(critiques: Mapping[Key, Critique], task: Task | None = None) -> dict[str, Any]:
    """Judgments by status and settling side; faults and acting faults by verdict; faults that do not act (and
    unparsed judgments) by reason. Acting is induce.acts under the run's settings, the test the rows' "acts"
    column uses (read here on the critic's judgments, before any flag filter): with config.QUOTE_CHECK off a fault
    acts without a checked quote, so it is counted as acting, never as unchecked."""
    status: dict[str, int] = {}
    settled: dict[str, int] = {}
    faults: dict[str, int] = {}
    checked: dict[str, int] = {}
    unchecked: dict[str, int] = {}
    for c in critiques.values():
        status[c.status] = status.get(c.status, 0) + 1
        settled[c.settled_by] = settled.get(c.settled_by, 0) + 1
        if c.status == "fault":
            faults[c.verdict] = faults.get(c.verdict, 0) + 1
            if induce.acts(c, task):
                checked[c.verdict] = checked.get(c.verdict, 0) + 1
        why = induce.unchecked_reason(c, task)
        if why:
            unchecked[why] = unchecked.get(why, 0) + 1
    return {"judged": len(critiques), "status": status, "settled_by": settled, "faults": faults,
            "acting": checked, "unchecked": unchecked}


def floor_counts(v0_outputs: Outputs, outputs: Outputs, field_name: str) -> tuple[int, int]:
    """K7's counts for one field: (outputs filled in v0 and empty now, outputs filled in v0). Filled means a
    parsed value (apply.parsed_filled), as in the staging's own count: a BadFormat value at v0 is left out."""
    filled_v0 = [k for k, v in v0_outputs.items() if k[1] == field_name and apply.parsed_filled(v)]
    emptied = sum(1 for k in filled_v0 if k in outputs and not isinstance(outputs[k], Error)
                  and is_empty(outputs[k]))
    return emptied, len(filled_v0)


# An answer cut at max_tokens is cached as the answer to its request (llm.chat). A judgment request holds the value,
# not the prompt, so staging the same correction again (under a new rule id) gets the same cut judgment back for a
# value that comes back the same; a task reply cut even at the doubled budget is taken as one the model gives again.
# Such a failed call is no reason to go on to another round (the night's rule for passes, SETTLED_ERRORS there).
_SETTLED_ERRORS = ("length:",)


def _settled_error(text: str) -> bool:
    """A failed call a new attempt would not change: an answer cut at max_tokens, as llm.chat reports it (a critic
    call's text carries critic.CALL_FAILED in front)."""
    t = str(text)
    prefix = critic.CALL_FAILED + ": "
    if t.startswith(prefix):
        t = t[len(prefix):]
    return t.startswith(_SETTLED_ERRORS)


def _may_retry(res: apply.StageResult) -> bool:
    """Whether a staging refused for errors may come out differently when staged again next round: some failed
    call was not a cut answer (or the failed calls are not known)."""
    if res.decided_by != "errors":
        return False
    return not res.errors or any(not _settled_error(e) for e in res.errors.values())


def _withdrawn(c: Critique) -> Critique:
    return dataclasses.replace(c, verdict="ok", status="ok", quote="", found_in_window=False, found_in_input=False,
                               witness="", should_be="", other_field="", claim_checked=True,
                               note="withdrawn by the flag filter")


def filter_flags(critiques: Mapping[Key, Critique], keep: Callable[[Critique], bool] | None) -> dict[Key, Critique]:
    """The judgments induction sees: every fault `keep` rejects is shown as "ok" (the rest unchanged)."""
    if keep is None:
        return dict(critiques)
    return {k: (_withdrawn(c) if c.status == "fault" and not keep(c) else c) for k, c in critiques.items()}


def _move_aside(out_dir: Path) -> Path | None:
    """Rename a folder left by an interrupted run (never a sealed one); returns the new path."""
    if not out_dir.exists():
        return None
    if (out_dir / SEAL_FILE).exists():
        raise RunError(f"{out_dir.name} is sealed: a sealed run is never written again")
    if not any(out_dir.iterdir()):
        return None
    n = 1
    while True:
        target = out_dir.with_name(f"{out_dir.name}.interrupted-{n}")
        if not target.exists():
            break
        n += 1
    out_dir.rename(target)
    return target


class _CallCounter:
    """The calls this process made during a run: answers appended to the response cache, by model. Failed calls
    are never cached and are counted from the outputs and judgments instead; the gateway's call log is the full
    record."""

    def __init__(self) -> None:
        self.store = cache.default_cache()
        self.start = len(self.store)

    def counts(self) -> dict[str, Any]:
        new = list(self.store.keys())[self.start:]
        by_model: dict[str, int] = {}
        for key in new:
            entry = self.store.entry(key) or {}
            model = str((entry.get("body") or {}).get("model", ""))
            by_model[model] = by_model.get(model, 0) + 1
        return {"new_cache_entries": len(new), "by_model": dict(sorted(by_model.items()))}


def _rule_brief(rule: Rule) -> dict[str, Any]:
    return {"id": rule.id, "verdict": rule.verdict, "archetype": rule.archetype, "detail": rule.detail,
            "instruction_kind": rule.instruction_kind, "fields": list(rule.fields),
            "cluster_size": rule.cluster_size, "pattern": rule.pattern, "source": rule.source}


def _effect_brief(e) -> dict[str, int]:
    keys = ("flag", "accepted", "protected", "fixed", "unfixed", "broke", "side_broke", "vetoed", "drift",
            "side_fixed", "filled", "emptied", "flag_emptied", "other_emptied", "changed", "stale", "errors",
            "sample_targets", "sample_changed", "sample_controls", "sample_control_breaks", "strict_breaks")
    out = {k: getattr(e, k) for k in keys}
    out["net"] = e.net
    return out


# --------------------------------------------------------------------------- the loop

def run(task: Task, *, items: Sequence[Item], fold: str, fold_seed: int, run_id: str, condition: str = "CR",
        variant: str = "natural", second: Outputs | None = None, allowance: Allowance | None = None,
        out_dir: Path | None = None, overrides: Mapping[str, object] | None = None,
        flag_filter: Callable[[Critique], bool] | None = None,
        log: Callable[[str], None] | None = None) -> RunResult:
    """Run the correction loop on one fold of one task and write its artifacts.

    `overrides` are config settings applied for the duration of the run (a condition's overrides; they are
    recorded in the manifest). `second` is the fold's second read (computed through the cache when None);
    `allowance` the (task, fold, variant) break allowance (measured on the placebo version when None).
    `flag_filter` (evaluation only) decides which round-1 faults may become rules. `log` receives progress lines.
    """
    with config.override(dict(overrides or {})):
        return _run(task, items=list(items), fold=str(fold), fold_seed=int(fold_seed), run_id=run_id,
                    condition=condition, variant=variant, second=second, allowance=allowance,
                    out_dir=Path(out_dir) if out_dir is not None else Path(config.RUNS_DIR) / run_id,
                    overrides=dict(overrides or {}), flag_filter=flag_filter, log=log or (lambda s: None))


def _run(task: Task, *, items: list[Item], fold: str, fold_seed: int, run_id: str, condition: str, variant: str,
         second: Outputs | None, allowance: Allowance | None, out_dir: Path, overrides: dict[str, object],
         flag_filter: Callable[[Critique], bool] | None, log: Callable[[str], None]) -> RunResult:
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise RunError(f"{run_id}: the fold holds duplicate item ids")
    if not items:
        raise RunError(f"{run_id}: the fold holds no items")
    if variant not in task.prompts:
        raise RunError(f"{run_id}: task {task.name} has no {variant!r} prompt")
    moved = _move_aside(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    experiment = f"{run_id}/{condition}/{fold}"
    by_id = {i.id: i for i in items}
    counter = _CallCounter()
    t0 = time.perf_counter()

    history = prompts.PromptHistory(task, variant)
    v0 = history.head
    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT, "run_id": run_id, "task": task.name, "condition": condition, "fold": fold,
        "fold_seed": fold_seed, "variant": variant, "items": ids, "status": "running", "started": _now(),
        "experiment": experiment, "overrides": overrides, "config_sha256": config_sha256(),
        "config_sha256_excludes": list(CONFIG_HASH_EXCLUDE),
        "settings": _settings(), "layout": task.layout, "gateway_url": config.GATEWAY_URL,
        "models": {"task": task.task_model, "critic": config.CRITIC_MODEL, "confirm": config.CONFIRM_MODEL,
                   "inducer": config.INDUCER_MODEL, "second": config.SECOND_MODEL,
                   "contradiction": config.CONTRADICTION_MODEL},
        "hashes": {"critic_prompt": critic.prompt_sha256(), "verdict_questions": verdicts.question_sha256(),
                   "templates": instruct.template_sha256(), "contradiction_prompt": verify.prompt_sha256()},
        "prompt_v0_sha8": v0.prompt_sha8, "flag_filter": flag_filter is not None,
        "moved_aside": moved.name if moved is not None else None, "rounds": [],
    }
    _write_json(out_dir / "manifest.json", manifest)
    log(f"{run_id}: {task.name} {fold} {variant} {condition}, {len(items)} items")

    # ---- before the first round: v0, peers, second read
    v0_outputs, _ = apply.run_version(task, v0, items, experiment=experiment)
    _write_json(out_dir / "prompt_v0.json", prompts.prompt_record(task, v0))
    records.append_jsonl(out_dir / "outputs_v0.jsonl",
                         _output_rows(v0_outputs, _ordered_keys(task, items, v0_outputs), version="v0", parent=None))
    peers = critic.peers_for(task, v0_outputs)
    second_given = second is not None
    if config.SECOND_ANSWER:
        second = dict(second) if second is not None else second_mod.second_read_fold(task, items,
                                                                                     experiment=experiment)
    else:
        second = {}
    manifest["v0"] = outputs_summary(task, v0_outputs)
    manifest["peers"] = peers
    manifest["second_read"] = {"on": bool(config.SECOND_ANSWER), "given": second_given, "values": len(second)}

    worklist = records.Worklist()
    outputs: Outputs = dict(v0_outputs)
    stop_reason = STOP_ROUNDS
    committed = 0
    rounds_done = 0

    for rnd in range(1, int(config.ROUNDS) + 1):
        rounds_done = rnd
        head = history.head
        refreshed: list[Key] = []
        if rnd > 1:
            fresh, _ = apply.run_version(task, head, items, experiment=experiment)
            # Answered requests are cached, so only a request that failed before can answer differently now.
            refreshed = _changed_keys(task, items, outputs, fresh)
            if refreshed:
                records.append_jsonl(out_dir / f"outputs_{head.id}.jsonl",
                                     _output_rows(fresh, refreshed, version=head.id, parent=head.parent,
                                                  refreshed=rnd))
                log(f"{run_id} round {rnd}: {len(refreshed)} outputs of {head.id} answered again")
            outputs = fresh
        agreement = second_mod.agreement(task, outputs, second) if second else {}
        crits = critic.critique_outputs(task, items, outputs, peers=peers, experiment=experiment)
        seen = filter_flags(crits, flag_filter) if rnd == 1 else crits
        records.append_jsonl(out_dir / f"critiques_round{rnd}.jsonl", _critique_rows(crits, task, seen))
        summary: dict[str, Any] = {"round": rnd, "head": head.id, "outputs": outputs_summary(task, outputs),
                                   "refreshed": len(refreshed), "critiques": critiques_summary(crits, task),
                                   "agreement": second_mod.summary(agreement) if agreement else {}}

        if rnd == 1:
            allowance = _allowance(task, allowance, fold=fold, variant=variant, items=items, v0_outputs=v0_outputs,
                                   critiques=crits, agreement=agreement, second=second, peers=peers,
                                   experiment=experiment)
            manifest["allowance"] = dataclasses.asdict(allowance)
            log(f"{run_id}: allowance {allowance.breaks_v0}/{allowance.protected_v0} breaks, "
                f"{allowance.emptied_v0}/{allowance.filled_v0} emptied ({allowance.mode})")

        rules, work = induce.candidates(task, seen, outputs, history, round=rnd, items=by_id,
                                        experiment=experiment, seed=fold_seed, peers=peers)
        worklist.extend(work)
        summary["candidates"] = [_rule_brief(r) for r in rules]
        summary["stagings"] = []
        log(f"{run_id} round {rnd}: {summary['critiques']['judged']} judgments, {len(rules)} candidates")

        if not rules:
            stop_reason = STOP_NO_CANDIDATES
            summary["committed"] = []
            manifest["rounds"].append(summary)
            worklist.write(out_dir / "worklist.jsonl")
            history.save(out_dir / "history.json")
            _write_json(out_dir / "manifest.json", manifest)
            break

        round_crits: dict[Key, Critique] = dict(crits)
        kept_now: list[str] = []
        retry = False
        skipped: dict[str, dict[str, str]] = {}
        for rule in rules:
            for name in list(rule.fields):
                entry = _stage_one(task, history, rule, name, items=items, outputs=outputs, critiques=round_crits,
                                   agreement=agreement, second=second, peers=peers, allowance=allowance,
                                   fold_seed=fold_seed, run_id=run_id, rnd=rnd, v0_outputs=v0_outputs,
                                   experiment=experiment, condition=condition, fold=fold, out_dir=out_dir,
                                   worklist=worklist)
                summary["stagings"].append(entry["summary"])
                if entry.get("skipped"):
                    skipped.setdefault(rule.id, {})[name] = entry["skipped"]
                    continue
                res = entry["result"]
                if _may_retry(res):
                    retry = True
                if not res.kept:
                    continue
                version = apply.commit(history, res)
                before = outputs
                outputs = apply.next_outputs(res, outputs)
                changed = _changed_keys(task, items, before, outputs)
                records.append_jsonl(out_dir / f"outputs_{version.id}.jsonl",
                                     _output_rows(outputs, changed, version=version.id, parent=version.parent))
                # outputs the staging called unchanged keep their judgment on the new text (apply's carried)
                round_crits.update(res.carried)
                round_crits.update(res.critiques)
                agreement = second_mod.agreement(task, outputs, second) if second else {}
                kept_now.append(version.id)
                committed += 1
                log(f"{run_id} round {rnd}: kept {rule.id} in {name} as {version.id}")

        for rule in rules:
            row = {"round": rnd}
            row.update(to_jsonable(rule))
            row["skipped"] = skipped.get(rule.id, {})
            records.append_jsonl(out_dir / "candidates.jsonl", [row])
        summary["committed"] = kept_now
        if not kept_now and retry:
            summary["retry"] = "a staging failed for errors; the next round may stage it again"
        manifest["rounds"].append(summary)
        worklist.write(out_dir / "worklist.jsonl")
        history.save(out_dir / "history.json")
        _write_json(out_dir / "manifest.json", manifest)
        if not kept_now and not retry:
            stop_reason = STOP_NO_COMMIT
            break
    else:
        stop_reason = STOP_ROUNDS

    final = history.head
    _write_json(out_dir / "prompt_final.json", prompts.prompt_record(task, final))
    history.save(out_dir / "history.json")
    worklist.write(out_dir / "worklist.jsonl")
    result = RunResult(run_id=run_id, task=task.name, condition=condition, fold=fold, variant=variant,
                       history=history, outputs=outputs, worklist=worklist.entries, rounds=rounds_done,
                       committed=committed, out_dir=out_dir, stop_reason=stop_reason, allowance=allowance,
                       v0_outputs=v0_outputs, manifest=manifest)
    manifest.update({
        "status": "finished", "finished": _now(), "seconds": round(time.perf_counter() - t0, 2),
        "stop_reason": stop_reason, "rounds_run": rounds_done, "committed": committed,
        "versions": [v.id for v in history.versions], "prompt_final_sha8": final.prompt_sha8,
        "final": outputs_summary(task, outputs), "worklist": worklist.counts(),
        "refusals": [{k: r[k] for k in ("rule_id", "field", "check", "base", "staged", "round") if k in r}
                     for r in history.refusals],
        "calls": counter.counts(),
    })
    write_manifest(result, out_dir)
    log(f"{run_id}: stopped ({stop_reason}) after {rounds_done} rounds, {committed} versions committed")
    return result


def _allowance(task: Task, given: Allowance | None, *, fold: str, variant: str, items: Sequence[Item],
               v0_outputs: Outputs, critiques: Mapping[Key, Critique], agreement: Mapping[Key, str],
               second: Outputs, peers: Mapping[str, Sequence[str]], experiment: str) -> Allowance:
    """The given allowance (read strictly under config.BREAK_ALLOWANCE "zero"), or the placebo's, measured now."""
    if given is not None:
        return apply.zero_allowance(given) if config.BREAK_ALLOWANCE == "zero" else given
    pv = prompts.placebo(task, variant)
    placebo_outputs, _ = apply.run_version(task, pv, items, experiment=experiment)
    # Every changed placebo output is judged as a staging judges one (verify.reverify through the cache).
    return apply.measure_allowance(task, fold=fold, variant=variant, v0_outputs=v0_outputs,
                                   placebo_outputs=placebo_outputs, critiques=critiques, agreement=agreement,
                                   placebo_critiques={}, second=second, items=items, peers=peers,
                                   experiment=experiment)


def _stage_one(task: Task, history, rule: Rule, name: str, *, items: Sequence[Item], outputs: Outputs,
               critiques: Mapping[Key, Critique], agreement: Mapping[Key, str], second: Outputs,
               peers: Mapping[str, Sequence[str]], allowance: Allowance, fold_seed: int, run_id: str, rnd: int,
               v0_outputs: Outputs, experiment: str, condition: str, fold: str, out_dir: Path,
               worklist: records.Worklist) -> dict[str, Any]:
    """Stage one rule in one field, record it, and return {"result"} or {"skipped": reason} with a summary."""
    refreshed, _ = apply.refresh_stale(rule, name, outputs, task)
    has_members = any(m.field == name for m in refreshed.members)
    reason = history.blocked(refreshed, name) if has_members else ""
    if reason:
        return _skip(rule, refreshed, name, reason, rnd, worklist)
    emptied, filled = floor_counts(v0_outputs, outputs, name)
    try:
        res = apply.stage(task, history, rule, name, items=items, outputs=outputs, critiques=critiques,
                          agreement=agreement, second=second, peers=peers, allowance=allowance,
                          fold_seed=fold_seed, run_id=run_id, round=rnd, emptied_since_v0=emptied,
                          filled_in_v0=filled, experiment=experiment, v0_outputs=v0_outputs, condition=condition,
                          fold=fold)
    except ValueError:
        # Only the history's own refusal to stage (a field the rule enters with no member of its own, under
        # ARCHETYPE_SCOPE) is a skip; any other error is a fault of the run and is raised.
        reason = history.blocked(refreshed, name)
        if not reason:
            raise
        return _skip(rule, refreshed, name, reason, rnd, worklist)
    records.write_decisions(out_dir / f"decisions_round{rnd}.jsonl", res.decisions)
    worklist.extend(apply.work_items(res, rnd))
    summary = {"rule": rule.id, "field": name, "kept": res.kept, "decided_by": res.decided_by,
               "strict_kept": res.strict_kept, "strict_decided_by": res.strict_decided_by,
               "deferred": res.deferred, "stopped_at": res.stopped_at, "base": res.base.id,
               "staged": res.staged.id if res.staged is not res.base else None,
               "effect": _effect_brief(res.effect), "checks": dict(res.checks),
               "decisions": len(res.decisions), "calls": len(res.call_ids)}
    return {"result": res, "summary": summary}


def _skip(rule: Rule, refreshed: Rule, name: str, reason: str, rnd: int, worklist: records.Worklist
          ) -> dict[str, Any]:
    kind = _BLOCKED_KIND.get(reason, "withheld")
    for m in refreshed.members:
        if m.field == name:
            worklist.add(WorkItem(kind=kind, field=name, verdict=m.verdict, item_id=m.item_id, rule_id=rule.id,
                                  check=reason.split(":")[0], round=rnd,
                                  detail=f"the history would not stage {rule.id} in {name}: {reason}"))
    summary = {"rule": rule.id, "field": name, "kept": False, "decided_by": "", "skipped": reason}
    return {"skipped": reason, "summary": summary}


def write_manifest(result: RunResult, out_dir: Path) -> Path:
    """Write the run's manifest (result.manifest, with the result's identity and counts) as manifest.json."""
    out_dir = Path(out_dir)
    data = dict(result.manifest)
    data.update({"run_id": result.run_id, "task": result.task, "condition": result.condition,
                 "fold": result.fold, "variant": result.variant, "rounds_run": result.rounds,
                 "committed": result.committed, "stop_reason": result.stop_reason})
    if result.allowance is not None:
        data["allowance"] = dataclasses.asdict(result.allowance)
    path = out_dir / "manifest.json"
    _write_json(path, data)
    return path


def load_outputs(path: Path) -> Outputs:
    """Outputs from an outputs_vN.jsonl file ((item, field) -> value)."""
    out: Outputs = {}
    for row in records.read_jsonl(path):
        out[parse_key(row["key"])] = decode_value(row["value"])
    return out


def final_outputs(run_dir: Path) -> Outputs:
    """The outputs of a finished run's final version: v0's outputs with every committed version's changes applied
    in order of the history."""
    run_dir = Path(run_dir)
    outputs = load_outputs(run_dir / "outputs_v0.jsonl")
    hist = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    for v in hist.get("versions", [])[1:]:
        p = run_dir / f"outputs_{v['id']}.jsonl"
        if p.exists():
            outputs.update(load_outputs(p))
    return outputs


__all__ = [
    "CONFIG_HASH_EXCLUDE", "MANIFEST_FORMAT", "RunError", "RunResult", "STOP_NO_CANDIDATES", "STOP_NO_COMMIT",
    "STOP_ROUNDS", "config_sha256", "critiques_summary", "filter_flags", "final_outputs", "floor_counts",
    "load_outputs", "outputs_summary", "run", "write_manifest",
]
