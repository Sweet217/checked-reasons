"""Flag precision against chance, the reason funnel, and the dev accounting of kept rules.

All three run on dev gold after the dev seal (cr_eval.reference kind "dev") and make no call. They read a run's
artifacts (critiques_round1.jsonl as Critique rows, candidates.jsonl as Rule rows, history.json, decisions_round*.jsonl
as Decision rows, worklist.jsonl as WorkItem rows, manifest.json) and score each judged value with
cr_eval.score.cell_right. A field with no gold (banking77's evidence) is left out and counted; so is an Error
output (counted apart). A run without critiques_round1.jsonl is refused unless its manifest records an empty
first round, so a wrong folder never reads as a run that flagged nothing.

**Flag precision.** For each verdict: precision = flagged outputs that are truly wrong / flagged outputs. The
chance line is the wrong share of the same population: the round's outputs the verdict could have been given to
(verdicts.applies on the output's field and state), which means filled outputs for every verdict that judges a
value and empty outputs for missing_but_present. Lift = precision / chance; recall = flagged wrong outputs / wrong
outputs of the population. Wilson 95% intervals for precision and chance, and an item-bootstrap interval for the
lift (one shared draw of items per resample for every verdict and kind, seeded). Reported for every fault and,
apart, for the checked faults only (the ones that may act); per kind too.

**The funnel.** Every round-1 flag (a fault or an unparsed critique) is tagged with the first check that stopped
it, or "kept". A flag that is a member of a candidate rule follows that rule in its field (stale, never staged,
the keep check that refused it, kept); any other flag is tagged from the worklist (confirmation, revolt guard,
venture, cluster too small, kind) or from its own state (a critic call that failed, unparsed, quote not found,
claim failed). Each bucket reports how many of its flags are truly wrong, next to the chance line of the flags'
states.

**Dev accounting.** For every kept rule, the outputs its kept staging changed, as won (wrong to right), lost
(right to wrong) or neutral against dev gold. Records of outputs the staging left as they were (an unfixed
target, a stale one) are counted apart as unchanged.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

from checked_reasons import config, critic, verdicts
from checked_reasons.records import read_jsonl
from checked_reasons.task import JsonTask
from checked_reasons.types import KEEP_CHECK_IDS, Error, Task, decode_value, encode_value, is_empty

from . import score, stats

FUNNEL_ORDER: tuple[str, ...] = (
    "critic_error", "unparsed", "quote", "claim", "confirm", "recurrence", "venture", "revolt", "blocked", "persists",
    "refused_before", "stale", "not_staged", "non_vacuous", "disc_test", "fixes", "breaks", "kind", "floor", "net",
    "errors", "kept",
)
FLAG_STATUSES = ("fault", "unparsed")
# why the run skipped a candidate in a field (prompts.PromptHistory.blocked) -> funnel bucket; others: "blocked"
SKIPPED_BUCKET = {"refused_before": "refused_before", "same_text": "persists", "same_verdict_detail": "persists",
                  "duplicate_id": "persists"}


# --------------------------------------------------------------------------- reading a run

def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def task_of(run_dir: Path, task: Task | None = None) -> Task:
    """The run's Task: the one given, else the task named in its manifest."""
    if task is not None:
        return task
    m = _read_json(Path(run_dir) / "manifest.json") or {}
    name = m.get("task")
    if not name:
        raise ValueError(f"{Path(run_dir).name}: no task given and none named in manifest.json")
    return JsonTask.load(str(name))


def critique_rows(run_dir: Path, round: int = 1) -> list[dict[str, Any]]:
    """The critiques of one round, each with its value decoded. FileNotFoundError when the file is missing, unless
    the manifest records that the round judged nothing (the loop writes no file for an empty round)."""
    path = Path(run_dir) / f"critiques_round{round}.jsonl"
    if not path.is_file():
        m = _read_json(Path(run_dir) / "manifest.json") or {}
        entry = next((r for r in m.get("rounds") or [] if isinstance(r, Mapping) and r.get("round") == round),
                     None)
        if entry is None or int(((entry.get("critiques") or {}).get("judged")) or 0) != 0:
            raise FileNotFoundError(f"{Path(run_dir).name}: no {path.name}, and the manifest does not record an "
                                    f"empty round {round}")
        return []
    rows = read_jsonl(path)
    for r in rows:
        if "item_id" not in r or "field" not in r:
            key = str(r.get("key", ""))
            item_id, _, name = key.rpartition("::")
            r["item_id"], r["field"] = item_id, name
        r["value"] = decode_value(r.get("value"))
    return rows


def is_checked(row: Mapping[str, Any]) -> bool:
    """types.Critique.checked on a JSON row: a fault with a code witness, or with a quote found in the shown window
    and every claim passing."""
    if row.get("status") != "fault":
        return False
    if "checked" in row:                      # the run writes Critique.checked next to the critique
        return bool(row["checked"])
    if row.get("witness"):
        return True
    return bool(row.get("quote")) and bool(row.get("found_in_window")) and bool(row.get("claim_checked", True))


def _judged(task: Task, rows: Sequence[Mapping[str, Any]], gold: Mapping[str, Any]) -> tuple[list[dict], int, int]:
    """Rows with gold, each with "wrong" and "empty"; the number left out for lack of gold (an unknown field, a
    field without gold, an item without a gold row); and the number of Error outputs left out."""
    out: list[dict] = []
    no_gold = errors = 0
    names = {f.name for f in task.fields}
    for r in rows:
        if isinstance(r["value"], Error):
            errors += 1
            continue
        if r["field"] not in names:
            no_gold += 1
            continue
        g = gold.get(r["item_id"])
        right = None if g is None else score.cell_right(task, r["field"], r["value"], g)
        if right is None:
            no_gold += 1
            continue
        out.append({**r, "wrong": not right, "empty": is_empty(r["value"])})
    return out, no_gold, errors


# --------------------------------------------------------------------------- flag precision

def _applies(task: Task, verdict: str, row: Mapping[str, Any]) -> bool:
    return verdicts.applies(verdict, task.field(row["field"]), empty=row["empty"], n_fields=len(task.fields))


def _group_stats(units: list[tuple[int, int, int, int]], draws: list[list[int]]) -> dict[str, Any]:
    """units[i] = (flagged, flagged wrong, population, population wrong) of item i; draws are item index lists."""
    fn = sum(u[0] for u in units)
    fk = sum(u[1] for u in units)
    pn = sum(u[2] for u in units)
    pk = sum(u[3] for u in units)
    precision = fk / fn if fn else None
    chance = pk / pn if pn else None
    lift = precision / chance if precision is not None and chance else None
    lifts: list[float] = []
    undefined = 0
    for d in draws:
        a = b = c = e = 0
        for i in d:
            u = units[i]
            a += u[0]
            b += u[1]
            c += u[2]
            e += u[3]
        if a and c and e:
            lifts.append((b / a) / (e / c))
        else:
            undefined += 1
    low = high = None
    if lifts:
        lifts.sort()
        tail = 0.025
        low, high = stats.percentile(lifts, tail), stats.percentile(lifts, 1 - tail)
    return {
        "flagged": fn, "flagged_wrong": fk, "precision": precision,
        "precision_wilson": stats.wilson(fk, fn) if fn else None,
        "population": pn, "population_wrong": pk, "chance": chance,
        "chance_wilson": stats.wilson(pk, pn) if pn else None,
        "recall": fk / pk if pk else None, "lift": lift, "lift_low": low, "lift_high": high,
        "lift_undefined_resamples": undefined,
    }


def flag_precision(run_dir: Path, gold: Mapping[str, Any], *, task: Task | None = None, round: int = 1,
                   resamples: int | None = None, seed: int | None = None) -> dict[str, Any]:
    """Per verdict and per kind: precision of the flagged outputs against chance, lift, recall, intervals."""
    run_dir = Path(run_dir)
    task = task_of(run_dir, task)
    rows, no_gold, error_outputs = _judged(task, critique_rows(run_dir, round), gold)
    items = sorted({r["item_id"] for r in rows})
    index = {i: n for n, i in enumerate(items)}
    rng = random.Random(config.SEED if seed is None else seed)
    n_res = config.BOOTSTRAP_RESAMPLES if resamples is None else int(resamples)
    draws = [rng.choices(range(len(items)), k=len(items)) for _ in range(n_res)] if items else []

    def units_for(match_verdict, checked_only: bool) -> list[tuple[int, int, int, int]]:
        acc = [[0, 0, 0, 0] for _ in items]
        for r in rows:
            u = acc[index[r["item_id"]]]
            flagged = r.get("status") == "fault" and match_verdict(r.get("verdict", "")) and (
                not checked_only or is_checked(r))
            in_pop = flagged or any(_applies(task, v, r) for v in verdicts.VERDICT_KEYS if match_verdict(v))
            if flagged:
                u[0] += 1
                u[1] += r["wrong"]
            if in_pop:
                u[2] += 1
                u[3] += r["wrong"]
        return [tuple(u) for u in acc]  # type: ignore[misc]

    out: dict[str, Any] = {"run": run_dir.name, "task": task.name, "round": round, "outputs": len(rows),
                           "items": len(items), "left_out_no_gold": no_gold, "left_out_errors": error_outputs,
                           "resamples": n_res,
                           "verdicts": {}, "kinds": {}}
    filled = [r for r in rows if not r["empty"]]
    empty = [r for r in rows if r["empty"]]
    out["chance_filled"] = sum(r["wrong"] for r in filled) / len(filled) if filled else None
    out["chance_empty"] = sum(r["wrong"] for r in empty) / len(empty) if empty else None
    faults = [v for v in verdicts.VERDICT_KEYS if v != "ok"]
    for v in faults:
        if not any(r.get("status") == "fault" and r.get("verdict") == v for r in rows):
            continue
        out["verdicts"][v] = {"kind": verdicts.KIND_OF[v],
                              "all": _group_stats(units_for(lambda x, v=v: x == v, False), draws),
                              "checked": _group_stats(units_for(lambda x, v=v: x == v, True), draws)}
    for kind in ("type", "support", "recovery"):
        members = {v for v in faults if verdicts.KIND_OF[v] == kind}
        if not any(r.get("status") == "fault" and r.get("verdict") in members for r in rows):
            continue
        out["kinds"][kind] = {"all": _group_stats(units_for(lambda x, m=members: x in m, False), draws),
                              "checked": _group_stats(units_for(lambda x, m=members: x in m, True), draws)}
    return out


# --------------------------------------------------------------------------- the funnel

def _rules(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Every rule the run proposed, by id: candidates.jsonl rows (a later row replaces an earlier one), then the
    history's kept rules and refusal snapshots filling in what the candidate rows lack."""
    run_dir = Path(run_dir)
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(run_dir / "candidates.jsonl"):
        if row.get("id"):
            out[row["id"]] = row
    hist = _read_json(run_dir / "history.json") or {}
    for rid, r in (hist.get("rules") or {}).items():
        out.setdefault(rid, r)
    for rec in hist.get("refusals") or []:
        r = rec.get("rule") or {}
        if r.get("id"):
            out.setdefault(r["id"], r)
    return out


def _fates(run_dir: Path) -> dict[tuple[str, str], str]:
    """(rule id, field) -> "kept" or the keep check that refused it (a kept staging wins over a refusal)."""
    out: dict[tuple[str, str], str] = {}
    hist = _read_json(Path(run_dir) / "history.json") or {}
    for rec in hist.get("refusals") or []:
        rid = rec.get("rule_id") or (rec.get("rule") or {}).get("id")
        if rid and rec.get("field"):
            out[(rid, rec["field"])] = _check_name(str(rec.get("check", "")))
    for v in (hist.get("versions") or [])[1:]:
        if v.get("rule_id") and v.get("field"):
            out[(v["rule_id"], v["field"])] = "kept"
    return out


def _check_name(check: str) -> str:
    return KEEP_CHECK_IDS.get(check, check)


def _outcome_fate(rule: Mapping[str, Any], field: str) -> str | None:
    o = (rule.get("outcome") or {}).get(field) or {}
    if o.get("kept"):
        return "kept"
    if o.get("deferred"):
        return "stale"          # every member went stale and the staging was put off; no check refused it
    check = o.get("check") or o.get("decided_by")
    if check and check != "kept":
        return _check_name(str(check))
    return None


def _bucket_of_work(entry: Mapping[str, Any]) -> str | None:
    kind, check = entry.get("kind"), str(entry.get("check") or "")
    if kind == "unchecked":
        if check.startswith("confirm"):
            return "confirm"
        if check == "error":
            return "critic_error"
        return check if check in ("unparsed", "quote", "claim") else None
    if kind == "withheld":
        return {"revolt": "revolt", "venture": "venture"}.get(check, "blocked")
    if kind == "below_min_support":
        return {"revolt": "revolt", "confirm": "confirm", "blocked": "blocked"}.get(check, "recurrence")
    if kind == "needs_emptying":
        return "kind"
    if kind == "persists_under_rule":
        return "persists"
    if kind == "refused":
        return "refused_before" if check == "refused_before" else _check_name(check) or "refused_before"
    return None


def _critic_failed(row: Mapping[str, Any]) -> bool:
    """critic.call_failed on a JSON row: an unparsed critique whose call returned an Error."""
    return row.get("status") == "unparsed" and str(row.get("note") or "").startswith(critic.CALL_FAILED)


def _own_bucket(row: Mapping[str, Any]) -> str:
    if row.get("status") == "unparsed":
        return "critic_error" if _critic_failed(row) else "unparsed"
    if is_checked(row):
        return "recurrence"
    if row.get("quote") and row.get("found_in_window") and not row.get("claim_checked", True):
        return "claim"
    return "quote"


def tag_flags(run_dir: Path, rows: Sequence[Mapping[str, Any]], *, round: int = 1) -> list[str]:
    """The funnel bucket of each flag row, in order."""
    run_dir = Path(run_dir)
    rules = _rules(run_dir)
    fates = _fates(run_dir)
    members: dict[tuple[str, str, str], list[str]] = {}
    for rid, r in rules.items():
        if r.get("round") not in (None, 0, round):
            continue
        for m in r.get("members") or []:
            if isinstance(m, Mapping):
                members.setdefault((str(m.get("item_id")), str(m.get("field")), str(r.get("verdict"))), []).append(rid)
    stale: set[tuple[str, str, str]] = set()
    for path in sorted(run_dir.glob("decisions_round*.jsonl")):
        for d in read_jsonl(path):
            if d.get("transition") == "stale":
                stale.add((str(d.get("rule_id")), str(d.get("item_id")), str(d.get("field"))))
    work: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    for w in read_jsonl(run_dir / "worklist.jsonl"):
        if w.get("round") in (None, 0, round):
            work.setdefault((str(w.get("item_id")), str(w.get("field")), str(w.get("verdict"))), []).append(w)

    out: list[str] = []
    for r in rows:
        key = (str(r["item_id"]), str(r["field"]), str(r.get("verdict", "")))
        bucket = None
        if r.get("status") == "fault":
            for rid in members.get(key, []):
                if (rid, key[0], key[1]) in stale:
                    bucket = "stale"
                    break
                fate = fates.get((rid, key[1])) or _outcome_fate(rules[rid], key[1])
                skipped = (rules[rid].get("skipped") or {}).get(key[1])
                bucket = fate or (SKIPPED_BUCKET.get(str(skipped), "blocked") if skipped else "not_staged")
                break
            if bucket is None:
                for w in work.get(key, []):
                    bucket = _bucket_of_work(w)
                    if bucket:
                        break
        out.append(bucket or _own_bucket(r))
    return out


def funnel(run_dir: Path, gold: Mapping[str, Any], *, task: Task | None = None, round: int = 1) -> dict[str, Any]:
    """Every round-1 flag tagged with the first check that stopped it, or "kept"; per bucket, k of n truly wrong
    with its Wilson interval, next to the chance line of the bucket's flags (filled or empty)."""
    run_dir = Path(run_dir)
    task = task_of(run_dir, task)
    all_rows = critique_rows(run_dir, round)
    judged, no_gold, error_outputs = _judged(task, all_rows, gold)
    filled = [r for r in judged if not r["empty"]]
    empty = [r for r in judged if r["empty"]]
    chance_filled = sum(r["wrong"] for r in filled) / len(filled) if filled else None
    chance_empty = sum(r["wrong"] for r in empty) / len(empty) if empty else None
    flags = [r for r in all_rows if r.get("status") in FLAG_STATUSES]
    buckets = tag_flags(run_dir, flags, round=round)
    truth = {(r["item_id"], r["field"]): r for r in judged}
    acc: dict[str, dict[str, Any]] = {}
    for r, b in zip(flags, buckets):
        a = acc.setdefault(b, {"n": 0, "with_gold": 0, "wrong": 0, "chance_sum": 0.0, "chance_n": 0})
        a["n"] += 1
        t = truth.get((r["item_id"], r["field"]))
        if t is None:
            continue
        a["with_gold"] += 1
        a["wrong"] += t["wrong"]
        c = chance_empty if t["empty"] else chance_filled
        if c is not None:
            a["chance_sum"] += c
            a["chance_n"] += 1
    order = [b for b in FUNNEL_ORDER if b in acc] + sorted(b for b in acc if b not in FUNNEL_ORDER)
    out_b: dict[str, Any] = {}
    for b in order:
        a = acc[b]
        k, n = a["wrong"], a["with_gold"]
        out_b[b] = {"n": a["n"], "with_gold": n, "wrong": k, "share_wrong": k / n if n else None,
                    "wilson": stats.wilson(k, n) if n else None,
                    "chance": a["chance_sum"] / a["chance_n"] if a["chance_n"] else None}
    return {"run": run_dir.name, "task": task.name, "round": round, "flags": len(flags),
            "left_out_no_gold": no_gold, "left_out_errors": error_outputs, "chance_filled": chance_filled,
            "chance_empty": chance_empty,
            "order": order, "buckets": out_b,
            "tagged": [{"item_id": r["item_id"], "field": r["field"], "verdict": r.get("verdict", ""),
                        "status": r.get("status"), "bucket": b,
                        "wrong": (truth.get((r["item_id"], r["field"])) or {}).get("wrong")}
                       for r, b in zip(flags, buckets)]}


# --------------------------------------------------------------------------- dev accounting

def dev_accounting(run_dir: Path, gold: Mapping[str, Any], *, task: Task | None = None) -> dict[str, Any]:
    """Per kept rule, the outputs its kept staging changed, as won (wrong to right), lost (right to wrong) or
    neutral against dev gold; records of outputs it left as they were (unchanged, stale) and outputs without gold
    are counted apart."""
    run_dir = Path(run_dir)
    task = task_of(run_dir, task)
    per: dict[str, dict[str, Any]] = {}
    for path in sorted(run_dir.glob("decisions_round*.jsonl")):
        for d in read_jsonl(path):
            if not d.get("kept"):
                continue
            rid = str(d.get("rule_id"))
            a = per.setdefault(rid, {"field": d.get("staged_field") or d.get("field"), "won": 0, "lost": 0,
                                     "neutral": 0, "unchanged": 0, "no_gold": 0, "decisions": 0})
            a["decisions"] += 1
            old, new = decode_value(d.get("old_value")), decode_value(d.get("new_value"))
            if d.get("transition") in ("stale", "unchanged") or encode_value(old) == encode_value(new):
                a["unchanged"] += 1
                continue
            g = gold.get(str(d.get("item_id")))
            name = str(d.get("field"))
            if g is None:
                a["no_gold"] += 1
                continue
            before = score.cell_right(task, name, old, g)
            after = score.cell_right(task, name, new, g)
            if before is None or after is None:
                a["no_gold"] += 1
            elif after and not before:
                a["won"] += 1
            elif before and not after:
                a["lost"] += 1
            else:
                a["neutral"] += 1
    totals = {k: sum(a[k] for a in per.values())
              for k in ("won", "lost", "neutral", "unchanged", "no_gold", "decisions")}
    return {"run": run_dir.name, "task": task.name, "rules": per, "totals": totals}


__all__ = ["FUNNEL_ORDER", "FLAG_STATUSES", "SKIPPED_BUCKET", "task_of", "critique_rows", "is_checked",
           "flag_precision", "tag_flags", "funnel", "dev_accounting"]
