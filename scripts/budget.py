#!/usr/bin/env python3
"""Calls and run time of the night, by block: the planning model of the experiment, re-run on measured seconds.

    uv run python -I scripts/budget.py                         # planning seconds per call
    uv run python -I scripts/budget.py --fast                  # the planning figures with a cached system prompt
    uv run python -I scripts/budget.py --measured              # seconds per call measured from the call log
    uv run python -I scripts/budget.py --measured --tier2 --json results/budget/measured.json

The model counts every call the night makes per block (A0 task passes, A1 judges, B CR loops and their held-out
runs, C REFLECT, D ablations; tier 2 on request) from the split sizes, the fields per item, the share of empty
outputs, and assumptions about the loop (candidates per round, the share passing the discriminative test, the share
of outputs a kept rule changes). Each count is priced in seconds per call per role and task: the planning figures
below, or, with --measured, the mean gateway latency of answered calls in the call log, per task and role, read from
the runs named by --prefixes (task calls, critic calls on filled and on empty values, second reads, inducer calls).
A role the log holds no call for keeps its planning figure, and the output says which figures were measured.
A prefix matches the start of a call's X-Experiment; the defaults name runs made with nothing else on the GPU.

The model is study v1's plan (its fold and held-out sizes, fold 3, its ablations and tier 2). Under another study
(CR_STUDY=v2) it refuses, since it would price v1's plan with that study's measured seconds; docs/V2-RUNBOOK.md
gives v2's estimates from v1's measured rates.

Nothing here calls a model; the call log is only read.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OVERHEAD = 0.013            # seconds per call the gateway and client add beyond the model
# Planning seconds per call (normal, with a cached system prompt): task model, one call per item (joint layout);
# critic per filled (cf) and per empty (ce) output; second read (read), one call per item.
PLANNING = {
    "squad2":    dict(task=(0.40, 0.30), cf=(2.3, 1.8), ce=(0.9, 0.7), read=(1.0, 0.8)),
    "e2e":       dict(task=(0.90, 0.80), cf=(1.9, 1.5), ce=(0.8, 0.6), read=(2.6, 2.3)),
    "banking77": dict(task=(0.50, 0.38), cf=(1.9, 1.5), ce=(0.8, 0.6), read=(1.4, 1.0)),
    "cord":      dict(task=(1.10, 0.97), cf=(2.4, 1.9), ce=(1.0, 0.8), read=(3.2, 2.8)),
}
PLANNING_LONG = dict(ind=(3.0, 2.2), grad=(7.0, 5.0), edit=(10.0, 7.0))   # inducer, reflection feedback, edit

# F judged fields per item (banking77's evidence is settled by code), split sizes, held-out subsample of the
# ablations, empty share of v0 outputs, candidates in round 1 (natural; kP more on the planted prompt).
TASK = {
    "squad2":    dict(F=1, n_d=60, n_h=400, n_abl=250, empty=0.25, k1=2, kP=2),
    "e2e":       dict(F=8, n_d=24, n_h=250, n_abl=150, empty=0.45, k1=4, kP=2),
    "banking77": dict(F=1, n_d=60, n_h=400, n_abl=250, empty=0.00, k1=3, kP=2),
    "cord":      dict(F=7, n_d=24, n_h=200, n_abl=150, empty=0.50, k1=4, kP=2),
}
FIELDS = {
    "squad2": {"answer"},
    "e2e": {"name", "eatType", "food", "priceRange", "customerRating", "area", "familyFriendly", "near"},
    "banking77": {"intent", "evidence"},
    "cord": {"subtotal", "service", "tax", "total", "cash", "change", "items"},
}
ROUND_SHARE = (1.0, 0.4, 0.15)   # candidates per round as a share of round 1
PASS = (0.5, 0.3, 0.3)           # share of candidates passing the discriminative test, per round
TARGETS, CONTROLS = 12, 12
TARGET_CHANGE = 0.8              # share of sample targets that change (re-verified)
CONTROL_CHANGE = 0.10            # share of control outputs that change (re-verified)
CHANGED_REST = 0.04              # share of the rest of the fold a kept rule changes
IND_PER_CAND = 0.5               # inducer calls per candidate
PLACEBO_CHANGED = 0.10           # share of outputs the placebo sentence changes
REFLECT_LONG_CALLS = 12          # 3 rounds x (2 feedback + 2 edit)
ORACLE_EVAL_ROUNDS = 3
ABL = {"noquote": 0.3, "norecur": 1.0, "nodisc": 0.4, "noreverify": 0.3, "nosplit": 0.5, "norevolt": 0.3}
DISTINCT = 0.7                   # share of ablations whose final prompt differs from CR's
R0 = {"crit": 100, "task": 100, "read": 50}
MAIN_FOLDS = (1, 2)
ABL_TASKS_MAIN = ("e2e", "banking77")
MIN_N, MIN_N_LONG = 3, 2          # fewest measured calls that replace a planning figure (short roles, long roles)
DEFAULT_PREFIXES = ("A0/", "room/", "judge-smoke-planted/", "loop-smoke.", "reflect-smoke.")


# --------------------------------------------------------------------------- measured seconds

def _task_of(text: str) -> str:
    names = set(re.findall(r"FIELD: [^\n]*\(([A-Za-z][A-Za-z0-9_]*)\)", text))
    hits = [t for t, f in FIELDS.items() if names & f]
    return hits[0] if len(hits) == 1 else ""


def measure(call_log: Path, prefixes: tuple[str, ...] = DEFAULT_PREFIXES) -> dict:
    """Mean gateway seconds of answered calls per (task, role) from the call log lines whose experiment starts
    with one of `prefixes`."""
    acc: dict[tuple[str, str], list[float]] = {}
    with open(call_log, "rb") as f:
        for raw in f:
            try:
                r = json.loads(raw)
            except json.JSONDecodeError:
                continue
            exp = str(r.get("experiment") or "")
            if r.get("status") != 200 or not any(exp.startswith(p) for p in prefixes):
                continue
            msgs = r.get("messages") or []
            text = "\n".join(str(m.get("content", "")) for m in msgs if isinstance(m, dict))
            role = {"task": "task", "critic": "cf", "confirm": "cf", "second": "read", "inducer": "ind",
                    "reflect_feedback": "grad", "reflect_edit": "edit"}.get(str(r.get("prompt_id")), "")
            if not role:
                continue
            if role == "cf" and re.search(r"^VALUE: \(empty\)", text, re.M):
                role = "ce"
            task = "" if role in ("ind", "grad", "edit") else _task_of(text)
            if role not in ("ind", "grad", "edit") and not task:
                continue
            acc.setdefault((task, role), []).append(float(r.get("latency_ms") or 0) / 1000)
    return {f"{t}:{role}" if t else role: {"n": len(v), "mean_s": round(statistics.mean(v), 3)}
            for (t, role), v in sorted(acc.items())}


def seconds_table(fast: bool, measured: dict | None) -> tuple[dict, dict, list[str]]:
    pick = 1 if fast else 0
    time = {t: {k: v[pick] for k, v in d.items()} for t, d in PLANNING.items()}
    long = {k: v[pick] for k, v in PLANNING_LONG.items()}
    used = []
    for key, m in (measured or {}).items():
        if m["n"] < (MIN_N_LONG if key in long else MIN_N):
            continue
        if ":" in key:
            t, role = key.split(":")
            if t in time and role in time[t]:
                time[t][role] = m["mean_s"]
                used.append(f"{key} {m['mean_s']:.2f} s (n {m['n']})")
        elif key in long:
            long[key] = m["mean_s"]
            used.append(f"{key} {m['mean_s']:.2f} s (n {m['n']})")
    return time, long, used


# --------------------------------------------------------------------------- the block model

def build(time: dict, long: dict, *, abl_main: tuple[str, ...] = ABL_TASKS_MAIN):
    def cost(task, n_task=0.0, n_cf=0.0, n_ce=0.0, n_read=0.0, n_ind=0.0, n_grad=0.0, n_edit=0.0):
        t = time[task]
        s = (n_task * t["task"] + n_cf * t["cf"] + n_ce * t["ce"] + n_read * t["read"] + n_ind * long["ind"]
             + n_grad * long["grad"] + n_edit * long["edit"])
        big = n_cf + n_ce + n_read + n_ind + n_grad + n_edit
        n = n_task + big
        return {"calls": n, "c8b": big, "c15b": n_task, "secs": s + n * OVERHEAD}

    def crit_cells(p, cells):
        return dict(n_cf=cells * (1 - p["empty"]), n_ce=cells * p["empty"])

    def cr_counts(task, planted):
        p = TASK[task]
        k = p["k1"] + (p["kP"] if planted else 0)
        n = dict(n_task=0.0, n_cf=0.0, n_ce=0.0, n_ind=0.0)
        T = min(TARGETS, p["n_d"])
        C = min(CONTROLS, p["n_d"] - T)
        for share, pas in zip(ROUND_SHARE, PASS):
            kr = k * share
            n["n_ind"] += kr * IND_PER_CAND
            n["n_task"] += kr * (T + C)
            n["n_cf"] += kr * (TARGET_CHANGE * T + CONTROL_CHANGE * C * p["F"])
            kept = kr * pas
            rest = p["n_d"] - T - C
            n["n_task"] += kept * rest
            n["n_cf"] += kept * CHANGED_REST * rest * p["F"]
        return n

    def cr_loop(task, planted, factor=1.0):
        return cost(task, **{k: v * factor for k, v in cr_counts(task, planted).items()})

    def reflect_loop(task, planted):
        n = cr_counts(task, planted)
        n8 = n["n_cf"] + n["n_ce"] + n["n_ind"] - REFLECT_LONG_CALLS
        return cost(task, n_task=n["n_task"], n_cf=max(0.0, n8), n_grad=REFLECT_LONG_CALLS / 2,
                    n_edit=REFLECT_LONG_CALLS / 2)

    def oracle_loop(task):
        p = TASK[task]
        return cost(task, n_task=ORACLE_EVAL_ROUNDS * 2 * p["n_d"], n_grad=REFLECT_LONG_CALLS / 2,
                    n_edit=REFLECT_LONG_CALLS / 2)

    def scale(c, f):
        return {k: v * f for k, v in c.items()}

    main, tier2 = [], []
    for task, p in TASK.items():
        for name in ("A0 held-out BASE natural", "A0 held-out BASE planted", "A0 held-out PLACEBO natural"):
            main.append((name, task, cost(task, n_task=p["n_h"])))
        tier2.append(("T2 held-out PLACEBO planted", task, cost(task, n_task=p["n_h"])))
        for fold in (1, 2, 3):
            dest = main if fold in MAIN_FOLDS else tier2
            tag = "" if fold in MAIN_FOLDS else "T2 fold 3: "
            for planted in (False, True):
                dest.append((tag + "A0 dev v0 and PLACEBO runs", task, cost(task, n_task=2 * p["n_d"])))
                dest.append((tag + "A1 round-1 critiques of v0 and PLACEBO changes", task,
                             cost(task, **crit_cells(p, p["n_d"] * p["F"]))))
                dest.append((tag + "A1 round-1 critiques of v0 and PLACEBO changes", task,
                             cost(task, **crit_cells(p, PLACEBO_CHANGED * p["n_d"] * p["F"]))))
                dest.append((tag + "B CR dev loop", task, cr_loop(task, planted)))
                dest.append((tag + "B CR held-out", task, cost(task, n_task=p["n_h"])))
                dest.append((tag + "C REFLECT dev loop", task, reflect_loop(task, planted)))
                dest.append((tag + "C REFLECT held-out", task, cost(task, n_task=p["n_h"])))
            dest.append((tag + "A1 second read", task, cost(task, n_read=p["n_d"])))
        for name, f in ABL.items():
            dest = main if task in abl_main else tier2
            tag = "" if task in abl_main else "T2 planted ablations (rest): "
            dest.append((tag + "D six ablations, planted, fold 1", task, cr_loop(task, True, f)))
            dest.append((tag + "D six ablations, held-out subsample", task,
                         cost(task, n_task=p["n_abl"] * DISTINCT)))
            tier2.append(("T2 natural ablations", task, cr_loop(task, False, f)))
            tier2.append(("T2 natural ablations", task, cost(task, n_task=p["n_abl"] * DISTINCT)))
        tier2.append(("T2 ORACLE planted, fold 1", task, oracle_loop(task)))
        tier2.append(("T2 ORACLE planted, fold 1", task, cost(task, n_task=p["n_h"])))
        tier2.append(("T2 ORACLE natural, fold 1", task, oracle_loop(task)))
        tier2.append(("T2 ORACLE natural, fold 1", task, cost(task, n_task=p["n_h"])))
        tier2.append(("T2 CR-none, REFLECT-raw, CR-zerobreak", task, scale(cr_loop(task, True, 0.8), 3)))
        tier2.append(("T2 CR-none, REFLECT-raw, CR-zerobreak", task, scale(cost(task, n_task=p["n_h"]), 3)))
    t_crit = sum(time[t]["cf"] for t in time) / 4
    t_task = sum(time[t]["task"] for t in time) / 4
    t_read = sum(time[t]["read"] for t in time) / 4
    main.append(("A0 and A1 R0 repeats", "all",
                 {"calls": sum(R0.values()), "c8b": R0["crit"] + R0["read"], "c15b": R0["task"],
                  "secs": R0["crit"] * t_crit + R0["task"] * t_task + R0["read"] * t_read
                  + sum(R0.values()) * OVERHEAD}))
    return main, tier2


def table(rows) -> dict:
    blocks: dict[str, dict] = {}
    for b, task, c in rows:
        d = blocks.setdefault(b, {"calls": 0.0, "c8b": 0.0, "c15b": 0.0, "secs": 0.0, "by": {}})
        for k in ("calls", "c8b", "c15b", "secs"):
            d[k] += c[k]
        d["by"][task] = d["by"].get(task, 0.0) + c["secs"]
    return blocks


def by_letter(blocks: dict) -> dict:
    out: dict[str, dict] = {}
    for name, d in blocks.items():
        key = name.split()[0]
        if name.startswith("A0 and A1 R0"):
            key = "R0"
        e = out.setdefault(key, {"calls": 0.0, "c8b": 0.0, "c15b": 0.0, "secs": 0.0})
        for k in e:
            e[k] += d[k]
    return out


def show(blocks: dict, title: str) -> float:
    print(f"\n{title}")
    print(f"{'block':52s} {'calls':>6s} {'8b':>6s} {'1.5b':>6s} {'hours':>6s}   by task (h)")
    for b in sorted(blocks):
        d = blocks[b]
        by = "  ".join(f"{k} {v / 3600:.2f}" for k, v in sorted(d["by"].items()))
        print(f"{b:52s} {d['calls']:6.0f} {d['c8b']:6.0f} {d['c15b']:6.0f} {d['secs'] / 3600:6.2f}   {by}")
    ts = sum(d["secs"] for d in blocks.values())
    print(f"{'TOTAL':52s} {sum(d['calls'] for d in blocks.values()):6.0f} "
          f"{sum(d['c8b'] for d in blocks.values()):6.0f} {sum(d['c15b'] for d in blocks.values()):6.0f} "
          f"{ts / 3600:6.2f}")
    return ts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fast", action="store_true", help="planning figures with a cached system prompt")
    ap.add_argument("--measured", action="store_true", help="seconds per call from the call log")
    ap.add_argument("--call-log", type=Path, default=None)
    ap.add_argument("--prefixes", nargs="*", default=list(DEFAULT_PREFIXES))
    ap.add_argument("--tier2", action="store_true")
    ap.add_argument("--json", type=Path, default=None, help="also write the figures and block totals here")
    args = ap.parse_args(argv)
    from checked_reasons import config
    if config.STUDY != "v1":
        print(f"refused: the budget model is study v1's plan (its split sizes, fold 3, its ablations and tier 2), "
              f"not study {config.STUDY}'s; docs/V2-RUNBOOK.md gives v2's estimates", file=sys.stderr)
        return 2
    measured = None
    if args.measured:
        measured = measure(args.call_log or Path(config.CALL_LOG), tuple(args.prefixes))
    time, long, used = seconds_table(args.fast, measured)
    if measured is not None:
        print("measured seconds per call (gateway latency, answered calls):")
        for k, m in measured.items():
            print(f"  {k:20s} n {m['n']:5d}  {m['mean_s']:.2f} s")
        print("used: " + ("; ".join(used) if used else "none (planning figures everywhere)"))
    main_rows, tier2_rows = build(time, long)
    blocks = table(main_rows)
    total = show(blocks, f"MAIN TIER ({'measured' if measured is not None else 'fast' if args.fast else 'planning'})")
    letters = by_letter(blocks)
    print("by block: " + ", ".join(f"{k} {v['secs'] / 3600:.2f} h" for k, v in sorted(letters.items())))
    out = {"figures": {"time": time, "long": long, "measured": measured, "used": used},
           "main_tier": {"hours": round(total / 3600, 3),
                         "blocks": {k: {kk: round(vv, 3) if kk != "secs" else round(vv / 3600, 3)
                                        for kk, vv in v.items()} for k, v in letters.items()}}}
    if args.tier2:
        t2 = show(table(tier2_rows), "TIER 2")
        out["tier2_hours"] = round(t2 / 3600, 3)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
