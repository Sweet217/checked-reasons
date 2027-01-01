"""Post hoc comparison with constrained decoding, study v3 (notes/decisions.md, D32). Not pre-registered, no claim.

    CR_STUDY=v3 uv run --offline python -I scripts/posthoc_constrained_v3.py run      # local model calls, resumes
    CR_STUDY=v3 uv run --offline python -I scripts/posthoc_constrained_v3.py score    # no call

Writes results/v3/posthoc/constrained/: control.jsonl, <task>.jsonl (one line per call, raw reply kept) and score.json.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, prompts, repair, studytask  # noqa: E402
from checked_reasons.types import Error, encode_value  # noqa: E402
from cr_eval import reference, score, stats  # noqa: E402

OUT = ROOT / "results" / "v3" / "posthoc" / "constrained"
RUNS = ROOT / "results" / "v3" / "runs"
OLLAMA = "http://127.0.0.1:11434/api/chat"
NUM_CTX = 8192          # scripts/gateway_experiment_v3.sh
CONTROL = 40
PRINTED_NUMBER = re.compile(r"\d[\d.,]*\d|\d")


def sealed(task_id: str, condition: str):
    return repair.sealed_outputs(RUNS / f"{task_id}.heldout.natural.{condition}" / "outputs_heldout.jsonl")[0]


def schema(task, item) -> dict:
    props: dict[str, dict] = {}
    for f in task.fields:
        blank = [""] if f.empty_allowed else []
        if f.closed:
            props[f.name] = {"type": "string", "enum": [c.value for c in f.choices] + blank}
        elif f.value_type == "number":
            props[f.name] = {"type": "string", "enum": list(dict.fromkeys(PRINTED_NUMBER.findall(task.evidence(item)))) + blank}
        else:
            props[f.name] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def call(task, messages: list[dict], fmt: dict | None) -> dict:
    limit = task.max_tokens
    for _ in range(2):
        body = {"model": task.task_model, "messages": messages, "stream": False, "truncate": False, "think": False,
                "options": {"num_predict": limit, "num_ctx": NUM_CTX, "temperature": config.TEMPERATURE, "seed": config.SEED}}
        if fmt is not None:
            body["format"] = fmt
        req = urllib.request.Request(OLLAMA, json.dumps(body).encode(), {"Content-Type": "application/json"})
        start = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            d = json.load(r)
        out = {"reply": d["message"]["content"], "done_reason": d.get("done_reason"), "seconds": round(time.perf_counter() - start, 3),
               "prompt_tokens": d.get("prompt_eval_count"), "completion_tokens": d.get("eval_count"), "limit": limit}
        if out["done_reason"] != "length":
            return out
        limit *= config.LENGTH_RETRY_FACTOR
    return out


def done(path: Path, task_id: str) -> set[str]:
    return {row["id"] for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row["task"] == task_id} if path.exists() else set()


def run() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for task_id in config.STUDY_TASKS:
        task = studytask.study_task(task_id)
        version = prompts.v0(task, "natural")
        base = sealed(task_id, "BASE")
        ids = list(dict.fromkeys(k[0] for k in base))
        for path, subset, free in ((OUT / "control.jsonl", ids[:CONTROL], True), (OUT / f"{task_id}.jsonl", ids, False)):
            have = done(path, task_id)
            with path.open("a", encoding="utf-8") as f:
                for n, i in enumerate(subset):
                    if i in have:
                        continue
                    item = task.item(i)
                    messages = [dict(m) for m in task.render(version, item)]
                    row = {"task": task_id, "id": i, **call(task, messages, None if free else schema(task, item))}
                    if free:
                        values = task.parse(row["reply"])
                        row["same_as_base"] = all(encode_value(values[x.name]) == encode_value(base[(i, x.name)]) for x in task.fields)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    f.flush()
                    if n % 100 == 0:
                        print(task_id, "control" if free else "constrained", n, len(subset), flush=True)
    print("finished", flush=True)


def outputs(task_id: str, task) -> dict:
    out = {}
    for line in (OUT / f"{task_id}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        values = task.parse(row["reply"]) if row["done_reason"] != "length" else {}
        for f in task.fields:
            out[(row["id"], f.name)] = values.get(f.name, Error("no value for this field"))
    return out


def checked(task, items, base: dict) -> tuple[dict, dict]:
    """The repair's clears and derived values applied to `base`; a cell that would need a second call is left alone."""
    out, count = dict(base), {"code": 0, "lexical": 0, "relation": 0, "left_reask": 0}
    for key, w in repair.witnessed_cells(task, items, base).items():
        action = repair.default_action(task, repair.block_key(w))
        if action == "REASK":
            count["left_reask"] += 1
            continue
        out[key] = w.derived if w.kind == "relation" else repair._empty(task, key[1])
        count[w.kind] += 1
    return out, count


def score_all() -> None:
    control = [json.loads(line) for line in (OUT / "control.jsonl").read_text(encoding="utf-8").splitlines()]
    result: dict = {"format": "checked-reasons/posthoc/1", "study": "v3", "note": "notes/decisions.md D32; not pre-registered; no claim",
                    "control": {"n": len(control), "same_as_base": sum(r["same_as_base"] for r in control)}, "tasks": {}}
    pool: dict[str, dict[str, list[float]]] = {}
    for task_id in config.STUDY_TASKS:
        task, gold = studytask.study_task(task_id), reference.load_opening(task_id, "heldout")
        base, wr, con = sealed(task_id, "BASE"), sealed(task_id, "WR"), outputs(task_id, task)
        ids = list(dict.fromkeys(k[0] for k in base))
        items = [task.item(i) for i in ids]
        both, count = checked(task, items, con)

        def scores(o: dict) -> dict[str, float]:
            return {i: score.score_item(task, i, {f.name: o[(i, f.name)] for f in task.fields}, gold[i]) for i in ids}
        s = {"BASE": scores(base), "WR": scores(wr), "CONSTRAINED": scores(con), "CONSTRAINED+CHECKS": scores(both)}
        right = {n: {k: bool(score.cell_right(task, k[1], o[k], gold[k[0]])) for k in base if k[1] in gold[k[0]]} for n, o in (("BASE", base), ("WR", wr), ("CONSTRAINED", con))}
        before, after = repair.witnessed_cells(task, items, base), repair.witnessed_cells(task, items, con)
        by_code = [k for k in right["WR"] if k in before and before[k].kind == "code"]
        other = [k for k in by_code if encode_value(con[k]) not in ("", encode_value(base[k]))]
        fate = {"flagged_before": sum(k in before for k in right["WR"]), "flagged_after": sum(k in after for k in right["WR"]), "code_flagged_before": len(by_code),
                "constrained_wrote_another_value": len(other), "another_value_right": sum(right["CONSTRAINED"][k] for k in other),
                "constrained_right": sum(right["CONSTRAINED"][k] for k in by_code), "wr_right": sum(right["WR"][k] for k in by_code)}
        unflagged = [k for k in right["WR"] if k not in before]
        fate |= {"unflagged_made_wrong": sum(right["BASE"][k] and not right["CONSTRAINED"][k] for k in unflagged),
                 "unflagged_made_right": sum(right["CONSTRAINED"][k] and not right["BASE"][k] for k in unflagged)}
        row: dict = {"scored_answers": fate, "items": len(ids), "scores": {k: 100 * sum(v.values()) / len(v) for k, v in s.items()}, "changed_by_checks": count,
                     "blank_cells": {n: sum(1 for i in ids for f in task.fields if encode_value(o[(i, f.name)]) == "") for n, o in (("BASE", base), ("CONSTRAINED", con))},
                     "pairs": {}}
        for a, b in (("CONSTRAINED", "BASE"), ("WR", "CONSTRAINED"), ("CONSTRAINED+CHECKS", "CONSTRAINED"), ("CONSTRAINED+CHECKS", "WR")):
            p = stats.paired_summary(s[b], s[a])
            row["pairs"][f"{a} - {b}"] = {"diff": 100 * p["mean_diff"], "lo": 100 * p["low"], "hi": 100 * p["high"], "better": p["helped"], "worse": p["hurt"], "sign_p": p["sign_p"]}
            pool.setdefault(f"{a} - {b}", {})[task_id] = [s[a][i] - s[b][i] for i in ids]
        result["tasks"][task_id] = row
    result["all"] = {}
    for name, groups in pool.items():
        m, lo, hi = stats.stratified_bootstrap_mean(groups)
        flat = [d for g in groups.values() for d in g]
        result["all"][name] = {"diff": 100 * m, "lo": 100 * lo, "hi": 100 * hi, "better": sum(d > 1e-12 for d in flat), "worse": sum(d < -1e-12 for d in flat)}
    (OUT / "score.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    if config.STUDY != "v3" or len(sys.argv) != 2 or sys.argv[1] not in ("run", "score"):
        raise SystemExit("CR_STUDY=v3 ... posthoc_constrained_v3.py run|score")
    run() if sys.argv[1] == "run" else score_all()
