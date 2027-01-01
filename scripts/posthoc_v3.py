"""Post hoc counts for study v3, made after the held-out opening. They are not in the pre-registration, carry no
claim and change no result. No model call is made.

    CR_STUDY=v3 uv run --offline python -I scripts/posthoc_v3.py

For every task and variant it rebuilds the witnesses from the sealed BASE outputs and asks, with the opened answers:

* precision: of the scored cells with a witness, how many were wrong in BASE, and how many WR made right;
* reach: of all scored cells that were wrong in BASE, how many had a witness;
* gain by witness kind: the item score points each kind of witness adds (they add up to WR minus BASE).

Writes results/v3/posthoc/cell_audit.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, repair, studytask  # noqa: E402
from checked_reasons.types import encode_value  # noqa: E402
from cr_eval import reference, score  # noqa: E402

OUT = ROOT / "results" / "v3" / "posthoc" / "cell_audit.json"


def audit(task_id: str, variant: str, gold: dict) -> dict:
    task = studytask.study_task(task_id)
    runs = ROOT / "results" / "v3" / "runs"
    base, base_info = repair.sealed_outputs(runs / f"{task_id}.heldout.{variant}.BASE" / "outputs_heldout.jsonl")
    wr, wr_info = repair.sealed_outputs(runs / f"{task_id}.heldout.{variant}.WR" / "outputs_heldout.jsonl")
    items = [task.item(i) for i in dict.fromkeys(k[0] for k in base)]
    seen = repair.witnessed_cells(task, items, base)
    per_field: dict[str, Counter] = defaultdict(Counter)
    per_kind: dict[str, Counter] = defaultdict(Counter)
    gain: Counter = Counter()
    hurt: list[dict] = []
    for item in items:
        fields = score.gold_fields(task, gold[item.id])
        for name in fields:
            b, w = base[(item.id, name)], wr[(item.id, name)]
            rb = bool(score.cell_right(task, name, b, gold[item.id]))
            rw = bool(score.cell_right(task, name, w, gold[item.id]))
            witness = seen.get((item.id, name))
            if witness is None and encode_value(b) != encode_value(w):
                raise SystemExit(f"{task_id}.{variant} {item.id} {name}: changed with no witness")
            kind = witness.kind if witness else "none"
            for c in (per_field[name], per_kind[kind]):
                c["cells"] += 1
                c["base_right"] += rb
                c["wr_right"] += rw
                c["fixed"] += (not rb) and rw
                c["broken"] += rb and not rw
            if witness:
                per_field[name]["witnessed"] += 1
                per_field[name]["witnessed_wrong"] += not rb
                gain[kind] += (rw - rb) / len(fields)
                if rb and not rw:
                    hurt.append({"item": item.id, "field": name, "kind": kind, "base": encode_value(b)})
    wrong = sum(c["cells"] - c["base_right"] for c in per_kind.values())
    with_witness = [c for k, c in per_kind.items() if k != "none"]
    return {
        "task": task_id, "variant": variant, "items": len(items),
        "base_sha256": base_info["sha256"], "wr_sha256": wr_info["sha256"],
        "cells": sum(c["cells"] for c in per_kind.values()), "wrong_in_base": wrong,
        "witnessed": sum(c["cells"] for c in with_witness),
        "witnessed_wrong": sum(c["cells"] - c["base_right"] for c in with_witness),
        "fixed": sum(c["fixed"] for c in with_witness), "broken": sum(c["broken"] for c in with_witness),
        "gain_points_by_kind": {k: 100 * v / len(items) for k, v in sorted(gain.items())},
        "per_kind": {k: dict(c) for k, c in sorted(per_kind.items())},
        "per_field": {k: dict(c) for k, c in per_field.items()},
        "broken_cells": hurt,
    }


def main() -> None:
    if config.STUDY != "v3":
        raise SystemExit("run with CR_STUDY=v3")
    rows = []
    for task_id in config.STUDY_TASKS:
        gold = reference.load_opening(task_id, "heldout")
        for variant in ("natural", "planted"):
            if variant == "planted" and task_id not in config.PLANTED_TASKS:
                continue
            rows.append(audit(task_id, variant, gold))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"format": "checked-reasons/posthoc/1", "study": "v3",
                               "note": "made after the held-out opening; not pre-registered; no claim",
                               "rows": rows}, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(r["task"], r["variant"], "cells", r["cells"], "wrong", r["wrong_in_base"], "witnessed", r["witnessed"],
              "wrong among them", r["witnessed_wrong"], "fixed", r["fixed"], "broken", r["broken"],
              {k: round(v, 2) for k, v in r["gain_points_by_kind"].items()})
        for k, c in r["per_kind"].items():
            print("   ", k, c)


if __name__ == "__main__":
    main()
