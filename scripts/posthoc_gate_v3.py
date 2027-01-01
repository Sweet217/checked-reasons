"""Post hoc, study v3: what the rewritten prompt's own values are worth on the flagged answers.

REFLECT-gate takes the rewrite's value on a flagged cell if it passes the checks, and WR's value if not. Here the two
sources are taken apart. REWRITE-ONLY is BASE with the rewrite's value on every flagged cell, passed or not, and no WR
value anywhere. No model call. Not pre-registered, no claim (notes/decisions.md, D33).

    CR_STUDY=v3 uv run python -I scripts/posthoc_gate_v3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from checked_reasons import repair, studytask  # noqa: E402
from checked_reasons.types import encode_value  # noqa: E402
from cr_eval import reference, score, stats  # noqa: E402

TASKS = ("e2e", "banking77", "cord")
OUT = ROOT / "results/v3/posthoc/gate_parts.json"


def sealed(run: str) -> dict:
    return repair.sealed_outputs(ROOT / "results/v3/runs" / run / "outputs_heldout.jsonl")[0]


def row(diff: dict[str, list[float]]) -> dict:
    flat = [x for v in diff.values() for x in v]
    mean, lo, hi = stats.stratified_bootstrap_mean(diff) if len(diff) > 1 else stats.bootstrap_mean(flat)
    return {"diff": 100 * mean, "lo": 100 * lo, "hi": 100 * hi, "better": sum(x > 1e-12 for x in flat),
            "worse": sum(x < -1e-12 for x in flat)}


def main() -> None:
    diffs: dict[str, dict[str, list[float]]] = {}
    sources: dict[str, dict] = {}
    for t in TASKS:
        task, gold = studytask.study_task(t), reference.load_opening(t, "heldout")
        base, wr = sealed(f"{t}.heldout.natural.BASE"), sealed(f"{t}.heldout.natural.WR")
        ids = list(dict.fromkeys(k[0] for k in base))
        flagged = [k for k in repair.witnessed_cells(task, [task.item(i) for i in ids], base) if k[1] in gold[k[0]]]

        def scores(o: dict) -> list[float]:
            return [score.score_item(task, i, {f.name: o[(i, f.name)] for f in task.fields}, gold[i]) for i in ids]

        only, mix, folds = [], [], []
        for fold in (1, 2):
            rewrite = sealed(f"{t}.fold{fold}.natural.REFLECT.heldout")
            gate = sealed(f"{t}.fold{fold}.natural.REFLECT-gate.heldout")
            funnel = json.loads((ROOT / "results/v3/runs" / f"{t}.fold{fold}.natural.REFLECT-gate.heldout/funnel.json").read_text())
            scored = [b for b in funnel["blocks"] if any(k[1] == b["field"] for k in flagged)]
            taken = sum(b["reflect"] for b in scored)
            assert taken + sum(b["fallback"] for b in scored) == len(flagged), (t, fold)
            only.append(scores({**base, **{k: rewrite[k] for k in flagged}}))
            mix.append(scores(gate))
            folds.append({"flagged": len(flagged), "from_rewrite": taken, "from_wr": len(flagged) - taken,
                          "rewrite_equals_base": sum(encode_value(rewrite[k]) == encode_value(base[k]) for k in flagged)})
        b, w = scores(base), scores(wr)
        half = [[(x + y) / 2 for x, y in zip(*pair)] for pair in (only, mix)]
        for name, left, right in (("REWRITE-ONLY - BASE", half[0], b), ("WR - REWRITE-ONLY", w, half[0]),
                                  ("REFLECT-gate - BASE", half[1], b)):
            diffs.setdefault(name, {})[t] = [x - y for x, y in zip(left, right)]
        sources[t] = {"folds": folds, **{c: sum(f[c] for f in folds) for c in
                                         ("flagged", "from_rewrite", "from_wr", "rewrite_equals_base")}}
    total = {c: sum(s[c] for s in sources.values()) for c in ("flagged", "from_rewrite", "from_wr", "rewrite_equals_base")}
    out = {"format": "checked-reasons/posthoc/1", "study": "v3", "note": "notes/decisions.md D33; not pre-registered; no claim",
           "sources": {**sources, "ALL": total},
           "pairs": {n: {**{t: row({t: v}) for t, v in d.items()}, "ALL": row(d)} for n, d in diffs.items()}}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["sources"]["ALL"]), *(f"{n}: {out['pairs'][n]['ALL']}" for n in out["pairs"]), sep="\n")


if __name__ == "__main__":
    main()
