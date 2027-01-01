"""Post hoc, study v3: how many restaurant texts have all eight fields right, before and after Witnessed Repair.

The registered score is the share of the fields that are right. This counts the texts with no mistake at all. No model
call. Not pre-registered, no claim.

    CR_STUDY=v3 uv run python -I scripts/posthoc_cards_v3.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from checked_reasons import repair, studytask  # noqa: E402
from cr_eval import reference, score  # noqa: E402

OUT = ROOT / "results/v3/posthoc/cards.json"


def main() -> None:
    task, gold = studytask.study_task("e2e"), reference.load_opening("e2e", "heldout")
    right = {}
    for c in ("BASE", "WR"):
        cells = repair.sealed_outputs(ROOT / "results/v3/runs" / f"e2e.heldout.natural.{c}" / "outputs_heldout.jsonl")[0]
        ids = list(dict.fromkeys(k[0] for k in cells))
        right[c] = {i for i in ids if score.score_item(task, i, {f.name: cells[(i, f.name)] for f in task.fields}, gold[i]) > 1 - 1e-9}
    out = {"format": "checked-reasons/posthoc/1", "study": "v3", "note": "made after the held-out opening; not pre-registered; no claim",
           "task": "e2e", "variant": "natural", "items": len(ids), "fields": len(task.fields),
           "all_right": {"BASE": len(right["BASE"]), "WR": len(right["WR"])},
           "became_all_right": len(right["WR"] - right["BASE"]), "no_longer_all_right": len(right["BASE"] - right["WR"])}
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
