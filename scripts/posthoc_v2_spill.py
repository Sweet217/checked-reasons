"""What one rule added to the prompt did to every answer, study v2 (banking77, natural prompt, held-out items).

    CR_STUDY=v2 uv run --offline python -I scripts/posthoc_v2_spill.py

Both main CR runs of v2 on this prompt kept the same rule ("Answer with exactly one of these values, copied exactly:"
and the 77 labels), so they end in one prompt. This compares its held-out answers with BASE's. No model call.
Post hoc and descriptive. Writes results/v2/posthoc/rule_spill.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, critic, repair, studytask  # noqa: E402
from checked_reasons.types import encode_value  # noqa: E402
from cr_eval import reference, score  # noqa: E402

RUNS = ROOT / "results" / "v2" / "runs"
FIELD = "intent"


def main() -> None:
    if config.STUDY != "v2":
        raise SystemExit("run with CR_STUDY=v2")
    task, gold = studytask.study_task("banking77"), reference.load_opening("banking77", "heldout")
    runs = {"base": "banking77.heldout.natural.BASE", "rule": "banking77.fold1.natural.CR.heldout", "rule_fold2": "banking77.fold2.natural.CR.heldout",
            "placebo": "banking77.heldout.natural.PLACEBO"}
    out = {k: repair.sealed_outputs(RUNS / v / "outputs_heldout.jsonl")[0] for k, v in runs.items() if (RUNS / v).exists()}
    ids = list(dict.fromkeys(k[0] for k in out["base"]))
    right = {k: {i: bool(score.cell_right(task, FIELD, o[(i, FIELD)], gold[i])) for i in ids} for k, o in out.items()}

    def off_list(value) -> bool:
        c = critic.code_checks(task, task.item(ids[0]), task.field(FIELD), value)
        return c is not None and c.verdict == "not_in_vocabulary"
    target = {i for i in ids if off_list(out["base"][(i, FIELD)])}

    def against_base(k: str) -> dict:
        changed = {i for i in ids if encode_value(out[k][(i, FIELD)]) != encode_value(out["base"][(i, FIELD)])}
        better = {i for i in ids if right[k][i] and not right["base"][i]}
        worse = {i for i in ids if right["base"][i] and not right[k][i]}
        return {"changed": len(changed), "changed_targets": len(changed & target), "changed_not_targets": len(changed - target),
                "better": len(better), "better_targets": len(better & target), "worse": len(worse), "worse_targets": len(worse & target)}
    result = {"format": "checked-reasons/posthoc/1", "study": "v2", "note": "descriptive; made after the opening", "items": len(ids),
              "off_list_in_base": len(target), "same_prompt_both_folds": out["rule"] == out["rule_fold2"],
              **{k: against_base(k) for k in out if k not in ("base", "rule_fold2")}}
    path = ROOT / "results" / "v2" / "posthoc" / "rule_spill.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
