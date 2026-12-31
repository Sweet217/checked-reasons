"""Predictions for v3's families P, R and S from v2 held-out records (opened). Read only; no call; no write.

WR: repair.apply_plan on v2's sealed held-out BASE outputs. A re-ask answers BASE's own value, except banking77
intent under the not_in_vocabulary template rule, which answers v2's fold-1 CR held-out value (that run's final
prompt is v0 plus that template line). REFLECT: v2's REFLECT held-out runs of folds 1 and 2. REFLECT-gate:
repair.apply_source. Scores: cr_eval.score.score_item against v2's opened held-out gold of exactly those ids.
"""
import json, re, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from checked_reasons import apply, config, repair  # noqa: E402
from checked_reasons.task import JsonTask  # noqa: E402
from cr_eval import score  # noqa: E402

base_dir = Path(config.REFERENCE_DIR).parent
for name, value in config.study_settings("v3", base_dir).items():
    setattr(config, name, value)
RUNS = REPO / "results" / "v2" / "runs"
_ID = re.compile(r'^\{"id": "([^"]+)"')


def gold_of(tid, ids):
    splits = json.loads((REPO / "data" / "splits_v2.json").read_text())["tasks"][tid]["splits"]
    assert ids <= set(splits["heldout"])
    out = {}
    with open(REPO / "reference" / tid / "reference.jsonl", encoding="utf-8") as fh:
        for line in fh:
            m = _ID.match(line)
            if m and m.group(1) in ids:
                out[m.group(1)] = json.loads(line)["gold"]
    assert set(out) == ids
    return out


def item_scores(t, items, outs, gold):
    return {it.id: score.score_item(t, it.id, {f.name: outs[(it.id, f.name)] for f in t.fields}, gold[it.id])
            for it in items}


def diff(a, b):
    ids = sorted(a)
    d = [a[i] - b[i] for i in ids]
    return 100 * sum(d) / len(d), sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d), len(d)


res = {}
for tid in ("e2e", "banking77", "cord"):
    t = JsonTask.load(tid, tasks_dir=REPO / "tasks", data_dir=REPO / "data")
    for variant in ("natural", "planted"):
        base, _ = repair.sealed_outputs(RUNS / f"{tid}.heldout.{variant}.BASE" / "outputs_heldout.jsonl")
        proxy = None
        if tid == "banking77":
            proxy, _ = repair.sealed_outputs(RUNS / f"banking77.fold1.{variant}.CR.heldout" / "outputs_heldout.jsonl")

        def reask(task_obj, version, items, *, fields=None, experiment="", _p=proxy, _b=base):
            src = _p if (_p is not None and version.rule_id == "not_in_vocabulary-label-01") else _b
            return {(i.id, f.name): src[(i.id, f.name)] for i in items for f in task_obj.fields}, {}

        apply.run_version = reask
        ids = list(dict.fromkeys(k[0] for k in base))
        items = [t.item(i) for i in ids]
        wr = repair.apply_plan(t, items, variant, base, experiment="predict/heldout").outputs
        gold = gold_of(tid, set(ids))
        sb = item_scores(t, items, base, gold)
        sw = item_scores(t, items, wr, gold)
        row = {"WR_BASE": diff(sw, sb), "folds": {}}
        pooled_r, pooled_g = {i: 0.0 for i in ids}, {i: 0.0 for i in ids}
        for fold in ("1", "2"):
            ref, _ = repair.sealed_outputs(RUNS / f"{tid}.fold{fold}.{variant}.REFLECT.heldout" / "outputs_heldout.jsonl")
            gate = repair.apply_source(t, items, base, wr, ref)
            sr = item_scores(t, items, ref, gold)
            sg = item_scores(t, items, gate.outputs, gold)
            took = sum(1 for c in gate.cells if c["outcome"] == "reflect")
            row["folds"][fold] = {"WR_REFLECT": diff(sw, sr), "WR_REFLECTGATE": diff(sw, sg),
                                  "REFLECTGATE_BASE": diff(sg, sb), "REFLECT_BASE": diff(sr, sb),
                                  "gate_from_reflect": took, "gate_cells": len(gate.cells)}
            for i in ids:
                pooled_r[i] += (sw[i] - sr[i]) / 2
                pooled_g[i] += (sw[i] - sg[i]) / 2
        z = {i: 0.0 for i in ids}
        row["WR_REFLECT_pooled"] = diff(pooled_r, z)
        row["WR_REFLECTGATE_pooled"] = diff(pooled_g, z)
        res[f"{tid}.{variant}"] = row
        print(tid, variant, json.dumps(row))
json.dump(res, open(Path(__file__).with_suffix(".json"), "w"), indent=1)
