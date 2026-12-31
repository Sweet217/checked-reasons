"""Ids used by v1 or v2 (any split), per task. Only these items and gold rows may be read for reach estimates:
v3 held-out (banking77, e2e) will be drawn from items outside this set, and cord's v3 held-out is the fresh
receipts outside it, so nothing here touches v3 held-out."""
import json, os
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
def used(task):
    out = {}
    for study, f in (("v1", "data/splits.json"), ("v2", "data/splits_v2.json")):
        d = json.load(open(f"{REPO}/{f}"))
        for name, ids in d["tasks"][task]["splits"].items():
            for i in ids:
                out.setdefault(i, set()).add(f"{study}.{name}")
    return out
def rows(path, keep):
    for line in open(path):
        r = json.loads(line)
        if r["id"] in keep:
            yield r
def items(task, keep):
    return {r["id"]: r for r in rows(f"{REPO}/data/{task}/items.jsonl", keep)}
def gold(task, keep):
    return {r["id"]: r["gold"] for r in rows(f"{REPO}/reference/{task}/reference.jsonl", keep)}
