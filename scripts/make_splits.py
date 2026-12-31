"""Draw the splits of every task from item metadata alone, seeded, and write the study's splits file.

    uv run python -I scripts/make_splits.py            # write data/splits.json (refuses to change an existing one)
    uv run python -I scripts/make_splits.py --check    # recompute and compare with data/splits.json
    uv run python -I scripts/make_splits.py --study v2            # write data/splits_v2.json, once
    CR_STUDY=v2 uv run python -I scripts/make_splits.py --check   # recompute v2's and compare with the file
    CR_STUDY=v3 uv run python -I scripts/make_splits.py           # write data/splits_v3.json, once
    CR_STUDY=v3 uv run python -I scripts/make_splits.py --check   # recompute v3's and compare with the file

The study is --study, else config.STUDY (CR_STUDY, default v1). v1's draw is described first, then v2's, then
v3's.

Reads only data/<task>/items.jsonl (ids, pools and, for squad2, the article and paragraph of each question); it
never opens reference/, so no split can depend on a gold value. Every task draws with its own random.Random seeded
with config.SEED (0):

* squad2: the article titles (file order) are shuffled; set A is the first 12 articles (smoke, room, folds), set B
  the other 23 (held-out). One question is drawn per paragraph, paragraphs in file order, so no two items share a
  passage. Set A's drawn questions are shuffled and dealt to smoke, room and the folds; set B's are shuffled and
  the first ones are held out.
* e2e, banking77, cord: the dev pool's ids (file order) are shuffled and dealt to smoke, room and the folds; the
  held-out pool's ids are shuffled and the first ones are held out (cord holds out all of validation and test).

A dev item whose evidence text (whitespace collapsed) is also the evidence of an item on the held-out side is
never dealt: it is dropped from the shuffled dev list before dealing, so the held-out split holds no input the dev
runs saw and the room opening shows no held-out item's gold. Dropping after the shuffle leaves every other draw as
it would be without the rule. The dropped ids are recorded (`same_input_excluded`).

Splits: smoke, room, fold1, fold2, fold3, heldout (disjoint). The file also records, per split, how many items
have evidence longer than config.WHOLE_INPUT_MAX_CHARS characters (the inputs with a second window), and for
squad2 the two article sets by their position in the source file (`article_index`).

v2 (data/splits_v2.json) draws fresh items only. It reads v1's splits file (ids only) and leaves out of its
candidates every item of a v1 split and every item whose evidence text (whitespace collapsed) is also a v1 split
item's; for squad2 the candidates are paragraphs, and a paragraph that holds a v1 item or repeats a v1 item's
passage is left out. So no v2 dev or held-out item is a v1 item or shows a v1 input. Every task draws with its own
random.Random seeded with v2's config.SPLIT_SEED (2), under v1's grouping rules:

* squad2: v1's article sets (its file's `articles`). One question is drawn per free paragraph, paragraphs in file
  order. Set A's drawn questions are shuffled and dealt to the folds, a question whose passage is also a set-B
  passage dropped first; set B's are shuffled and all held out.
* e2e, banking77: the free dev pool's ids (file order) are shuffled and dealt to the folds, a dev item whose
  evidence is also a free held-out pool item's dropped first; the free held-out pool's ids are shuffled and the
  first ones are held out.
* cord: v1 held out all of validation and test, so both sides come from the free train receipts. Their ids (file
  order) are shuffled, the first ones are held out, and the rest are dealt to the folds after dropping any receipt
  whose text is also a held-out receipt's, so identical receipts stay on one side.

v2's splits: smoke (v1's smoke split, the same ids), fold1, fold2, heldout; no room split and no fold 3. The file
records the seed, the pools, v1's splits file with its sha256, per task the candidates each exclusion removed
(`v1_exclusions`) and the ids dropped for an input shared across the two sides (`same_input_excluded`), the sizes
and the long inputs. It is written once and never overwritten; --check recomputes it.

v3 (data/splits_v3.json) runs e2e, banking77 and cord (its config.STUDY_TASKS) and draws fresh items against both
earlier studies. It reads v1's and v2's splits files (ids only) and leaves out of its candidates every item of a
v1 or v2 split and every item whose evidence text (whitespace collapsed) is also such an item's. Every task draws
with its own random.Random seeded with v3's config.SPLIT_SEED (3):

* e2e, banking77: v2's draw (draw_rows_v2) with every v1 and v2 split id as the used set, at v2's sizes.
* cord: no fresh train receipts are left for dev folds, so the folds are v2's cord folds 1 and 2, copied as they
  are (their gold is open: they are not blind). The held-out split is every train receipt in no v1 or v2 split
  and with no such receipt's input, one per distinct input (the first in file order; a later id with the same
  input is recorded in `repeated_input_excluded`), shuffled.
* effect: v1's smoke, room and fold 3 ids, in that order. Only the pilot and the planted effect check read it; it
  shares no id and no input with a v3 fold or the held-out split.

v3's splits: smoke (v1's smoke split), effect, fold1, fold2, heldout. The file records the seed, the pools, v1's
and v2's splits files with their sha256 (`v1_splits`, `v2_splits`), per task where each split comes from
(`sources`), the candidates each exclusion removed (`earlier_exclusions`), the ids dropped for an input shared
across the two sides (`same_input_excluded`), the sizes and the long inputs. It is written once and never
overwritten; --check recomputes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from checked_reasons import config
from checked_reasons import task as task_layer

REPO = Path(__file__).resolve().parent.parent
TASKS = ("squad2", "e2e", "banking77", "cord")
SPLITS = ("smoke", "room", "fold1", "fold2", "fold3", "heldout")
FOLDS = 3

# Pools: where dev splits (smoke, room, folds) and the held-out split come from. heldout None takes the whole pool.
# v1's plan.
PLAN: dict[str, dict[str, Any]] = {
    "squad2": {"dev_pool": ("dev",), "heldout_pool": ("dev",), "smoke": 10, "room": 40, "fold": 60,
               "heldout": 400, "articles_a": 12},
    "e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "smoke": 10, "room": 40, "fold": 24, "heldout": 250},
    "banking77": {"dev_pool": ("train",), "heldout_pool": ("test",), "smoke": 10, "room": 40, "fold": 60,
                  "heldout": 400},
    "cord": {"dev_pool": ("train",), "heldout_pool": ("validation", "test"), "smoke": 10, "room": 40, "fold": 24,
             "heldout": None},
}


# v2's plan: fold sizes and held-out sizes; smoke is v1's, and v2 has neither a room split nor a fold 3.
V2_FOLDS = len(config.study_settings("v2")["FOLD_SEEDS"])
V2_SPLITS = ("smoke",) + tuple(f"fold{k}" for k in range(1, V2_FOLDS + 1)) + ("heldout",)
V2_PLAN: dict[str, dict[str, Any]] = {
    "squad2": {"dev_pool": ("dev",), "heldout_pool": ("dev",), "fold": 90, "heldout": None},
    "e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 72, "heldout": 400},
    "banking77": {"dev_pool": ("train",), "heldout_pool": ("test",), "fold": 120, "heldout": 600},
    "cord": {"dev_pool": ("train",), "heldout_pool": ("train",), "fold": 72, "heldout": 400},
}


def read_rows(path: Path, parts: Sequence[str]) -> list[dict]:
    with open(task_layer.refuse_reference(path), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    task_layer.check_item_rows(rows, parts)
    return rows


def deal(ids: Sequence[str], plan: Mapping[str, Any]) -> dict[str, list[str]]:
    """Cut a shuffled dev list into smoke, room and the folds."""
    need = plan["smoke"] + plan["room"] + FOLDS * plan["fold"]
    if len(ids) < need:
        raise ValueError(f"the dev pool has {len(ids)} items, {need} are needed")
    out = {"smoke": list(ids[:plan["smoke"]])}
    at = plan["smoke"]
    out["room"] = list(ids[at:at + plan["room"]])
    at += plan["room"]
    for k in range(1, FOLDS + 1):
        out[f"fold{k}"] = list(ids[at:at + plan["fold"]])
        at += plan["fold"]
    return out


def evidence_text(row: Mapping[str, Any], evidence_parts: Sequence[str] | None = None) -> str:
    """A row's evidence parts (all parts when None), joined as the Task joins them, whitespace collapsed."""
    names = list(evidence_parts) if evidence_parts else list(row["parts"])
    return " ".join("\n\n".join(row["parts"][p] for p in names).split())


def same_input(dev_rows: Sequence[Mapping[str, Any]], held_rows: Sequence[Mapping[str, Any]],
               evidence_parts: Sequence[str] | None = None) -> set[str]:
    """Ids of dev rows whose evidence text is also the evidence of a held-out row (inputs only, no gold)."""
    held = {evidence_text(r, evidence_parts) for r in held_rows}
    return {r["id"] for r in dev_rows if evidence_text(r, evidence_parts) in held}


def draw_rows(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int,
              evidence_parts: Sequence[str] | None = None,
              excluded: set[str] | None = None) -> dict[str, list[str]]:
    """Seeded rows: dev pool shuffled and dealt, held-out pool shuffled and cut. A dev row whose evidence is also
    a held-out pool row's is dropped after the shuffle (its id is added to `excluded` when a set is passed)."""
    if set(plan["dev_pool"]) & set(plan["heldout_pool"]):
        raise ValueError("the dev and held-out pools must be different source pools")
    rng = random.Random(seed)
    dev_rows = [r for r in rows if r["split"] in plan["dev_pool"]]
    held_rows = [r for r in rows if r["split"] in plan["heldout_pool"]]
    drop = same_input(dev_rows, held_rows, evidence_parts)
    if excluded is not None:
        excluded |= drop
    dev = [r["id"] for r in dev_rows]
    held = [r["id"] for r in held_rows]
    rng.shuffle(dev)
    out = deal([i for i in dev if i not in drop], plan)
    rng.shuffle(held)
    n = plan["heldout"]
    if n is not None and len(held) < n:
        raise ValueError(f"the held-out pool has {len(held)} items, {n} are needed")
    out["heldout"] = held if n is None else held[:n]
    return out


def draw_by_article(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int,
                    evidence_parts: Sequence[str] | None = ("context",),
                    excluded: set[str] | None = None) -> tuple[dict[str, list[str]], dict[str, list[int]]]:
    """squad2: article sets A and B, one question per paragraph. A set-A question whose passage is also a set-B
    passage is dropped after the shuffle (its id is added to `excluded` when a set is passed). Returns (splits,
    article sets as source-file positions)."""
    rng = random.Random(seed)
    titles: list[str] = []
    position: dict[str, int] = {}
    for r in rows:
        t = r["meta"]["article"]
        if t not in titles:
            titles.append(t)
            position[t] = int(r["meta"]["article_index"])
    rng.shuffle(titles)
    set_a = set(titles[:plan["articles_a"]])
    paragraphs: dict[tuple[str, int], list[str]] = {}
    for r in rows:
        paragraphs.setdefault((r["meta"]["article"], int(r["meta"]["paragraph"])), []).append(r["id"])
    chosen_a, chosen_b = [], []
    for (title, _), qids in paragraphs.items():
        pick = rng.choice(qids)
        (chosen_a if title in set_a else chosen_b).append(pick)
    drop = same_input([r for r in rows if r["meta"]["article"] in set_a],
                      [r for r in rows if r["meta"]["article"] not in set_a], evidence_parts)
    if excluded is not None:
        excluded |= drop & set(chosen_a)
    rng.shuffle(chosen_a)
    out = deal([i for i in chosen_a if i not in drop], plan)
    rng.shuffle(chosen_b)
    if len(chosen_b) < plan["heldout"]:
        raise ValueError(f"article set B has {len(chosen_b)} paragraphs, {plan['heldout']} are needed")
    out["heldout"] = chosen_b[:plan["heldout"]]
    articles = {"A": [position[t] for t in titles if t in set_a], "B": [position[t] for t in titles if t not in set_a]}
    return out, articles


def check_disjoint(splits: Mapping[str, Sequence[str]]) -> None:
    seen: dict[str, str] = {}
    for name, ids in splits.items():
        for i in ids:
            if i in seen:
                raise ValueError(f"{i} is in both {seen[i]} and {name}")
            seen[i] = name


def check_no_shared_input(rows: Sequence[Mapping[str, Any]], evidence_parts: Sequence[str],
                          splits: Mapping[str, Sequence[str]]) -> None:
    """Refuse a draw in which a dev split and the held-out split hold the same evidence text."""
    text = {r["id"]: evidence_text(r, evidence_parts) for r in rows}
    held = {text[i] for i in splits.get("heldout", ())}
    for name, ids in splits.items():
        if name == "heldout":
            continue
        shared = [i for i in ids if text[i] in held]
        if shared:
            raise ValueError(f"{name} shares its input with a held-out item: {shared[:3]}")


def long_inputs(rows: Sequence[Mapping[str, Any]], evidence_parts: Sequence[str],
                splits: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    """Per split, the number of items whose evidence is longer than config.WHOLE_INPUT_MAX_CHARS (no gold read)."""
    limit = int(config.WHOLE_INPUT_MAX_CHARS)
    length = {r["id"]: len("\n\n".join(r["parts"][p] for p in evidence_parts)) for r in rows}
    out: dict[str, Any] = {"threshold_chars": limit}
    for name, ids in splits.items():
        out[name] = sum(1 for i in ids if length[i] > limit)
    return out


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_task(task_id: str, data_dir: Path, tasks_dir: Path, seed: int) -> dict[str, Any]:
    spec = json.loads((tasks_dir / f"{task_id}.json").read_text(encoding="utf-8"))
    path = data_dir / task_id / "items.jsonl"
    rows = read_rows(path, spec["parts"])
    plan = PLAN[task_id]
    entry: dict[str, Any] = {"items_sha256": sha256_file(path), "seed": seed,
                             "pools": {"dev": list(plan["dev_pool"]), "heldout": list(plan["heldout_pool"])}}
    excluded: set[str] = set()
    if task_id == "squad2":
        splits, articles = draw_by_article(rows, plan, seed, spec["evidence_parts"], excluded)
        entry["articles"] = articles
    else:
        splits = draw_rows(rows, plan, seed, spec["evidence_parts"], excluded)
    entry["same_input_excluded"] = sorted(excluded)
    check_disjoint(splits)
    check_no_shared_input(rows, spec["evidence_parts"], splits)
    entry["sizes"] = {k: len(v) for k, v in splits.items()}
    entry["splits"] = {k: splits[k] for k in SPLITS}
    entry["long_inputs"] = long_inputs(rows, spec["evidence_parts"], splits)
    return entry


def make_all(task_ids: Sequence[str], data_dir: Path, tasks_dir: Path, seed: int) -> dict[str, Any]:
    return {"seed": seed, "splits": list(SPLITS),
            "tasks": {t: make_task(t, data_dir, tasks_dir, seed) for t in task_ids}}


# --------------------------------------------------------------------------- v2: fresh items only

def deal_folds(ids: Sequence[str], fold: int, folds: int = V2_FOLDS) -> dict[str, list[str]]:
    """Cut a shuffled dev list into `folds` folds of `fold` items."""
    if len(ids) < folds * fold:
        raise ValueError(f"the dev side has {len(ids)} items, {folds * fold} are needed")
    return {f"fold{k}": list(ids[(k - 1) * fold:k * fold]) for k in range(1, folds + 1)}


def v1_ids(v1_entry: Mapping[str, Any]) -> set[str]:
    """Every id of every split of a task's v1 entry."""
    return {str(i) for ids in (v1_entry.get("splits") or {}).values() for i in ids}


def free_rows(rows: Sequence[Mapping[str, Any]], pools: Sequence[str], used: set[str],
              evidence_parts: Sequence[str]) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """(the rows of `pools` that are fresh, what each exclusion removed per pool). A row is fresh when it is in no
    v1 split (`used`) and its evidence text is no v1 split item's (inputs only, no gold)."""
    used_text = {evidence_text(r, evidence_parts) for r in rows if r["id"] in used}
    counts: dict[str, dict[str, int]] = {p: {"pool": 0, "in_v1_split": 0, "same_input_as_v1": 0, "free": 0}
                                         for p in pools}
    same: list[str] = []
    out = []
    for r in rows:
        if r["split"] not in counts:
            continue
        c = counts[r["split"]]
        c["pool"] += 1
        if r["id"] in used:
            c["in_v1_split"] += 1
        elif evidence_text(r, evidence_parts) in used_text:
            c["same_input_as_v1"] += 1
            same.append(r["id"])
        else:
            c["free"] += 1
            out.append(r)
    return out, {"unit": "item", "pools": counts, "same_input_as_v1": sorted(same)}


def draw_rows_v2(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int, used: set[str],
                 evidence_parts: Sequence[str], excluded: set[str] | None = None, folds: int = V2_FOLDS
                 ) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Two source pools (e2e, banking77): the fresh dev pool shuffled and dealt to the folds, the fresh held-out
    pool shuffled and cut. A dev row whose evidence is also a fresh held-out row's is dropped after the shuffle
    (its id is added to `excluded`). Returns (splits without smoke, the exclusions)."""
    if set(plan["dev_pool"]) & set(plan["heldout_pool"]):
        raise ValueError("the dev and held-out pools must be different source pools")
    fresh, record = free_rows(rows, tuple(plan["dev_pool"]) + tuple(plan["heldout_pool"]), used, evidence_parts)
    rng = random.Random(seed)
    dev_rows = [r for r in fresh if r["split"] in plan["dev_pool"]]
    held_rows = [r for r in fresh if r["split"] in plan["heldout_pool"]]
    drop = same_input(dev_rows, held_rows, evidence_parts)
    if excluded is not None:
        excluded |= drop
    dev = [r["id"] for r in dev_rows]
    held = [r["id"] for r in held_rows]
    rng.shuffle(dev)
    out = deal_folds([i for i in dev if i not in drop], plan["fold"], folds)
    rng.shuffle(held)
    n = plan["heldout"]
    if n is not None and len(held) < n:
        raise ValueError(f"the fresh held-out pool has {len(held)} items, {n} are needed")
    out["heldout"] = held if n is None else held[:n]
    return out, record


def draw_pool_v2(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int, used: set[str],
                 evidence_parts: Sequence[str], excluded: set[str] | None = None, folds: int = V2_FOLDS
                 ) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """One source pool for both sides (cord): the fresh ids shuffled, the first ones held out, the rest dealt to
    the folds after dropping any whose evidence is also a held-out item's (its id is added to `excluded`), so
    identical inputs stay on one side. Returns (splits without smoke, the exclusions)."""
    if tuple(plan["dev_pool"]) != tuple(plan["heldout_pool"]):
        raise ValueError("one pool for both sides: the dev and held-out pools must be the same")
    fresh, record = free_rows(rows, tuple(plan["dev_pool"]), used, evidence_parts)
    text = {r["id"]: evidence_text(r, evidence_parts) for r in fresh}
    rng = random.Random(seed)
    ids = [r["id"] for r in fresh]
    rng.shuffle(ids)
    n = plan["heldout"]
    if n is None or len(ids) < n:
        raise ValueError(f"the fresh pool has {len(ids)} items, {n} are needed for the held-out side")
    held = ids[:n]
    held_text = {text[i] for i in held}
    rest = ids[n:]
    drop = {i for i in rest if text[i] in held_text}
    if excluded is not None:
        excluded |= drop
    out = deal_folds([i for i in rest if i not in drop], plan["fold"], folds)
    out["heldout"] = held
    return out, record


def draw_squad2_v2(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int,
                   v1_entry: Mapping[str, Any], evidence_parts: Sequence[str] = ("context",),
                   excluded: set[str] | None = None, folds: int = V2_FOLDS
                   ) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """squad2: v1's article sets, one question per fresh paragraph (paragraphs in file order). A paragraph is fresh
    when it holds no v1 item and its passage is no v1 item's. Set A's questions are shuffled and dealt to the folds,
    a question whose passage is also a set-B passage dropped first (its id is added to `excluded`); set B's are
    shuffled and held out (all of them when the plan's heldout is None). Returns (splits without smoke, the
    exclusions, counted in paragraphs)."""
    sets = {"A": {int(a) for a in v1_entry["articles"]["A"]}, "B": {int(b) for b in v1_entry["articles"]["B"]}}
    used = v1_ids(v1_entry)
    text = {r["id"]: evidence_text(r, evidence_parts) for r in rows}
    used_text = {text[i] for i in used if i in text}
    paragraphs: dict[tuple[int, int], list[str]] = {}
    for r in rows:
        paragraphs.setdefault((int(r["meta"]["article_index"]), int(r["meta"]["paragraph"])), []).append(r["id"])
    side = {}
    for (article, _) in paragraphs:
        names = [k for k, v in sets.items() if article in v]
        if len(names) != 1:
            raise ValueError(f"article {article} is in {len(names)} of v1's article sets, not one")
        side[article] = names[0]
    counts = {k: {"pool": 0, "in_v1_split": 0, "same_input_as_v1": 0, "free": 0} for k in ("A", "B")}
    same: list[str] = []
    rng = random.Random(seed)
    chosen: dict[str, list[str]] = {"A": [], "B": []}
    for key, qids in paragraphs.items():
        c = counts[side[key[0]]]
        c["pool"] += 1
        if any(q in used for q in qids):
            c["in_v1_split"] += 1
            continue
        if any(text[q] in used_text for q in qids):
            c["same_input_as_v1"] += 1
            same.append(f"{key[0]}:{key[1]}")
            continue
        c["free"] += 1
        chosen[side[key[0]]].append(rng.choice(qids))
    drop = same_input([r for r in rows if side[int(r["meta"]["article_index"])] == "A"],
                      [r for r in rows if side[int(r["meta"]["article_index"])] == "B"], evidence_parts)
    drop &= set(chosen["A"])
    if excluded is not None:
        excluded |= drop
    rng.shuffle(chosen["A"])
    out = deal_folds([i for i in chosen["A"] if i not in drop], plan["fold"], folds)
    rng.shuffle(chosen["B"])
    n = plan["heldout"]
    if n is not None and len(chosen["B"]) < n:
        raise ValueError(f"article set B has {len(chosen['B'])} fresh paragraphs, {n} are needed")
    out["heldout"] = chosen["B"] if n is None else chosen["B"][:n]
    record = {"unit": "paragraph", "pools": {f"set {k}": v for k, v in counts.items()},
              "same_input_as_v1": same}
    return out, record


def check_fresh(rows: Sequence[Mapping[str, Any]], evidence_parts: Sequence[str],
                splits: Mapping[str, Sequence[str]], v1_entry: Mapping[str, Any]) -> None:
    """Refuse a v2 draw whose dev or held-out splits hold a v1 split item or a v1 split item's input (smoke is
    v1's by design)."""
    used = v1_ids(v1_entry)
    text = {r["id"]: evidence_text(r, evidence_parts) for r in rows}
    used_text = {text[i] for i in used if i in text}
    for name, ids in splits.items():
        if name == "smoke":
            continue
        again = [i for i in ids if i in used]
        if again:
            raise ValueError(f"{name} holds v1 split items: {again[:3]}")
        shared = [i for i in ids if text[i] in used_text]
        if shared:
            raise ValueError(f"{name} shares its input with a v1 split item: {shared[:3]}")


def make_task_v2(task_id: str, data_dir: Path, tasks_dir: Path, seed: int, v1_doc: Mapping[str, Any]
                 ) -> dict[str, Any]:
    spec = json.loads((tasks_dir / f"{task_id}.json").read_text(encoding="utf-8"))
    path = data_dir / task_id / "items.jsonl"
    rows = read_rows(path, spec["parts"])
    v1_entry = (v1_doc.get("tasks") or {}).get(task_id)
    if not v1_entry:
        raise ValueError(f"v1's splits file has no entry for {task_id}")
    digest = sha256_file(path)
    if digest != v1_entry.get("items_sha256"):
        raise ValueError(f"data/{task_id}/items.jsonl is not the items file v1's splits were drawn from")
    plan = V2_PLAN[task_id]
    ep = spec["evidence_parts"]
    entry: dict[str, Any] = {"items_sha256": digest, "seed": seed,
                             "pools": {"dev": list(plan["dev_pool"]), "heldout": list(plan["heldout_pool"])}}
    excluded: set[str] = set()
    if task_id == "squad2":
        splits, record = draw_squad2_v2(rows, plan, seed, v1_entry, ep, excluded)
        entry["articles"] = {k: list(v) for k, v in v1_entry["articles"].items()}
    elif tuple(plan["dev_pool"]) == tuple(plan["heldout_pool"]):
        splits, record = draw_pool_v2(rows, plan, seed, v1_ids(v1_entry), ep, excluded)
    else:
        splits, record = draw_rows_v2(rows, plan, seed, v1_ids(v1_entry), ep, excluded)
    splits = {"smoke": [str(i) for i in v1_entry["splits"]["smoke"]], **splits}
    entry["v1_exclusions"] = record
    entry["same_input_excluded"] = sorted(excluded)
    check_disjoint(splits)
    check_no_shared_input(rows, ep, splits)
    check_fresh(rows, ep, splits, v1_entry)
    ordered = {k: splits[k] for k in V2_SPLITS}
    entry["sizes"] = {k: len(v) for k, v in ordered.items()}
    entry["splits"] = ordered
    entry["long_inputs"] = long_inputs(rows, ep, ordered)
    return entry


def make_all_v2(task_ids: Sequence[str], data_dir: Path, tasks_dir: Path, seed: int,
                v1_path: Path) -> dict[str, Any]:
    v1_doc = json.loads(Path(v1_path).read_text(encoding="utf-8"))
    return {"study": "v2", "seed": seed, "splits": list(V2_SPLITS),
            "v1_splits": {"file": f"data/{Path(v1_path).name}", "sha256": sha256_file(Path(v1_path))},
            "tasks": {t: make_task_v2(t, data_dir, tasks_dir, seed, v1_doc) for t in task_ids}}


def _print_sizes(data: Mapping[str, Any], names: Sequence[str]) -> None:
    for t, e in data["tasks"].items():
        print(f"{t}: " + ", ".join(f"{k} {n}" for k, n in e["sizes"].items())
              + f"; evidence over {e['long_inputs']['threshold_chars']} characters: "
              + ", ".join(f"{k} {e['long_inputs'][k]}" for k in names))
        rec = e.get("v1_exclusions")
        if rec:
            for pool, c in rec["pools"].items():
                print(f"  {pool} ({rec['unit']}s): {c['pool']} in the pool, {c['in_v1_split']} in a v1 split, "
                      f"{c['same_input_as_v1']} with a v1 item's input, {c['free']} fresh")
            print(f"  dropped for an input on the other side: {len(e['same_input_excluded'])}")


def main_v2(args: argparse.Namespace) -> int:
    """v2's splits file: written once, never overwritten; --check recomputes and compares."""
    st = config.study_settings("v2")
    out_path = args.data_dir / st["SPLITS_FILE"]
    v1_path = args.data_dir / config.study_settings("v1")["SPLITS_FILE"]
    if args.force:
        print("v2's splits file is written once: --force is refused (it never overwrites)")
        return 2
    if not v1_path.is_file():
        print(f"{v1_path} does not exist: v2 draws only items that are in no v1 split")
        return 1
    data = make_all_v2(args.tasks, args.data_dir, args.tasks_dir, int(st["SPLIT_SEED"]), v1_path)
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if not out_path.exists():
            print(f"{out_path}: does not exist")
            return 1
        if sorted(args.tasks) == sorted(TASKS):
            same = out_path.read_text(encoding="utf-8") == text
        else:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            same = ({k: v for k, v in old.items() if k != "tasks"} == {k: v for k, v in data.items() if k != "tasks"}
                    and all((old.get("tasks") or {}).get(t) == data["tasks"][t] for t in args.tasks))
        print(f"{out_path}: {'reproduced exactly' if same else 'DIFFERS from a fresh draw'}")
        return 0 if same else 1
    if out_path.exists():
        same = out_path.read_text(encoding="utf-8") == text
        print(f"{out_path} exists and {'is this draw' if same else 'differs from this draw'}; not overwritten "
              "(v2's splits are written once)")
        return 0 if same else 1
    if sorted(args.tasks) != sorted(TASKS):
        print("v2's splits file is written once, for every task: run it without --tasks")
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    _print_sizes(data, V2_SPLITS)
    return 0


# --------------------------------------------------------------------------- v3: fresh against v1 and v2

V3_STUDY = "v3"
V3_EARLIER = tuple(config.studies()[:config.studies().index(V3_STUDY)])       # ("v1", "v2")
V3_TASKS = tuple(config.study_settings(V3_STUDY)["STUDY_TASKS"])
V3_FOLDS = len(config.study_settings(V3_STUDY)["FOLD_SEEDS"])
V3_SPLITS = ("smoke", "effect") + tuple(f"fold{k}" for k in range(1, V3_FOLDS + 1)) + ("heldout",)
EFFECT_FROM = ("smoke", "room", "fold3")          # v1's splits that make the effect split, in this order
NOT_FRESH = ("smoke", "effect")                   # v1's ids by design
# v3's plan: v2's sizes; cord's folds are copied from v2's file and its held-out split takes every fresh receipt.
V3_PLAN: dict[str, dict[str, Any]] = {
    "e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "fold": 72, "heldout": 400},
    "banking77": {"dev_pool": ("train",), "heldout_pool": ("test",), "fold": 120, "heldout": 600},
    "cord": {"dev_pool": ("train",), "heldout_pool": ("train",), "folds_from": "v2", "heldout": None},
}


def free_rows_v3(rows: Sequence[Mapping[str, Any]], pools: Sequence[str], used_by: Mapping[str, set[str]],
                 evidence_parts: Sequence[str]) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """(the rows of `pools` that are fresh, what each exclusion removed per pool). A row is fresh when it is in no
    split of an earlier study (`used_by`: study to ids) and its evidence text is no such item's (inputs only, no
    gold). A row can be in a split of both earlier studies (the smoke split), so the per-study counts may overlap;
    pool = in_an_earlier_split + same_input_as_earlier + free."""
    used = set().union(*used_by.values()) if used_by else set()
    used_text = {evidence_text(r, evidence_parts) for r in rows if r["id"] in used}
    keys = ["pool"] + [f"in_{s}_split" for s in used_by] + ["in_an_earlier_split", "same_input_as_earlier", "free"]
    counts: dict[str, dict[str, int]] = {p: dict.fromkeys(keys, 0) for p in dict.fromkeys(pools)}
    same: list[str] = []
    out = []
    for r in rows:
        if r["split"] not in counts:
            continue
        c = counts[r["split"]]
        c["pool"] += 1
        for s, ids in used_by.items():
            c[f"in_{s}_split"] += int(r["id"] in ids)
        if r["id"] in used:
            c["in_an_earlier_split"] += 1
        elif evidence_text(r, evidence_parts) in used_text:
            c["same_input_as_earlier"] += 1
            same.append(r["id"])
        else:
            c["free"] += 1
            out.append(r)
    return out, {"unit": "item", "studies": list(used_by), "pools": counts, "same_input_as_earlier": sorted(same)}


def draw_rows_v3(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int,
                 used_by: Mapping[str, set[str]], evidence_parts: Sequence[str], excluded: set[str] | None = None,
                 folds: int = V3_FOLDS) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Two source pools (e2e, banking77): v2's draw (draw_rows_v2) with every id of every earlier study's split as
    the used set, so the rules are v2's. Returns (splits without smoke and effect, the exclusions per earlier
    study)."""
    used = set().union(*used_by.values()) if used_by else set()
    splits, _ = draw_rows_v2(rows, plan, seed, used, evidence_parts, excluded, folds)
    _, record = free_rows_v3(rows, tuple(plan["dev_pool"]) + tuple(plan["heldout_pool"]), used_by, evidence_parts)
    return splits, record


def draw_cord_v3(rows: Sequence[Mapping[str, Any]], plan: Mapping[str, Any], seed: int,
                 used_by: Mapping[str, set[str]], evidence_parts: Sequence[str], folds_entry: Mapping[str, Any],
                 folds: int = V3_FOLDS) -> tuple[dict[str, list[str]], dict[str, Any], list[str]]:
    """One source pool (cord): the folds are those of an earlier study's entry (`folds_entry`, v2's), as they are;
    the held-out split is every fresh row of the pool, one per distinct evidence text (the first in file order),
    shuffled, and cut to the plan's heldout when it is not None. Returns (splits without smoke and effect, the
    exclusions, the ids left out for repeating a kept row's input)."""
    if tuple(plan["dev_pool"]) != tuple(plan["heldout_pool"]):
        raise ValueError("one pool for both sides: the dev and held-out pools must be the same")
    fresh, record = free_rows_v3(rows, tuple(plan["dev_pool"]), used_by, evidence_parts)
    seen: set[str] = set()
    held: list[str] = []
    repeated: list[str] = []
    for r in fresh:
        t = evidence_text(r, evidence_parts)
        if t in seen:
            repeated.append(r["id"])
            continue
        seen.add(t)
        held.append(r["id"])
    rng = random.Random(seed)
    rng.shuffle(held)
    n = plan["heldout"]
    if n is not None:
        if len(held) < n:
            raise ValueError(f"the fresh pool has {len(held)} distinct inputs, {n} are needed for the held-out side")
        held = held[:n]
    src = folds_entry.get("splits") or {}
    missing = [f"fold{k}" for k in range(1, folds + 1) if f"fold{k}" not in src]
    if missing:
        raise ValueError(f"the folds' source has no {', '.join(missing)}")
    out = {f"fold{k}": [str(i) for i in src[f"fold{k}"]] for k in range(1, folds + 1)}
    out["heldout"] = held
    return out, record, sorted(repeated)


def draw_effect_v3(v1_entry: Mapping[str, Any]) -> list[str]:
    """The effect split: v1's smoke, room and fold 3 ids, in that order. No v2 fold or held-out split holds a v1 id,
    and no v3 one does, so the pilot and the planted effect check, which read only this split, never see a v3 dev
    or held-out item."""
    splits = v1_entry.get("splits") or {}
    missing = [k for k in EFFECT_FROM if k not in splits]
    if missing:
        raise ValueError(f"v1's entry has no {', '.join(missing)} split")
    out = [str(i) for k in EFFECT_FROM for i in splits[k]]
    if len(set(out)) != len(out):
        raise ValueError("v1's smoke, room and fold 3 splits overlap")
    return out


def check_fresh_v3(rows: Sequence[Mapping[str, Any]], evidence_parts: Sequence[str],
                   splits: Mapping[str, Sequence[str]], earlier: Mapping[str, Mapping[str, Any]],
                   copied: Mapping[str, str] | None = None) -> None:
    """Refuse a v3 draw whose folds or held-out split hold an item of an earlier study's split (`earlier`: study to
    its task entry) or such an item's input. smoke and effect are v1's by design; a split copied from an earlier
    study (`copied`: split to study, cord's folds from v2) is checked against the other earlier studies."""
    copied = dict(copied or {})
    text = {r["id"]: evidence_text(r, evidence_parts) for r in rows}
    for study, entry in earlier.items():
        used = v1_ids(entry)
        used_text = {text[i] for i in used if i in text}
        for name, ids in splits.items():
            if name in NOT_FRESH or copied.get(name) == study:
                continue
            again = [i for i in ids if i in used]
            if again:
                raise ValueError(f"{name} holds {study} split items: {again[:3]}")
            shared = [i for i in ids if text[i] in used_text]
            if shared:
                raise ValueError(f"{name} shares its input with a {study} split item: {shared[:3]}")


def check_effect_apart(rows: Sequence[Mapping[str, Any]], evidence_parts: Sequence[str],
                       splits: Mapping[str, Sequence[str]]) -> None:
    """Refuse a v3 draw whose effect split shares an id or an input with a fold or the held-out split."""
    text = {r["id"]: evidence_text(r, evidence_parts) for r in rows}
    effect = set(splits.get("effect", ()))
    effect_text = {text[i] for i in effect}
    for name, ids in splits.items():
        if name in NOT_FRESH:
            continue
        again = [i for i in ids if i in effect]
        if again:
            raise ValueError(f"{name} holds effect items: {again[:3]}")
        shared = [i for i in ids if text[i] in effect_text]
        if shared:
            raise ValueError(f"{name} shares its input with an effect item: {shared[:3]}")


def make_task_v3(task_id: str, data_dir: Path, tasks_dir: Path, seed: int,
                 earlier_docs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    spec = json.loads((tasks_dir / f"{task_id}.json").read_text(encoding="utf-8"))
    path = data_dir / task_id / "items.jsonl"
    rows = read_rows(path, spec["parts"])
    entries: dict[str, Mapping[str, Any]] = {}
    for study, doc in earlier_docs.items():
        e = (doc.get("tasks") or {}).get(task_id)
        if not e:
            raise ValueError(f"{study}'s splits file has no entry for {task_id}")
        entries[study] = e
    digest = sha256_file(path)
    for study, e in entries.items():
        if digest != e.get("items_sha256"):
            raise ValueError(f"data/{task_id}/items.jsonl is not the items file {study}'s splits were drawn from")
    plan = V3_PLAN[task_id]
    ep = spec["evidence_parts"]
    used_by = {study: v1_ids(e) for study, e in entries.items()}
    entry: dict[str, Any] = {"items_sha256": digest, "seed": seed,
                             "pools": {"dev": list(plan["dev_pool"]), "heldout": list(plan["heldout_pool"])}}
    excluded: set[str] = set()
    repeated: list[str] | None = None
    copied: dict[str, str] = {}
    if plan.get("folds_from"):
        src = plan["folds_from"]
        drawn, record, repeated = draw_cord_v3(rows, plan, seed, used_by, ep, entries[src])
        copied = {f"fold{k}": src for k in range(1, V3_FOLDS + 1)}
    else:
        drawn, record = draw_rows_v3(rows, plan, seed, used_by, ep, excluded)
    v1_entry = entries["v1"]
    splits = {"smoke": [str(i) for i in v1_entry["splits"]["smoke"]], "effect": draw_effect_v3(v1_entry), **drawn}
    sources = {"smoke": ["v1.smoke"], "effect": [f"v1.{k}" for k in EFFECT_FROM],
               **{k: ([f"{copied[k]}.{k}"] if k in copied else ["fresh"]) for k in drawn}}
    entry["sources"] = {k: sources[k] for k in V3_SPLITS}
    entry["earlier_exclusions"] = record
    entry["same_input_excluded"] = sorted(excluded)
    if repeated is not None:
        entry["repeated_input_excluded"] = repeated
    check_disjoint({k: v for k, v in splits.items() if k != "effect"})       # effect holds the smoke ids
    check_effect_apart(rows, ep, splits)
    check_no_shared_input(rows, ep, splits)
    check_fresh_v3(rows, ep, splits, entries, copied)
    ordered = {k: splits[k] for k in V3_SPLITS}
    entry["sizes"] = {k: len(v) for k, v in ordered.items()}
    entry["splits"] = ordered
    entry["long_inputs"] = long_inputs(rows, ep, ordered)
    return entry


def make_all_v3(task_ids: Sequence[str], data_dir: Path, tasks_dir: Path, seed: int,
                earlier_paths: Mapping[str, Path]) -> dict[str, Any]:
    """v3's splits document. `earlier_paths`: study to its splits file, in study order. A splits file that records
    another earlier one (v2's records v1's) must name that file's present sha256."""
    docs = {s: json.loads(Path(p).read_text(encoding="utf-8")) for s, p in earlier_paths.items()}
    for s, doc in docs.items():
        for t, p in earlier_paths.items():
            rec = doc.get(f"{t}_splits")
            if rec is not None and rec.get("sha256") != sha256_file(Path(p)):
                raise ValueError(f"{s}'s splits file was drawn against another {Path(p).name}")
    out: dict[str, Any] = {"study": V3_STUDY, "seed": seed, "splits": list(V3_SPLITS)}
    for s, p in earlier_paths.items():
        out[f"{s}_splits"] = {"file": f"data/{Path(p).name}", "sha256": sha256_file(Path(p))}
    out["tasks"] = {t: make_task_v3(t, data_dir, tasks_dir, seed, docs) for t in task_ids}
    return out


def _print_sizes_v3(data: Mapping[str, Any]) -> None:
    for t, e in data["tasks"].items():
        print(f"{t}: " + ", ".join(f"{k} {n}" for k, n in e["sizes"].items())
              + f"; evidence over {e['long_inputs']['threshold_chars']} characters: "
              + ", ".join(f"{k} {e['long_inputs'][k]}" for k in V3_SPLITS))
        rec = e["earlier_exclusions"]
        who = " or ".join(rec["studies"])
        for pool, c in rec["pools"].items():
            print(f"  {pool} ({rec['unit']}s): {c['pool']} in the pool, {c['in_an_earlier_split']} in a {who} split, "
                  f"{c['same_input_as_earlier']} with such an item's input, {c['free']} fresh")
        print(f"  dropped for an input on the other side: {len(e['same_input_excluded'])}")
        if "repeated_input_excluded" in e:
            print(f"  dropped for repeating a kept item's input: {len(e['repeated_input_excluded'])}")
        print("  sources: " + "; ".join(f"{k} {', '.join(v)}" for k, v in e["sources"].items()))


def main_v3(args: argparse.Namespace) -> int:
    """v3's splits file: written once, never overwritten; --check recomputes and compares."""
    st = config.study_settings(V3_STUDY)
    out_path = args.data_dir / st["SPLITS_FILE"]
    earlier = {s: args.data_dir / config.study_settings(s)["SPLITS_FILE"] for s in V3_EARLIER}
    if args.force:
        print("v3's splits file is written once: --force is refused (it never overwrites)")
        return 2
    unknown = [t for t in args.tasks if t not in V3_PLAN]
    if unknown:
        print(f"v3 has no split plan for {', '.join(unknown)} (its tasks: {', '.join(V3_TASKS)})")
        return 2
    missing = [p for p in earlier.values() if not p.is_file()]
    if missing:
        print(f"{missing[0]} does not exist: v3 draws only items that are in no {' or '.join(V3_EARLIER)} split")
        return 1
    data = make_all_v3(args.tasks, args.data_dir, args.tasks_dir, int(st["SPLIT_SEED"]), earlier)
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        if not out_path.exists():
            print(f"{out_path}: does not exist")
            return 1
        if sorted(args.tasks) == sorted(V3_TASKS):
            same = out_path.read_text(encoding="utf-8") == text
        else:
            old = json.loads(out_path.read_text(encoding="utf-8"))
            same = ({k: v for k, v in old.items() if k != "tasks"} == {k: v for k, v in data.items() if k != "tasks"}
                    and all((old.get("tasks") or {}).get(t) == data["tasks"][t] for t in args.tasks))
        print(f"{out_path}: {'reproduced exactly' if same else 'DIFFERS from a fresh draw'}")
        return 0 if same else 1
    if out_path.exists():
        same = out_path.read_text(encoding="utf-8") == text
        print(f"{out_path} exists and {'is this draw' if same else 'differs from this draw'}; not overwritten "
              "(v3's splits are written once)")
        return 0 if same else 1
    if sorted(args.tasks) != sorted(V3_TASKS):
        print("v3's splits file is written once, for every task of the study: run it without --tasks")
        return 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    _print_sizes_v3(data)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", choices=config.studies(), default=None,
                    help="the study whose splits file to draw (default: config.STUDY, from CR_STUDY)")
    ap.add_argument("--tasks", nargs="*", default=None, help="default: every task of the study")
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--tasks-dir", type=Path, default=REPO / "tasks")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the existing file")
    ap.add_argument("--force", action="store_true", help="v1: overwrite an existing, different file (v2 and v3 refuse)")
    args = ap.parse_args(argv)
    study = args.study or config.STUDY
    if args.tasks is None:
        args.tasks = list(V3_TASKS if study == V3_STUDY else TASKS)
    if study == "v2":
        return main_v2(args)
    if study == V3_STUDY:
        return main_v3(args)
    out_path = args.data_dir / config.study_settings("v1")["SPLITS_FILE"]
    data = make_all(args.tasks, args.data_dir, args.tasks_dir, int(config.SEED))
    if out_path.exists():                     # a subset of tasks keeps the other tasks' entries as they are
        old = json.loads(out_path.read_text(encoding="utf-8"))
        merged = dict(old.get("tasks") or {})
        merged.update(data["tasks"])
        data["tasks"] = {t: merged[t] for t in TASKS if t in merged} | {
            t: v for t, v in merged.items() if t not in TASKS}
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        same = out_path.exists() and out_path.read_text(encoding="utf-8") == text
        print(f"{out_path}: {'reproduced exactly' if same else 'DIFFERS from a fresh draw'}")
        return 0 if same else 1
    if out_path.exists() and out_path.read_text(encoding="utf-8") != text and not args.force:
        print(f"{out_path} exists and differs from this draw; not overwritten (splits are frozen at F1)")
        return 1
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    _print_sizes(data, SPLITS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
