"""Draw the splits of every task from item metadata alone, seeded, and write data/splits.json.

    uv run python -I scripts/make_splits.py            # write data/splits.json (refuses to change an existing one)
    uv run python -I scripts/make_splits.py --check    # recompute and compare with data/splits.json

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
PLAN: dict[str, dict[str, Any]] = {
    "squad2": {"dev_pool": ("dev",), "heldout_pool": ("dev",), "smoke": 10, "room": 40, "fold": 60,
               "heldout": 400, "articles_a": 12},
    "e2e": {"dev_pool": ("devel",), "heldout_pool": ("test",), "smoke": 10, "room": 40, "fold": 24, "heldout": 250},
    "banking77": {"dev_pool": ("train",), "heldout_pool": ("test",), "smoke": 10, "room": 40, "fold": 60,
                  "heldout": 400},
    "cord": {"dev_pool": ("train",), "heldout_pool": ("validation", "test"), "smoke": 10, "room": 40, "fold": 24,
             "heldout": None},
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", nargs="*", default=list(TASKS))
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--tasks-dir", type=Path, default=REPO / "tasks")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the existing file")
    ap.add_argument("--force", action="store_true", help="overwrite an existing, different file")
    args = ap.parse_args(argv)
    out_path = args.data_dir / "splits.json"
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
    for t, e in data["tasks"].items():
        print(f"{t}: " + ", ".join(f"{k} {n}" for k, n in e["sizes"].items())
              + f"; evidence over {e['long_inputs']['threshold_chars']} characters: "
              + ", ".join(f"{k} {e['long_inputs'][k]}" for k in SPLITS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
