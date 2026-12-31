"""List the v3 cord held-out receipts that nearly repeat a receipt of a v1 or v2 split, from the inputs alone.

    uv run python -I scripts/neardup_v3.py            # write tasks/v3/cord_neardup.json, once
    uv run python -I scripts/neardup_v3.py --check    # recompute and compare with the file

v3's cord held-out split is every train receipt in no v1 or v2 split and with no such receipt's input
(scripts/make_splits.py), so no receipt repeats a used one exactly. Some come close: a used receipt of the same
shop and items with another total. This script lists them before any run, so the pre-registration can declare
them and a descriptive cord row can leave them out.

Reads the splits files of v1, v2 and v3 (ids only) and data/cord/items.jsonl (the receipt text); it never opens
reference/, so the list cannot depend on a gold value. A receipt's tokens are the set of its lowercased runs of
letters, digits and underscores (the evidence parts joined by spaces). The similarity of two receipts is the token
Jaccard index: shared tokens over the union. For each v3 cord held-out receipt, the nearest used receipt is the
receipt of every v1 and v2 cord split (smoke, room, folds and held-out) with the highest index, the first in the
items file on a tie. A held-out receipt is listed when that index is at least THRESHOLD (0.9).

The file records its inputs with their sha256, the threshold, the counts per band and per split of the nearest
receipt, and per listed receipt the index (rounded, with its shared and union token counts), the nearest used id
and every split that holds it. It is written once and never overwritten; --check recomputes it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from checked_reasons import config
from checked_reasons import task as task_layer

REPO = Path(__file__).resolve().parent.parent
FORMAT = "checked-reasons/near-duplicates/1"
STUDY = "v3"
TASK = "cord"
SPLIT = "heldout"
EARLIER = tuple(config.studies()[:config.studies().index(STUDY)])            # ("v1", "v2")
THRESHOLD = Fraction(9, 10)
BAND = Fraction(95, 100)                                                       # the upper band's lower edge
OUT_REL = "tasks/v3/cord_neardup.json"
WORD = re.compile(r"\w+")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path: Path, parts: Sequence[str]) -> list[dict]:
    with open(task_layer.refuse_reference(path), encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    task_layer.check_item_rows(rows, parts)
    return rows


def tokens(row: Mapping[str, Any], evidence_parts: Sequence[str]) -> frozenset[str]:
    """The set of a row's lowercased word runs over its evidence parts."""
    return frozenset(WORD.findall(" ".join(row["parts"][p] for p in evidence_parts).lower()))


def overlap(a: frozenset[str], b: frozenset[str]) -> tuple[int, int]:
    """(shared tokens, tokens in the union)."""
    return len(a & b), len(a | b)


def index_of(shared: int, union: int) -> Fraction:
    return Fraction(shared, union) if union else Fraction(0)


def nearest(t: frozenset[str], used: Sequence[tuple[str, frozenset[str]]]) -> tuple[str | None, int, int]:
    """(the id of the used receipt with the highest Jaccard index, shared, union); the first one wins a tie."""
    best: tuple[str | None, int, int] = (None, 0, 0)
    for uid, u in used:
        shared, union = overlap(t, u)
        if best[0] is None or index_of(shared, union) > index_of(best[1], best[2]):
            best = (uid, shared, union)
    return best


def used_splits(earlier_docs: Mapping[str, Mapping[str, Any]], task_id: str = TASK) -> dict[str, list[str]]:
    """Every id of every split of the task in the earlier studies' splits files, with the splits that hold it
    ("<study>.<split>", in file order)."""
    out: dict[str, list[str]] = {}
    for study, doc in earlier_docs.items():
        entry = (doc.get("tasks") or {}).get(task_id)
        if not entry:
            raise ValueError(f"{study}'s splits file has no entry for {task_id}")
        for name, ids in (entry.get("splits") or {}).items():
            for i in ids:
                out.setdefault(str(i), []).append(f"{study}.{name}")
    return out


def near_duplicates(rows: Sequence[Mapping[str, Any]], evidence_parts: Sequence[str], heldout: Sequence[str],
                    used: Mapping[str, Sequence[str]], threshold: Fraction = THRESHOLD) -> list[dict[str, Any]]:
    """The held-out ids whose nearest used receipt has a Jaccard index of at least `threshold`, sorted by id. Used
    receipts are taken in the items file's order."""
    by_id = {r["id"]: r for r in rows}
    missing = [i for i in list(heldout) + list(used) if i not in by_id]
    if missing:
        raise ValueError(f"ids not in the items file: {missing[:3]}")
    used_tokens = [(r["id"], tokens(r, evidence_parts)) for r in rows if r["id"] in used]
    out = []
    for i in sorted(heldout):
        if i in used:
            raise ValueError(f"{i} is a held-out id and a used one")
        uid, shared, union = nearest(tokens(by_id[i], evidence_parts), used_tokens)
        j = index_of(shared, union)
        if uid is not None and j >= threshold:
            out.append({"id": i, "jaccard": round(float(j), 4), "shared_tokens": shared, "union_tokens": union,
                        "nearest_id": uid, "nearest_splits": list(used[uid])})
    return out


def build(data_dir: Path, tasks_dir: Path) -> dict[str, Any]:
    """The near-duplicate list of v3's cord held-out split (inputs only)."""
    spec = json.loads((tasks_dir / f"{TASK}.json").read_text(encoding="utf-8"))
    ep = spec["evidence_parts"]
    items = data_dir / TASK / "items.jsonl"
    rows = read_rows(items, spec["parts"])
    paths = {s: data_dir / config.study_settings(s)["SPLITS_FILE"] for s in EARLIER + (STUDY,)}
    docs = {s: json.loads(p.read_text(encoding="utf-8")) for s, p in paths.items()}
    v3_doc = docs[STUDY]
    for s in EARLIER:
        rec = v3_doc.get(f"{s}_splits") or {}
        if rec.get("sha256") != sha256_file(paths[s]):
            raise ValueError(f"{paths[STUDY].name} was drawn against another {paths[s].name}")
    entry = (v3_doc.get("tasks") or {}).get(TASK) or {}
    if entry.get("items_sha256") != sha256_file(items):
        raise ValueError(f"data/{TASK}/items.jsonl is not the items file v3's splits were drawn from")
    heldout = [str(i) for i in (entry.get("splits") or {}).get(SPLIT, [])]
    if not heldout:
        raise ValueError(f"v3's splits file has no {TASK} {SPLIT} split")
    used = used_splits({s: docs[s] for s in EARLIER})
    listed = near_duplicates(rows, ep, heldout, used)
    top = sum(1 for r in listed if Fraction(r["shared_tokens"], r["union_tokens"]) >= BAND)
    by_split = Counter(s for r in listed for s in r["nearest_splits"])
    return {
        "format": FORMAT,
        "study": STUDY,
        "task": TASK,
        "split": SPLIT,
        "method": "token Jaccard index of lowercased word runs over the evidence parts, against every receipt of "
                  "every v1 and v2 split; the nearest is the highest index, the first in the items file on a tie",
        "threshold": float(THRESHOLD),
        "inputs": {"items": {"file": f"data/{TASK}/items.jsonl", "sha256": sha256_file(items)},
                   **{f"{s}_splits": {"file": f"data/{p.name}", "sha256": sha256_file(p)} for s, p in paths.items()}},
        "heldout_receipts": len(heldout),
        "used_receipts": len(used),
        "counts": {"listed": len(listed), f"at_least_{float(BAND)}": top,
                   f"from_{float(THRESHOLD)}_to_{float(BAND)}": len(listed) - top,
                   "kept": len(heldout) - len(listed),
                   "nearest_in": dict(sorted(by_split.items()))},
        "near_duplicates": listed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--tasks-dir", type=Path, default=REPO / "tasks")
    ap.add_argument("--out", type=Path, default=REPO / OUT_REL)
    ap.add_argument("--check", action="store_true", help="recompute and compare with the existing file")
    args = ap.parse_args(argv)
    v3_splits = args.data_dir / config.study_settings(STUDY)["SPLITS_FILE"]
    if not v3_splits.is_file():
        print(f"{v3_splits} does not exist: draw v3's splits first (scripts/make_splits.py --study v3)")
        return 1
    data = build(args.data_dir, args.tasks_dir)
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.check:
        same = args.out.is_file() and args.out.read_text(encoding="utf-8") == text
        print(f"{args.out}: {'reproduced exactly' if same else 'DIFFERS from a fresh computation'}")
        return 0 if same else 1
    if args.out.exists():
        same = args.out.read_text(encoding="utf-8") == text
        print(f"{args.out} exists and {'is this list' if same else 'differs from this list'}; not overwritten "
              "(the list is written once)")
        return 0 if same else 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    c = data["counts"]
    print(f"{args.out}: {c['listed']} of {data['heldout_receipts']} held-out receipts at Jaccard >= "
          f"{data['threshold']} ({c[f'at_least_{float(BAND)}']} at >= {float(BAND)}), nearest in "
          + ", ".join(f"{k} {n}" for k, n in c["nearest_in"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
