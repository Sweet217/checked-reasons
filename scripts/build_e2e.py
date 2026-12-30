"""Build the e2e items and reference from the cleaned E2E files (D2, D3).

    uv run python -I scripts/build_e2e.py --raw raw/e2e/devel/devel-fixed.no-ol.csv raw/e2e/test/test-fixed.csv

Items (data/e2e/items.jsonl): one row per text, id "<pool>-NNNN" (pool "devel" or "test", NNNN the row in the
file), parts = the human-written text (the `ref` column) only. Reference (reference/e2e/reference.jsonl): the
cleaned meaning representation (the `mr` column) parsed into the eight fields, each as the list of values the record
gives it (empty when the record does not set it; the cleaned records sometimes give one attribute two values, as in
"eatType[coffee shop], eatType[restaurant]", and both are kept in order). The `orig_mr` and `fixed` columns are not
used.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from checked_reasons import task as task_layer

REPO = Path(__file__).resolve().parent.parent
TASK = "e2e"
RAW = (REPO / "raw" / "e2e" / "devel" / "devel-fixed.no-ol.csv", REPO / "raw" / "e2e" / "test" / "test-fixed.csv")
POOLS = ("devel", "test")
EXPECTED_ROWS = {"devel": 4_299, "test": 4_693}
COLUMNS = ("mr", "ref", "fixed", "orig_mr")

# Attribute names of the meaning representation, mapped to the spec's field names.
ATTRIBUTES = {
    "name": "name", "eatType": "eatType", "food": "food", "priceRange": "priceRange",
    "customer rating": "customerRating", "area": "area", "familyFriendly": "familyFriendly", "near": "near",
}
_PAIR = re.compile(r"\s*([^\[\],]+?)\s*\[([^\]]*)\]\s*(?:,|$)")


def parse_mr(mr: str) -> dict[str, list[str]]:
    """The eight fields of one meaning representation ("name[X], eatType[pub], ..."), each as the list of its
    values in order (an attribute given twice keeps both values, once each); refuses anything else."""
    out: dict[str, list[str]] = {f: [] for f in ATTRIBUTES.values()}
    pos = 0
    text = mr.strip()
    while pos < len(text):
        m = _PAIR.match(text, pos)
        if not m or m.end() == pos:
            raise ValueError(f"cannot read the record {mr!r} at position {pos}")
        attr, value = m.group(1).strip(), m.group(2).strip()
        if attr not in ATTRIBUTES:
            raise ValueError(f"unknown attribute {attr!r} in {mr!r}")
        if not value:
            raise ValueError(f"attribute {attr!r} without a value in {mr!r}")
        if value not in out[ATTRIBUTES[attr]]:
            out[ATTRIBUTES[attr]].append(value)
        pos = m.end()
    return out


def build_pool(pool: str, rows: list[dict]) -> tuple[list[dict], list[dict]]:
    items, reference = [], []
    for i, row in enumerate(rows):
        item_id = f"{pool}-{i:04d}"
        items.append({"id": item_id, "split": pool, "parts": {"text": row["ref"].strip()}})
        reference.append({"id": item_id, "gold": parse_mr(row["mr"])})
    return items, reference


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, found {reader.fieldnames}")
        return list(reader)


def build(tables: dict[str, list[dict]], expected: dict | None = EXPECTED_ROWS) -> tuple[list[dict], list[dict]]:
    """(item rows, reference rows) of both pools; the row counts are checked unless `expected` is None."""
    items, reference = [], []
    for pool in POOLS:
        rows = tables[pool]
        if expected is not None and len(rows) != expected[pool]:
            raise ValueError(f"{pool}: expected {expected[pool]} rows, found {len(rows)}")
        i, r = build_pool(pool, rows)
        items += i
        reference += r
    return items, reference


def write_reference(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    partial.replace(path)


def write(items: list[dict], reference: list[dict], *, data_dir: Path, reference_dir: Path,
          tasks_dir: Path) -> int:
    spec = json.loads((tasks_dir / f"{TASK}.json").read_text(encoding="utf-8"))
    n = task_layer.check_item_rows(items, spec["parts"])
    if [r["id"] for r in reference] != [r["id"] for r in items]:
        raise ValueError("reference rows do not match the item rows")
    task_layer.write_jsonl(data_dir / TASK / "items.jsonl", items)
    write_reference(reference_dir / TASK / "reference.jsonl", reference)
    loaded = task_layer.JsonTask.load(TASK, tasks_dir=tasks_dir, data_dir=data_dir)
    task_layer.check_evidence_invariant(loaded)
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, nargs=2, default=list(RAW), metavar=("DEVEL_CSV", "TEST_CSV"))
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--reference-dir", type=Path, default=REPO / "reference")
    ap.add_argument("--tasks-dir", type=Path, default=REPO / "tasks")
    args = ap.parse_args(argv)
    tables = {pool: read_csv(path) for pool, path in zip(POOLS, args.raw)}
    items, reference = build(tables)
    n = write(items, reference, data_dir=args.data_dir, reference_dir=args.reference_dir,
              tasks_dir=args.tasks_dir)
    several = sum(1 for r in reference if any(len(v) > 1 for v in r["gold"].values()))
    print(f"{TASK}: {n} items written, ids unique, parts non-empty, evidence in every rendered prompt; "
          f"{several} records give some attribute more than one value")
    return 0


if __name__ == "__main__":
    sys.exit(main())
