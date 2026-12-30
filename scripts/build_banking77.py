"""Build the banking77 items and reference from the Banking77 files (D4).

    uv run python -I scripts/build_banking77.py --raw raw/banking77

Items (data/banking77/items.jsonl): one row per message, id "<pool>-NNNNN" (pool "train" or "test", NNNNN the
row in the file), parts = the message text only. Reference (reference/banking77/reference.jsonl): the label. The
label list of categories.json must be exactly the spec's 77 strings (kept as shipped, quirks included), and every
label in the files must be on it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from checked_reasons import task as task_layer

REPO = Path(__file__).resolve().parent.parent
TASK = "banking77"
RAW = REPO / "raw" / "banking77"
POOLS = ("train", "test")
EXPECTED_ROWS = {"train": 10_003, "test": 3_080}
COLUMNS = ("text", "category")
LABEL_FIELD = "intent"


def spec_labels(spec: dict) -> list[str]:
    field = next(f for f in spec["fields"] if f["name"] == LABEL_FIELD)
    return [c["value"] if isinstance(c, dict) else str(c) for c in field["choices"]]


def check_categories(categories: list, labels: list[str]) -> None:
    """categories.json must hold exactly the spec's label strings, each once."""
    if not isinstance(categories, list) or not all(isinstance(c, str) for c in categories):
        raise ValueError("categories.json is not a list of strings")
    if len(set(categories)) != len(categories):
        raise ValueError("categories.json repeats a label")
    if set(categories) != set(labels) or len(labels) != 77:
        missing = sorted(set(labels) - set(categories))
        extra = sorted(set(categories) - set(labels))
        raise ValueError(f"label lists differ: in the spec only {missing}; in categories.json only {extra}")


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError(f"{path}: expected columns {COLUMNS}, found {reader.fieldnames}")
        return list(reader)


def build(tables: dict[str, list[dict]], labels: list[str],
          expected: dict | None = EXPECTED_ROWS) -> tuple[list[dict], list[dict]]:
    """(item rows, reference rows) of both pools; the row counts are checked unless `expected` is None."""
    allowed = set(labels)
    items, reference = [], []
    width = {"train": 5, "test": 4}
    for pool in POOLS:
        rows = tables[pool]
        if expected is not None and len(rows) != expected[pool]:
            raise ValueError(f"{pool}: expected {expected[pool]} rows, found {len(rows)}")
        for i, row in enumerate(rows):
            label = row["category"]
            if label not in allowed:
                raise ValueError(f"{pool} row {i}: label {label!r} is not on the label list")
            item_id = f"{pool}-{i:0{width[pool]}d}"
            items.append({"id": item_id, "split": pool, "parts": {"text": row["text"].strip()}})
            reference.append({"id": item_id, "gold": {LABEL_FIELD: label}})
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
    ap.add_argument("--raw", type=Path, default=RAW, help="the directory holding train.csv, test.csv, "
                                                            "categories.json")
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--reference-dir", type=Path, default=REPO / "reference")
    ap.add_argument("--tasks-dir", type=Path, default=REPO / "tasks")
    args = ap.parse_args(argv)
    spec = json.loads((args.tasks_dir / f"{TASK}.json").read_text(encoding="utf-8"))
    labels = spec_labels(spec)
    check_categories(json.loads((args.raw / "categories.json").read_text(encoding="utf-8")), labels)
    tables = {pool: read_csv(args.raw / f"{pool}.csv") for pool in POOLS}
    items, reference = build(tables, labels)
    n = write(items, reference, data_dir=args.data_dir, reference_dir=args.reference_dir,
              tasks_dir=args.tasks_dir)
    print(f"{TASK}: {n} items written, label list matches the spec, ids unique, evidence in every rendered prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
