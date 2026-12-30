"""Build the cord items and reference from the receipts' ground_truth column (D5, read by fetch_cord.py).

    uv run python -I scripts/build_cord.py --raw raw/cord/ground_truth.jsonl

Items (data/cord/items.jsonl): one row per receipt, id "<pool>-NNN" (pool "train", "validation" or "test", NNN
the row within the pool), parts = the receipt text rebuilt from the word annotations alone: the words of every
`valid_line` grouped by their row id, rows in row id order, the words of a row ordered by the left edge of their
box and joined by one space, rows joined by newlines. `receipt_text` reads nothing but each word's text, row id
and box: never a line's category, a word's is_key flag, a group id, or the parse.

Reference (reference/cord/reference.jsonl): the seven summary amounts of the receipt's parse, each as the list of
strings printed for it (empty when the receipt does not print it; several when it prints several). The subtotal
group may be named `sub_total` or `subtotal`; any other name for it stops the build.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from checked_reasons import task as task_layer

REPO = Path(__file__).resolve().parent.parent
TASK = "cord"
RAW = REPO / "raw" / "cord" / "ground_truth.jsonl"
POOLS = ("train", "validation", "test")
EXPECTED_ROWS = {"train": 800, "validation": 100, "test": 100}
SUBTOTAL_GROUPS = ("sub_total", "subtotal")
TOTAL_GROUP = "total"
# field -> (group, key) in the parse; "sub" stands for whichever subtotal group name the receipt uses
GOLD_PATHS: dict[str, tuple[str, str]] = {
    "subtotal": ("sub", "subtotal_price"),
    "service": ("sub", "service_price"),
    "tax": ("sub", "tax_price"),
    "total": (TOTAL_GROUP, "total_price"),
    "cash": (TOTAL_GROUP, "cashprice"),
    "change": (TOTAL_GROUP, "changeprice"),
    "items": (TOTAL_GROUP, "menuqty_cnt"),
}


def _left(quad: Mapping[str, Any]) -> float:
    return min(float(quad["x1"]), float(quad["x4"]))


def receipt_text(valid_line: Sequence[Mapping[str, Any]]) -> str:
    """The receipt as printed lines, from the words' text, row id and box only."""
    rows: dict[int, list[tuple[float, int, str]]] = {}
    order = 0
    for line in valid_line:
        for word in line["words"]:
            text = " ".join(str(word["text"]).split())
            if not text:
                continue
            rows.setdefault(int(word["row_id"]), []).append((_left(word["quad"]), order, text))
            order += 1
    lines = []
    for row_id in sorted(rows):
        words = sorted(rows[row_id])
        lines.append(" ".join(w for _, _, w in words))
    return "\n".join(lines)


def _strings(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (int, float)):
        return [str(value)]
    if isinstance(value, list):
        out: list[str] = []
        for v in value:
            out.extend(_strings(v))
        return out
    raise ValueError(f"unexpected value in the parse: {value!r}")


def _groups(parse: Mapping[str, Any], name: str) -> list[Mapping[str, Any]]:
    g = parse.get(name)
    if g is None:
        return []
    if isinstance(g, Mapping):
        return [g]
    if isinstance(g, list) and all(isinstance(x, Mapping) for x in g):
        return list(g)
    raise ValueError(f"group {name!r} is neither an object nor a list of objects")


def subtotal_group(parse: Mapping[str, Any]) -> str | None:
    """The name this receipt's parse uses for the subtotal group, None when it has none."""
    present = [k for k in SUBTOTAL_GROUPS if k in parse]
    odd = [k for k in parse if k not in SUBTOTAL_GROUPS
           and str(k).replace("_", "").replace("-", "").replace(" ", "").casefold() == "subtotal"]
    if odd or len(present) > 1:
        raise ValueError(f"subtotal group named {odd or present}: expected exactly one of {SUBTOTAL_GROUPS}")
    return present[0] if present else None


def gold(parse: Mapping[str, Any]) -> dict[str, list[str]]:
    sub = subtotal_group(parse)
    out: dict[str, list[str]] = {}
    for field, (group, key) in GOLD_PATHS.items():
        name = sub if group == "sub" else group
        values: list[str] = []
        if name is not None:
            for g in _groups(parse, name):
                values.extend(_strings(g.get(key)))
        out[field] = values
    return out


def build(rows: list[dict], expected: dict | None = EXPECTED_ROWS) -> tuple[list[dict], list[dict]]:
    """(item rows, reference rows); the receipt counts per pool are checked unless `expected` is None."""
    items, reference = [], []
    counts = {p: 0 for p in POOLS}
    with_subtotal = 0
    for r in rows:
        pool = r["split"]
        if pool not in counts:
            raise ValueError(f"unknown split {pool!r}")
        if int(r["row"]) != counts[pool]:
            raise ValueError(f"{pool}: rows out of order at {r['row']}")
        counts[pool] += 1
        gt = json.loads(r["ground_truth"])
        item_id = f"{pool}-{int(r['row']):03d}"
        text = receipt_text(gt["valid_line"])
        items.append({"id": item_id, "split": pool, "parts": {"receipt": text}})
        parse = gt["gt_parse"]
        if subtotal_group(parse) is not None:
            with_subtotal += 1
        reference.append({"id": item_id, "gold": gold(parse)})
    if expected is not None and counts != expected:
        raise ValueError(f"expected {expected} receipts, found {counts}")
    if with_subtotal == 0:
        raise ValueError(f"no receipt has a subtotal group named {' or '.join(SUBTOTAL_GROUPS)}")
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
    ap.add_argument("--raw", type=Path, default=RAW)
    ap.add_argument("--data-dir", type=Path, default=REPO / "data")
    ap.add_argument("--reference-dir", type=Path, default=REPO / "reference")
    ap.add_argument("--tasks-dir", type=Path, default=REPO / "tasks")
    args = ap.parse_args(argv)
    with open(args.raw, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    items, reference = build(rows)
    n = write(items, reference, data_dir=args.data_dir, reference_dir=args.reference_dir,
              tasks_dir=args.tasks_dir)
    print(f"{TASK}: {n} items written, ids unique, parts non-empty, evidence in every rendered prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
