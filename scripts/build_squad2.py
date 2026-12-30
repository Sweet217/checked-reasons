"""Build the squad2 items and reference from the SQuAD 2.0 development file (D1).

    uv run python -I scripts/build_squad2.py --raw raw/squad2/dev-v2.0.json

Items (data/squad2/items.jsonl): one row per question, id = the question's id, parts = the paragraph (context)
and the question, meta = the article title and the paragraph's position (what the seeded split needs; no gold).
Reference (reference/squad2/reference.jsonl): the answer texts, their character offsets and the unanswerable flag.
Every question of the file is written; scripts/make_splits.py draws the items that are used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from checked_reasons import task as task_layer

REPO = Path(__file__).resolve().parent.parent
TASK = "squad2"
RAW = REPO / "raw" / "squad2" / "dev-v2.0.json"
EXPECTED = {"version": "v2.0", "articles": 35, "questions": 11_873}


def build(data: dict, expected: dict | None = EXPECTED) -> tuple[list[dict], list[dict]]:
    """(item rows, reference rows) from the parsed JSON file. `expected` (version, article and question counts)
    is checked unless None."""
    if expected is not None and data.get("version") != expected["version"]:
        raise ValueError(f"expected version {expected['version']}, found {data.get('version')!r}")
    items: list[dict] = []
    reference: list[dict] = []
    for a_index, article in enumerate(data["data"]):
        title = str(article["title"])
        for p_index, paragraph in enumerate(article["paragraphs"]):
            context = paragraph["context"]
            for qa in paragraph["qas"]:
                qid = str(qa["id"])
                items.append({"id": qid, "split": "dev",
                              "parts": {"context": context, "question": qa["question"]},
                              "meta": {"article": title, "article_index": a_index, "paragraph": p_index}})
                answers = qa.get("answers") or []
                impossible = bool(qa.get("is_impossible", False))
                if impossible == bool(answers):
                    raise ValueError(f"{qid}: unanswerable flag {impossible} with {len(answers)} answers")
                reference.append({"id": qid, "gold": {
                    "answers": [a["text"] for a in answers],
                    "answer_starts": [int(a["answer_start"]) for a in answers],
                    "is_impossible": impossible,
                }})
    if expected is not None and (len(data["data"]) != expected["articles"] or len(items) != expected["questions"]):
        raise ValueError(f"expected {expected['articles']} articles and {expected['questions']} questions, found "
                         f"{len(data['data'])} and {len(items)}")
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
    data = json.loads(args.raw.read_text(encoding="utf-8"))
    items, reference = build(data)
    n = write(items, reference, data_dir=args.data_dir, reference_dir=args.reference_dir,
              tasks_dir=args.tasks_dir)
    print(f"{TASK}: {n} items written, ids unique, parts non-empty, evidence in every rendered prompt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
