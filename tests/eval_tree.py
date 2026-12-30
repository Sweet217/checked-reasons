"""A small repository tree for the evaluation tests: the stub task's spec, items, splits and reference, an F1
freeze of the reference and splits, and room passes, all under the isolated test root (config.REFERENCE_DIR's
parent), so the openings and the room gate run exactly as they would on the real tree."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

from checked_reasons import config
from checked_reasons.types import encode_value

from conftest import STUB_GOLD, STUB_PROFILE, STUB_SPEC, STUB_TEXTS, stub_v0_outputs

REPO = Path(__file__).resolve().parent.parent
ROOM = ["s01", "s02", "s03", "s04", "s05", "s06"]
FOLD1 = ["s07", "s08", "s09"]
FOLD2 = ["s10", "s11", "s12"]
SMOKE = ["s01", "s02"]


def load_script(name: str):
    mod_name = f"cr_script_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Tree:
    """The isolated repository tree of one test."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.tasks = root / "tasks"
        self.data = root / "data"
        self.reference = root / "reference"
        self.frozen = root / "results" / "frozen"
        self.runs = root / "results" / "runs"

    def write_task(self, gold: Mapping[str, Mapping[str, Any]] | None = None, *, splits: Mapping[str, list] | None
                   = None) -> None:
        self.tasks.mkdir(parents=True, exist_ok=True)
        (self.tasks / "stub.json").write_text(json.dumps(STUB_SPEC, indent=1), encoding="utf-8")
        (self.tasks / "stub.parse.json").write_text(json.dumps(STUB_PROFILE, indent=1), encoding="utf-8")
        (self.data / "stub").mkdir(parents=True, exist_ok=True)
        with open(self.data / "stub" / "items.jsonl", "w", encoding="utf-8") as f:
            for item_id, text in STUB_TEXTS.items():
                f.write(json.dumps({"id": item_id, "split": "dev", "parts": {"text": text}}) + "\n")
        sp = splits or {"smoke": SMOKE, "room": ROOM, "fold1": FOLD1, "fold2": FOLD2, "fold3": [],
                        "heldout": ["s01", "s02", "s03"]}
        doc = {"seed": 0, "splits": list(sp), "tasks": {"stub": {"splits": {k: list(v) for k, v in sp.items()}}}}
        (self.data / "splits.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
        (self.reference / "stub").mkdir(parents=True, exist_ok=True)
        rows = gold or STUB_GOLD
        with open(self.reference / "stub" / "reference.jsonl", "w", encoding="utf-8") as f:
            for item_id, g in rows.items():
                f.write(json.dumps({"id": item_id, "gold": dict(g)}) + "\n")

    def freeze_f1(self) -> Path:
        files = {"reference/stub/reference.jsonl": sha256(self.reference / "stub" / "reference.jsonl"),
                 "data/splits.json": sha256(self.data / "splits.json")}
        self.frozen.mkdir(parents=True, exist_ok=True)
        path = self.frozen / "F1.json"
        path.write_text(json.dumps({"layer": "F1", "files": files, "requires": {}, "settings": {}}, indent=1),
                        encoding="utf-8")
        return path

    def write_pass(self, run: str = "room", split: str = "room", values: Mapping[str, Mapping[str, Any]] | None
                   = None, ids: list[str] | None = None) -> Path:
        v0 = stub_v0_outputs()
        ids = ids if ids is not None else {"room": ROOM}.get(split, ROOM)
        path = self.runs / run / "passes" / f"stub.{split}.natural.v0.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for i in ids:
                row = values[i] if values is not None else {n: v0[(i, n)] for n in ("product", "status", "price")}
                f.write(json.dumps({"id": i, "values": {k: encode_value(x) for k, x in row.items()}}) + "\n")
        return path

    def write_run(self, run: str, files: Mapping[str, Any] | None = None) -> Path:
        """A finished run folder that seal.py can seal (manifest and prompt_v0.json)."""
        d = self.runs / run
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps({"run_id": run, "task": "stub"}), encoding="utf-8")
        (d / "prompt_v0.json").write_text(json.dumps({"system": "x"}), encoding="utf-8")
        for name, data in (files or {}).items():
            (d / name).write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return d


@pytest.fixture
def tree(_isolated: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    """The stub task's tree under the isolated root, with config.TASKS_DIR and config.DATA_DIR pointing at it and
    a room gate for the stub (cells, 0.10)."""
    root = Path(config.REFERENCE_DIR).parent
    t = Tree(root)
    monkeypatch.setattr(config, "TASKS_DIR", t.tasks)
    monkeypatch.setattr(config, "DATA_DIR", t.data)
    monkeypatch.setattr(config, "ROOM_GATE", {**config.ROOM_GATE, "stub": ("cells", 0.10)})
    t.write_task()
    return t
