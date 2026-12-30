"""scripts/make_figdata.py under study v2, and study v1's outputs unchanged, on synthetic trees in tmp_path.

Every test sets the study it needs itself (config.study_settings, as a process started with CR_STUDY holds it,
with the paths in tmp_path), so the file passes whatever CR_STUDY the suite runs with. No model is called, no
socket is opened, and no gold is read: the openings are simulated by patching `reference.opened` and
`reference.read_marker`, and `reference.load_reference` serves the synthetic gold of the test, recording the study
each call was made under.

Cases:

* v1 byte for byte: the script at tag v1 and this script write the same files (every output of --check,
  --record and the default mode, the time stamps and the script's own hash aside) from the same synthetic v1 tree
  with usable fixed, CR and REFLECT held-out runs.
* v2's layout: results/v2/figdata/, results/v2/frozen/analysis.json, notes/v2-preregistration.md, the night whose
  queue started last, and the v2 queue's plan (tier 1).
* v2's record: written after the three freezes and before any run of the study, and refused once a queue, a run
  folder, a stage seal or an opening of the study exists; the default mode checks that the record is older than
  every night queue of the study.
* v2's deviations: a freeze taken again after the record, a changed provenance script and a parse fix refuse
  without --deviation and run with it, each listed with its old and new sha256 in every output's header, and each
  part of the environment a retaken F1 holds otherwise with its old and new value; a changed method file or
  setting refuses even with it, also through a freeze taken again, and so does a missing or unreadable record;
  v1's default mode refuses a freeze taken again and a changed provenance script as before.
* v2's outputs: no fold-3 row or key, the keys without an input in the plan left out and listed with their reason,
  CR minus CR-floorK3 as a descriptive row with its scores and kept corrections, and the e2e row without the
  items whose meaning representation is one of v1's held-out items (v1's gold read only under v1's settings).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from checked_reasons import conditions, config, llm
from cr_eval import reference, stats

from eval_tree import load_script

REPO = Path(__file__).resolve().parent.parent
mf = load_script("make_figdata")
night = load_script("run_night")
seal = load_script("seal")

TASKS = tuple(night.TASKS)
VARIANTS = ("natural", "planted")
V1_NIGHT = "2026-12-28"
V2_NIGHTS = ("2099-01-02", "2099-01-03")           # night 1 (S A0 A1 H0) and night 2 (the whole queue)
LATE = "2099-02-01T00:00:00Z"                     # the simulated openings, after every queue
STOP_REASON = "07:00 reached"
LOG_LINES = [{"experiment": "A0/e2e", "status": 200, "requested": "qwen3:8b", "served": "qwen3:8b",
              "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "latency_ms": 1500},
             {"experiment": "elsewhere/x", "status": 200, "requested": "qwen3:32b", "served": "qwen3:32b",
              "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "latency_ms": 100}]
MASKED = ("made_at", "script_sha256", "recorded_at", "sha256")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def snapshot(base: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not base.exists():
        return out
    for p in sorted(base.rglob("*")):
        out[str(p.relative_to(base))] = sha256(p) if p.is_file() else "dir"
    return out


# --------------------------------------------------------------------------- guards and the study

@pytest.fixture(autouse=True)
def guards(monkeypatch: pytest.MonkeyPatch) -> None:
    def chat(*a: Any, **k: Any) -> Any:
        raise AssertionError("make_figdata called llm.chat")

    def connect(self: Any, *a: Any, **k: Any) -> Any:
        raise AssertionError(f"make_figdata opened a socket to {a}")

    def gold(*a: Any, **k: Any) -> Any:
        raise AssertionError("a test read gold without a simulated opening")

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: connect(None, *a))
    monkeypatch.setattr(reference, "load_reference", gold)
    monkeypatch.setattr(reference, "load_opening", gold)


def use_study(monkeypatch: pytest.MonkeyPatch, study: str, root: Path) -> None:
    """config as a process started with CR_STUDY=`study` holds it, every path under `root`."""
    for k, v in config.study_settings(study, root).items():
        monkeypatch.setattr(config, k, v)
    for k, sub in (("TASKS_DIR", "tasks"), ("DATA_DIR", "data"), ("REFERENCE_DIR", "reference")):
        monkeypatch.setattr(config, k, Path(root) / sub)


class Openings:
    """Simulated openings per study, and synthetic gold per study; every gold read is recorded with the study,
    splits file and marker folder it was made under."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, gold: dict[str, dict[str, dict[str, Any]]]) -> None:
        self.kinds: dict[str, set[str]] = {}
        self.gold = gold
        self.reads: list[dict[str, Any]] = []
        monkeypatch.setattr(reference, "opened", lambda kind: kind in self.kinds.get(config.STUDY, set()))
        monkeypatch.setattr(reference, "read_marker", self.marker)
        monkeypatch.setattr(reference, "load_reference", self.load)

    def marker(self, kind: str) -> dict[str, Any] | None:
        if kind not in self.kinds.get(config.STUDY, set()):
            return None
        return {"kind": kind, "format": reference.MARKER_FORMAT, "opened_at": LATE, "study": config.STUDY}

    def load(self, task_id: str, ids: Any, *, kind: str) -> dict[str, Any]:
        ids = list(ids)
        self.reads.append({"study": config.STUDY, "splits": config.SPLITS_FILE, "markers": config.MARKER_SUBDIR,
                           "task": task_id, "ids": ids, "kind": kind})
        if kind not in self.kinds.get(config.STUDY, set()):
            raise reference.NotOpened(f"{kind} of {config.STUDY}")
        table = self.gold.get(config.STUDY, {}).get(task_id, {})
        missing = [i for i in ids if i not in table]
        if missing:
            raise KeyError(f"no synthetic gold for {missing[0]}")
        return {i: table[i] for i in ids}


# --------------------------------------------------------------------------- a synthetic tree

def copy_tasks(root: Path) -> None:
    (root / "tasks").mkdir(parents=True)
    names = ["conditions.json", "conditions_v2.json", "planted_registry.json"]
    names += [f"{x}{s}" for x in TASKS for s in (".json", ".parse.json")]
    for name in names:
        shutil.copyfile(REPO / "tasks" / name, root / "tasks" / name)
    (root / "data").mkdir()
    (root / "reference").mkdir()


def write_freezes() -> None:
    frozen = Path(config.FROZEN_DIR)
    frozen.mkdir(parents=True, exist_ok=True)
    for f in seal.FREEZES:
        (frozen / f"{f}.json").write_text(json.dumps({"layer": f, "files": {}}), encoding="utf-8")


def write_log() -> Path:
    log = Path(config.CALL_LOG)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps(r) + "\n" for r in LOG_LINES), encoding="utf-8")
    return log


def stage_seal(stage: str, runs: dict[str, str]) -> None:
    log = Path(config.CALL_LOG)
    n = log.stat().st_size
    doc = {"stage": stage, "sealed_at": "2099-01-03T14:00:00Z", "runs": runs, "expected": [],
           "freezes": seal.freeze_hashes(Path(config.FROZEN_DIR)),
           "call_log": {"path": f"{config.RESULTS_PLACE}/calls/{config.CALL_LOG_NAME}", "present": True,
                        "log_bytes": n, "log_sha256": seal.prefix_sha256(log, n)}}
    seal.stage_path(stage, Path(config.FROZEN_DIR)).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def make_run(jid: str, answers: dict[str, str] | None, *, source: str = "", history: dict | None = None) -> str:
    """A sealed run folder: held-out outputs of the field `name` when `answers` is given, the seal sha256 of its
    dev run in its manifest when `source` is given, a history.json when `history` is given."""
    runs = Path(config.RUNS_DIR)
    d = runs / jid
    d.mkdir(parents=True)
    man: dict[str, Any] = {"run_id": jid, "config_sha256": "c"}
    if source:
        man["source"] = {"run_id": source, "seal_sha256": sha256(runs / source / seal.SEAL_FILE)}
    (d / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    (d / "prompt_v0.json").write_text(json.dumps({"system": "s"}), encoding="utf-8")
    if history is not None:
        (d / "history.json").write_text(json.dumps(history), encoding="utf-8")
        (d / "prompt_final.json").write_text(json.dumps({"system": "s and a rule"}), encoding="utf-8")
    if answers is not None:
        with open(d / "outputs_heldout.jsonl", "w", encoding="utf-8") as f:
            for i, v in answers.items():
                f.write(json.dumps({"key": f"{i}::name", "value": v}) + "\n")
    seal.seal_run(jid, call_log=Path(config.CALL_LOG), runs_dir=runs, frozen_dir=Path(config.FROZEN_DIR))
    return sha256(d / seal.SEAL_FILE)


def entry(j: Any, status: str, **extra: Any) -> dict[str, Any]:
    return {"tier": j.tier, "block": j.block, "kind": j.kind, "status": status, **extra}


def write_queue(night_id: str, doc: dict[str, Any]) -> Path:
    p = Path(config.RESULTS_DIR) / "night" / night_id / "queue.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return p


def answers_of(names: dict[str, str], right: str) -> dict[str, str]:
    """The answer of each item: its gold name where `right` has "1" at the item's place, else "x"."""
    return {i: (n if r == "1" else "x") for (i, n), r in zip(names.items(), right)}


def by_row(rows: list[dict[str, Any]], **want: Any) -> list[dict[str, Any]]:
    return [r for r in rows if all(r.get(k) == v for k, v in want.items())]


# --------------------------------------------------------------------------- v1: byte for byte as at tag v1

V1_NAMES = {"h1": "Alimentum", "h2": "Bibimbap", "h3": "Cotto", "h4": "Zizzi", "h5": "Wildwood", "h6": "Strada"}
V1_RIGHT = {"e2e.heldout.natural.BASE": "100100", "e2e.heldout.natural.PLACEBO": "110100",
            "e2e.fold1.natural.CR.heldout": "111100", "e2e.fold2.natural.CR.heldout": "110110",
            "e2e.fold1.natural.REFLECT.heldout": "100110", "e2e.fold2.natural.REFLECT.heldout": "101100"}


def build_v1_tree(root: Path) -> None:
    """A v1 tree: the queue of the plan with --d-tier2 and cord's natural arm closed, stopped; six e2e natural
    held-out runs usable (BASE, PLACEBO, CR and REFLECT on folds 1 and 2), their dev runs sealed but not done."""
    copy_tasks(root)
    (root / "notes").mkdir()
    (root / mf.STUDIES["v1"]["prereg"]).write_text("# Pre-registration\n\nSynthetic.\n", encoding="utf-8")
    write_freezes()
    write_log()
    arm = {x: x != "cord" for x in TASKS}
    room = {"natural_arm": arm, "tasks": {x: {"errors": 3 if arm[x] else 0, "n": 60, "threshold": 0.02,
                                              "passes": arm[x]} for x in TASKS}}
    (Path(config.RESULTS_DIR) / "room_gate.json").write_text(json.dumps(room, indent=1), encoding="utf-8")
    jobs = night.plan(conditions.load_conditions(), d_tier2=True, natural_arm=arm)
    by_id = {j.id: j for j in jobs}
    q: dict[str, Any] = {}
    for j in jobs:
        if j.skip:
            q[j.id] = entry(j, "skipped", reason=j.skip)
        elif j.tier in (0, 1):
            q[j.id] = entry(j, "stopped", reason=STOP_REASON)
    hs = {}
    for jid, right in V1_RIGHT.items():
        src = by_id[jid].source
        if src:
            make_run(src, None)
        hs[jid] = make_run(jid, answers_of(V1_NAMES, right), source=src)
        q[jid] = entry(by_id[jid], "done", seconds=4.0)
    write_queue(V1_NIGHT, {"format": night.NIGHT_FORMAT, "night": V1_NIGHT, "started": "2026-12-28T19:00:00-0700",
                           "resumed": "2026-12-28T19:00:00-0700", "stopped": "2026-12-29T07:00:05-0700",
                           "order": [j.id for j in jobs], "jobs": q})
    stage_seal("dev", {})
    stage_seal("heldout", hs)


def load_v1_script(tmp: Path) -> Any:
    """scripts/make_figdata.py as tagged v1, loaded beside this one (it shares the sibling scripts already
    loaded); skips when the tag cannot be read."""
    try:
        text = subprocess.run(["git", "-C", str(REPO), "show", "v1:scripts/make_figdata.py"], check=True,
                              capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError) as e:
        pytest.skip(f"tag v1 does not read: {e}")
    path = tmp / "v1script" / "scripts" / "make_figdata.py"
    path.parent.mkdir(parents=True)
    path.write_text(text, encoding="utf-8")
    name = "cr_script_make_figdata_at_v1"
    saved = list(sys.path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
    return mod


def masked(path: Path) -> str:
    doc = read(path)
    if isinstance(doc, dict):
        doc = {k: ("<masked>" if k in MASKED else v) for k, v in doc.items()}
    return json.dumps(doc, indent=1, sort_keys=True)


def v1_outputs(script: Any, root: Path, openings: Openings, capsys: pytest.CaptureFixture) -> dict[str, str]:
    """--check, --record and the default mode of `script` on the tree, which is left as it was found."""
    out = root.parent / "check"
    openings.kinds = {"v1": {"room", "dev"}}
    assert script.main(["--root", str(root), "--check", "--out", str(out)]) == 0, capsys.readouterr().err
    assert script.main(["--root", str(root), "--record"]) == 0, capsys.readouterr().err
    openings.kinds = {"v1": {"room", "dev", "heldout"}}
    assert script.main(["--root", str(root)]) == 0, capsys.readouterr().err
    figdata = Path(config.RESULTS_DIR) / "figdata"
    record = Path(config.FROZEN_DIR) / "analysis.json"
    files = {f"check/{p.name}": masked(p) for p in sorted(out.glob("*.json"))}
    files.update({f"figdata/{p.name}": masked(p) for p in sorted(figdata.glob("*.json"))})
    files["record"] = masked(record)
    shutil.rmtree(out)
    shutil.rmtree(figdata)
    record.unlink()
    return files


def test_v1_outputs_are_byte_for_byte_those_of_the_v1_script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             capsys: pytest.CaptureFixture) -> None:
    old = load_v1_script(tmp_path)
    root = tmp_path / "tree"
    use_study(monkeypatch, "v1", root)
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 400)
    build_v1_tree(root)
    openings = Openings(monkeypatch, {"v1": {"e2e": {i: {"name": n} for i, n in V1_NAMES.items()}}})
    before = snapshot(root)
    want = v1_outputs(old, root, openings, capsys)
    assert snapshot(root) == before
    got = v1_outputs(mf, root, openings, capsys)
    assert snapshot(root) == before
    assert sorted(got) == sorted(want)
    for name in want:
        assert got[name] == want[name], f"{name} differs from the v1 script's"
    paired = json.loads(want["figdata/paired.json"])["rows"]
    usable = by_row(paired, task="e2e", variant="natural", fold="pooled", a="CR", b="BASE")
    assert usable and usable[0]["n"] == len(V1_NAMES), "the comparison should have numbers to compare"
    assert by_row(paired, fold="pooled_1_3") and by_row(paired, task="ALL", fold="3")
    assert "absent" not in json.loads(want["figdata/values_meta.json"])


def test_v1_study_row_keeps_v1_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v1", tmp_path)
    assert mf.prereg_file() == "notes/preregistration.md"
    assert mf.record_shown() == "results/frozen/analysis.json"
    assert mf.all_folds() == ("1", "2", "3") and mf.has_fold3()
    assert mf.pooled_rows() == (("pooled", ("1", "2")), ("pooled_1_3", ("1", "2", "3")))
    assert mf.night_of(None) == V1_NIGHT and mf.night_of("x") == "x"
    assert mf.figdata_dir() == tmp_path / "results" / "figdata"
    assert mf.record_path() == tmp_path / "results" / "frozen" / "analysis.json"
    assert not mf.record_before_runs()


# --------------------------------------------------------------------------- v2: the study's layout and night

def test_v2_study_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v2", tmp_path)
    assert mf.prereg_file() == "notes/v2-preregistration.md"
    assert mf.record_shown() == "results/v2/frozen/analysis.json"
    assert mf.all_folds() == ("1", "2") and not mf.has_fold3()
    assert mf.pooled_rows() == (("pooled", ("1", "2")),)
    assert mf.figdata_dir() == tmp_path / "results" / "v2" / "figdata"
    assert mf.record_path() == tmp_path / "results" / "v2" / "frozen" / "analysis.json"
    assert mf.record_before_runs()
    assert mf.repo_root() == tmp_path


def test_v2_preregistration_exists_in_the_repository() -> None:
    text = (REPO / mf.STUDIES["v2"]["prereg"]).read_text(encoding="utf-8")
    assert text.startswith("# ") and "CR-floorK3" in text
    assert "\u2013" not in text and "\u2014" not in text


def test_v2_night_is_the_queue_that_started_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v2", tmp_path)
    with pytest.raises(mf.Refused, match="no night queue"):
        mf.night_of(None)
    write_queue(V2_NIGHTS[1], {"started": "2099-01-03T19:00:00-0700"})
    assert mf.night_of(None) == V2_NIGHTS[1]
    write_queue(V2_NIGHTS[0], {"started": "2099-01-02T19:00:00-0700"})
    assert mf.night_of(None) == V2_NIGHTS[1]
    assert mf.night_of(V2_NIGHTS[0]) == V2_NIGHTS[0]
    write_queue("2099-01-04", {"started": "never"})
    with pytest.raises(mf.Refused, match="no start time"):
        mf.night_of(None)


# --------------------------------------------------------------------------- v2: a synthetic queue

def v2_jobs() -> list[Any]:
    """The plan of study v2, as scripts/run_night.py makes it under v2's settings (night.plan reads config.STUDY at
    call time): S, A0, A1, H0, B (CR), C (REFLECT), H for B and C, D (CR-floorK3), H for D, the seals and the dev
    opening."""
    assert config.STUDY == "v2"
    return night.plan(conditions.load_conditions(), tiers=(1,), d_tier2=False)


# e2e's v2 held-out items: h1 and h2 have the meaning representation of a v1 held-out item (v1a and v1b)
V2_NAMES = {"h1": "Alimentum", "h2": "Bibimbap", "h3": "Cotto", "h4": "Zizzi", "h5": "Wildwood", "h6": "Strada",
            "h7": "Loch Fyne", "h8": "Aromi"}
V1_HELDOUT = {"v1a": {"name": "Alimentum"}, "v1b": {"name": "Bibimbap"}, "v1c": {"name": "Giraffe"}}
V2_RIGHT = {"e2e.heldout.natural.BASE": "00101010", "e2e.heldout.planted.BASE": "00000000",
            "e2e.heldout.natural.PLACEBO": "00101010",
            "e2e.fold1.natural.CR.heldout": "11111010", "e2e.fold2.natural.CR.heldout": "11101100",
            "e2e.fold1.natural.REFLECT.heldout": "10101010", "e2e.fold2.natural.REFLECT.heldout": "10101010",
            "e2e.fold1.natural.CR-floorK3.heldout": "00111010", "e2e.fold2.natural.CR-floorK3.heldout": "00111010"}
KEPT_RULE = {"versions": [{"id": "v0"}, {"id": "v1", "rule_id": "missing_value-1", "field": "name", "round": 1}],
             "rules": {"missing_value-1": {"verdict": "missing_value"}}}


def item_scores(right: str) -> dict[str, float]:
    return {i: float(r) for i, r in zip(V2_NAMES, right)}


class V2Tree:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.prereg = root / mf.STUDIES["v2"]["prereg"]

    def main(self, *args: str) -> int:
        return mf.main(["--root", str(self.root), *args])

    @property
    def record(self) -> Path:
        return Path(config.FROZEN_DIR) / mf.RECORD_FILE

    @property
    def figdata(self) -> Path:
        return Path(config.RESULTS_DIR) / mf.FIGDATA


@pytest.fixture
def v2tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> V2Tree:
    """A v2 tree before any run: the task files, a v1 splits file with e2e's v1 held-out ids, the three freezes
    and the v2 pre-registration."""
    t = V2Tree(tmp_path / "tree")
    use_study(monkeypatch, "v2", t.root)
    monkeypatch.setattr(config, "BOOTSTRAP_RESAMPLES", 400)
    copy_tasks(t.root)
    splits = {"tasks": {"e2e": {"splits": {"heldout": sorted(V1_HELDOUT)}}}}
    (t.root / "data" / "splits.json").write_text(json.dumps(splits), encoding="utf-8")
    t.prereg.parent.mkdir()
    t.prereg.write_text("# v2 pre-registration\n\nSynthetic.\n", encoding="utf-8")
    write_freezes()
    return t


def run_the_queue(t: V2Tree) -> list[Any]:
    """Nights 1 and 2 after the record: e2e natural's held-out runs usable, CR-floorK3's e2e natural dev runs
    done (one kept rule on fold 1), every other job stopped; the stage seals."""
    write_log()
    jobs = v2_jobs()
    by_id = {j.id: j for j in jobs}
    q = {j.id: entry(j, "stopped", reason=STOP_REASON) for j in jobs if j.kind != "seal_heldout"}
    first = [j.id for j in jobs if j.block in ("S", "A0", "A1")]
    assert first == ["smoke", "A0", "A1"], first
    for jid in first:
        q[jid] = entry(by_id[jid], "done", note="found done")
    hs: dict[str, str] = {}
    dev: dict[str, str] = {}
    for jid, right in V2_RIGHT.items():
        src = by_id[jid].source
        if src and not (Path(config.RUNS_DIR) / src).exists():
            floor = by_id[src].condition == mf.FLOOR_K3
            hist = (KEPT_RULE if by_id[src].fold == "fold1" else {"versions": [{"id": "v0"}]}) if floor else None
            dev[src] = make_run(src, None, history=hist)
            if floor:
                q[src] = entry(by_id[src], "done", seconds=8.0)
        hs[jid] = make_run(jid, answers_of(V2_NAMES, right), source=src)
        q[jid] = entry(by_id[jid], "done", seconds=4.0)
    order = [j.id for j in jobs]
    write_queue(V2_NIGHTS[0], {"format": night.NIGHT_FORMAT, "night": V2_NIGHTS[0],
                               "started": "2099-01-02T19:00:00-0700", "stopped": "2099-01-03T01:00:00-0700",
                               "order": order, "jobs": {k: q[k] for k in first}})
    write_queue(V2_NIGHTS[1], {"format": night.NIGHT_FORMAT, "night": V2_NIGHTS[1],
                               "started": "2099-01-03T19:00:00-0700", "resumed": "2099-01-03T19:00:00-0700",
                               "stopped": "2099-01-04T07:00:05-0700", "order": order, "jobs": q})
    stage_seal("dev", {k: v for k, v in dev.items() if by_id[k].condition == mf.FLOOR_K3})
    stage_seal("heldout", hs)
    return jobs


def v2_gold() -> dict[str, dict[str, dict[str, Any]]]:
    return {"v2": {"e2e": {i: {"name": n} for i, n in V2_NAMES.items()}}, "v1": {"e2e": V1_HELDOUT}}


# --------------------------------------------------------------------------- v2: the record, before any run

def test_v2_record_comes_after_the_freezes_and_before_any_run(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture) -> None:
    Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    rec = read(v2tree.record)
    assert v2tree.record == v2tree.root / "results" / "v2" / "frozen" / "analysis.json"
    assert rec["format"] == mf.RECORD_FORMAT and rec["study"] == "v2"
    assert rec["sha256"] == sha256(REPO / "scripts" / "make_figdata.py")
    assert rec["preregistration"] == {"path": "notes/v2-preregistration.md", "sha256": sha256(v2tree.prereg)}
    assert rec["freezes"] == {f: sha256(Path(config.FROZEN_DIR) / f"{f}.json") for f in seal.FREEZES}
    assert rec["call_log"] == {"present": False, "log_bytes": 0, "log_sha256": None}
    assert set(rec["provenance"]) == set(mf.PLAN_SCRIPTS)
    assert "dev_seal" not in rec and "queue_stopped" not in rec
    assert not (v2tree.root / "results" / "frozen").exists(), "v2 wrote into v1's results"
    first = v2tree.record.read_bytes()
    assert v2tree.main("--record") == 1
    assert "recorded once" in capsys.readouterr().err
    assert v2tree.record.read_bytes() == first


@pytest.mark.parametrize("case", ["queue", "run_folder", "stage_seal", "dev_open", "heldout_open", "no_F3",
                                  "no_prereg", "figdata", "audit_file"])
def test_v2_record_refusals(v2tree: V2Tree, case: str, monkeypatch: pytest.MonkeyPatch,
                            capsys: pytest.CaptureFixture) -> None:
    openings = Openings(monkeypatch, v2_gold())
    openings.kinds = {"v1": {"room", "dev", "heldout"}}     # v1's openings never stop v2's record
    results = Path(config.RESULTS_DIR)
    if case == "queue":
        write_queue(V2_NIGHTS[0], {"started": "2099-01-02T19:00:00-0700"})
    elif case == "run_folder":
        (Path(config.RUNS_DIR) / "S").mkdir(parents=True)
    elif case == "stage_seal":
        write_log()
        stage_seal("dev", {})
    elif case in ("dev_open", "heldout_open"):
        openings.kinds["v2"] = {case.removesuffix("_open")}
    elif case == "no_F3":
        (Path(config.FROZEN_DIR) / "F3.json").unlink()
    elif case == "no_prereg":
        v2tree.prereg.unlink()
    elif case == "figdata":
        (results / "figdata").mkdir(parents=True)
    elif case == "audit_file":
        (results / "scores").mkdir(parents=True)
        (results / "scores" / "audit.x.json").write_text("{}", encoding="utf-8")
    assert v2tree.main("--record") == 1
    assert capsys.readouterr().err.startswith("refused:")
    assert not v2tree.record.exists()


def test_v2_record_refuses_a_frozen_file_changed_after_its_freeze(v2tree: V2Tree, capsys: pytest.CaptureFixture
                                                                   ) -> None:
    f = v2tree.root / "tasks" / "e2e.json"
    (Path(config.FROZEN_DIR) / "F1.json").write_text(json.dumps({"layer": "F1", "files": {"tasks/e2e.json":
                                                                                      "0" * 64}}), encoding="utf-8")
    assert f.is_file()
    assert v2tree.main("--record") == 1
    assert "changed after their freeze" in capsys.readouterr().err


def test_v2_default_refuses_a_record_made_after_the_first_night(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture) -> None:
    openings = Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    q1 = Path(config.RESULTS_DIR) / "night" / V2_NIGHTS[0] / "queue.json"
    doc = read(q1)
    doc["started"] = "2000-01-01T00:00:00-0700"
    q1.write_text(json.dumps(doc), encoding="utf-8")
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 1
    assert "before the study's first night queue started" in capsys.readouterr().err
    assert openings.reads == [] and not v2tree.figdata.exists()


def test_v2_default_refuses_before_the_v2_openings(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture) -> None:
    openings = Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    openings.kinds = {"v2": {"dev"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 1
    assert "held-out gold is not open" in capsys.readouterr().err
    assert openings.reads == [] and not v2tree.figdata.exists()


# --------------------------------------------------------------------------- v2: deviations after the record

METHOD_FILE = "checked_reasons/apply.py"          # compared by F3 (its "files")
RUNNER = "scripts/run_night.py"                   # a provenance file of F3: recorded, never compared
LOCK = "uv.lock"                                  # a provenance file of F1


def write_freeze(f: str, *, files: dict | None = None, provenance: dict | None = None, settings: dict | None = None,
                 amendable: tuple[str, ...] = (), created: str = "2099-01-01T00:00:00Z") -> Path:
    path = Path(config.FROZEN_DIR) / f"{f}.json"
    path.write_text(json.dumps({"layer": f, "created_at": created, "amendable": list(amendable),
                                "files": files or {}, "provenance": provenance or {}, "settings": settings or {}}),
                    encoding="utf-8")
    return path


def freeze_with_files(t: V2Tree) -> dict[str, Path]:
    """The tree's F1 records uv.lock as provenance; F3 compares a method file and its settings and records the
    runner as provenance."""
    paths = {}
    for rel, text in ((METHOD_FILE, "K3_TEST = 'binomial'\n"), (RUNNER, "RUNNER = 1\n"), (LOCK, "lock 1\n")):
        paths[rel] = t.root / rel
        paths[rel].parent.mkdir(parents=True, exist_ok=True)
        paths[rel].write_text(text, encoding="utf-8")
    write_freeze("F1", provenance={LOCK: sha256(paths[LOCK])})
    write_freeze("F3", files={METHOD_FILE: sha256(paths[METHOD_FILE])}, provenance={RUNNER: sha256(paths[RUNNER])},
                 settings={"template_sha256": "t1"})
    return paths


def take_f3_again(paths: dict[str, Path], **over: Any) -> Path:
    """F3 taken again after the record (the old one moved aside, as v1's was, D23), over the files as they are."""
    frozen = Path(config.FROZEN_DIR)
    (frozen / "superseded").mkdir(exist_ok=True)
    (frozen / "F3.json").rename(frozen / "superseded" / "F3.json")
    kw: dict[str, Any] = {"files": {METHOD_FILE: sha256(paths[METHOD_FILE])},
                          "provenance": {RUNNER: sha256(paths[RUNNER])}, "settings": {"template_sha256": "t1"},
                          "created": "2099-01-03T12:00:00Z"}
    kw.update(over)
    return write_freeze("F3", **kw)


def test_v2_record_keeps_a_copy_of_what_each_freeze_holds(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture) -> None:
    Openings(monkeypatch, v2_gold())
    paths = freeze_with_files(v2tree)
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    copies = read(v2tree.record)["freeze_contents"]
    assert sorted(copies) == list(seal.FREEZES)
    assert copies["F3"]["files"] == {METHOD_FILE: sha256(paths[METHOD_FILE])} and copies["F3"]["amendable"] == []
    assert copies["F3"]["provenance"] == {RUNNER: sha256(paths[RUNNER])}
    assert copies["F1"]["provenance"] == {LOCK: sha256(paths[LOCK])}
    assert copies["F3"]["settings_sha256"] != copies["F2"]["settings_sha256"] == mf.json_sha256({})
    assert all(copies[f]["environment"] == {} for f in seal.FREEZES)        # no freeze here recorded a probe


def test_v2_deviation_lets_a_freeze_taken_again_and_a_changed_provenance_script_through(
        v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """A runner fix between the nights, F3 taken again over it, and a new uv.lock: refused without --deviation,
    then run with it, every change listed with its old and new sha256 in the header of every output."""
    openings = Openings(monkeypatch, v2_gold())
    paths = freeze_with_files(v2tree)
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    f3 = Path(config.FROZEN_DIR) / "F3.json"
    old = {"F3": sha256(f3), RUNNER: sha256(paths[RUNNER]), LOCK: sha256(paths[LOCK])}
    paths[RUNNER].write_text("RUNNER = 2\n", encoding="utf-8")
    take_f3_again(paths)
    paths[LOCK].write_text("lock 2\n", encoding="utf-8")
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 1
    err = capsys.readouterr().err
    assert err.startswith("refused: changed since the record: results/v2/frozen/F3.json (F3 taken again after the "
                          "record)") and f"{RUNNER} (a provenance file of F3)" in err and "--deviation" in err, err
    assert openings.reads == [] and not v2tree.figdata.exists()
    reason = "a runner fix between the nights, and F3 taken again over it"
    assert v2tree.main("--deviation", reason) == 0, capsys.readouterr().err
    want = [{"kind": "freeze", "change": "F3 taken again after the record", "freeze": "F3",
             "file": "results/v2/frozen/F3.json", "old_sha256": old["F3"], "new_sha256": sha256(f3)},
            {"kind": "provenance", "change": "a provenance file of F1", "freeze": "F1", "file": LOCK,
             "old_sha256": old[LOCK], "new_sha256": sha256(paths[LOCK])},
            {"kind": "provenance", "change": "a provenance file of F3", "freeze": "F3", "file": RUNNER,
             "old_sha256": old[RUNNER], "new_sha256": sha256(paths[RUNNER])}]
    assert old["F3"] != want[0]["new_sha256"] and old[RUNNER] != want[2]["new_sha256"]
    for name in mf.OUTPUTS + ("values_meta",):
        doc = read(v2tree.figdata / f"{name}.json")
        assert doc["deviation"] == reason and doc["deviations"] == want, name
        assert f"{RUNNER} differs from the record (a provenance file of F3)" in doc["record_problems"]
        assert ("results/v2/frozen/F3.json differs from the record (F3 taken again after the record)"
                in doc["record_problems"])


def test_v2_deviation_lists_a_parse_fix_with_its_hashes(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                                        capsys: pytest.CaptureFixture) -> None:
    openings = Openings(monkeypatch, v2_gold())
    rel = "checked_reasons/task.py"
    path = v2tree.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("PARSE = 1\n", encoding="utf-8")
    write_freeze("F1", files={rel: sha256(path)}, amendable=(rel,))
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    before = sha256(path)
    path.write_text("PARSE = 2\n", encoding="utf-8")                # a parse fix after the record
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 1
    assert "files a freeze lets change differ from the record" in capsys.readouterr().err
    assert v2tree.main("--deviation", "a parse fix after the smoke check") == 0, capsys.readouterr().err
    meta = read(v2tree.figdata / "values_meta.json")
    assert meta["deviations"] == [{"kind": "amendable", "change": "a file a freeze lets change (a parse fix)",
                                   "freeze": "F1", "file": rel, "old_sha256": before, "new_sha256": sha256(path)}]
    assert any(rel in p for p in meta["record_problems"])


@pytest.mark.parametrize("case", ["changed", "taken_again", "settings", "made_amendable", "no_copy"])
def test_v2_a_changed_method_file_refuses_even_with_a_deviation(v2tree: V2Tree, case: str,
                                                                monkeypatch: pytest.MonkeyPatch,
                                                                capsys: pytest.CaptureFixture) -> None:
    """A file or setting F3 compares changes the method being tested, whether it changed under its freeze or a
    freeze taken again after the record holds it: no --deviation lets it through."""
    openings = Openings(monkeypatch, v2_gold())
    paths = freeze_with_files(v2tree)
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    want = f"{METHOD_FILE} differs from its F3 hash"
    if case in ("changed", "taken_again"):
        paths[METHOD_FILE].write_text("K3_TEST = 'floor'\n", encoding="utf-8")
    if case == "taken_again":
        take_f3_again(paths)
        want = f"F3 was taken again after the record with another hash of {METHOD_FILE}"
    elif case == "settings":
        take_f3_again(paths, settings={"template_sha256": "t2"})
        want = "F3 was taken again after the record with other settings"
    elif case == "made_amendable":
        take_f3_again(paths, amendable=(METHOD_FILE,))
        want = f"F3 was taken again after the record without {METHOD_FILE}"
    elif case == "no_copy":
        rec = read(v2tree.record)
        del rec["freeze_contents"]
        v2tree.record.write_text(json.dumps(rec), encoding="utf-8")
        take_f3_again(paths)
        want = "the record holds no copy of what F3 compares"
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 1
    err = capsys.readouterr().err
    if case == "made_amendable":         # a file the record did not list as amendable: a record problem first
        assert err.startswith(f"refused: files a freeze lets change differ from the record: {METHOD_FILE}"), err
    else:
        assert err.startswith("refused: frozen files changed after their freeze") and want in err, err
    assert v2tree.main("--deviation", "the keep rule changed") == 1
    err = capsys.readouterr().err
    assert err.startswith("refused: frozen files changed after their freeze") and want in err, err
    assert "part of the method being tested, so --deviation does not let it through" in err
    assert openings.reads == [] and not v2tree.figdata.exists()


@pytest.mark.parametrize("case", ["missing", "unreadable", "not_an_object"])
def test_v2_without_a_record_refuses_even_with_a_deviation(v2tree: V2Tree, case: str,
                                                           monkeypatch: pytest.MonkeyPatch,
                                                           capsys: pytest.CaptureFixture) -> None:
    """Step 3 of the run book skipped (or its file broken), then a method change through F3 taken again: without
    the record's copy of each freeze the retake cannot be checked, so no --deviation lets the analysis run."""
    openings = Openings(monkeypatch, v2_gold())
    paths = freeze_with_files(v2tree)
    if case != "missing":
        v2tree.record.write_text("{not json" if case == "unreadable" else "[]", encoding="utf-8")
    run_the_queue(v2tree)
    paths[METHOD_FILE].write_text("K3_TEST = 'floor'\n", encoding="utf-8")
    take_f3_again(paths)
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    want = ("refused: results/v2/frozen/analysis.json does not exist or does not read: v2's record holds the copy of "
            "what each freeze compares, so a freeze taken again cannot be checked without it, and --deviation does "
            "not let it through\n")
    for args in ((), ("--deviation", "the record was not made"), ("--deviation", "x", "--dry-run")):
        assert v2tree.main(*args) == 1
        err = capsys.readouterr().err
        assert err == want, err
    assert openings.reads == [] and not v2tree.figdata.exists()


def test_v2_freeze_changes_without_a_record_is_a_method_problem_for_every_freeze(v2tree: V2Tree) -> None:
    method, changes = mf.freeze_changes(None)
    assert method == [f"there is no record, so {f} taken again after the record cannot be checked against its copy"
                      for f in seal.FREEZES]
    assert changes == []


ENV = {"gatewise": {"commit": "c1", "code_sha256": "g" * 64, "pyproject.toml": "p" * 64, "uv.lock": "u" * 64},
       "ollama": {"url": "http://ollama", "version": "0.9.0",
                  "models": {"qwen3:8b": {"present": True, "digest": "d" * 64, "size": 1}}},
       "ollama_service": {"plist": "x.plist", "env": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}}}


def test_v2_lists_each_environment_part_a_retaken_f1_holds_otherwise(v2tree: V2Tree,
                                                                     monkeypatch: pytest.MonkeyPatch,
                                                                     capsys: pytest.CaptureFixture) -> None:
    """F1 taken again over another gateway code and other Ollama service settings: its file differs, which was all
    the header showed; now each part of the environment F1's check compares is listed with its old and new value.
    A new gatewise commit alone (notes, an article) is not compared, as F1's check does not compare it."""
    openings = Openings(monkeypatch, v2_gold())
    paths = freeze_with_files(v2tree)
    f1 = Path(config.FROZEN_DIR) / "F1.json"
    doc = read(f1)
    doc["environment"] = ENV
    f1.write_text(json.dumps(doc), encoding="utf-8")
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    copies = read(v2tree.record)["freeze_contents"]
    assert copies["F1"]["environment"] == {
        "Ollama version": "0.9.0", "digest of qwen3:8b": "d" * 64, "gatewise code_sha256": "g" * 64,
        "gatewise pyproject.toml": "p" * 64, "gatewise uv.lock": "u" * 64,
        "Ollama service settings": {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}}
    assert copies["F2"]["environment"] == copies["F3"]["environment"] == {}
    run_the_queue(v2tree)
    old_f1 = sha256(f1)
    env = json.loads(json.dumps(ENV))
    env["gatewise"].update({"commit": "c2", "code_sha256": "h" * 64})
    env["ollama_service"]["env"]["OLLAMA_NUM_PARALLEL"] = "2"
    (Path(config.FROZEN_DIR) / "superseded").mkdir()
    f1.rename(Path(config.FROZEN_DIR) / "superseded" / "F1.json")
    f1.write_text(json.dumps({**doc, "created_at": "2099-01-03T12:00:00Z", "environment": env}), encoding="utf-8")
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 1
    err = capsys.readouterr().err
    assert err.startswith("refused: changed since the record: results/v2/frozen/F1.json (F1 taken again after the "
                          "record), results/v2/frozen/F1.json (F1 taken again after the record with Ollama service "
                          "settings changed), results/v2/frozen/F1.json (F1 taken again after the record with "
                          "gatewise code_sha256 changed). --deviation"), err
    assert v2tree.main("--deviation", "the gateway was fixed between the nights") == 0, capsys.readouterr().err
    want = [{"kind": "freeze", "change": "F1 taken again after the record", "freeze": "F1",
             "file": "results/v2/frozen/F1.json", "old_sha256": old_f1, "new_sha256": sha256(f1)},
            {"kind": "environment", "freeze": "F1", "file": "results/v2/frozen/F1.json",
             "change": "F1 taken again after the record with Ollama service settings changed",
             "key": "Ollama service settings",
             "old": ENV["ollama_service"]["env"], "new": env["ollama_service"]["env"]},
            {"kind": "environment", "freeze": "F1", "file": "results/v2/frozen/F1.json",
             "change": "F1 taken again after the record with gatewise code_sha256 changed",
             "key": "gatewise code_sha256",
             "old": "g" * 64, "new": "h" * 64}]
    for name in mf.OUTPUTS + ("values_meta",):
        assert read(v2tree.figdata / f"{name}.json")["deviations"] == want, name


def test_v1_still_refuses_a_freeze_taken_again_and_a_changed_provenance_script(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    """v1's default mode is unchanged: neither change passes, with or without --deviation, and v1's record
    keeps no copy of the freezes."""
    root = tmp_path / "tree"
    use_study(monkeypatch, "v1", root)
    build_v1_tree(root)
    runner = root / RUNNER
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("RUNNER = 1\n", encoding="utf-8")
    write_freeze("F3", provenance={RUNNER: sha256(runner)})
    openings = Openings(monkeypatch, {"v1": {"e2e": {i: {"name": n} for i, n in V1_NAMES.items()}}})
    openings.kinds = {"v1": {"room", "dev"}}
    assert mf.main(["--root", str(root), "--record"]) == 0, capsys.readouterr().err
    assert "freeze_contents" not in read(Path(config.FROZEN_DIR) / mf.RECORD_FILE)
    openings.kinds = {"v1": {"room", "dev", "heldout"}}
    runner.write_text("RUNNER = 2\n", encoding="utf-8")
    for args in ((), ("--deviation", "a runner fix")):
        assert mf.main(["--root", str(root), *args]) == 1
        err = capsys.readouterr().err
        assert err == f"refused: frozen files changed after their freeze: {RUNNER} differs from its F3 hash\n", err
    write_freeze("F3", provenance={RUNNER: sha256(runner)}, created="2099-01-03T12:00:00Z")
    for args in ((), ("--deviation", "F3 taken again")):
        assert mf.main(["--root", str(root), *args]) == 1
        assert capsys.readouterr().err == "refused: changed since the record: freeze F3\n"
    assert openings.reads == [] and not (Path(config.RESULTS_DIR) / mf.FIGDATA).exists()


# --------------------------------------------------------------------------- v2: the outputs

@pytest.fixture
def v2run(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> tuple[V2Tree, Openings]:
    """The record, the queue, the openings and the default mode on the v2 tree."""
    openings = Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 0, capsys.readouterr().err
    return v2tree, openings


def test_v2_writes_its_own_figdata(v2run: tuple[V2Tree, Openings]) -> None:
    t, _ = v2run
    assert t.figdata == t.root / "results" / "v2" / "figdata"
    assert sorted(p.stem for p in t.figdata.glob("*.json")) == sorted(mf.OUTPUTS + mf.VALUE_FILES)
    assert not (t.root / "results" / "figdata").exists()
    for name in mf.OUTPUTS + ("values_meta",):
        doc = read(t.figdata / f"{name}.json")
        assert doc["study"] == "v2" and doc["record"] == "results/v2/frozen/analysis.json"
        assert doc["plan"]["tiers"] == [1] and doc["plan"]["d_tier2"] is False
    cov = read(t.figdata / "coverage.json")
    assert cov["summary"]["night"] == V2_NIGHTS[1]
    assert [r["id"] for r in cov["rows"]] == [j.id for j in v2_jobs()]
    blocks = [r["block"] for r in cov["rows"]]
    runs = ["S", "A0", "A1"] + ["H0"] * 12 + ["B"] * 16 + ["C"] * 16 + ["H"] * 32 + ["D"] * 16 + ["H"] * 16
    assert blocks == runs + ["seal"] * 3


def test_v2_reads_every_night_queue(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture) -> None:
    """A later night that ran one job again (--only, a new --night) holds that job's status alone. The analysis
    still finds every job where the earlier nights recorded it, and R_NIGHT_HOURS adds up every night."""
    openings = Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    jobs = run_the_queue(v2tree)
    by_id = {j.id: j for j in jobs}
    redo = "e2e.fold1.natural.CR.heldout"
    later = "2099-01-05"
    write_queue(later, {"format": night.NIGHT_FORMAT, "night": later, "started": "2099-01-05T10:00:00-0700",
                        "resumed": "2099-01-05T10:00:00-0700", "stopped": "2099-01-05T10:30:00-0700",
                        "order": [j.id for j in jobs], "jobs": {redo: entry(by_id[redo], "done", note="found done")}})
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    assert v2tree.main() == 0, capsys.readouterr().err
    cov = read(v2tree.figdata / "coverage.json")
    assert cov["summary"]["night"] == later
    assert [n["night"] for n in cov["summary"]["nights"]] == [*V2_NIGHTS, later]
    rows = {r["id"]: r for r in cov["rows"]}
    for jid in V2_RIGHT:
        assert rows[jid]["status"] == "done" and rows[jid]["usable"], rows[jid]
    assert rows[redo]["night"] == V2_NIGHTS[1] and rows[redo]["seconds"] == 4.0     # the night that ran it
    assert rows["smoke"]["night"] == V2_NIGHTS[0]
    assert rows["squad2.fold1.natural.CR"]["status"] == "stopped"
    shown, raw = read(v2tree.figdata / "values.json"), read(v2tree.figdata / "values_raw.json")
    assert shown["R_JOBS_ABSENT"] == "1"                     # the held-out seal, which no queue recorded
    assert raw["R_NIGHT_HOURS"] == pytest.approx(6 + 12 + 5 / 3600 + 0.5)
    cost = read(v2tree.figdata / "cost.json")
    assert [n["night"] for n in cost["nights"]] == [*V2_NIGHTS, later]
    assert cost["night_wall_s"] == pytest.approx((18.5 * 3600) + 5)


def test_v2_merges_the_status_of_every_night(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v2", tmp_path)
    write_queue("n1", {"started": "2099-01-02T19:00:00-0700",
                       "jobs": {"a": {"status": "done", "seconds": 3.0}, "b": {"status": "failed"},
                                "c": {"status": "stopped"}}})
    n2 = {"started": "2099-01-03T19:00:00-0700",
          "jobs": {"a": {"status": "done", "note": "found done"}, "b": {"status": "done", "seconds": 2.0},
                   "c": {"status": "skipped", "reason": "needs b"}}}
    write_queue("n2", n2)
    n3 = {"started": "2099-01-04T19:00:00-0700", "jobs": {"b": {"status": "failed"}}}
    write_queue("n3", n3)
    got = mf.queue_jobs("n3", n3)
    assert got["a"] == {"status": "done", "seconds": 3.0, "night": "n1"}      # done stays with the night that ran it
    assert got["b"] == {"status": "done", "seconds": 2.0, "night": "n2"}      # a later failure does not undo it
    assert got["c"] == {"status": "skipped", "reason": "needs b", "night": "n2"}
    assert [n["night"] for n in mf.night_spans("n3", n3)] == ["n1", "n2", "n3"]
    write_queue("n4", {"jobs": {}})
    with pytest.raises(mf.Refused, match="no start time"):
        mf.queue_jobs("n3", n3)
    use_study(monkeypatch, "v1", tmp_path)
    assert mf.queue_jobs("n3", n3) == n3["jobs"] and not mf.multi_night()


def test_v2_has_no_fold_3_row_or_key(v2run: tuple[V2Tree, Openings]) -> None:
    t, _ = v2run
    paired = read(t.figdata / "paired.json")["rows"]
    assert paired and not [r for r in paired if r["fold"] in ("3", "pooled_1_3")]
    assert {r["fold"] for r in paired if r["task"] == "ALL"} <= {"pooled", "1"}
    shown = read(t.figdata / "values.json")
    meta = read(t.figdata / "values_meta.json")
    for k in ("R_ALL_NAT_CR_BASE_F3_DIFF", "R_ALL_PLA_CR_BASE_F3_LO", "R_F3_SAME_SIGN_K", "R_F3_SAME_SIGN_N",
              "R_PLANTED_CR_NAMED_F3_K", "R_PLANTED_CR_NAMED_F3_N"):
        assert k not in shown and "no fold 3" in meta["absent"][k], k
    assert not [k for k in shown if "_F3_" in k]


def test_v2_leaves_out_and_names_the_keys_its_plan_has_no_input_for(v2run: tuple[V2Tree, Openings]) -> None:
    t, _ = v2run
    shown = read(t.figdata / "values.json")
    raw = read(t.figdata / "values_raw.json")
    meta = read(t.figdata / "values_meta.json")
    absent = meta["absent"]
    assert set(shown) == set(raw) == set(meta["kinds"]) and not set(absent) & set(shown)
    for prefix in ("R_ROOM_", "R_ABL_", "R_PLANTED_ORACLE_", "R_MINSIG_ABL_"):
        gone = [k for k in absent if k.startswith(prefix)]
        assert gone and not [k for k in shown if k.startswith(prefix)], prefix
    assert "no room opening" in absent[next(k for k in absent if k.startswith("R_ROOM_"))]
    assert "CR-noquote is not in the plan of study v2" in absent["R_ABL_NOQUOTE_KEPT"]
    for cid in ("CR-zerobreak", "J1.5", "TT-repair"):
        k = f"R_{mf.cond_tok(cid)}_KEPT"
        assert k not in shown and absent[k] == f"{cid} is not in the plan of study v2"
    assert not [k for k in shown if "ORACLE" in k or "NOSPLIT" in k]
    # the planned rows stay, numbers or "not run" with their reason
    for k in ("R_E2E_NAT_CR_BASE_DIFF", "R_E2E_NAT_CR_REFLECT_BEATS", "R_SQUAD2_PLA_CR_BASE_DIFF", "R_JOBS_T1_PLANNED",
              "R_CR_KEPT_N", "R_E2E_NAT_CRFLOORK3_SCORE"):
        assert k in shown, k
    assert shown["R_SQUAD2_PLA_CR_BASE_DIFF"] == mf.NOT_RUN and meta["left_out"]["R_SQUAD2_PLA_CR_BASE_DIFF"]
    assert shown["R_JOBS_T2_PLANNED"] == "0" and shown["R_JOBS_T3_PLANNED"] == "0"


def test_v2_families_are_v1s_restricted_to_its_plan(v2run: tuple[V2Tree, Openings]) -> None:
    t, _ = v2run
    fams = read(t.figdata / "paired.json")["families"]
    assert set(fams) == {"P", "S", "PT.nat", "PT.pla", "ST.nat", "ST.pla"}
    assert [(r["a"], r["b"], r["variant"]) for r in fams["P"]] == [("CR", "BASE", v) for v in VARIANTS]
    assert [r["task"] for r in fams["PT.nat"]] == list(TASKS) and [r["task"] for r in fams["ST.pla"]] == list(TASKS)
    assert all(r["fold"] == "pooled" for f in fams.values() for r in f)


def test_v2_cr_minus_cr_floork3_is_descriptive(v2run: tuple[V2Tree, Openings]) -> None:
    t, _ = v2run
    paired = read(t.figdata / "paired.json")["rows"]
    rows = by_row(paired, task="e2e", variant="natural", a="CR", b=mf.FLOOR_K3)
    assert sorted(r["fold"] for r in rows) == ["1", "2", "pooled"]
    cr = {f: item_scores(V2_RIGHT[f"e2e.fold{f}.natural.CR.heldout"]) for f in ("1", "2")}
    fl = {f: item_scores(V2_RIGHT[f"e2e.fold{f}.natural.CR-floorK3.heldout"]) for f in ("1", "2")}
    pooled = stats.pool_folds({f: stats.paired(fl[f], cr[f])["diffs"] for f in ("1", "2")})
    p = by_row(rows, fold="pooled")[0]
    assert p["n"] == len(V2_NAMES) and p["mean_diff"] == pytest.approx(sum(pooled.values()) / len(pooled))
    assert p["family"] == "descriptive" and p["p_holm"] is None
    assert p["helps"] is None and p["no_harm"] is None and p["beats"] is None
    for v in VARIANTS:
        assert by_row(paired, task="ALL", variant=v, a="CR", b=mf.FLOOR_K3, fold="pooled")
        assert by_row(paired, task="squad2", variant=v, a="CR", b=mf.FLOOR_K3, fold="pooled")
    raw = read(t.figdata / "values_raw.json")
    assert raw["R_E2E_NAT_CR_FLOORK3_DIFF"] == pytest.approx(p["mean_diff"])
    assert raw["R_E2E_NAT_CR_FLOORK3_N"] == len(V2_NAMES)
    assert "R_E2E_NAT_CR_FLOORK3_PHOLM" not in raw and "R_E2E_NAT_CR_FLOORK3_HELPS" not in raw
    assert "R_ALL_NAT_CR_FLOORK3_DIFF" in raw and raw["R_SQUAD2_NAT_CR_FLOORK3_DIFF"] is None
    pooled_floor = stats.pool_folds({f: fl[f] for f in ("1", "2")})
    assert raw["R_E2E_NAT_CRFLOORK3_SCORE"] == pytest.approx(sum(pooled_floor.values()) / len(pooled_floor))
    scores = read(t.figdata / "scores.json")["rows"]
    assert by_row(scores, task="e2e", variant="natural", fold="pooled", condition=mf.FLOOR_K3, field=None,
                  subset=None)[0]["n"] == len(V2_NAMES)
    assert (raw["R_CRFLOORK3_KEPT_N"], raw["R_CRFLOORK3_RUNS_WITH_KEPT_K"], raw["R_CRFLOORK3_RUNS_WITH_KEPT_N"]) \
        == (1, 1, 2)


def test_v2_mr_sensitivity_leaves_out_the_items_whose_mr_is_one_of_v1s(v2run: tuple[V2Tree, Openings]) -> None:
    t, openings = v2run
    doc = read(t.figdata / "paired.json")["mr_sensitivity"]
    assert doc["task"] == "e2e" and doc["prior_study"] == "v1" and doc["reason"] is None
    assert (doc["items"], doc["shared"], doc["shared_mrs"], doc["prior_mrs"]) == (8, 2, 2, 3)
    keep = [i for i in V2_NAMES if i not in ("h1", "h2")]
    base = item_scores(V2_RIGHT["e2e.heldout.natural.BASE"])
    cr = {f: item_scores(V2_RIGHT[f"e2e.fold{f}.natural.CR.heldout"]) for f in ("1", "2")}
    pooled = stats.pool_folds({f: {i: x for i, x in stats.paired(base, cr[f])["diffs"].items() if i in keep}
                               for f in ("1", "2")})
    row = next(r for r in doc["rows"] if (r["variant"], r["b"]) == ("natural", "BASE"))
    assert row["fold"] == "pooled" and row["family"] == "descriptive" and row["items_left_out"] == 2
    assert row["n"] == len(keep) and row["mean_diff"] == pytest.approx(sum(pooled.values()) / len(keep))
    assert (row["helped"], row["hurt"]) == (sum(x > 0 for x in pooled.values()), sum(x < 0 for x in pooled.values()))
    assert row["folds"]["1"]["n"] == len(keep)
    full = by_row(read(t.figdata / "paired.json")["rows"], task="e2e", variant="natural", fold="pooled", a="CR",
                  b="BASE")[0]
    assert full["n"] == len(V2_NAMES) and full["mean_diff"] != pytest.approx(row["mean_diff"])
    assert row["claim_full"] == {"helps": full["helps"], "no_harm": full["no_harm"]}
    raw = read(t.figdata / "values_raw.json")
    assert (raw["R_E2E_MR_SHARED_K"], raw["R_E2E_MR_SHARED_N"]) == (2, 8)
    assert raw["R_E2E_NAT_CR_BASE_NEWMR_DIFF"] == pytest.approx(row["mean_diff"])
    assert raw["R_E2E_NAT_CR_BASE_NEWMR_N"] == len(keep)
    assert raw["R_E2E_NAT_CR_REFLECT_NEWMR_N"] == len(keep) and "R_E2E_NAT_CR_REFLECT_NEWMR_BEATS" in raw
    assert raw["R_E2E_PLA_CR_BASE_NEWMR_DIFF"] is None
    assert "R_MR_CLAIMS_CHANGED" in raw
    # v1's gold is read under v1's settings only, for v1's held-out ids of e2e, and v2's only under v2's
    v1_reads = [r for r in openings.reads if r["study"] == "v1"]
    assert v1_reads and all(r == {"study": "v1", "splits": "splits.json", "markers": "", "task": "e2e",
                                  "ids": sorted(V1_HELDOUT), "kind": "heldout"} for r in v1_reads)
    v2_reads = [r for r in openings.reads if r["study"] == "v2"]
    assert v2_reads and all((r["splits"], r["markers"], r["task"], r["kind"]) == ("splits_v2.json", "v2", "e2e",
                                                                                   "heldout") for r in v2_reads)
    assert all(set(r["ids"]) <= set(V2_NAMES) for r in v2_reads)


def test_v2_mr_row_is_named_when_v1s_gold_does_not_read(v2tree: V2Tree, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture) -> None:
    openings = Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev"}}       # v1's held-out marker not there
    assert v2tree.main() == 0, capsys.readouterr().err
    doc = read(v2tree.figdata / "paired.json")["mr_sensitivity"]
    assert doc["shared"] is None and "do not read" in doc["reason"]
    raw = read(v2tree.figdata / "values_raw.json")
    meta = read(v2tree.figdata / "values_meta.json")
    assert raw["R_E2E_NAT_CR_BASE_NEWMR_DIFF"] is None and raw["R_E2E_MR_SHARED_K"] is None
    assert "do not read" in meta["left_out"]["R_E2E_NAT_CR_BASE_NEWMR_DIFF"]
    assert raw["R_E2E_NAT_CR_BASE_DIFF"] is not None, "the main rows do not wait for the sensitivity row"


def test_v2_check_mode_reads_no_gold_and_writes_outside_results(v2tree: V2Tree, tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch,
                                                                 capsys: pytest.CaptureFixture) -> None:
    openings = Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    openings.kinds = {"v2": {"dev", "heldout"}, "v1": {"room", "dev", "heldout"}}
    before = snapshot(v2tree.root / "results")
    for where in ("results/v2/figdata", "results/figdata", "results"):
        assert v2tree.main("--check", "--out", str(v2tree.root / where)) == 1
        assert "writes nothing under results/" in capsys.readouterr().err
    out = tmp_path / "check"
    assert v2tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    assert snapshot(v2tree.root / "results") == before and openings.reads == []
    shown = read(out / "values.json")
    assert shown["R_CRFLOORK3_KEPT_N"] == "1"
    assert not [k for k in shown if k.startswith(("R_ROOM_", "R_ABL_"))]
    assert shown["R_E2E_NAT_CR_BASE_NEWMR_DIFF"] == mf.NOT_RUN


def test_v2_dry_run_lists_no_absent_key(v2tree: V2Tree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture) -> None:
    Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    capsys.readouterr()
    assert v2tree.main("--check", "--dry-run", "--out", str(tmp_path / "check")) == 0
    printed = capsys.readouterr().out
    assert "  R_E2E_NAT_CR_FLOORK3_DIFF\n" in printed and "  R_E2E_NAT_CR_BASE_NEWMR_DIFF\n" in printed
    assert "  R_ROOM_" not in printed and "_F3_" not in printed and "  R_ABL_" not in printed


def test_v2_refuses_a_queue_that_is_not_its_plan(v2tree: V2Tree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture) -> None:
    Openings(monkeypatch, v2_gold())
    assert v2tree.main("--record") == 0, capsys.readouterr().err
    run_the_queue(v2tree)
    q = Path(config.RESULTS_DIR) / "night" / V2_NIGHTS[1] / "queue.json"
    doc = read(q)
    doc["order"] = list(reversed(doc["order"]))
    q.write_text(json.dumps(doc), encoding="utf-8")
    assert v2tree.main("--check", "--out", str(tmp_path / "check")) == 1
    assert "does not match the plan of study v2" in capsys.readouterr().err


def test_v1_tree_has_no_v2_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """v1's conditions file has no CR-floorK3, so v1 gets neither the comparison nor its keys."""
    use_study(monkeypatch, "v1", tmp_path)
    copy_tasks(tmp_path)
    conds = conditions.load_conditions()
    assert mf.FLOOR_K3 not in conds
    jobs = night.plan(conds, d_tier2=True)
    ctx = mf.Ctx(gold=True, night_id=V1_NIGHT, deviation=None, conds=conds, jobs=jobs, d_tier2=True, queue={},
                 natural=None, room=None, registry=None, dev_seal=None, heldout_seal=None)
    assert "CR_FLOORK3" not in [c.token for c in mf.comparisons(ctx)]
    assert mf.unplanned_keys(ctx) == [] and not mf.floor_planned(ctx)
    vals = mf.Values()
    mf.declare_skeleton(ctx, vals, "x")
    assert not [k for k in vals.raw if "FLOORK3" in k or "NEWMR" in k or "MR_SHARED" in k]


def test_v2_floor_comparison_takes_fold_1_when_the_plan_has_only_fold_1(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    use_study(monkeypatch, "v2", tmp_path)
    copy_tasks(tmp_path)
    conds = conditions.load_conditions()
    jobs = [j for j in v2_jobs() if not (j.condition == mf.FLOOR_K3 and j.fold == "fold2")]
    ctx = mf.Ctx(gold=True, night_id="n", deviation=None, conds=conds, jobs=jobs, d_tier2=False, queue={},
                 natural=None, room=None, registry=None, dev_seal=None, heldout_seal=None)
    comp = mf.floor_comp(ctx)
    assert (comp.token, comp.shape, comp.key_label) == ("CR_FLOORK3", "fold1", "1")
    full = mf.Ctx(gold=True, night_id="n", deviation=None, conds=conds, jobs=v2_jobs(), d_tier2=False,
                  queue={}, natural=None, room=None, registry=None, dev_seal=None, heldout_seal=None)
    assert mf.floor_comp(full).shape == "folds"


def test_v2_rounds_a_half_away_from_zero_and_v1_keeps_its_strings(monkeypatch, tmp_path):
    use_study(monkeypatch, "v2", tmp_path)
    assert mf.display(0.0045, "points") == "0.5"
    assert mf.display(0.2275, "pct") == "22.8"
    assert mf.display(-0.2275, "points") == "-22.8"
    assert mf.display(0.125, "ratio") == "0.13"
    assert mf.display(1234.25, "rate") == "1,234.3"
    assert mf.display(-0.0004, "points") == "0.0"
    use_study(monkeypatch, "v1", tmp_path)
    assert mf.display(0.0045, "points") == f"{100 * 0.0045:.1f}"
    assert mf.display(0.2275, "pct") == f"{100 * 0.2275:.1f}"
