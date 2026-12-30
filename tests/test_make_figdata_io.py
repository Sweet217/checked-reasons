"""The modes and outputs of scripts/make_figdata.py on a synthetic repository tree in tmp_path.

The tree holds copies of the task specs, the conditions and the planted registry (no data, no reference, no gold),
synthetic freezes, stage seals, a room gate result, a call log and a night queue whose order is the rebuilt plan.
No job of the queue is usable: some are stopped, one failed, the room gate's skips are skipped, one is done but
not sealed, and the later tiers are absent. Every test patches checked_reasons.llm.chat and socket connects to
raise, and patches the gold functions of cr_eval.reference: the openings are simulated by patching
`reference.opened` and `reference.read_marker`, never by an opening.

Cases: --check (gold-free, refuses to write under results/), --record (once), the default mode refusing before
both openings and on a record that does not fit, --dry-run writing nothing, --root on the synthetic tree, jobs that
did not run left out and named (never counted as zero), and every output having the shape that paper/build.py
and paper/figures.py read.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import socket
import sys
from pathlib import Path
from typing import Any

import pytest

from checked_reasons import conditions, config, llm
from cr_eval import reference

from eval_tree import load_script

REPO = Path(__file__).resolve().parent.parent
mf = load_script("make_figdata")
night = load_script("run_night")
seal = load_script("seal")

# v1's names (the tests here are v1's, and the script's own module constants are the study of the process)
V1_NIGHT = mf.STUDIES["v1"]["night"]
V1_CALL_LOG_NAME = config.study_settings("v1")["CALL_LOG_NAME"]
V1_PREREG = mf.STUDIES["v1"]["prereg"]
TASKS = ("squad2", "e2e", "banking77", "cord")
CLOSED_TASK = "cord"                          # the room gate closes its natural arm in the synthetic tree
STARTED = "2026-12-28T19:00:00-0700"
STOPPED = "2026-12-29T07:00:05-0700"
STOP_REASON = "07:00 reached"
FAIL_ERROR = "RuntimeError: synthetic failure"
UNSEALED = "squad2.heldout.natural.BASE"      # done in the queue, but its folder holds no seal
HEADER_KEYS = ("format", "name", "made_at", "script_sha256", "record", "deviation", "inputs", "left_out", "rows")
INPUT_KEYS = ("heldout_seal", "dev_seal", "queue", "registry", "call_log_prefix")
LEFT_OUT_KEYS = ("what", "job", "status", "reason")
RESULT_KEY = re.compile(r"^R_[A-Z0-9_]+$")
PROSE_KEY = re.compile(r"^(R_.*_TEXT|R_DISCUSSION_.*|R_CONCLUSION|R_ROOM_GATE|R_TIERS_REACHED|R_SETTINGS_ORIGIN)$")
REASON_JOB = re.compile(r"^([A-Za-z0-9_.+-]+): (.+)$")
PAIRED_KEYS = ("task", "variant", "fold", "a", "b", "n", "mean_diff", "lo", "hi", "helped", "hurt", "unchanged",
               "only_base", "only_other", "sign_p", "p_holm", "p_holm8", "family", "fold_means", "helps",
               "no_harm", "beats", "cluster_lo", "cluster_hi", "cluster_claim_changed", "fold_free", "subsample",
               "runs", "reason")
PAIRED_NUMBERS = ("mean_diff", "lo", "hi", "helped", "hurt", "unchanged", "only_base", "only_other", "sign_p",
                  "p_holm", "p_holm8", "cluster_lo", "cluster_hi")
SCORES_KEYS = ("task", "variant", "fold", "condition", "field", "subset", "n", "score", "lo", "hi", "fold_free",
               "reason")
COVERAGE_KEYS = ("id", "tier", "block", "kind", "task", "fold", "variant", "condition", "status", "reason",
                 "seconds", "usable", "in_heldout_seal", "problem")
TIER_COUNTS = ("planned", "done", "usable", "stopped", "failed", "skipped", "absent", "interrupted")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


if not (REPO / "paper" / "build.py").exists():
    pytest.skip("paper/ (the paper's build) is not in this copy of the repository", allow_module_level=True)

build = _load("cr_paper_build_io", REPO / "paper" / "build.py")
figures = _load("cr_paper_figures_io", REPO / "paper" / "figures.py")


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(base: Path) -> dict[str, str]:
    """Every file under base with its sha256 (directories by name, so an empty folder counts too)."""
    out: dict[str, str] = {}
    if not base.exists():
        return out
    for p in sorted(base.rglob("*")):
        out[str(p.relative_to(base))] = sha256(p) if p.is_file() else "dir"
    return out


# --------------------------------------------------------------------------- guards: no model, no socket, no gold

class Calls:
    def __init__(self) -> None:
        self.chat: list[Any] = []
        self.gold: list[Any] = []


@pytest.fixture(autouse=True)
def guards(monkeypatch: pytest.MonkeyPatch) -> Calls:
    calls = Calls()

    def chat(*a: Any, **k: Any) -> Any:
        calls.chat.append((a, k))
        raise AssertionError("make_figdata called llm.chat")

    def connect(self: Any, *a: Any, **k: Any) -> Any:
        raise AssertionError(f"make_figdata opened a socket to {a}")

    def gold(*a: Any, **k: Any) -> Any:
        calls.gold.append((a, k))
        raise reference.NotOpened("synthetic tree: no gold before the simulated opening")

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: connect(None, *a))
    monkeypatch.setattr(reference, "load_reference", gold)
    monkeypatch.setattr(reference, "load_opening", gold)
    return calls


def simulate_openings(monkeypatch: pytest.MonkeyPatch, kinds: set[str], opened_at: str = "2099-01-01T00:00:00Z",
                      gold: Any = None) -> list[Any]:
    """Patch reference so that `kinds` read as opened (no marker is written, no opening runs). `gold` replaces
    load_reference (default: an empty map, as no usable run asks for gold); returns the recorded gold calls."""
    seen: list[Any] = []

    def marker(kind: str) -> dict[str, Any] | None:
        return {"kind": kind, "format": reference.MARKER_FORMAT, "opened_at": opened_at} if kind in kinds else None

    def load(task_id: str, ids: Any, *, kind: str) -> dict[str, Any]:
        seen.append((task_id, list(ids), kind))
        if kind not in kinds:
            raise reference.NotOpened(kind)
        return gold(task_id, ids, kind) if gold else {}

    monkeypatch.setattr(reference, "opened", lambda kind: kind in kinds)
    monkeypatch.setattr(reference, "read_marker", marker)
    monkeypatch.setattr(reference, "load_reference", load)
    return seen


# --------------------------------------------------------------------------- the synthetic tree

class Tree:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.tasks = root / "tasks"
        self.results = root / "results"
        self.frozen = self.results / "frozen"
        self.runs = self.results / "runs"
        self.queue_path = self.results / "night" / V1_NIGHT / "queue.json"
        self.log = self.results / "calls" / V1_CALL_LOG_NAME
        self.record = self.frozen / mf.RECORD_FILE
        self.figdata = self.results / mf.FIGDATA
        self.prereg = root / V1_PREREG
        self.jobs: list[Any] = []
        self.queue: dict[str, Any] = {}

    def main(self, *args: str) -> int:
        return mf.main(["--root", str(self.root), *args])

    def job(self, jid: str) -> Any:
        return next(j for j in self.jobs if j.id == jid)

    def write_queue(self) -> None:
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self.queue_path.write_text(json.dumps(self.queue, indent=1), encoding="utf-8")

    def stage_seal(self, stage: str, runs: dict[str, str]) -> None:
        n = self.log.stat().st_size
        doc = {"stage": stage, "sealed_at": "2026-12-29T14:00:00Z", "runs": runs, "expected": [],
               "freezes": seal.freeze_hashes(self.frozen),
               "call_log": {"path": "results/calls/" + V1_CALL_LOG_NAME, "present": True, "log_bytes": n,
                            "log_sha256": seal.prefix_sha256(self.log, n)}}
        seal.stage_path(stage, self.frozen).write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def _queue_entries(jobs: list[Any]) -> dict[str, dict[str, Any]]:
    """Tier 1 reached and stopped (one loop failed, one fixed run done but unsealed), the room gate's skips
    skipped, tiers 2 and 3 never reached (absent), except TT-repair, which the stop marked "stopped" as on the
    real night (its runner would have skipped it: it has none)."""
    out: dict[str, dict[str, Any]] = {}
    failed = False
    for j in jobs:
        base = {"tier": j.tier, "block": j.block, "kind": j.kind}
        if j.skip:
            out[j.id] = {**base, "status": "skipped", "reason": j.skip}
        elif j.id == UNSEALED:
            out[j.id] = {**base, "status": "done", "seconds": 12.5}
        elif j.tier == 1 and j.kind == "loop" and not failed:
            out[j.id] = {**base, "status": "failed", "error": FAIL_ERROR}
            failed = True
        elif j.tier in (0, 1) or j.kind == "test_time":
            out[j.id] = {**base, "status": "stopped", "reason": STOP_REASON}
    return out


@pytest.fixture
def tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Tree:
    t = Tree(tmp_path / "tree")
    t.tasks.mkdir(parents=True)
    for name in ["conditions.json", "planted_registry.json"] + [f"{x}{s}" for x in TASKS
                                                                  for s in (".json", ".parse.json")]:
        shutil.copyfile(REPO / "tasks" / name, t.tasks / name)
    (t.root / "data").mkdir()
    (t.root / "reference").mkdir()
    t.prereg.parent.mkdir()
    t.prereg.write_text("# Pre-registration\n\nA synthetic pre-registration for the tests.\n", encoding="utf-8")
    for k, v in mf.root_settings(t.root).items():
        monkeypatch.setattr(config, k, v)
    t.frozen.mkdir(parents=True)
    for f in seal.FREEZES:
        (t.frozen / f"{f}.json").write_text(json.dumps({"layer": f, "files": {}}), encoding="utf-8")
    t.runs.mkdir(parents=True)
    t.log.parent.mkdir(parents=True)
    lines = [{"experiment": "A0/squad2", "status": 200, "requested": "qwen3:8b", "served": "qwen3:8b",
              "usage": {"prompt_tokens": 100, "completion_tokens": 20}, "latency_ms": 1500},
             {"experiment": "A0/e2e", "status": 429, "requested": "qwen3:8b",
              "usage": {}, "latency_ms": 10},
             {"experiment": "elsewhere/x", "status": 200, "requested": "qwen3:32b", "served": "qwen3:32b",
              "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "latency_ms": 100}]
    t.log.write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    arm = {x: x != CLOSED_TASK for x in TASKS}
    room = {"natural_arm": arm, "tasks": {x: {"errors": 3 if arm[x] else 0, "n": 60, "share": (3 if arm[x] else 0)
                                              / 60, "threshold": 0.02, "passes": arm[x]} for x in TASKS}}
    (t.results / "room_gate.json").write_text(json.dumps(room, indent=1), encoding="utf-8")
    conds = conditions.load_conditions(t.tasks / "conditions.json")
    t.jobs = night.plan(conds, d_tier2=True, natural_arm=arm)
    t.queue = {"format": night.NIGHT_FORMAT, "night": V1_NIGHT, "started": STARTED, "resumed": STARTED,
               "stopped": STOPPED, "order": [j.id for j in t.jobs], "jobs": _queue_entries(t.jobs)}
    t.write_queue()
    (t.runs / UNSEALED).mkdir()
    (t.runs / UNSEALED / "manifest.json").write_text(json.dumps({"run_id": UNSEALED}), encoding="utf-8")
    t.stage_seal("dev", {})
    t.stage_seal("heldout", {})
    return t


def read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_default(tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> list[Any]:
    """--record before the (simulated) openings, then the default mode after them."""
    assert tree.main("--record") == 0, capsys.readouterr().err
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 0, capsys.readouterr().err
    return seen


# --------------------------------------------------------------------------- --check

def test_check_writes_gold_free_outputs_only_to_out(tree: Tree, tmp_path: Path, guards: Calls,
                                                    capsys: pytest.CaptureFixture) -> None:
    before = snapshot(tree.results)
    out = tmp_path / "check"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    assert snapshot(tree.results) == before, "--check wrote under results/"
    names = sorted(p.stem for p in out.glob("*.json"))
    assert names == sorted(mf.GOLD_FREE_OUTPUTS + mf.VALUE_FILES)
    assert guards.chat == [] and guards.gold == []
    for name in mf.GOLD_FREE_OUTPUTS:
        doc = read(out / f"{name}.json")
        assert doc["mode"] == "check"
        assert doc["inputs"]["call_log_prefix"] == seal.prefix_sha256(tree.log, tree.log.stat().st_size)


@pytest.mark.parametrize("where", ["results/figdata", "results", "results/frozen/x", "results/runs/new"])
def test_check_refuses_out_under_results(tree: Tree, where: str, capsys: pytest.CaptureFixture) -> None:
    before = snapshot(tree.results)
    assert tree.main("--check", "--out", str(tree.root / where)) == 1
    assert "writes nothing under results/" in capsys.readouterr().err
    assert snapshot(tree.results) == before


def test_check_needs_out(tree: Tree, capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--check") == 1
    assert "--out" in capsys.readouterr().err


def test_check_dry_run_writes_nothing(tree: Tree, tmp_path: Path, guards: Calls, capsys: pytest.CaptureFixture
                                      ) -> None:
    before = snapshot(tree.root)
    out = tmp_path / "check"
    assert tree.main("--check", "--dry-run", "--out", str(out)) == 0
    assert not out.exists()
    assert snapshot(tree.root) == before
    printed = capsys.readouterr().out
    for name in mf.GOLD_FREE_OUTPUTS + mf.VALUE_FILES:
        assert f"would write {out / (name + '.json')}" in printed
    assert guards.chat == [] and guards.gold == []


def test_check_reads_no_gold_even_after_the_openings(tree: Tree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture) -> None:
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main("--check", "--out", str(tmp_path / "check")) == 0, capsys.readouterr().err
    assert seen == []


def test_root_reads_the_given_tree_not_the_repository(tree: Tree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture) -> None:
    """With config pointed elsewhere, --root alone decides what is read."""
    for k in ("RESULTS_DIR", "RUNS_DIR", "FROZEN_DIR", "TASKS_DIR", "CALL_LOG"):
        monkeypatch.setattr(config, k, tmp_path / "nowhere" / k)
    out = tmp_path / "check"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    cov = read(out / "coverage.json")
    assert [r["id"] for r in cov["rows"]] == tree.queue["order"]
    assert cov["inputs"]["queue"] == sha256(tree.queue_path)
    assert cov["inputs"]["heldout_seal"] == sha256(seal.stage_path("heldout", tree.frozen))
    assert cov["inputs"]["registry"] == sha256(tree.tasks / "planted_registry.json")
    assert not (tmp_path / "nowhere").exists()


def test_root_order_mismatch_is_refused(tree: Tree, tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    tree.queue["order"] = list(reversed(tree.queue["order"]))
    tree.write_queue()
    assert tree.main("--check", "--out", str(tmp_path / "check")) == 1
    assert "order matches neither" in capsys.readouterr().err


# --------------------------------------------------------------------------- --record

def test_record_writes_the_record_once(tree: Tree, guards: Calls, capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0, capsys.readouterr().err
    rec = read(tree.record)
    assert rec["format"] == mf.RECORD_FORMAT
    assert rec["script"] == "scripts/make_figdata.py"
    assert rec["sha256"] == sha256(REPO / "scripts" / "make_figdata.py")
    assert mf.parse_time(rec["recorded_at"]) is not None
    assert rec["freezes"] == {f: sha256(tree.frozen / f"{f}.json") for f in seal.FREEZES}
    assert rec["dev_seal"] == sha256(seal.stage_path("dev", tree.frozen))
    assert rec["heldout_seal"] == sha256(seal.stage_path("heldout", tree.frozen))
    assert rec["scores_present"] is False and rec["figdata_present"] is False
    assert rec["queue_stopped"] == STOPPED
    assert rec["preregistration"] == {"path": "notes/preregistration.md", "sha256": sha256(tree.prereg)}
    assert guards.chat == [] and guards.gold == []
    first = tree.record.read_bytes()
    assert tree.main("--record") == 1
    assert "recorded once" in capsys.readouterr().err
    assert tree.record.read_bytes() == first


def test_record_dry_run_writes_nothing(tree: Tree, capsys: pytest.CaptureFixture) -> None:
    before = snapshot(tree.root)
    assert tree.main("--record", "--dry-run") == 0
    assert snapshot(tree.root) == before
    assert "would write" in capsys.readouterr().out


@pytest.mark.parametrize("case", ["heldout_open", "audit_file", "figdata", "no_dev_seal", "queue_going"])
def test_record_refusals(tree: Tree, case: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
                         ) -> None:
    if case == "heldout_open":
        simulate_openings(monkeypatch, {"dev", "heldout"})
    elif case == "audit_file":
        (tree.results / "scores").mkdir()
        (tree.results / "scores" / "audit.x.json").write_text("{}", encoding="utf-8")
    elif case == "figdata":
        tree.figdata.mkdir()
    elif case == "no_dev_seal":
        seal.stage_path("dev", tree.frozen).unlink()
    elif case == "queue_going":
        del tree.queue["stopped"]
        tree.write_queue()
    assert tree.main("--record") == 1
    assert capsys.readouterr().err.startswith("refused:")
    assert not tree.record.exists()


def test_record_with_dev_gold_open_only_is_allowed(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture) -> None:
    simulate_openings(monkeypatch, {"dev"})
    assert tree.main("--record") == 0, capsys.readouterr().err
    assert tree.record.is_file()


# --------------------------------------------------------------------------- the default mode: refusals

@pytest.mark.parametrize("kinds", [set(), {"dev"}, {"heldout"}])
def test_default_refuses_before_both_openings(tree: Tree, kinds: set[str], guards: Calls,
                                              monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0
    seen = simulate_openings(monkeypatch, kinds)
    before = snapshot(tree.root)
    assert tree.main() == 1
    assert "held-out gold is not open" in capsys.readouterr().err
    assert seen == [] and guards.chat == []
    assert snapshot(tree.root) == before
    assert tree.main("--dry-run") == 1
    assert snapshot(tree.root) == before


def test_default_refuses_without_a_record(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture) -> None:
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 1
    assert "does not exist" in capsys.readouterr().err
    assert seen == [] and not tree.figdata.exists()


def test_default_refuses_a_changed_script(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0
    rec = read(tree.record)
    rec["sha256"] = "0" * 64
    tree.record.write_text(json.dumps(rec), encoding="utf-8")
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 1
    assert "sha256 is not the recorded one" in capsys.readouterr().err
    assert seen == [] and not tree.figdata.exists()


def test_default_refuses_a_record_made_after_the_opening(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0
    seen = simulate_openings(monkeypatch, {"dev", "heldout"}, opened_at="2000-01-01T00:00:00Z")
    assert tree.main() == 1
    assert "not made before the held-out opening" in capsys.readouterr().err
    assert seen == [] and not tree.figdata.exists()


@pytest.mark.parametrize("what", ["F2", "heldout_seal"])
def test_default_refuses_inputs_changed_since_the_record(tree: Tree, what: str, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0
    if what == "F2":
        (tree.frozen / "F2.json").write_text(json.dumps({"layer": "F2", "files": {"x": "y"}}), encoding="utf-8")
    else:
        tree.stage_seal("heldout", {"other": "0" * 64})
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 1
    assert "changed since the record" in capsys.readouterr().err
    assert seen == [] and not tree.figdata.exists()


def test_default_refuses_a_queue_still_going(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                             capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0
    del tree.queue["stopped"]
    tree.write_queue()
    simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 1
    assert "queue" in capsys.readouterr().err
    assert not tree.figdata.exists()


def test_default_dry_run_writes_nothing_and_reads_no_gold(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    before = snapshot(tree.root)
    assert tree.main("--dry-run") == 0, capsys.readouterr().err
    assert snapshot(tree.root) == before
    printed = capsys.readouterr().out
    for name in mf.OUTPUTS + mf.VALUE_FILES:
        assert f"would write {tree.figdata / (name + '.json')}" in printed
    assert seen == []


# --------------------------------------------------------------------------- the default mode: outputs

def test_default_writes_every_output_once(tree: Tree, guards: Calls, monkeypatch: pytest.MonkeyPatch,
                                          capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    names = sorted(p.stem for p in tree.figdata.glob("*.json"))
    assert names == sorted(mf.OUTPUTS + mf.VALUE_FILES)
    assert guards.chat == []
    first = snapshot(tree.figdata)
    assert tree.main() == 1
    assert "writes it once" in capsys.readouterr().err
    assert snapshot(tree.figdata) == first


def test_output_headers(tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    script = sha256(REPO / "scripts" / "make_figdata.py")
    for name in mf.OUTPUTS + ("values_meta",):
        doc = read(tree.figdata / f"{name}.json")
        missing = [k for k in HEADER_KEYS if k not in doc and not (name == "values_meta" and k == "rows")]
        assert not missing, f"{name}.json lacks {missing}"
        assert doc["format"] == mf.FIGDATA_FORMAT == build.FIGDATA_FORMAT
        assert doc["name"] == name
        assert mf.parse_time(doc["made_at"]) is not None
        assert doc["script_sha256"] == script
        assert doc["record"] == "results/frozen/analysis.json"
        assert doc["deviation"] is None
        assert sorted(doc["inputs"]) == sorted(INPUT_KEYS)
        assert doc["inputs"]["heldout_seal"] == sha256(seal.stage_path("heldout", tree.frozen))
        assert doc["inputs"]["dev_seal"] == sha256(seal.stage_path("dev", tree.frozen))
        assert doc["inputs"]["queue"] == sha256(tree.queue_path)
        assert doc["inputs"]["registry"] == sha256(tree.tasks / "planted_registry.json")
        assert doc["inputs"]["call_log_prefix"] == seal.prefix_sha256(tree.log, tree.log.stat().st_size)
        if name == "values_meta":
            assert isinstance(doc["left_out"], dict)
            continue
        assert isinstance(doc["rows"], list)
        for lo in doc["left_out"]:
            assert sorted(lo) == sorted(LEFT_OUT_KEYS), f"{name}.json left_out entry {lo}"
            assert lo["reason"], f"{name}.json leaves out {lo['what']} with no reason"


def test_values_files_are_what_build_reads(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                           capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    shown, raw = read(tree.figdata / "values.json"), read(tree.figdata / "values_raw.json")
    meta = read(tree.figdata / "values_meta.json")
    assert shown and sorted(shown) == sorted(raw)
    assert all(RESULT_KEY.match(k) and not PROSE_KEY.match(k) for k in shown)
    assert all(isinstance(v, str) for v in shown.values())
    assert all(v is None or isinstance(v, (bool, int, float, str)) for v in raw.values())
    for k, v in shown.items():
        assert (v == mf.NOT_RUN) == (raw[k] is None), k
        if raw[k] is None:
            assert meta["left_out"].get(k), f"{k} reads not run with no reason in values_meta.json"
    assert build.results_values() == shown
    assert build.results_deviation() == ""


def test_coverage_names_every_job_that_did_not_run(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    cov = read(tree.figdata / "coverage.json")
    rows = {r["id"]: r for r in cov["rows"]}
    assert list(rows) == tree.queue["order"]
    for r in cov["rows"]:
        assert all(k in r for k in COVERAGE_KEYS), r
    entries = tree.queue["jobs"]
    for jid, r in rows.items():
        e = entries.get(jid)
        if r["kind"] == "test_time":
            # spec 2.2 item 4: TT-repair has no runner; it reads skipped with that reason whatever the queue wrote
            assert (r["status"], r["reason"], r["usable"]) == ("skipped", "no runner in this repository", False)
        elif e is None:
            assert (r["status"], r["reason"], r["usable"]) == ("absent", "the queue never reached it", False)
        else:
            assert r["status"] == e["status"]
            if e["status"] in ("stopped", "skipped", "failed"):
                assert r["reason"] == (e.get("reason") or e.get("error")), jid
    tt = [r for r in cov["rows"] if r["kind"] == "test_time"]
    assert tt and all(entries[r["id"]]["status"] == "stopped" for r in tt), "the tree must hold the stopped TT-repair"
    unsealed = rows[UNSEALED]
    assert unsealed["status"] == "done" and unsealed["usable"] is False and "not sealed" in unsealed["problem"]
    named = {lo["job"]: lo for lo in cov["left_out"]}
    for jid, r in rows.items():
        if r["kind"] in night.RUN_KINDS:
            assert jid in named, f"{jid} is not usable but not named in left_out"
            assert named[jid]["status"] == r["status"]
    summary = cov["summary"]
    assert (summary["started"], summary["stopped"], summary["night"]) == (STARTED, STOPPED, V1_NIGHT)
    for t in ("1", "2", "3"):
        c = summary["by_tier"][t]
        assert all(k in c for k in TIER_COUNTS)
        rs = [r for r in cov["rows"] if str(r["tier"]) == t]
        assert c["planned"] == len(rs)
        for s in ("done", "stopped", "failed", "skipped", "absent"):
            assert c[s] == sum(r["status"] == s for r in rs)
    shown = read(tree.figdata / "values.json")
    for s in ("stopped", "failed", "skipped", "absent"):
        n = sum(r["status"] == s for r in cov["rows"])
        assert shown[f"R_JOBS_{s.upper()}"] == f"{n:,}"
    assert shown["R_JOBS_T2_USABLE"] == "0" and shown["R_QUEUE_STOPPED_AT"] == "07:00"


def _assert_named(row: dict[str, Any], planned: set[str], what: str) -> None:
    assert row["reason"], f"{what}: no reason"
    m = REASON_JOB.match(row["reason"])
    assert m and m.group(1) in planned, f"{what}: reason {row['reason']!r} does not start with a planned job id"


def test_paired_rows_without_runs_are_named_not_zero(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    planned = {j.id for j in tree.jobs}
    doc = read(tree.figdata / "paired.json")
    rows = doc["rows"]
    assert rows
    for r in rows:
        assert all(k in r for k in PAIRED_KEYS), f"paired row lacks {[k for k in PAIRED_KEYS if k not in r]}"
        what = f"paired {r['task']} {r['variant']} {r['a']}-{r['b']} fold {r['fold']}"
        assert r["n"] == 0, what
        assert all(r[k] is None for k in PAIRED_NUMBERS), f"{what}: a number without runs"
        assert r["helps"] is None and r["no_harm"] is None and r["beats"] is None, f"{what}: a claim without runs"
        if r["task"] != "ALL":
            _assert_named(r, planned, what)
        else:
            assert r["reason"], what
    for t in TASKS + ("ALL",):
        for v in ("natural", "planted"):
            for b in ("BASE", "REFLECT"):
                got = [r for r in rows if (r["task"], r["variant"], r["a"], r["b"], r["fold"])
                       == (t, v, "CR", b, "pooled")]
                assert len(got) == 1, f"{len(got)} pooled CR-{b} rows for {t} {v}"
    closed = next(r for r in rows if (r["task"], r["variant"], r["a"], r["b"], r["fold"])
                  == (CLOSED_TASK, "natural", "CR", "BASE", "pooled"))
    assert "skipped" in closed["reason"] and night.NO_ROOM in closed["reason"]
    shown = read(tree.figdata / "values.json")
    for key in ("R_SQUAD2_NAT_CR_BASE_HELPED", "R_SQUAD2_NAT_CR_BASE_N", "R_ALL_PLA_CR_BASE_HURT",
                "R_ALL_NAT_CR_BASE_DIFF", "R_E2E_PLA_CR_BASE_HELPS", "R_E2E_PLA_CR_BASE_PHOLM",
                "R_SQUAD2_PLA_CR_HURT_K", "R_BANKING77_NAT_BASE_SCORE"):
        assert shown.get(key) == mf.NOT_RUN, f"{key} reads {shown.get(key)!r}, not 'not run'"


def test_holm_families_keep_their_size_with_p_one(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    doc = read(tree.figdata / "paired.json")
    fam = doc.get("families")
    assert isinstance(fam, dict) and fam, "paired.json has no families"
    sizes = {"P": 2, "S": 2, "PT.nat": 4, "PT.pla": 4, "ST.nat": 4, "ST.pla": 4}
    for name, m in sizes.items():
        tests = fam.get(name)
        assert tests is not None, f"family {name} missing"
        n_closed = 1 if name.endswith(".nat") else 0     # the closed natural arm is not a planned test
        assert len(tests) == m - n_closed, f"family {name}: {len(tests)} tests"
        for t in tests:
            p = t.get("p") if isinstance(t, dict) else None
            assert p == 1, f"family {name}: a test without runs enters with p {p!r}"


def test_scores_rows_without_runs_are_named(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                            capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    planned = {j.id for j in tree.jobs}
    rows = read(tree.figdata / "scores.json")["rows"]
    assert rows
    for r in rows:
        assert all(k in r for k in SCORES_KEYS), f"scores row lacks {[k for k in SCORES_KEYS if k not in r]}"
        what = f"scores {r['task']} {r['variant']} {r['condition']} {r['fold']} {r['field']} {r['subset']}"
        assert r["n"] == 0 and r["score"] is None and r["lo"] is None and r["hi"] is None, what
        _assert_named(r, planned, what)
    whole = {(r["task"], r["variant"], r["condition"]) for r in rows
             if r["fold"] == "pooled" and r["field"] is None and r["subset"] is None}
    for t in TASKS:
        for v in ("natural", "planted"):
            for c in build.MAIN_CONDITIONS:
                assert (t, v, c) in whole, f"no pooled whole-task scores row for {c} on {t} {v}"


def test_scores_field_and_subset_rows_are_written_when_not_run(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                               capsys: pytest.CaptureFixture) -> None:
    """Spec 2.3 and 5.2: the per-field rows (e2e, cord) and the has-answer and no-answer rows (squad2) of a planned
    condition are written with n 0 and the job's reason when its run is not usable, as the whole-task row is."""
    run_default(tree, monkeypatch, capsys)
    rows = read(tree.figdata / "scores.json")["rows"]
    missing = []
    for t in mf.FIELD_ROW_TASKS:
        names = [f["name"] for f in read(tree.tasks / f"{t}.json")["fields"]]
        for v in ("natural", "planted"):
            for c in build.MAIN_CONDITIONS:
                got = {r["field"] for r in rows if (r["task"], r["variant"], r["condition"], r["fold"])
                       == (t, v, c, "pooled") and r["field"] is not None}
                missing += [f"{t} {v} {c} field {n}" for n in names if n not in got]
    for v in ("natural", "planted"):
        for c in build.MAIN_CONDITIONS:
            got = {r["subset"] for r in rows if (r["task"], r["variant"], r["condition"], r["fold"])
                   == (mf.SUBSET_TASK, v, c, "pooled") and r["subset"] is not None}
            missing += [f"{mf.SUBSET_TASK} {v} {c} subset {x}" for x in ("has_answer", "no_answer") if x not in got]
    assert not missing, f"{len(missing)} planned scores rows not written, e.g. {missing[:3]}"


def test_gold_outputs_name_what_they_leave_out(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                               capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    planted_doc = read(tree.figdata / "planted.json")
    for r in planted_doc["rows"]:
        if r.get("cause") != "ALL" and r.get("restoration") is None and r.get("cr_may_act"):
            assert r.get("reason"), f"planted row {r.get('cause')} {r.get('condition')} has no reason"
    funnel = read(tree.figdata / "funnel.json")
    assert "totals" in funnel and "per_run" in funnel
    for r in funnel["rows"]:
        assert all(k in r for k in ("bucket", "k", "n", "chance", "lo", "hi", "reason")), r
        if not r["n"]:
            assert r["reason"], f"funnel bucket {r['bucket']} with n 0 has no reason"
    for r in read(tree.figdata / "ablations.json")["rows"]:
        if r.get("figure") is True and r.get("delta_net") is None:
            assert r.get("reason"), f"ablation {r.get('condition')} has no value and no reason"
    shown = read(tree.figdata / "values.json")
    for key in ("R_CR_KEPT_N", "R_CR_DEV_WON", "R_FLAGS_N", "R_PLANTED_CR_NAMED_K", "R_ABL_TESTS_N",
                "R_CR_DRIFT_N", "R_ALL_NAT_CR_CALLS_PER_HELPED"):
        assert key in shown, f"{key} is not written"


# Keys that rest on the queue, the call log, the room gate or the drawing alone, not on a run's outputs: a number
# is right for them even when no run is usable.
RUN_FREE_KEYS = re.compile(r"^R_(JOBS_|ROOM_|COST_|NIGHT_HOURS$|QUEUE_STOPPED_AT$"
                           r"|SHARED_(FIRST_PASS|BOTH|CR_ONLY)_CALLS$|REST_PLOTTED_N$|[A-Z0-9]+_TASKS_K$)")


def test_no_key_counts_runs_that_did_not_run_as_zero(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                     capsys: pytest.CaptureFixture) -> None:
    """No run of the tree is usable, so every key that rests on runs reads "not run" with its reason (spec 2.3)."""
    run_default(tree, monkeypatch, capsys)
    shown = read(tree.figdata / "values.json")
    meta = read(tree.figdata / "values_meta.json")
    counted = {k: v for k, v in shown.items() if v != mf.NOT_RUN and not RUN_FREE_KEYS.match(k)}
    assert counted == {}, f"keys with a value although no run behind them is usable: {counted}"
    assert all(meta["left_out"].get(k) for k, v in shown.items() if v == mf.NOT_RUN)


# --------------------------------------------------------------------------- the readers

def test_figures_read_every_input(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                  capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    for fig, spec in figures.FIGURES.items():
        if spec["input"] is None:
            continue
        rows, digest = figures.load_rows(tree.results, spec["input"])
        assert digest == {f"figdata/{spec['input']}": sha256(tree.figdata / spec["input"])}
        p = spec["prep"](rows)
        assert p.rows == [], f"{fig} drew a row without runs"
        if fig in ("fig2", "fig3"):
            assert p.left_out, f"{fig} names nothing it left out"
            for line in p.left_out:
                assert "0 of 0" not in line and "no run" not in line, f"{fig}: {line!r} does not name the job"


def test_build_tables_read_every_output(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    for name in ("table_main", "table_planted", "table_corrections", "table_cost", "table_ablations", "table_r0",
                 "table_flag_precision", "table_funnel", "table_calls_helped"):
        html = getattr(build, name)()
        if name == "table_corrections":
            continue                                   # built from kept corrections of sealed runs: none here
        assert html, f"build.{name} found nothing to build"
        if name == "table_main":
            assert "Not run:" in html and UNSEALED in html and STOP_REASON in html
            assert "no row in" not in html, "a planned comparison has no row (spec 2.3: it is written, n 0)"


def test_build_reads_check_outputs(tree: Tree, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture) -> None:
    """The gold-free files of --check have the same shape: build reads them from a figdata folder."""
    out = tmp_path / "check_results" / "figdata"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    monkeypatch.setattr(config, "RESULTS_DIR", out.parent)
    assert build.table_corrections() is None          # no kept correction in the tree; it must still read
    for name in ("table_cost", "table_r0", "table_calls_helped"):
        assert getattr(build, name)(), f"build.{name} found nothing in the --check outputs"
    shown = build.results_values()
    cov = read(out / "coverage.json")
    absent = sum(r["status"] == "absent" for r in cov["rows"])
    assert shown["R_JOBS_ABSENT"] == f"{absent:,}"
    assert shown["R_COST_CALLS"] == "1" and shown["R_COST_FAILED"] == "1"
    for key in ("R_SQUAD2_NAT_CR_BASE_DIFF", "R_FLAGS_N"):
        assert shown.get(key) == mf.NOT_RUN


# --------------------------------------------------------------------------- left out and named, with a seal

def test_a_run_with_a_broken_seal_is_left_out_and_named(tree: Tree, tmp_path: Path,
                                                        capsys: pytest.CaptureFixture) -> None:
    jid = "e2e.heldout.planted.BASE"
    d = tree.runs / jid
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"run_id": jid, "config_sha256": "c"}), encoding="utf-8")
    (d / "prompt_v0.json").write_text(json.dumps({"system": "s"}), encoding="utf-8")
    (d / "outputs_heldout.jsonl").write_text('{"id": "x", "values": {}}\n', encoding="utf-8")
    seal.seal_run(jid, call_log=tree.log, runs_dir=tree.runs, frozen_dir=tree.frozen)
    tree.stage_seal("heldout", {jid: sha256(d / "seal.json")})
    tree.queue["jobs"][jid] = {"tier": 1, "block": "B", "kind": "fixed", "status": "done", "seconds": 3.0}
    tree.write_queue()
    out = tmp_path / "check"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    row = next(r for r in read(out / "coverage.json")["rows"] if r["id"] == jid)
    assert row["usable"] is True and row["problem"] is None and row["in_heldout_seal"] is True
    (d / "outputs_heldout.jsonl").write_text('{"id": "x", "values": {"a": "b"}}\n', encoding="utf-8")
    out2 = tmp_path / "check2"
    assert tree.main("--check", "--out", str(out2)) == 0, capsys.readouterr().err
    cov = read(out2 / "coverage.json")
    row = next(r for r in cov["rows"] if r["id"] == jid)
    assert row["usable"] is False and "changed after the seal" in row["problem"]
    named = next(lo for lo in cov["left_out"] if lo["job"] == jid)
    assert "changed after the seal" in named["reason"] and named["status"] == "done"
    assert d.joinpath("outputs_heldout.jsonl").read_text(encoding="utf-8").count('"a"') == 1   # never repaired


def test_check_parses_held_out_outputs_and_names_one_that_does_not_read(tree: Tree, tmp_path: Path, guards: Calls,
                                                                       capsys: pytest.CaptureFixture) -> None:
    """Spec 1.2: --check proves every input parses. A sealed held-out run whose outputs file is not JSON lines is
    left out and named by --check, as the default mode would after the opening, and no gold is read."""
    jid = "e2e.heldout.planted.BASE"
    d = tree.runs / jid
    d.mkdir()
    (d / "manifest.json").write_text(json.dumps({"run_id": jid, "config_sha256": "c"}), encoding="utf-8")
    (d / "prompt_v0.json").write_text(json.dumps({"system": "s"}), encoding="utf-8")
    (d / "outputs_heldout.jsonl").write_text("not json\n", encoding="utf-8")
    seal.seal_run(jid, call_log=tree.log, runs_dir=tree.runs, frozen_dir=tree.frozen)
    tree.stage_seal("heldout", {jid: sha256(d / "seal.json")})
    tree.queue["jobs"][jid] = {"tier": 1, "block": "B", "kind": "fixed", "status": "done", "seconds": 3.0}
    tree.write_queue()
    out = tmp_path / "check"
    assert tree.main("--check", "--out", str(out)) == 0
    err = capsys.readouterr().err
    cov = read(out / "coverage.json")
    row = next(r for r in cov["rows"] if r["id"] == jid)
    assert row["usable"] is False and "held-out outputs do not read" in row["problem"]
    named = next(lo for lo in cov["left_out"] if lo["job"] == jid)
    assert "held-out outputs do not read" in named["reason"]
    assert f"warning: {jid} is left out" in err
    assert not guards.gold


# --------------------------------------------------------------------------- two usable runs, the rest named

E2E_GOLD = {"h1": {"name": "Alimentum"}, "h2": {"name": "Bibimbap"}, "h3": {"name": "Cotto"}, "h4": {"name": "Zizzi"}}
E2E_ANSWERS = {"e2e.heldout.natural.BASE": {"h1": "Alimentum", "h2": "x", "h3": "x", "h4": "x"},
               "e2e.heldout.natural.PLACEBO": {"h1": "Alimentum", "h2": "Bibimbap", "h3": "Cotto", "h4": "x"}}


def _usable_fixed_runs(tree: Tree) -> None:
    hs = {}
    for jid, answers in E2E_ANSWERS.items():
        d = tree.runs / jid
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"run_id": jid, "config_sha256": "c"}), encoding="utf-8")
        (d / "prompt_v0.json").write_text(json.dumps({"system": "s"}), encoding="utf-8")
        with open(d / "outputs_heldout.jsonl", "w", encoding="utf-8") as f:
            for i, v in answers.items():
                f.write(json.dumps({"key": f"{i}::name", "value": v}) + "\n")
        seal.seal_run(jid, call_log=tree.log, runs_dir=tree.runs, frozen_dir=tree.frozen)
        hs[jid] = sha256(d / "seal.json")
        j = tree.job(jid)
        tree.queue["jobs"][jid] = {"tier": j.tier, "block": j.block, "kind": j.kind, "status": "done",
                                   "seconds": 4.0}
    tree.stage_seal("heldout", hs)
    tree.write_queue()


def test_usable_runs_are_scored_and_the_rest_named(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                   capsys: pytest.CaptureFixture) -> None:
    _usable_fixed_runs(tree)
    assert tree.main("--record") == 0, capsys.readouterr().err
    seen = simulate_openings(monkeypatch, {"dev", "heldout"},
                             gold=lambda task, ids, kind: {i: E2E_GOLD[i] for i in ids})
    assert tree.main() == 0, capsys.readouterr().err
    assert seen and all(s == ("e2e", ["h1", "h2", "h3", "h4"], "heldout") for s in seen), seen
    paired = read(tree.figdata / "paired.json")["rows"]
    pb = [r for r in paired if (r["task"], r["variant"], r["a"], r["b"]) == ("e2e", "natural", "PLACEBO", "BASE")]
    assert len(pb) == 1 and pb[0]["fold"] == "pooled" and pb[0]["fold_free"] is True
    r = pb[0]
    assert (r["n"], r["helped"], r["hurt"], r["unchanged"]) == (4, 2, 0, 2)
    assert r["mean_diff"] == pytest.approx(0.5) and r["reason"] is None and r["family"] == "descriptive"
    assert r["lo"] is not None and r["hi"] is not None and r["lo"] <= 0.5 <= r["hi"]
    crb = next(x for x in paired if (x["task"], x["variant"], x["a"], x["b"], x["fold"])
               == ("e2e", "natural", "CR", "BASE", "pooled"))
    assert crb["n"] == 0 and crb["helped"] is None
    _assert_named(crb, {j.id for j in tree.jobs}, "e2e natural CR-BASE pooled")
    assert "CR" in REASON_JOB.match(crb["reason"]).group(1)
    scores = read(tree.figdata / "scores.json")["rows"]
    whole = {r["condition"]: r for r in scores if (r["task"], r["variant"], r["fold"], r["field"], r["subset"])
             == ("e2e", "natural", "pooled", None, None)}
    assert whole["BASE"]["n"] == 4 and whole["BASE"]["score"] == pytest.approx(0.25)
    assert whole["PLACEBO"]["n"] == 4 and whole["PLACEBO"]["score"] == pytest.approx(0.75)
    assert whole["CR"]["n"] == 0 and whole["CR"]["score"] is None and whole["CR"]["reason"]
    shown = read(tree.figdata / "values.json")
    assert shown["R_E2E_NAT_PLACEBO_BASE_DIFF"] == "50.0"
    assert (shown["R_E2E_NAT_PLACEBO_BASE_HELPED"], shown["R_E2E_NAT_PLACEBO_BASE_N"]) == ("2", "4")
    assert shown["R_E2E_NAT_BASE_SCORE"] == "25.0" and shown["R_E2E_NAT_PLACEBO_SCORE"] == "75.0"
    assert shown["R_E2E_NAT_CR_BASE_DIFF"] == mf.NOT_RUN
    cov = {r["id"]: r for r in read(tree.figdata / "coverage.json")["rows"]}
    assert all(cov[j]["usable"] and cov[j]["in_heldout_seal"] for j in E2E_ANSWERS)
    html = build.table_main()
    assert "25.0" in html and "75.0" in html and "Not run:" in html


# --------------------------------------------------------------------------- --deviation and the display rule

def test_deviation_goes_into_every_header_and_moves_the_old_folder_aside(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                                       capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    first = snapshot(tree.figdata)
    rec = read(tree.record)
    rec["sha256"] = "0" * 64
    tree.record.write_text(json.dumps(rec), encoding="utf-8")
    text = "the script changed after the record"
    assert tree.main("--deviation", text) == 0, capsys.readouterr().err
    assert snapshot(tree.results / "figdata.replaced-1") == first
    for name in mf.OUTPUTS + ("values_meta",):
        doc = read(tree.figdata / f"{name}.json")
        assert doc["deviation"] == text, name
        assert doc.get("record_problems"), name
    assert build.results_deviation() == text


def test_deviation_belongs_to_the_default_mode(tree: Tree, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        tree.main("--check", "--out", str(tmp_path / "x"), "--deviation", "why")
    with pytest.raises(SystemExit):
        tree.main("--record", "--deviation", "why")
    assert not (tmp_path / "x").exists() and not tree.record.exists()


@pytest.mark.parametrize("raw, kind, shown", [
    (None, "points", "not run"), (0.1234, "points", "12.3"), (-0.1234, "points", "-12.3"),
    (-0.0004, "points", "0.0"), (3 / 8, "pct", "37.5"), (12345, "count", "12,345"), (0, "count", "0"),
    (0.0004, "p", "below 0.001"), (0.04567, "p", "0.0457"), (1.0, "p", "1.00"), (0.5, "p", "0.500"),
    (1.236, "ratio", "1.24"), (True, "claim", "yes"), (False, "claim", "no"), (12.04, "hours", "12.0"),
    ("07:00", "text", "07:00"),
])
def test_display_rule(raw: Any, kind: str, shown: str) -> None:
    assert mf.display(raw, kind) == shown
    assert "\u2212" not in shown and "\u2013" not in shown and "\u2014" not in shown


# --------------------------------------------------------------------------- frozen files after their freeze

def _freeze_a_file(tree: Tree, rel: str, *, amendable: bool, layer: str = "F1") -> Path:
    """A code file of the synthetic tree, hashed by a freeze as the real F1 hashes checked_reasons/*.py."""
    path = tree.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("VALUE = 1\n", encoding="utf-8")
    doc = {"layer": layer, "files": {rel: sha256(path)}, "amendable": [rel] if amendable else []}
    (tree.frozen / f"{layer}.json").write_text(json.dumps(doc), encoding="utf-8")
    tree.stage_seal("dev", {})            # the stage seals record the freeze hashes of their time
    tree.stage_seal("heldout", {})
    return path


def test_record_refuses_a_frozen_file_that_changed_after_its_freeze(tree: Tree, capsys: pytest.CaptureFixture
                                                                    ) -> None:
    """The record stores the bytes of F1 to F3 only, so a frozen file that changed later would pass unseen."""
    path = _freeze_a_file(tree, "cr_eval/stats.py", amendable=False, layer="F3")
    path.write_text("VALUE = 2\n", encoding="utf-8")
    assert tree.main("--record") == 1
    err = capsys.readouterr().err
    assert "frozen files changed after their freeze" in err and "cr_eval/stats.py" in err
    assert not tree.record.exists()


def test_record_refuses_a_frozen_data_file_that_changed_but_not_a_reference_file(
        tree: Tree, capsys: pytest.CaptureFixture) -> None:
    """data/ files F1 froze (items, splits) are hashed again; reference/ files are left to the openings."""
    path = _freeze_a_file(tree, "data/squad2/items.jsonl", amendable=False)
    path.write_text("VALUE = 2\n", encoding="utf-8")
    assert tree.main("--record") == 1
    err = capsys.readouterr().err
    assert "frozen files changed after their freeze" in err and "data/squad2/items.jsonl" in err
    assert not tree.record.exists()
    path = _freeze_a_file(tree, "reference/squad2/reference.jsonl", amendable=False)
    path.write_text("VALUE = 2\n", encoding="utf-8")
    assert mf.frozen_problems() == []


def test_default_refuses_a_frozen_file_changed_after_the_record_even_with_a_deviation(
        tree: Tree, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    path = _freeze_a_file(tree, "scripts/score_all.py", amendable=False, layer="F3")
    assert tree.main("--record") == 0, capsys.readouterr().err
    path.write_text("VALUE = 2\n", encoding="utf-8")
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    for args in ((), ("--deviation", "a frozen helper changed")):
        assert tree.main(*args) == 1
        err = capsys.readouterr().err
        assert "frozen files changed after their freeze" in err and "scripts/score_all.py" in err
    assert seen == [] and not tree.figdata.exists()


def test_an_amendable_file_is_fixed_by_the_record(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                  capsys: pytest.CaptureFixture) -> None:
    """A file F1 lets change (a parse fix) may differ from F1, but not from the record without a deviation."""
    rel = "checked_reasons/task.py"
    path = _freeze_a_file(tree, rel, amendable=True)
    path.write_text("VALUE = 2\n", encoding="utf-8")               # an allowed parse fix before the record
    assert tree.main("--record") == 0, capsys.readouterr().err
    assert read(tree.record)["amendable"] == {rel: sha256(path)}
    path.write_text("VALUE = 3\n", encoding="utf-8")               # a change after the record
    simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 1
    assert "differ from the record: checked_reasons/task.py" in capsys.readouterr().err
    assert not tree.figdata.exists()
    assert tree.main("--deviation", "a parse fix after the record") == 0, capsys.readouterr().err
    meta = read(tree.figdata / "values_meta.json")
    assert any(rel in p for p in meta["record_problems"])


def test_record_refuses_settings_that_differ_from_f3(tree: Tree, capsys: pytest.CaptureFixture) -> None:
    """The bootstrap resamples, the seed and the claim thresholds come from checked_reasons.config, which F3
    fixes by its config hash; a setting changed after F3 would change every interval without a trace."""
    doc = {"layer": "F3", "files": {}, "settings": {"config_sha256": "0" * 64,
                                                    "config_sha256_excludes": ["RUN_ID", "GATEWAY_URL"]}}
    (tree.frozen / "F3.json").write_text(json.dumps(doc), encoding="utf-8")
    tree.stage_seal("dev", {})
    tree.stage_seal("heldout", {})
    assert tree.main("--record") == 1
    assert "the settings differ from the config hash F3 froze" in capsys.readouterr().err
    doc["settings"]["config_sha256"] = config.sha256(exclude=("RUN_ID", "GATEWAY_URL"))
    (tree.frozen / "F3.json").write_text(json.dumps(doc), encoding="utf-8")
    tree.stage_seal("dev", {})
    tree.stage_seal("heldout", {})
    assert tree.main("--record") == 0, capsys.readouterr().err


# --------------------------------------------------------------------------- spec 14.A: additions before the record

PART_A_FREE = ("R_REFLECT_BUDGET_RUNS_N", "R_REFLECT_OVER_BUDGET_N", "R_REFLECT_EXCESS_CALLS", "R_REFLECT_FLOOR_N",
               "R_STRICT_KEPT_N", "R_STRICT_REFUSE_K", "R_KEPT_ROUND1_N", "R_WORKLIST_NEEDS_EMPTYING_N",
               "R_WORKLIST_PERSISTS_UNDER_RULE_N", "R_WORKLIST_BELOW_MIN_SUPPORT_N")
PART_A_GOLD = ("R_STRICT_REFUSED_WON", "R_STRICT_REFUSED_LOST", "R_PROTECTED_RIGHT_K", "R_PROTECTED_RIGHT_HI",
               "R_AGREE_RIGHT_N", "R_SQUAD2_PROTECTED_RIGHT_LO", "R_CORD_AGREE_RIGHT_K")


def test_check_writes_the_reflect_budget_strict_rounds_and_worklist_named(tree: Tree, tmp_path: Path,
                                                                           capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "check_out"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    rb = read(out / "runs.json")["reflect_budget"]
    planned = {j.id for j in tree.jobs if j.kind == "reflect"}
    assert planned and {r["run"] for r in rb["rows"]} == planned
    assert all(r["reason"] for r in rb["rows"]) and {x["job"] for x in rb["left_out"]} == planned
    assert all(tuple(x) == LEFT_OUT_KEYS for x in rb["left_out"]) and rb["summary"] is None
    summary = read(out / "corrections.json")["summary"]
    assert (summary["strict"], summary["kept_by_round"], summary["worklist"]) == (None, None, None)
    shown, meta = read(out / "values.json"), read(out / "values_meta.json")
    for k in PART_A_FREE:
        assert shown[k] == mf.NOT_RUN and meta["left_out"][k] != mf.NO_GOLD_MODE, k
    for k in PART_A_GOLD:
        assert shown[k] == mf.NOT_RUN and meta["left_out"][k] == mf.NO_GOLD_MODE, k


def test_default_writes_the_protected_rows_named(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    prot = read(tree.figdata / "funnel.json")["protected"]
    assert prot["per_run"] == []
    assert {(r["set"], r["task"]) for r in prot["rows"]} == {(s, t) for s in ("ok", "agree")
                                                              for t in (*TASKS, "ALL")}
    assert all(r["k"] is None and r["reason"] for r in prot["rows"])
    shown = read(tree.figdata / "values.json")
    for k in PART_A_FREE + PART_A_GOLD:
        assert shown[k] == mf.NOT_RUN, k


# --------------------------------------------------------------------------- spec 14.B: additions before the record

def test_check_writes_the_smallest_significant_differences_named(tree: Tree, tmp_path: Path, guards: Calls,
                                                                  capsys: pytest.CaptureFixture) -> None:
    out = tmp_path / "check_out"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    ms = read(out / "coverage.json")["minsig"]
    assert ms["alpha"] == 0.05 and ms["shares_pct"] == [5, 10, 20]
    scopes = {(r["scope"], r["task"], r["variant"]) for r in ms["rows"]}
    assert {("main", t, v) for t in TASKS for v in ("natural", "planted")} <= scopes
    assert {("ablation", t, "planted") for t in TASKS} <= scopes
    assert all(r["n"] is None and r["reason"] for r in ms["rows"])          # no CR held-out run is usable here
    assert {x["what"] for x in ms["left_out"]} == {
        f"smallest significant difference, {r['scope']} {r['condition']} on {r['task']} {r['variant']}"
        for r in ms["rows"]}
    shown, meta = read(out / "values.json"), read(out / "values_meta.json")
    for t in TASKS:
        for pre in ("R_MINSIG", "R_MINSIG_ABL"):
            for suf in ("D05", "D10", "D20"):
                k = f"{pre}_{t.upper()}_{suf}"
                assert shown[k] == mf.NOT_RUN and meta["left_out"][k] != mf.NO_GOLD_MODE, k
        for x in ("NOREVERIFY", "NODISC"):
            k = f"R_{t.upper()}_ABL_{x}_BASE_DIFF"
            assert shown[k] == mf.NOT_RUN and meta["left_out"][k] == mf.NO_GOLD_MODE, k
    assert guards.gold == [] and guards.chat == []


def test_record_refuses_without_the_preregistration(tree: Tree, capsys: pytest.CaptureFixture) -> None:
    tree.prereg.unlink()
    assert tree.main("--record") == 1
    assert "notes/preregistration.md does not exist" in capsys.readouterr().err
    assert not tree.record.exists()


@pytest.mark.parametrize("case", ["changed", "removed", "not_recorded"])
def test_default_treats_a_changed_preregistration_as_a_record_problem(tree: Tree, case: str,
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      capsys: pytest.CaptureFixture) -> None:
    assert tree.main("--record") == 0, capsys.readouterr().err
    if case == "changed":
        tree.prereg.write_text("# Pre-registration\n\nEdited after the record.\n", encoding="utf-8")
    elif case == "removed":
        tree.prereg.unlink()
    else:
        rec = read(tree.record)
        del rec["preregistration"]
        tree.record.write_text(json.dumps(rec), encoding="utf-8")
    seen = simulate_openings(monkeypatch, {"dev", "heldout"})
    assert tree.main() == 1
    err = capsys.readouterr().err
    want = "the record holds no sha256 of" if case == "not_recorded" else "notes/preregistration.md differs"
    assert want in err
    assert seen == [] and not tree.figdata.exists()
    assert tree.main("--deviation", "the pre-registration changed after the record") == 0, capsys.readouterr().err
    meta = read(tree.figdata / "values_meta.json")
    assert any("preregistration.md" in p for p in meta["record_problems"])


def test_default_writes_the_ablation_base_norecur_and_mcnemar_rows_named(tree: Tree,
                                                                        monkeypatch: pytest.MonkeyPatch,
                                                                        capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    abl = read(tree.figdata / "ablations.json")
    rows = [r for r in abl["rows"] if not r["figure"]]
    assert rows and all("heldout_base" in r for r in abl["rows"])
    for r in rows:
        if r["condition"] in mf.BASE_ABLATIONS:
            hb = r["heldout_base"]
            assert (hb["a"], hb["b"], hb["family"]) == (r["condition"], "BASE", "descriptive")
            assert hb["n"] == 0 and hb["reason"], r
        else:
            assert r["heldout_base"] is None
    paired = read(tree.figdata / "paired.json")
    assert not [r for r in paired["rows"] if r["a"] in mf.BASE_ABLATIONS and r["b"] == "BASE"]
    nr = read(tree.figdata / "corrections.json")["norecur"]
    assert nr["role"] == "descriptive" and nr["rows"] == [] and nr["fields"] == []
    assert nr["summary"]["kept"] is None and "no usable CR-norecur" in nr["summary"]["reason"]
    cr = next(r for r in read(tree.figdata / "planted.json")["rows"] if (r["cause"], r["condition"]) == ("ALL", "CR"))
    assert cr["mcnemar_role"] == "descriptive" and cr["mcnemar_note"] == mf.MCNEMAR_NOTE
    shown, meta = read(tree.figdata / "values.json"), read(tree.figdata / "values_meta.json")
    for t in TASKS:
        for x in ("NOREVERIFY", "NODISC"):
            for suf in ("DIFF", "LO", "HI", "N", "HELPED", "HURT"):
                k = f"R_{t.upper()}_ABL_{x}_BASE_{suf}"
                assert shown[k] == mf.NOT_RUN and meta["left_out"][k] != mf.NO_GOLD_MODE, k
        assert shown[f"R_MINSIG_{t.upper()}_D05"] == mf.NOT_RUN


# --------------------------------------------------------------------------- spec 14c: last additions before the record

PART_C_FREE = ("R_REFLECT_MAIN_BUDGET_RUNS_N", "R_REFLECT_MAIN_OVER_BUDGET_N", "R_REFLECT_MAIN_EXCESS_CALLS",
               "R_REFLECT_MAIN_FLOOR_N", "R_REFLECT_OVER_BUDGET_LO", "R_REFLECT_OVER_BUDGET_HI",
               "R_REFLECT_MAIN_OVER_BUDGET_LO", "R_REFLECT_MAIN_OVER_BUDGET_HI", "R_STRICT_REFUSE_LO",
               "R_STRICT_REFUSE_HI", "R_ALL_NAT_CR_CRONLY_CALLS_PER_HELPED", "R_ALL_PLA_CR_CRONLY_CALLS_PER_HELPED",
               "R_SQUAD2_PLA_CR_CRONLY_CALLS_PER_HELPED", "R_REFLECT_MAIN_OVER_TOTAL_N",
               "R_REFLECT_MAIN_OVER_TOTAL_LO", "R_REFLECT_MAIN_TOTAL_EXCESS_CALLS", "R_REFLECT_MAIN_ZERO_BUDGET_N",
               "R_REFLECT_MAIN_ZERO_BUDGET_EXCESS_CALLS", "R_REFLECT_OVER_TOTAL_N", "R_REFLECT_ZERO_BUDGET_N",
               "R_SHARED_BOTH_UNATTRIBUTED_CALLS", "R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS", "R_REFLECT_OVER_TOTAL_LO",
               "R_REFLECT_OVER_TOTAL_HI", "R_REFLECT_MAIN_OVER_TOTAL_HI", "R_REFLECT_TOTAL_EXCESS_CALLS",
               "R_REFLECT_ZERO_BUDGET_EXCESS_CALLS")


def test_check_writes_the_last_gold_free_keys_named(tree: Tree, tmp_path: Path, guards: Calls,
                                                    capsys: pytest.CaptureFixture) -> None:
    """--check on the tree with no usable run: the main-tier REFLECT keys, the Wilson ends, the CR+CR-only rows and
    the Holm-bar differences read "not run" with a reason other than the no-gold one; the stage split of the shared
    pass is a call-log count (this log holds no shared prefix), and the CR+CR-only rows name A0 and A1."""
    out = tmp_path / "check_out"
    assert tree.main("--check", "--out", str(out)) == 0, capsys.readouterr().err
    shown, meta = read(out / "values.json"), read(out / "values_meta.json")
    for k in PART_C_FREE + tuple(f"R_MINSIG{p}_{t.upper()}_{s}_H" for t in TASKS for p in ("", "_ABL")
                                 for s in ("D05", "D10", "D20")):
        assert shown[k] == mf.NOT_RUN and meta["left_out"][k] and meta["left_out"][k] != mf.NO_GOLD_MODE, k
    assert (shown["R_SHARED_BOTH_CALLS"], shown["R_SHARED_CR_ONLY_CALLS"]) == ("0", "0")
    for k in ("R_PLANTED_CR_FOUND_LO", "R_E2E_ABL_CR_BASE_DIFF", "R_BANKING77_ABL_CR_BASE_N"):
        assert shown[k] == mf.NOT_RUN and meta["left_out"][k] == mf.NO_GOLD_MODE, k
    ch = read(out / "calls_helped.json")
    assert ch["shared_split"]["both"] == 0 and ch["shared_split"]["attribution_reason"].startswith("A0: ")
    crs = [r for r in ch["rows"] if r["condition"] == mf.CR_ONLY_ROW]
    assert {(r["task"], r["variant"]) for r in crs} >= {("ALL", "natural"), ("ALL", "planted")}
    assert all(r["calls"] is None and r["reason"] for r in crs)
    ms = read(out / "coverage.json")["minsig"]
    assert ms["unit"] == "points" and ms["reading"] == mf.MINSIG_NOTE
    main = [r for r in ms["rows"] if r["scope"] == "main" and r["variant"] == "planted"]
    assert main and all(r["holm_m"] == len(TASKS) for r in main)
    abl = [r for r in ms["rows"] if r["scope"] == "ablation"]
    assert abl and all(r["holm_m"] == len(night.ABLATIONS) for r in abl if r["variant"] == "planted")
    closed = [r for r in ms["rows"] if r["variant"] == "natural" and r["task"] == CLOSED_TASK]
    assert closed and all(r["holm_m"] == 0 and r["splits_holm"] == [] for r in closed)   # in no family
    assert read(out / "runs.json")["reflect_budget"]["summary"] is None
    assert guards.gold == [] and guards.chat == []


def test_default_writes_cr_minus_base_on_the_ablation_items_named(tree: Tree, monkeypatch: pytest.MonkeyPatch,
                                                                  capsys: pytest.CaptureFixture) -> None:
    run_default(tree, monkeypatch, capsys)
    abl = read(tree.figdata / "ablations.json")
    rows = [r for r in abl["rows"] if not r["figure"]]
    assert rows and all("heldout_cr_base" in r for r in abl["rows"])
    for r in rows:
        hc = r["heldout_cr_base"]
        assert (hc["a"], hc["b"], hc["family"]) == ("CR", "BASE", "descriptive")
        assert hc["n"] == 0 and hc["reason"] and hc["subsample"], r
    assert all(r["heldout_cr_base"] is None for r in abl["rows"] if r["figure"])
    paired = read(tree.figdata / "paired.json")
    assert not [r for r in paired["rows"] if (r["a"], r["b"], r["fold"]) == ("CR", "BASE", "1") and r["subsample"]]
    shown, meta = read(tree.figdata / "values.json"), read(tree.figdata / "values_meta.json")
    for t in TASKS:
        for suf in ("DIFF", "LO", "HI", "N", "HELPED", "HURT"):
            k = f"R_{t.upper()}_ABL_CR_BASE_{suf}"
            assert shown[k] == mf.NOT_RUN and meta["left_out"][k] != mf.NO_GOLD_MODE, k
    for k in ("R_PLANTED_CR_FOUND_LO", "R_PLANTED_CR_KEPT_HI", "R_STRICT_REFUSE_LO", "R_REFLECT_MAIN_FLOOR_N"):
        assert shown[k] == mf.NOT_RUN and meta["left_out"][k], k
    corr = read(tree.figdata / "corrections.json")
    assert corr["rows"] == []                                           # no usable CR run: nothing to read
