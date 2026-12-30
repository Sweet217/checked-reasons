"""The reasons behind one run's corrections, written out for a person to check.

    uv run python scripts/report_reasons.py RUN [RUN ...] [--out DIR]
    uv run python scripts/report_reasons.py --all [--out DIR]
    uv run python scripts/report_reasons.py RUN --stdout

RUN is a run id under config.RUNS_DIR or a run folder. The report is built from the run's own records only:
manifest.json, history.json, prompt_final.json, candidates.jsonl, critiques_roundN.jsonl, decisions_roundN.jsonl
and worklist.jsonl (each one optional, so a run that stopped early still gets a report). It never reads gold and
never imports cr_eval. --all leaves out the folders interrupted runs left behind ("<run_id>.interrupted-N") unless
--interrupted is given. For each run it writes, into OUT/<run folder name>/ (default results/reports/<run_id>/):

    reasons.md      the kept corrections, each with its instruction text, the checked reasons it rests on (quote
                    or code witness), its effect and the checks it passed; the refused corrections with the check
                    that refused them and the strict counterfactual; faults per verdict and round; the worklist.
    decisions.csv   one row per decision record (a staged output that was FLAG or changed).
    worklist.csv    one row per worklist entry (what the method recorded and did not act on).

The run folder itself is never written: a seal hashes every file in it, so a report written there would show as
"added after the seal". An output folder inside a run folder, or one that holds a seal or other run records, is
refused, and so are two runs that would share one report folder.

In both CSV files the columns a person fills in sit after the recorded reason and before the machine's own
judgment of the same row (re-verification, agreement, keep decision), so the person reads the input, the values
and the reason, decides, and only then reads what the machine concluded. An empty value is written "(empty)" so
that a blank cell always means "not filled in by the person".
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, records  # noqa: E402
from checked_reasons.types import (  # noqa: E402
    KEEP_CHECK_IDS,
    KEEP_CHECKS,
    TRANSITIONS,
    WORK_KINDS,
    Allowance,
    BadFormat,
    Decision,
    Error,
    WorkItem,
    decode_value,
)

REPORT_FILES = ("reasons.md", "decisions.csv", "worklist.csv")
SEAL_FILE = "seal.json"
EMPTY_SHOWN = "(empty)"

# K id of each keep check, for display ("K5 breaks").
CHECK_ID: dict[str, str] = {name: kid for kid, name in KEEP_CHECK_IDS.items()}
CHECK_TEXT: dict[str, str] = {
    "recurrence": "the cluster had too few checked members, or none left after the stale refresh",
    "non_vacuous": "the field had too few accepted outputs to measure breaks on",
    "disc_test": (f"the {config.DISC_TARGETS} + {config.DISC_CONTROLS} sample: too few targets changed, or the "
                  "controls broke more than the allowance"),
    "fixes": "too few FLAG outputs were fixed on the whole fold",
    "breaks": "breaks and vetoes over every field exceeded the allowance",
    "kind": "a support-kind rule emptied a FLAG output, or emptied others more often than the placebo did",
    "floor": "the field lost more filled outputs since v0 than the coverage floor allows",
    "net": "fixes and fills did not outnumber breaks and vetoes",
    "errors": "a staging call failed",
    "deferred": "the staging was put off to a later round (not a final refusal)",
}
# K1's text when the run asked the staged field for more than one checked member (config.K1_FIELD_MIN, v2's 3);
# with one (v1) CHECK_TEXT's is used, so a v1 report reads as before
RECURRENCE_FIELD_TEXT = ("the cluster had too few checked members, or the staged field kept fewer than {n} of them "
                         "after the stale refresh")
INTERRUPTED = ".interrupted-"   # a folder left by an interrupted run, renamed aside by the loop or the night runner
RUN_RECORDS = ("manifest.json", "history.json", "worklist.jsonl", "candidates.jsonl")
WORK_TEXT: dict[str, str] = {
    "needs_emptying": "support faults whose fix is an empty output, which a support rule may not make",
    "persists_under_rule": "faults that remain under their own rule in the same field",
    "below_min_support": "clusters with fewer checked members than the recurrence threshold",
    "unchecked": "faults without a quote found in the input, with a failed claim, or with an unparsed critique",
    "refused": "corrections staged and refused, with the check that refused them",
    "withheld": "checked faults in a field a rule may not enter (revolt guard, a field not produced)",
}
EFFECT_SHOWN = ("flag", "fixed", "unfixed", "broke", "vetoed", "drift", "side_fixed", "side_broke", "filled",
                "emptied", "changed", "errors")

# Column order of decisions.csv: where, what changed, the recorded reason, the person's check, then the machine.
DECISION_COLUMNS: tuple[str, ...] = (
    "run_id", "condition", "fold", "variant", "round", "rule_id", "staged_field", "field", "item_id",
    "base_version", "staged_version", "pre_class",
    "old_value", "new_value",
    "target_verdict", "target_quote", "target_found_in_window", "target_found_in_input", "target_witness",
    "person", "person_reason_right", "person_new_value_right", "person_note",
    "transition", "new_verdict", "new_status", "new_quote", "new_witness", "contradiction", "agree_before",
    "agree_after", "kept", "decided_by", "strict_break", "strict_kept", "strict_decided_by", "call_ids",
)
WORKLIST_COLUMNS: tuple[str, ...] = (
    "run_id", "kind", "round", "field", "item_id", "verdict", "rule_id", "detail",
    "person", "person_agrees", "person_note",
    "check",
)
PERSON_COLUMNS = frozenset({"person", "person_reason_right", "person_new_value_right", "person_note",
                            "person_agrees"})


class ReportError(Exception):
    """A run folder that cannot be reported, or an output folder that may not be written."""


# --------------------------------------------------------------------------- reading a run

@dataclass
class Run:
    """Everything a run left behind that the report reads (raw JSON data except decisions and worklist)."""

    run_dir: Path
    run_id: str
    manifest: dict[str, Any] = field(default_factory=dict)
    history: dict[str, Any] = field(default_factory=dict)
    prompt_final: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = field(default_factory=list)
    critiques: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    decisions: list[Decision] = field(default_factory=list)
    worklist: list[WorkItem] = field(default_factory=list)
    sealed: bool = False

    @property
    def versions(self) -> list[dict[str, Any]]:
        return list(self.history.get("versions") or [])

    @property
    def refusals(self) -> list[dict[str, Any]]:
        return list(self.history.get("refusals") or [])

    @property
    def kept_rules(self) -> dict[str, dict[str, Any]]:
        return dict(self.history.get("rules") or {})

    @property
    def allowance(self) -> Allowance | None:
        """The run's break allowance, from the manifest (None when the run stopped before measuring it)."""
        data = self.manifest.get("allowance")
        if not isinstance(data, Mapping):
            return None
        names = {f.name for f in dataclasses.fields(Allowance)}
        try:
            return Allowance(**{k: v for k, v in data.items() if k in names})
        except TypeError:
            return None

    @property
    def k1_field_min(self) -> int:
        """The checked members K1 asked the staged field to keep (K1_FIELD_MIN): the setting the run recorded in its
        manifest, else 1 (v1's value; v1's runs predate the setting)."""
        v = (self.manifest.get("settings") or {}).get("K1_FIELD_MIN")
        return v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else 1

    def check_text(self, check: str) -> str:
        """What a keep check found, as the report says it, for this run (K1 names the run's field minimum)."""
        name = KEEP_CHECK_IDS.get(check, check)
        if name == "recurrence" and self.k1_field_min > 1:
            return RECURRENCE_FIELD_TEXT.format(n=self.k1_field_min)
        return CHECK_TEXT.get(name, "")

    def allowed_breaks(self, effect: Mapping[str, Any] | None) -> int | None:
        """Breaks plus vetoes a staging with this Effect was allowed (K5), or None when unknown."""
        a = self.allowance
        if a is None or not effect or "protected" not in effect:
            return None
        return a.breaks_allowed(int(effect.get("protected") or 0))

    def meta(self, key: str) -> str:
        """A run attribute from the manifest, else from the history or the decision records."""
        for source in (self.manifest, self.manifest.get("run") or {}):
            if isinstance(source, Mapping) and source.get(key) not in (None, ""):
                return str(source[key])
        if key == "task" and self.history.get("task"):
            return str(self.history["task"])
        if key == "variant" and self.history.get("variant"):
            return str(self.history["variant"])
        for d in self.decisions:
            v = getattr(d, key, "")
            if v not in (None, ""):
                return str(v)
        return ""


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReportError(f"{path}: not JSON ({exc.msg}, line {exc.lineno})") from None


def _round_of(path: Path, stem: str) -> int:
    m = re.fullmatch(rf"{stem}_round(\d+)\.jsonl", path.name)
    return int(m.group(1)) if m else -1


def run_dir_of(run: str | Path, runs_dir: Path | None = None) -> Path:
    """A run folder from a run id (under config.RUNS_DIR) or a path."""
    p = Path(run)
    if p.is_dir():
        return p
    return Path(runs_dir if runs_dir is not None else config.RUNS_DIR) / str(run)


def load_run(run: str | Path, runs_dir: Path | None = None) -> Run:
    """Read one run's records. Raises ReportError for a missing folder or one with no records at all."""
    run_dir = run_dir_of(run, runs_dir)
    if not run_dir.is_dir():
        raise ReportError(f"no run folder {run_dir}")
    out = Run(run_dir=run_dir, run_id=run_dir.name)
    if (run_dir / "manifest.json").is_file():
        data = _read_json(run_dir / "manifest.json")
        out.manifest = data if isinstance(data, dict) else {}
    if (run_dir / "history.json").is_file():
        data = _read_json(run_dir / "history.json")
        out.history = data if isinstance(data, dict) else {}
    if (run_dir / "prompt_final.json").is_file():
        data = _read_json(run_dir / "prompt_final.json")
        out.prompt_final = data if isinstance(data, dict) else None
    out.candidates = records.read_jsonl(run_dir / "candidates.jsonl")
    for path in sorted(run_dir.glob("critiques_round*.jsonl"), key=lambda p: _round_of(p, "critiques")):
        out.critiques[_round_of(path, "critiques")] = records.read_jsonl(path)
    for path in sorted(run_dir.glob("decisions_round*.jsonl"), key=lambda p: _round_of(p, "decisions")):
        out.decisions.extend(records.read_decisions(path))
    if (run_dir / "worklist.jsonl").is_file():
        out.worklist = records.Worklist.load(run_dir / "worklist.jsonl").entries
    out.sealed = (run_dir / SEAL_FILE).is_file()
    if out.manifest.get("run_id"):
        out.run_id = str(out.manifest["run_id"])
    if not (out.manifest or out.history or out.decisions or out.worklist or out.critiques or out.candidates):
        raise ReportError(f"{run_dir} holds no run records")
    return out


def all_runs(runs_dir: Path | None = None, *, interrupted: bool = False) -> list[Path]:
    """Every run folder under config.RUNS_DIR that holds a history, decision records or a worklist. A folder an
    interrupted run left behind (renamed "<run_id>.interrupted-N", its manifest still naming the run id) is left
    out unless `interrupted`: its records are not the run's."""
    base = Path(runs_dir if runs_dir is not None else config.RUNS_DIR)
    if not base.is_dir():
        return []
    out = []
    for p in sorted(base.iterdir()):
        if not interrupted and INTERRUPTED in p.name:
            continue
        if p.is_dir() and ((p / "history.json").is_file() or (p / "worklist.jsonl").is_file()
                           or any(p.glob("decisions_round*.jsonl"))):
            out.append(p)
    return out


# --------------------------------------------------------------------------- showing values

def show_value(value: Any) -> str:
    """One output value as a person reads it: "(empty)", the text, list entries joined by "; ", or the error."""
    if isinstance(value, (dict, list)) or value is None:
        try:
            value = decode_value(value)
        except ValueError:
            return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Error):
        return f"(call failed: {str(value)})"
    if isinstance(value, BadFormat):
        return f"(bad format: {value.witness}) {str(value)}".rstrip()
    if isinstance(value, list):
        return "; ".join(str(v) for v in value) if value else EMPTY_SHOWN
    text = str(value)
    return text if text != "" else EMPTY_SHOWN


def _flag(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def check_label(name: str) -> str:
    """ "K5 breaks" for a keep check, the name itself for anything else ("kept", "stale")."""
    if not name:
        return ""
    name = KEEP_CHECK_IDS.get(name, name)
    return f"{CHECK_ID[name]} {name}" if name in CHECK_ID else name


def md_cell(text: Any, limit: int | None = 160) -> str:
    """Text safe inside a markdown table cell: one line, pipes escaped, long text cut with a marker."""
    s = " ".join(str(text).split())
    if limit is not None and len(s) > limit:
        s = s[: limit - 3].rstrip() + "..."
    return s.replace("\\", "\\\\").replace("|", "\\|")


def md_table(head: Sequence[str], rows: Iterable[Sequence[Any]], limit: int | None = 160) -> list[str]:
    out = ["| " + " | ".join(md_cell(h, None) for h in head) + " |",
           "|" + "|".join("---" for _ in head) + "|"]
    for row in rows:
        out.append("| " + " | ".join(md_cell(c, limit) for c in row) + " |")
    return out


# --------------------------------------------------------------------------- rows for the CSV files

def decision_row(run: Run, d: Decision) -> dict[str, str]:
    row = {
        "run_id": d.run_id or run.run_id,
        "condition": d.condition or run.meta("condition"),
        "fold": d.fold or run.meta("fold"),
        "variant": d.variant or run.meta("variant"),
        "round": str(d.round),
        "rule_id": d.rule_id,
        "staged_field": d.staged_field or d.field,
        "field": d.field,
        "item_id": d.item_id,
        "base_version": d.base_version,
        "staged_version": d.staged_version,
        "pre_class": d.pre_class,
        "old_value": show_value(d.old_value),
        "new_value": show_value(d.new_value),
        "target_verdict": d.target_verdict,
        "target_quote": d.target_quote,
        "target_found_in_window": _flag(d.target_found_in_window) if d.target_verdict else "",
        "target_found_in_input": _flag(d.target_found_in_input) if d.target_verdict else "",
        "target_witness": d.target_witness,
        "transition": d.transition,
        "new_verdict": d.new_verdict,
        "new_status": d.new_status,
        "new_quote": d.new_quote,
        "new_witness": d.new_witness,
        "contradiction": d.contradiction,
        "agree_before": _flag(d.agree_before),
        "agree_after": _flag(d.agree_after),
        "kept": _flag(d.kept),
        "decided_by": check_label(d.decided_by),
        "strict_break": _flag(d.strict_break),
        "strict_kept": _flag(d.strict_kept),
        "strict_decided_by": check_label(d.strict_decided_by),
        "call_ids": " ".join(d.call_ids),
    }
    for c in PERSON_COLUMNS & set(DECISION_COLUMNS):
        row[c] = ""
    return {c: row[c] for c in DECISION_COLUMNS}


def _transition_order(t: str) -> int:
    return TRANSITIONS.index(t) if t in TRANSITIONS else len(TRANSITIONS)


def decision_rows(run: Run) -> list[dict[str, str]]:
    """decisions.csv rows, by round, staged version, field and item (the order a person checks them in)."""
    ds = sorted(run.decisions, key=lambda d: (d.round, _version_number(d.staged_version), d.staged_field or d.field,
                                              d.field, d.item_id))
    return [decision_row(run, d) for d in ds]


def worklist_rows(run: Run) -> list[dict[str, str]]:
    order = {k: i for i, k in enumerate(WORK_KINDS)}
    entries = sorted(run.worklist, key=lambda w: (order.get(w.kind, len(order)), w.round, w.field, w.item_id))
    out = []
    for w in entries:
        row = {"run_id": run.run_id, "kind": w.kind, "round": str(w.round), "field": w.field,
               "item_id": w.item_id, "verdict": w.verdict, "rule_id": w.rule_id, "detail": w.detail,
               "check": check_label(w.check)}
        for c in PERSON_COLUMNS & set(WORKLIST_COLUMNS):
            row[c] = ""
        out.append({c: row[c] for c in WORKLIST_COLUMNS})
    return out


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, str]]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="raise")
        w.writeheader()
        for row in rows:
            w.writerow(row)
            n += 1
    return n


# --------------------------------------------------------------------------- the markdown report

def _version_number(vid: str) -> int:
    m = re.fullmatch(r"v(\d+)", vid or "")
    return int(m.group(1)) if m else -1


def _member_reason(m: Mapping[str, Any]) -> str:
    if m.get("witness"):
        return f"witness: {m['witness']}"
    if m.get("quote"):
        found = "found in the shown input" if m.get("found_in_window") else "not found in the shown input"
        return f'"{m["quote"]}" ({found})'
    return "(no quote)"


def _breaks(e: Mapping[str, Any]) -> int:
    """K5's quantity: breaks plus vetoes plus side breaks, over every field."""
    return int(e.get("broke", 0) or 0) + int(e.get("vetoed", 0) or 0) + int(e.get("side_broke", 0) or 0)


def _effect_line(effect: Mapping[str, Any] | None, allowed: int | None = None) -> str:
    if not effect:
        return "Effect: not recorded."
    e = dict(effect)
    flag, fixed = int(e.get("flag", 0) or 0), int(e.get("fixed", 0) or 0)
    parts = [f"fixed {fixed} of {flag} FLAG outputs"]
    parts += [f"{k.replace('_', ' ')} {int(e.get(k, 0) or 0)}" for k in EFFECT_SHOWN if k not in ("flag", "fixed")]
    net = (fixed + int(e.get("side_fixed", 0) or 0) + int(e.get("filled", 0) or 0) - int(e.get("broke", 0) or 0)
           - int(e.get("vetoed", 0) or 0) - int(e.get("side_broke", 0) or 0))
    parts.append(f"net {net}")
    protected = int(e.get("protected", 0) or 0)
    strict = int(e.get("strict_breaks", 0) or 0)
    tail = f" Protected outputs at the base: {protected}; strict count of changed protected outputs: {strict}."
    if allowed is not None:
        tail += f" Breaks and vetoes {_breaks(e)}, allowed {allowed}."
    return "Effect: " + ", ".join(parts) + "." + tail


def _checks_line(checks: Mapping[str, Any] | None) -> str:
    if not checks:
        return "Checks: not recorded."
    passed = [check_label(k) for k in KEEP_CHECKS if checks.get(k) is True]
    failed = [check_label(k) for k in KEEP_CHECKS if checks.get(k) is False]
    text = "Checks passed: " + (", ".join(passed) if passed else "none")
    if failed:
        text += "; failed: " + ", ".join(failed)
    return text + "."


def _strict_line(outcome: Mapping[str, Any] | None) -> str:
    if not outcome or "strict_kept" not in outcome:
        return ""
    if outcome.get("strict_kept"):
        return "Under the strict reading (no break allowed) it would also have been kept."
    return ("Under the strict reading (no break allowed) it would have been refused by "
            f"{check_label(str(outcome.get('strict_decided_by', '')))}.")


def _decisions_of(run: Run, staged_version: str) -> list[Decision]:
    return [d for d in run.decisions if d.staged_version == staged_version]


def _decision_table(ds: Sequence[Decision]) -> list[str]:
    rows = []
    for d in sorted(ds, key=lambda d: (_transition_order(d.transition), d.field, d.item_id)):
        re_ver = d.new_verdict or ""
        if d.new_quote:
            re_ver += f' "{d.new_quote}"'
        elif d.new_witness:
            re_ver += f" ({d.new_witness})"
        rows.append((d.item_id, d.field, d.pre_class, show_value(d.old_value), show_value(d.new_value),
                     d.transition, re_ver.strip()))
    return md_table(("item", "field", "class before", "before", "after", "transition", "re-verification"), rows)


def _members_table(members: Sequence[Mapping[str, Any]]) -> list[str]:
    rows = [(m.get("item_id", ""), show_value(m.get("value", "")), m.get("verdict", ""), _member_reason(m),
             m.get("note", "")) for m in members]
    return md_table(("item", "value", "verdict", "reason checked against the input", "note"), rows)


def kept_section(run: Run) -> list[str]:
    out = ["## Kept corrections", ""]
    versions = [v for v in run.versions if v.get("id") != "v0" and v.get("rule_id")]
    if not versions:
        out += ["No correction was kept: the final prompt is v0.", ""]
        return out
    rules = run.kept_rules
    for v in versions:
        rid, f = v.get("rule_id", ""), v.get("field", "")
        rule = rules.get(rid, {})
        outcome = (rule.get("outcome") or {}).get(f) if isinstance(rule, Mapping) else None
        out.append(f"### {v.get('id')}: {rid} in {f} (round {v.get('round', '')})")
        out.append("")
        verdict = rule.get("verdict", "") if isinstance(rule, Mapping) else ""
        kind = rule.get("instruction_kind", "") if isinstance(rule, Mapping) else ""
        if verdict or kind:
            out.append(f"Verdict {verdict}, instruction kind {kind}." if kind else f"Verdict {verdict}.")
            out.append("")
        out.append("Instruction written into the rules slot of " + f"{f}:")
        out.append("")
        out.append("> " + " ".join(str(v.get("instruction", "")).split()))
        out.append("")
        out.append(f"Prompt {v.get('prompt_sha8', '')} (parent {v.get('parent', '')}); block of {f} "
                   f"{v.get('block_sha8_before', '')} before, {v.get('block_sha8_after', '')} after.")
        out.append("")
        out.append(_effect_line(v.get("effect"), run.allowed_breaks(v.get("effect"))))
        out.append("")
        out.append(_checks_line(v.get("checks")))
        strict = _strict_line(outcome)
        if strict:
            out += ["", strict]
        out.append("")
        members = list(v.get("members") or [])
        out.append(f"The {len(members)} checked reasons it rests on:")
        out.append("")
        out += _members_table(members) if members else ["(none recorded)"]
        out.append("")
        ds = _decisions_of(run, str(v.get("id", "")))
        out.append(f"Decision records of this staging: {len(ds)}.")
        if ds:
            out.append("")
            out += _decision_table(ds)
        out.append("")
    return out


def refused_section(run: Run) -> list[str]:
    out = ["## Refused corrections", ""]
    refusals = run.refusals
    if not refusals:
        out += ["No staged correction was refused.", ""]
        return out
    by_check = Counter(str(r.get("check", "")) for r in refusals)
    out.append("Refused by check: " + ", ".join(f"{check_label(c)} {n}" for c, n in
                                               sorted(by_check.items(), key=lambda kv: _check_order(kv[0]))) + ".")
    out.append("")
    rows = []
    for r in refusals:
        rule = r.get("rule") or {}
        f = r.get("field", "")
        outcome = (rule.get("outcome") or {}).get(f) or {}
        effect = outcome.get("effect") or {}
        fixed = f"{int(effect.get('fixed', 0) or 0)} of {int(effect.get('flag', 0) or 0)}" if effect else ""
        breaks: Any = _breaks(effect) if effect else ""
        allowed = run.allowed_breaks(effect)
        if effect and allowed is not None:
            breaks = f"{breaks} (allowed {allowed})"
        strict = ""
        if "strict_kept" in outcome:
            strict = "kept" if outcome.get("strict_kept") else check_label(str(outcome.get("strict_decided_by", "")))
        rows.append((r.get("round", ""), rule.get("id", r.get("rule_id", "")), f, check_label(str(r.get("check", ""))),
                     run.check_text(str(r.get("check", ""))),
                     fixed, breaks, strict, r.get("instruction", "")))
    out += md_table(("round", "rule", "field", "refused by", "what that check found", "fixed of FLAG",
                     "breaks and vetoes", "strict reading", "instruction"), rows, limit=220)
    out.append("")
    return out


def _check_order(name: str) -> int:
    name = KEEP_CHECK_IDS.get(name, name)
    return KEEP_CHECKS.index(name) if name in KEEP_CHECKS else len(KEEP_CHECKS)


def faults_section(run: Run) -> list[str]:
    out = ["## Faults found, per round", ""]
    if not run.critiques:
        out += ["No critique file in this run.", ""]
        return out
    rows = []
    for rnd, crits in sorted(run.critiques.items()):
        counts: dict[str, list[int]] = {}
        unparsed = 0
        for c in crits:
            status = c.get("status")
            if status == "unparsed":
                unparsed += 1
                continue
            if status != "fault":
                continue
            v = str(c.get("verdict", ""))
            if isinstance(c.get("checked"), bool):          # the loop writes Critique.checked into each row
                checked = c["checked"]
            else:
                checked = bool(c.get("witness")) or (bool(c.get("quote")) and bool(c.get("found_in_window"))
                                                    and c.get("claim_checked", True) is not False)
            counts.setdefault(v, [0, 0])[0 if checked else 1] += 1
        judged = sum(1 for c in crits if c.get("status") in ("ok", "fault"))
        for v, (checked, unchecked) in sorted(counts.items(), key=lambda kv: (-(sum(kv[1])), kv[0])):
            rows.append((rnd, v, checked + unchecked, checked, unchecked))
        rows.append((rnd, "(all outputs judged)", judged, "", ""))
        if unparsed:
            rows.append((rnd, "(unparsed critiques)", unparsed, "", ""))
    out += md_table(("round", "verdict", "faults", "checked", "unchecked"), rows)
    out += ["", "A fault is checked when it carries a code witness, or a quote found in the shown input with every "
                "claim passing its code check; only checked faults may become rules.", ""]
    return out


def worklist_section(run: Run, examples: int = 8) -> list[str]:
    out = ["## What was not acted on (worklist)", ""]
    if not run.worklist:
        out += ["The worklist is empty.", ""]
        return out
    groups: dict[str, list[WorkItem]] = {}
    for w in run.worklist:
        groups.setdefault(w.kind, []).append(w)
    order = [k for k in WORK_KINDS if k in groups] + sorted(k for k in groups if k not in WORK_KINDS)
    for kind in order:
        ws = groups[kind]
        out.append(f"### {kind}: {len(ws)}")
        out.append("")
        if WORK_TEXT.get(kind):
            out.append(WORK_TEXT[kind].capitalize() + ".")
            out.append("")
        by_field = Counter((w.field, w.verdict) for w in ws)
        out.append("By field and verdict: " + ", ".join(
            f"{f or '(no field)'} {v or '(no verdict)'} {n}" for (f, v), n in sorted(by_field.items())) + ".")
        out.append("")
        shown = sorted(ws, key=lambda w: (w.round, w.field, w.item_id))[:examples]
        out += md_table(("round", "field", "verdict", "item", "rule", "check", "detail"),
                        [(w.round, w.field, w.verdict, w.item_id, w.rule_id, check_label(w.check), w.detail)
                         for w in shown], limit=200)
        if len(ws) > examples:
            out.append("")
            out.append(f"({len(ws) - examples} more in worklist.csv.)")
        out.append("")
    return out


def final_prompt_section(run: Run) -> list[str]:
    out = ["## Rules in the final prompt", ""]
    pf = run.prompt_final
    if pf is None:
        out += ["No prompt_final.json in this run.", ""]
        return out
    rules = list(pf.get("rules") or [])
    out.append(f"Version {pf.get('version', '')}, prompt {pf.get('prompt_sha8', '')}, {len(rules)} rule"
               f"{'' if len(rules) == 1 else 's'}.")
    out.append("")
    if rules:
        out += md_table(("field", "rule", "instruction"),
                        [(r.get("field", ""), r.get("rule_id", ""), r.get("text", "")) for r in rules], limit=None)
        out.append("")
    return out


def summary_section(run: Run) -> list[str]:
    kept = [v for v in run.versions if v.get("id") != "v0" and v.get("rule_id")]
    transitions = Counter(d.transition for d in run.decisions)
    work = Counter(w.kind for w in run.worklist)
    rows = [("prompt versions kept (after v0)", len(kept)),
            ("corrections refused", len(run.refusals)),
            ("candidates recorded", len(run.candidates)),
            ("decision records", len(run.decisions)),
            ("worklist entries", len(run.worklist))]
    out = ["## Summary", ""]
    out += md_table(("", "count"), rows)
    out.append("")
    a = run.allowance
    if a is not None:
        reading = "strict reading: no break allowed" if a.mode == "zero" else "placebo allowance"
        out.append(f"Break allowance ({reading}), measured once on the placebo against v0: {a.breaks_v0} of "
                   f"{a.protected_v0} protected outputs broken, {a.emptied_v0} of {a.filled_v0} filled outputs "
                   "emptied.")
        out.append("")
    if transitions:
        out.append("Decision records by transition: " + ", ".join(
            f"{t} {n}" for t, n in sorted(transitions.items(), key=lambda kv: _transition_order(kv[0]))) + ".")
        out.append("")
    if work:
        out.append("Worklist by kind: " + ", ".join(f"{k} {work[k]}" for k in WORK_KINDS if work.get(k)) + ".")
        out.append("")
    return out


def report_markdown(run: Run) -> str:
    """The whole markdown report of one run."""
    meta = [(k, run.meta(k)) for k in ("task", "condition", "fold", "variant")]
    lines = [f"# Reasons report: {run.run_id}", ""]
    lines.append(", ".join(f"{k} {v}" for k, v in meta if v) + ("." if any(v for _, v in meta) else ""))
    lines.append("")
    lines.append("Built from the run's own records only (no gold label is read). Sealed: "
                 f"{'yes' if run.sealed else 'no'}.")
    lines.append("")
    lines.append("How to check: for each row of decisions.csv, read the input of the item, the value before and "
                 "after, and the recorded reason (verdict with its quote or witness). Write your name in "
                 "`person`, then yes, partly or no in `person_reason_right` (the reason is right for this input) "
                 "and in `person_new_value_right` (the value after is right), before reading the columns to the "
                 "right, which hold the machine's own judgment.")
    lines.append("")
    for section in (summary_section, final_prompt_section, kept_section, refused_section, faults_section,
                    worklist_section):
        lines += section(run)
    text = "\n".join(lines).rstrip() + "\n"
    return text


# --------------------------------------------------------------------------- writing

def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def check_out_dir(out_dir: Path, run: Run) -> None:
    """Refuse an output folder that is the run folder, lies inside it or inside any run folder, holds a seal or
    other run records (a run folder somewhere else, which a later seal would hash with the report in it), or lies
    under the reference folder."""
    out_dir = Path(out_dir)
    if _inside(out_dir, run.run_dir):
        raise ReportError(f"{out_dir} is inside the run folder {run.run_dir}: a seal hashes every file there")
    runs_dir = Path(config.RUNS_DIR)
    if _inside(out_dir, runs_dir) and out_dir.resolve() != runs_dir.resolve():
        raise ReportError(f"{out_dir} is inside the runs folder {runs_dir}: write reports elsewhere")
    if (out_dir / SEAL_FILE).exists():
        raise ReportError(f"{out_dir} holds a {SEAL_FILE}: it is a run folder")
    held = [name for name in RUN_RECORDS if (out_dir / name).exists()]
    if held or any(out_dir.glob("decisions_round*.jsonl")):
        raise ReportError(f"{out_dir} holds run records ({', '.join(held) or 'decisions'}): it is a run folder")
    if _inside(out_dir, Path(config.REFERENCE_DIR)):
        raise ReportError(f"{out_dir} is under the reference folder")


def default_out_base() -> Path:
    return Path(config.RESULTS_DIR) / "reports"


def out_dir_of(run: Run, out_base: Path | None = None) -> Path:
    """The report folder of a run: out_base/<name of the run folder>. The folder name, not the manifest's run id,
    so two folders that hold the same run id (a run and the folder an interrupted attempt left) never share one."""
    return Path(out_base if out_base is not None else default_out_base()) / run.run_dir.name


def write_report(run: Run, out_base: Path | None = None) -> dict[str, Path]:
    """Write reasons.md, decisions.csv and worklist.csv into out_base/<run folder name>/ and return their paths."""
    out_dir = out_dir_of(run, out_base)
    check_out_dir(out_dir, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / name for name in REPORT_FILES}
    paths["reasons.md"].write_text(report_markdown(run), encoding="utf-8")
    write_csv(paths["decisions.csv"], DECISION_COLUMNS, decision_rows(run))
    write_csv(paths["worklist.csv"], WORKLIST_COLUMNS, worklist_rows(run))
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write the reasons report of one or more runs.")
    ap.add_argument("runs", nargs="*", help="run ids (under the runs folder) or run folders")
    ap.add_argument("--all", action="store_true", help="every run under the runs folder")
    ap.add_argument("--interrupted", action="store_true",
                    help="with --all, also the folders interrupted runs left behind")
    ap.add_argument("--out", type=Path, default=None, help="base folder of the reports (default results/reports)")
    ap.add_argument("--stdout", action="store_true", help="print the markdown report and write nothing")
    args = ap.parse_args(argv)
    targets: list[str | Path] = list(args.runs)
    if args.all:
        targets += all_runs(interrupted=args.interrupted)
    if not targets:
        ap.error("name at least one run, or pass --all")
    status = 0
    written: dict[Path, Path] = {}          # report folder -> the run folder it was written from
    for t in targets:
        try:
            run = load_run(t)
            if args.stdout:
                sys.stdout.write(report_markdown(run))
                continue
            out_dir = out_dir_of(run, args.out).resolve()
            if out_dir in written and written[out_dir] != run.run_dir.resolve():
                raise ReportError(f"{run.run_dir} and {written[out_dir]} would share the report folder {out_dir}")
            if out_dir in written:
                continue                     # the same run named twice
            paths = write_report(run, args.out)
            written[out_dir] = run.run_dir.resolve()
        except ReportError as exc:
            print(f"report_reasons: {exc}", file=sys.stderr)
            status = 1
            continue
        print(f"{run.run_id}: " + ", ".join(str(p) for p in paths.values()))
    return status


__all__ = [
    "DECISION_COLUMNS", "WORKLIST_COLUMNS", "PERSON_COLUMNS", "REPORT_FILES", "ReportError", "Run", "all_runs",
    "check_out_dir", "decision_rows", "load_run", "out_dir_of", "report_markdown", "run_dir_of", "show_value",
    "worklist_rows", "write_report", "main",
]

if __name__ == "__main__":
    sys.exit(main())
