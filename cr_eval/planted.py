"""Judging planted causes.

A planted cause is a known edit to a rendering copy of a starting prompt (the spec stays the standard). Its truth
needs no gold: does a run find the failure the edit causes, and does what it keeps name that cause.
tasks/planted_registry.json (frozen at F3) lists the causes with the verdicts they are expected to draw, mapped
onto the closed list, and their cue words. This module is the only reader of those keys besides the registry's
own test: the method package never sees them.

Automatic judgment (computed after the run, no calls):

* CR and its ablations: found = at least config.MIN_SUPPORT checked round-1 faults on the cause's field with an
  expected verdict; proposed = a candidate rule with an expected verdict in that field; kept = a committed rule
  in that field; named = a committed rule in that field whose verdict (and, for wrong_field, other field) is
  expected. The texts of the named rules, and of every kept rule in the field, are also checked for cue words,
  and the hits reported. When the cause is not named, the check that stopped it is reported (a refusal's keep
  check, a worklist reason, or "not found"). A loop run without critiques_round1.jsonl is refused unless its
  manifest records an empty first round.
* REFLECT and ORACLE, which rewrite instead of adding rules: named = an added or changed sentence of the final
  prompt holds a cue word, or the planted sentence was removed (plan 4.5 item 1). The planted sentence is removed
  only when no sentence of the final prompt is a near-copy of it (token Jaccard without function words of at
  least config.SAME_JACCARD, the measure of evidence.same), so a changed comma is not a removal. A stricter
  reading is reported beside it as named_scoped, where a sentence counts only where it can speak to the cause, as
  a CR rule must sit in the cause's field: in the cause's field block (its "FIELD: <label> (<name>)" paragraph,
  as prompts.block_text reads a block) or in a task-wide paragraph, not a near-copy of the planted sentence, and
  only with a cue word that block did not already hold at v0.
* Restoration on held-out, on the cause's field: (corrected - planted) / (clean - planted), clean being BASE on
  the natural prompt, reported only when the planted damage (clean - planted) is at least
  config.RESTORATION_MIN_DAMAGE, with an item-bootstrap interval.

The blind human check (primary for the claim) gets its sheet from `blind_items` (shuffled, condition hidden)
and its agreement with the automatic judgment from `agreement`.

Run artifacts read (all optional except what a judgment needs): manifest.json (condition, task, fold, variant;
a loop run), reflect.json (the same keys; a REFLECT or ORACLE run, which writes no manifest), history.json
(PromptHistory.to_dict), prompt_v0.json and prompt_final.json (prompts.prompt_record, or any JSON with a
"system" text), candidates.jsonl (Rule rows), critiques_round1.jsonl (Critique rows), worklist.jsonl.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from checked_reasons import config, evidence
from checked_reasons.records import read_jsonl
from checked_reasons.verdicts import KIND_OF, VERDICT_KEYS

from . import audit, stats

REGISTRY_FILE = "planted_registry.json"
REGISTRY_FORMAT = "checked-reasons/planted-registry/1"
TEXT_CONDITIONS = ("REFLECT", "ORACLE")       # conditions that rewrite the prompt instead of adding rules

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_FIELD_HEAD = re.compile(r"^FIELD:.*\(([A-Za-z][A-Za-z0-9_]*)\)$")
_TOL = 1e-9                                   # float slack when a damage of exactly the minimum is compared


# --------------------------------------------------------------------------- the registry

def registry_path() -> Path:
    return Path(config.TASKS_DIR) / REGISTRY_FILE


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """The registry, checked: known format, unique causes, expected verdicts from the closed list, kinds that are
    the kinds of the expected verdicts, a wrong_field expectation naming its other field, cue words present.
    Returns the document with an added "by_cause" index of the active causes."""
    p = Path(path) if path is not None else registry_path()
    data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("format") != REGISTRY_FORMAT:
        raise ValueError(f"{p.name}: not a planted registry (format {data.get('format')!r})")
    seen: dict[str, dict] = {}
    for c in data.get("causes") or []:
        cid = c.get("cause")
        if not cid or cid in seen:
            raise ValueError(f"{p.name}: missing or repeated cause id {cid!r}")
        for key in ("task", "field", "expected", "kinds", "cue_words", "description"):
            if not c.get(key):
                raise ValueError(f"{p.name}: cause {cid} has no {key}")
        kinds = set()
        for e in c["expected"]:
            v = e.get("verdict")
            if v not in VERDICT_KEYS or v == "ok":
                raise ValueError(f"{p.name}: cause {cid} expects {v!r}, not a fault of the closed list")
            if v == "wrong_field" and not e.get("other_field"):
                raise ValueError(f"{p.name}: cause {cid} expects wrong_field without naming the other field")
            kinds.add(KIND_OF[v])
        if kinds != set(c["kinds"]):
            raise ValueError(f"{p.name}: cause {cid} lists kinds {c['kinds']}, its verdicts have {sorted(kinds)}")
        seen[cid] = c
    data["by_cause"] = {k: v for k, v in seen.items() if v.get("active", True)}
    return data


def cause_of(cause: str | Mapping[str, Any], registry: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if isinstance(cause, Mapping):
        return dict(cause)
    reg = registry if registry is not None else load_registry()
    try:
        return dict(reg["by_cause"][cause])
    except KeyError:
        raise KeyError(f"no active planted cause {cause!r}") from None


def causes_of_task(task_id: str, registry: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    reg = registry if registry is not None else load_registry()
    return [dict(c) for c in reg["by_cause"].values() if c["task"] == task_id]


def expects(cause: Mapping[str, Any], verdict: str, other_field: str = "") -> bool:
    """Whether a verdict (with its other field, for wrong_field) is one the cause is expected to draw."""
    for e in cause["expected"]:
        if e["verdict"] != verdict:
            continue
        if e.get("other_field") and e["other_field"] != other_field:
            continue
        return True
    return False


# --------------------------------------------------------------------------- texts

def cue_hits(text: str, cue_words: Iterable[str]) -> list[str]:
    """The cue words found word bounded in a text, after the shared normalizer."""
    return [c for c in cue_words if evidence.contains(text or "", c)]


def sentences(text: str) -> list[str]:
    """A prompt's sentences: each non-empty line, split after ".", "!" or "?" followed by a space."""
    out: list[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            out += [s.strip() for s in _SENTENCE_END.split(line) if s.strip()]
    return out


def changed_sentences(before: str, after: str) -> list[str]:
    """Sentences of `after` that are not in `before` (added or changed), compared after the normalizer."""
    old = {evidence.N(s) for s in sentences(before)}
    return [s for s in sentences(after) if evidence.N(s) not in old]


def block_sentences(text: str) -> list[tuple[str, str]]:
    """(block, sentence) for every sentence of a prompt, in order (sentences as `sentences` splits them). The
    block is the field name for a sentence of a "FIELD: <label> (<name>)" paragraph (from that line to the next
    blank line), and "" for a sentence of any other paragraph (the task-wide lines before and after the fields)."""
    out: list[tuple[str, str]] = []
    block = ""
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            block = ""
            continue
        m = _FIELD_HEAD.match(line)
        if m:
            block = m.group(1)
        out += [(block, s.strip()) for s in _SENTENCE_END.split(line) if s.strip()]
    return out


def _content(text: str) -> set[str]:
    return {w for w in evidence.words(text) if w not in evidence.FUNCTION_WORDS}


def near_copy(sentence: str, planted: str) -> bool:
    """Whether a sentence is the planted sentence kept or reworded: the token Jaccard of the two, function words
    left out, is at least config.SAME_JACCARD (the measure evidence.same uses for text)."""
    a, b = _content(sentence), _content(planted)
    return bool(a and b) and len(a & b) / len(a | b) >= config.SAME_JACCARD


def judge_texts(cause: str | Mapping[str, Any], before: str, after: str, *,
                registry: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The automatic judgment of a rewrite (REFLECT, ORACLE), as plan 4.5 item 1 states it: an added or changed
    sentence holding a cue word, or the planted sentence removed (no near-copy of it left). `named_scoped` and
    `scoped_cue_sentences` give the stricter reading beside it: only a changed sentence in the cause's field
    block or a task-wide paragraph, not a near-copy of the planted sentence, with a cue word its block did not
    hold at v0."""
    c = cause_of(cause, registry)
    field, cues = c["field"], c["cue_words"]
    planted = c.get("planted_text") or ""
    changed = changed_sentences(before, after)
    anywhere = [{"sentence": s, "cues": cue_hits(s, cues)} for s in changed]
    anywhere = [h for h in anywhere if h["cues"]]
    old: dict[str, list[str]] = {}
    for b, s in block_sentences(before):
        old.setdefault(b, []).append(s)
    old_text = {b: "\n".join(v) for b, v in old.items()}
    old_norm = {b: {evidence.N(s) for s in v} for b, v in old.items()}
    hits = []
    for b, s in block_sentences(after):
        if b not in ("", field) or evidence.N(s) in old_norm.get(b, set()):
            continue                                   # another field's block, or unchanged in its block
        if planted and near_copy(s, planted):
            continue                                   # the planted sentence kept or reworded
        new = [cue for cue in cue_hits(s, cues) if not evidence.contains(old_text.get(b, ""), cue)]
        if new:
            hits.append({"sentence": s, "block": b or "task", "cues": new})
    removed = (bool(planted) and evidence.contains(before, planted) and not evidence.contains(after, planted)
               and not any(near_copy(s, planted) for s in sentences(after)))
    return {"cause": c["cause"], "changed_sentences": len(changed), "cue_sentences": anywhere,
            "planted_removed": removed, "changed": evidence.N(before) != evidence.N(after),
            "named": bool(anywhere) or removed, "scoped_cue_sentences": hits,
            "named_scoped": bool(hits) or removed}


# --------------------------------------------------------------------------- run artifacts

def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _system_of(doc: Any) -> str:
    if not isinstance(doc, Mapping):
        return ""
    for key in ("system", "system_final", "system_text"):
        if isinstance(doc.get(key), str):
            return doc[key]
    return ""


RUN_INFO_FILES = ("manifest.json", "reflect.json", "prompt_final.json", "prompt_v0.json")


def run_info(run_dir: Path) -> dict[str, str]:
    """{"condition", "task", "source"} of a run folder. A loop run names both in manifest.json; a REFLECT or
    ORACLE run writes no manifest, and names them in reflect.json and its prompt files. The first file that names
    a condition wins; "" when none does."""
    run_dir = Path(run_dir)
    task = ""
    for name in RUN_INFO_FILES:
        doc = _read_json(run_dir / name)
        if not isinstance(doc, Mapping):
            continue
        task = task or str(doc.get("task") or "")
        if doc.get("condition"):
            return {"condition": str(doc["condition"]), "task": task or str(doc.get("task") or ""), "source": name}
    return {"condition": "", "task": task, "source": ""}


def condition_of(run_dir: Path) -> str:
    return run_info(run_dir)["condition"]


def round_one_critiques(run_dir: Path) -> list[dict[str, Any]]:
    """critiques_round1.jsonl of a loop run (audit.critique_rows): a missing file is an error unless the manifest
    records that round 1 judged nothing, so a wrong folder never reads as "found nothing"."""
    return audit.critique_rows(Path(run_dir), 1)


def is_text_condition(condition: str) -> bool:
    return any(condition == c or condition.startswith(c + "-") for c in TEXT_CONDITIONS)


def kept_rules(run_dir: Path) -> list[dict[str, Any]]:
    """The committed rules of a CR run, in order of adoption: field, rule id, verdict, detail, text.

    From history.json when the run has one, else from prompt_final.json (a rule id starts with its verdict)."""
    run_dir = Path(run_dir)
    hist = _read_json(run_dir / "history.json")
    out: list[dict[str, Any]] = []
    if isinstance(hist, Mapping) and hist.get("versions"):
        rules = hist.get("rules") or {}
        for v in hist["versions"][1:]:
            rid, field = v.get("rule_id"), v.get("field")
            r = rules.get(rid) or {}
            text = v.get("instruction") or (v.get("instructions") or {}).get(rid, "")
            out.append({"field": field, "rule_id": rid, "verdict": r.get("verdict") or str(rid).split("-")[0],
                        "detail": r.get("detail", ""), "text": text, "version": v.get("id")})
        return out
    final = _read_json(run_dir / "prompt_final.json")
    for r in (final or {}).get("rules") or []:
        rid = str(r.get("rule_id", ""))
        out.append({"field": r.get("field"), "rule_id": rid, "verdict": rid.split("-")[0], "detail": "",
                    "text": r.get("text", ""), "version": (final or {}).get("version")})
    return out


def _latest_candidates(run_dir: Path) -> dict[str, dict[str, Any]]:
    """Candidate rules by id; a later row of the same id replaces an earlier one."""
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(Path(run_dir) / "candidates.jsonl"):
        if row.get("id"):
            out[row["id"]] = row
    return out


def _refusals(run_dir: Path) -> list[dict[str, Any]]:
    hist = _read_json(Path(run_dir) / "history.json") or {}
    return list(hist.get("refusals") or [])


def _rule_fields(rule: Mapping[str, Any]) -> set[str]:
    fields = set(rule.get("fields") or [])
    fields |= {m.get("field") for m in rule.get("members") or [] if isinstance(m, Mapping)}
    fields |= set((rule.get("outcome") or {}).keys())
    return {f for f in fields if f}


def _checked(row: Mapping[str, Any]) -> bool:
    if row.get("status") != "fault":
        return False
    if "checked" in row:                      # the run writes Critique.checked next to the critique
        return bool(row["checked"])
    if row.get("witness"):
        return True
    return bool(row.get("quote")) and bool(row.get("found_in_window")) and bool(row.get("claim_checked", True))


def judge_run(run_dir: Path, cause: str | Mapping[str, Any], *, registry: Mapping[str, Any] | None = None,
              condition: str | None = None) -> dict[str, Any]:
    """The automatic judgment of one cause in one run: found, proposed, kept, named, the cue hits, and the check
    that stopped it. `condition` defaults to the run manifest's (REFLECT and ORACLE are judged on their texts)."""
    run_dir = Path(run_dir)
    c = cause_of(cause, registry)
    cond = condition if condition is not None else condition_of(run_dir)
    base = {"cause": c["cause"], "task": c["task"], "field": c["field"], "run": run_dir.name, "condition": cond,
            "cr_may_act": bool(c.get("cr_may_act", True))}
    if is_text_condition(cond):
        before = _system_of(_read_json(run_dir / "prompt_v0.json"))
        after = _system_of(_read_json(run_dir / "prompt_final.json"))
        if not before or not after:
            raise FileNotFoundError(f"{run_dir.name}: prompt_v0.json and prompt_final.json with a system text "
                                    "are needed to judge a rewrite")
        t = judge_texts(c, before, after)
        return {**base, "found": None, "proposed": None, "kept": t["changed"], "named": t["named"],
                "cue_hits": sorted({cue for h in t["cue_sentences"] for cue in h["cues"]}),
                "named_scoped": t["named_scoped"],
                "scoped_cue_hits": sorted({cue for h in t["scoped_cue_sentences"] for cue in h["cues"]}),
                "planted_removed": t["planted_removed"], "stopped_by": None if t["named"] else
                ("unchanged" if not t["changed"] else "no cue")}

    field = c["field"]
    flags = [r for r in round_one_critiques(run_dir)
             if r.get("field") == field and _checked(r) and expects(c, r.get("verdict", ""), r.get("other_field", ""))]
    found = len(flags) >= config.MIN_SUPPORT
    cands = [r for r in _latest_candidates(run_dir).values()
             if field in _rule_fields(r) and expects(c, r.get("verdict", ""), r.get("detail", ""))]
    kept = [r for r in kept_rules(run_dir) if r["field"] == field]
    named = [r for r in kept if expects(c, r["verdict"], r.get("detail", ""))]
    cue = sorted({h for r in named for h in cue_hits(r["text"], c["cue_words"])})
    kept_cue = sorted({h for r in kept for h in cue_hits(r["text"], c["cue_words"])})
    stopped = None
    if not named:
        stopped = _stopped_by(run_dir, c, cands)
        if stopped is None:
            stopped = "not found" if not found else "not proposed"
    return {**base, "found": found, "found_flags": len(flags), "proposed": bool(cands), "kept": bool(kept),
            "kept_rules": [r["rule_id"] for r in kept], "named": bool(named),
            "named_rules": [r["rule_id"] for r in named], "cue_hits": cue, "kept_cue_hits": kept_cue,
            "stopped_by": stopped}


def _stopped_by(run_dir: Path, cause: Mapping[str, Any], cands: Sequence[Mapping[str, Any]]) -> str | None:
    field = cause["field"]
    ids = {r["id"] for r in cands}
    for rec in _refusals(run_dir):
        if rec.get("field") == field and (rec.get("rule_id") in ids or (rec.get("rule") or {}).get("id") in ids):
            return str(rec.get("check"))
    for r in cands:
        out = (r.get("outcome") or {}).get(field) or {}
        if out.get("deferred") and not out.get("kept"):
            return "stale"      # every member went stale and the staging was put off; no check refused it
        check = out.get("check") or out.get("decided_by")
        if check and check != "kept":
            return str(check)
        skipped = (r.get("skipped") or {}).get(field)
        if skipped:
            return f"skipped:{skipped}"
    if cands:
        return "not staged"
    verdicts = {e["verdict"] for e in cause["expected"]}
    for w in read_jsonl(Path(run_dir) / "worklist.jsonl"):
        if w.get("field") == field and w.get("verdict") in verdicts:
            return f"{w.get('kind')}:{w.get('check')}" if w.get("check") else str(w.get("kind"))
    return None


# --------------------------------------------------------------------------- restoration

def restoration(corrected: float, planted: float, clean: float) -> float | None:
    """(corrected - planted) / (clean - planted), or None when the planted damage (clean - planted) is below
    config.RESTORATION_MIN_DAMAGE ("no damage to restore"). Scores are shares (0 to 1)."""
    damage = clean - planted
    if damage <= 0 or damage < config.RESTORATION_MIN_DAMAGE - _TOL:
        return None
    return (corrected - planted) / damage


def restoration_interval(corrected: Mapping[str, float], planted: Mapping[str, float], clean: Mapping[str, float],
                         *, resamples: int | None = None, seed: int | None = None) -> dict[str, Any]:
    """Restoration with an item-bootstrap interval over the items scored under all three prompts (per-item
    scores on the cause's field). Resamples whose damage is below the minimum are left out and counted."""
    ids = sorted(set(corrected) & set(planted) & set(clean))
    units = [(corrected[i], planted[i], clean[i]) for i in ids]

    def stat(us: Sequence[tuple[float, float, float]]) -> float | None:
        n = len(us)
        return restoration(sum(u[0] for u in us) / n, sum(u[1] for u in us) / n, sum(u[2] for u in us) / n)

    if not units:
        return {"n": 0, "restoration": None, "low": None, "high": None, "undefined": 0, "damage": None}
    point, low, high, undefined = stats.bootstrap_statistic(units, stat, resamples=resamples, seed=seed)
    n = len(units)
    return {"n": n, "restoration": point, "low": low, "high": high, "undefined": undefined,
            "damage": sum(u[2] for u in units) / n - sum(u[1] for u in units) / n}


# --------------------------------------------------------------------------- the blind human check

def blind_items(entries: Sequence[Mapping[str, Any]], *, seed: int | None = None,
                registry: Mapping[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """(sheet, key): the shuffled sheet a person marks yes, partly or no, and the hidden key.

    Each entry is {"cause", "condition", "run", "text"} (a kept rule's text, or a rewrite's changed sentences).
    The sheet shows only a blind id, the cause's one-line description and the text; the key maps each blind id
    back to its cause, condition and run."""
    rows = [dict(e) for e in entries]
    rng = random.Random(config.SEED if seed is None else seed)
    rng.shuffle(rows)
    sheet: list[dict[str, Any]] = []
    key: dict[str, dict[str, Any]] = {}
    for n, e in enumerate(rows, start=1):
        bid = f"B{n:03d}"
        c = cause_of(e["cause"], registry)
        sheet.append({"id": bid, "cause_description": c["description"], "text": e["text"], "mark": ""})
        key[bid] = {k: e.get(k) for k in ("cause", "condition", "run", "auto")}
    return sheet, key


def agreement(auto: Mapping[str, bool], marks: Mapping[str, str]) -> dict[str, Any]:
    """Agreement of the automatic judgment with the blind marks: yes counts as named, no as not named, partly
    is reported apart and left out of the agreement share."""
    agree = disagree = partly = 0
    for bid, mark in marks.items():
        m = str(mark).strip().lower()
        if bid not in auto:
            continue
        if m == "partly":
            partly += 1
        elif m in ("yes", "no"):
            if (m == "yes") == bool(auto[bid]):
                agree += 1
            else:
                disagree += 1
        else:
            raise ValueError(f"mark {mark!r} for {bid}: expected yes, partly or no")
    n = agree + disagree
    return {"n": n, "agree": agree, "disagree": disagree, "partly": partly,
            "share": agree / n if n else None, "wilson": stats.wilson(agree, n) if n else None}


__all__ = [
    "REGISTRY_FILE", "REGISTRY_FORMAT", "TEXT_CONDITIONS", "registry_path", "load_registry", "cause_of",
    "causes_of_task", "expects", "cue_hits", "sentences", "changed_sentences", "block_sentences", "near_copy",
    "judge_texts", "RUN_INFO_FILES",
    "run_info", "condition_of", "round_one_critiques", "is_text_condition", "kept_rules", "judge_run",
    "restoration", "restoration_interval", "blind_items", "agreement",
]
