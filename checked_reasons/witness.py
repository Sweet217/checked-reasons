"""Witnesses: code-computed reasons why one output cell is wrong (study v3, Witnessed Repair).

A witness reads only the task spec, the item's input and the item's output row, never gold. Three kinds, kept at
most one per cell in this priority order:

    code      a verdict of critic.code_checks in config.REPAIR_VERDICTS (not_in_input, not_in_vocabulary,
              bad_format in v3), with its sub-case for bad_format (critic.format_case). These are proofs: a
              value outside the vocabulary, absent from the input, or without the field's form is wrong
              whatever the gold says. implausible_value is never a witness (a range check fires on right values:
              receipts print a negative change), even if a setting names it.
    lexical   unanchored_label (config.REPAIR_LEXICAL): a closed, assigned, empty-allowed field is filled, but no
              word of the field's label, name, value or definition appears in the input (a word matches a token
              exactly, with a plural "s" on either side, or on its first LEXICAL_STEM_CHARS characters). Not a
              proof: it is a lexical check, the main source of possible harm.
    relation  a declared arithmetic relation between number fields (config.REPAIR_RELATIONS, a file in
              config.TASKS_DIR) that fails in the one way its derived value repairs; it acts only when the
              derived value passes every code check (so it is printed in the input).

The one relation kind, "difference": target := left minus right. It fires when left, target and right are filled
and pass every code check, abs(left - target - right) > tolerance and abs(target - left) < tolerance (the value
of left was copied into target). cord's total_from_change: total := cash minus change.

Under v1 and v2 every switch is off (REPAIR_VERDICTS empty, REPAIR_LEXICAL false, REPAIR_RELATIONS ""), so
`witnesses` returns {} for every row.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import config, critic, evidence, verdicts
from .types import BadFormat, Error, FieldSpec, Item, Task, Value, is_empty

KINDS: tuple[str, ...] = ("code", "lexical", "relation")      # priority order
LEXICAL_VERDICT = "unanchored_label"
NEVER_WITNESS: frozenset[str] = frozenset({"implausible_value"})
LEXICAL_STEM_CHARS = 5
LABEL_WORD_MIN = 3          # label, name and value words: at least this many letters
DEFINITION_WORD_MIN = 4     # definition words: at least this many letters
RELATIONS_FORMAT = "checked-reasons/relations/1"
RELATION_KINDS: tuple[str, ...] = ("difference",)


@dataclass(frozen=True)
class Witness:
    """Why one cell is wrong. `verdict` is the code verdict, LEXICAL_VERDICT, or the relation's id; `case` is the
    bad_format sub-case ("" otherwise); `derived` is a relation's repaired value (None otherwise); `note` is the
    code witness text or a short reason."""

    field: str
    kind: str
    verdict: str
    case: str = ""
    derived: str | None = None
    note: str = ""


@dataclass(frozen=True)
class Relation:
    """A declared arithmetic relation of one task: target := left minus right (kind "difference")."""

    id: str
    task: str
    kind: str
    target: str
    left: str
    right: str
    tolerance: float = 0.5
    note: str = ""


# --------------------------------------------------------------------------- shared helpers

def usable(value: Value) -> bool:
    return not isinstance(value, (Error, BadFormat))


def filled(value: Value) -> bool:
    return usable(value) and not is_empty(value)


def _fold_words(text: str) -> list[str]:
    s = unicodedata.normalize("NFKC", str(text)).casefold()
    s = re.sub(r"[^\w]+|_", " ", s)
    return s.split()


def _camel_words(name: str) -> list[str]:
    return [w.casefold() for w in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+", name)]


def field_words(spec: FieldSpec) -> set[str]:
    """The words that name a field: its label and name words of at least LABEL_WORD_MIN letters (spec only)."""
    ws = {w for w in _fold_words(spec.label) if len(w) >= LABEL_WORD_MIN and w.isalpha()}
    ws |= {w for w in _camel_words(spec.name) if len(w) >= LABEL_WORD_MIN and w.isalpha()}
    return ws


def _value_text(value: Value) -> str:
    return " ".join(str(v) for v in value) if isinstance(value, list) else str(value)


def anchor_words(spec: FieldSpec, value: Value) -> set[str]:
    """Every word whose presence in the input anchors a filled label: the field's words, the value's words (at
    least LABEL_WORD_MIN letters, or digits) and the definition's content words (at least DEFINITION_WORD_MIN
    letters)."""
    words = set(field_words(spec))
    words |= {w for w in _fold_words(_value_text(value)) if (len(w) >= LABEL_WORD_MIN and w.isalpha()) or w.isdigit()}
    words |= {w for w in _fold_words(spec.definition) if len(w) >= DEFINITION_WORD_MIN and w.isalpha()}
    return words


def lexical_applies(spec: FieldSpec) -> bool:
    """The fields the lexical witness reads: closed, assigned and allowed to be empty."""
    return spec.closed and spec.grounding == "assigned" and spec.empty_allowed


# --------------------------------------------------------------------------- the three kinds

def code_witness(task: Task, item: Item, field: str, value: Value) -> Witness | None:
    """The code witness of one cell: a critic.code_checks verdict in config.REPAIR_VERDICTS (never
    implausible_value), or None. An Error value has none."""
    if isinstance(value, Error) or not config.REPAIR_VERDICTS:
        return None
    c = critic.code_checks(task, item, task.field(field), value)
    if c is None or c.verdict in NEVER_WITNESS or c.verdict not in config.REPAIR_VERDICTS:
        return None
    case = critic.format_case(c.witness) if c.verdict == "bad_format" else ""
    return Witness(field=field, kind="code", verdict=c.verdict, case=case, note=c.witness)


def unanchored_label(task: Task, item: Item, field: str, value: Value) -> Witness | None:
    """The lexical witness of one cell (W6c), or None. Reads no setting: `witnesses` applies
    config.REPAIR_LEXICAL."""
    spec = task.field(field)
    if not lexical_applies(spec) or not filled(value):
        return None
    toks = _fold_words(task.evidence(item))
    tokset = set(toks)
    stems = {tk[:LEXICAL_STEM_CHARS] for tk in toks if len(tk) >= LEXICAL_STEM_CHARS}

    def hit(w: str) -> bool:
        if w in tokset or w + "s" in tokset or (w.endswith("s") and w[:-1] in tokset):
            return True
        return len(w) >= LEXICAL_STEM_CHARS and w[:LEXICAL_STEM_CHARS] in stems

    if any(hit(w) for w in anchor_words(spec, value)):
        return None
    return Witness(field=field, kind="lexical", verdict=LEXICAL_VERDICT,
                   note=f"no word of {spec.label}, its value or its definition is in the input")


def passes(task: Task, item: Item, field: str, value: Value) -> bool:
    """A value passes code: not an Error, and critic.code_checks gives no verdict in config.REPAIR_VERDICTS."""
    if isinstance(value, Error):
        return False
    c = critic.code_checks(task, item, task.field(field), value)
    return c is None or c.verdict not in config.REPAIR_VERDICTS


def _clean(task: Task, item: Item, field: str, value: Value) -> bool:
    """A relation's operand: filled and passing every code check (no verdict at all)."""
    return filled(value) and critic.code_checks(task, item, task.field(field), value) is None


def _number(value: Value, spec: FieldSpec) -> float | None:
    if not filled(value) or isinstance(value, list):
        return None
    try:
        return float(str(value))
    except ValueError:
        return evidence.parse_number(str(value), spec.number_format)


def _relation_from(d: Mapping[str, Any], where: str) -> Relation:
    need = ("id", "task", "kind", "target", "left", "right")
    missing = [k for k in need if not isinstance(d.get(k), str) or not d.get(k)]
    if missing:
        raise ValueError(f"{where}: a relation needs {', '.join(missing)}")
    if d["kind"] not in RELATION_KINDS:
        raise ValueError(f"{where}: unknown relation kind {d['kind']!r} (one of {', '.join(RELATION_KINDS)})")
    if d["id"] in verdicts.BY_KEY or d["id"] == LEXICAL_VERDICT:
        raise ValueError(f"{where}: a relation id may not be a verdict: {d['id']!r}")
    tol = d.get("tolerance", 0.5)
    if not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol < 0:
        raise ValueError(f"{where}: tolerance must be a number of at least 0")
    return Relation(id=d["id"], task=d["task"], kind=d["kind"], target=d["target"], left=d["left"],
                    right=d["right"], tolerance=float(tol), note=str(d.get("note", "")))


_RELATIONS_CACHE: dict[tuple[str, int, int], tuple[Relation, ...]] = {}


def relations_path(path: Path | str | None = None) -> Path | None:
    """The relations file: `path`, else config.REPAIR_RELATIONS under config.TASKS_DIR; None when off ("")."""
    if path is None:
        if not config.REPAIR_RELATIONS:
            return None
        return Path(config.TASKS_DIR) / config.REPAIR_RELATIONS
    return Path(path)


def load_relations(path: Path | str | None = None) -> tuple[Relation, ...]:
    """The declared relations (default: config.REPAIR_RELATIONS; () when that is "")."""
    p = relations_path(path)
    if p is None:
        return ()
    st = p.stat()
    key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    if key in _RELATIONS_CACHE:
        return _RELATIONS_CACHE[key]
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != RELATIONS_FORMAT:
        raise ValueError(f"{p}: not a relations file (format {RELATIONS_FORMAT})")
    rows = data.get("relations")
    if not isinstance(rows, list):
        raise ValueError(f"{p}: relations must be a list")
    out = tuple(_relation_from(r if isinstance(r, dict) else {}, f"{p} relation {i}") for i, r in enumerate(rows))
    ids = [r.id for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{p}: duplicate relation ids")
    _RELATIONS_CACHE[key] = out
    return out


def relation_witnesses(task: Task, item: Item, values: Mapping[str, Value],
                       relations: Sequence[Relation]) -> dict[str, Witness]:
    """The relation witnesses of one output row, by target field. A relation of another task, or one whose
    fields the task does not have, is skipped."""
    names = {f.name for f in task.fields}
    out: dict[str, Witness] = {}
    for r in relations:
        if r.task != task.name or not {r.target, r.left, r.right} <= names or r.target in out:
            continue
        vals = {n: values.get(n, "") for n in (r.left, r.target, r.right)}
        if not all(_clean(task, item, n, v) for n, v in vals.items()):
            continue
        a, t, b = (_number(vals[n], task.field(n)) for n in (r.left, r.target, r.right))
        if a is None or t is None or b is None:
            continue
        if abs(a - t - b) <= r.tolerance or abs(t - a) >= r.tolerance:
            continue
        derived = evidence.format_number(a - b)
        if critic.code_checks(task, item, task.field(r.target), derived) is not None:
            continue
        out[r.target] = Witness(field=r.target, kind="relation", verdict=r.id, derived=derived,
                                note=f"{r.target} equals {r.left}; {r.left} - {r.right} = {derived}")
    return out


def witness_of(task: Task, item: Item, field: str, values: Mapping[str, Value],
               relations: Sequence[Relation] | None = None) -> Witness | None:
    """The witness of one cell of a row, by priority (code, lexical, relation), under the current settings."""
    value = values.get(field, "")
    w = code_witness(task, item, field, value)
    if w is None and config.REPAIR_LEXICAL:
        w = unanchored_label(task, item, field, value)
    if w is None:
        rels = load_relations() if relations is None else relations
        if rels:
            w = relation_witnesses(task, item, values, rels).get(field)
    return w


def witnesses(task: Task, item: Item, values: Mapping[str, Value],
              relations: Sequence[Relation] | None = None) -> dict[str, Witness]:
    """Every witnessed cell of one output row (field -> Witness, in field order), at most one per cell by
    priority. {} under v1 and v2 settings."""
    rels = load_relations() if relations is None else relations
    out: dict[str, Witness] = {}
    rel = relation_witnesses(task, item, values, rels) if rels else {}
    for f in task.fields:
        value = values.get(f.name, "")
        w = code_witness(task, item, f.name, value)
        if w is None and config.REPAIR_LEXICAL:
            w = unanchored_label(task, item, f.name, value)
        if w is None:
            w = rel.get(f.name)
        if w is not None:
            out[f.name] = w
    return out


def still_fires(task: Task, item: Item, field: str, value: Value, values: Mapping[str, Value],
                witness: Witness, relations: Sequence[Relation] | None = None) -> bool:
    """True when the cell holding `value` (every other cell of the row as in `values`) is still witnessed: the
    given witness's own check fires again, or any witness of the current settings fires on it."""
    row = dict(values)
    row[field] = value
    rels = load_relations() if relations is None else relations
    if witness.kind == "lexical" and unanchored_label(task, item, field, value) is not None:
        return True
    if witness.kind == "relation":
        own = [r for r in rels if r.id == witness.verdict]
        if own and relation_witnesses(task, item, row, own).get(field) is not None:
            return True
    if witness.kind == "code" and not isinstance(value, Error):
        c = critic.code_checks(task, item, task.field(field), value)
        if c is not None and c.verdict == witness.verdict:
            return True
    return witness_of(task, item, field, row, rels) is not None


def kind_of_verdict(verdict: str) -> str:
    """The witness kind a block's verdict names: a code verdict, the lexical verdict, else a relation id."""
    if verdict == LEXICAL_VERDICT:
        return "lexical"
    if verdict in verdicts.BY_KEY:
        return "code"
    return "relation"


__all__ = [
    "KINDS", "LEXICAL_VERDICT", "NEVER_WITNESS", "LEXICAL_STEM_CHARS", "RELATIONS_FORMAT", "RELATION_KINDS",
    "Witness", "Relation", "usable", "filled", "field_words", "anchor_words", "lexical_applies", "code_witness",
    "unanchored_label", "passes", "relations_path", "load_relations", "relation_witnesses", "witness_of",
    "witnesses", "still_fires", "kind_of_verdict",
]
