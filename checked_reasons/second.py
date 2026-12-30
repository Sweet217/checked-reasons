"""The second read and agreement classes.

The second read is an independent plain read of every field of an item, built from the Task's spec alone: the
field notes (label, name, definition, allowed values, list separator, word limit, empty rule, format line) come
from the FieldSpecs and the input is laid out with the spec's user template, so nothing of the system prompt
under correction (its wording, its rules slots, a planted definition) ever reaches it, and it never sees another
output (no peers). It follows
the Task's layout: one call per item for every field (joint) or one call per item and field (per_field), on
config.SECOND_MODEL with the task's max_tokens (config.SECOND_MAX_TOKENS when set). It does not depend on the
prompt version, the variant, the condition or any output, so one read per (task, fold) serves all of them, and
since every call is cached by its full request a repeated read costs nothing.

Inputs longer than config.WHOLE_INPUT_MAX_CHARS are not shown whole: each evidence part is replaced by the union
of the asked fields' ranked passages (retrieve.union_passage). A field's query terms come from its label,
definition, name and queries and from the item's own query (the question, when the task has one), never from
peers, so the passages depend on the spec and the input alone. Shorter inputs are shown whole.

Every value read goes through the Task's own parse and then through the same checks as any output, so the second
read can never corroborate what the input does not hold:

  a reply that does not parse (BadFormat)            counts as empty   (dropped: "bad_format")
  a closed field's value that snaps to no choice      counts as empty   (dropped: "not_in_vocabulary")
  a quoted field's value that is not in the input     counts as empty   (dropped: "not_in_input")

List entries are checked one by one, and only the entries that fail are dropped. A failed call stays an Error.
A field whose spec says it is not produced (venture false) is not asked while config.RESPECT_VENTURE is on; its
second value is empty.

Agreement classes (types.AGREEMENT_CLASSES) of an output against the second read of the same item and field:

  agree        both filled and evidence.same(lenient=True) holds: a difference of completeness (one read
               inside the other, two lists sharing an entry) is agreement, because an agreed output can only
               be protected by it, never changed
  contested    both filled and different (an output with the wrong form never agrees)
  only_output  the output is filled, the second read is empty
  only_second  the output is empty, the second read is filled
  both_empty   neither is filled

A key is left out when its output or its second value is an Error, or when the second read lacks it: its class
is unknown, not empty. Only "agree" is protected by the second read (protected = ACC or AGREE in the keep rule).
With config.SECOND_ANSWER off there is no second read, no class and no protection.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from . import config, evidence, llm, retrieve
from .types import (
    AGREEMENT_CLASSES,
    BadFormat,
    CallMeta,
    Error,
    FieldSpec,
    Item,
    Key,
    Outputs,
    Task,
    Value,
    is_empty,
)

ROLE = "second"

AGREE, CONTESTED, ONLY_OUTPUT, ONLY_SECOND, BOTH_EMPTY = AGREEMENT_CLASSES

DROP_REASONS: tuple[str, ...] = ("bad_format", "not_in_vocabulary", "not_in_input")

PREAMBLE = (
    "Read the input and fill in the fields described below. For each field give only what the input states: "
    "copy words and numbers as they are written there, in as few words as the field allows, and for a field "
    "with allowed values give one of those values, copied exactly. When the input does not state a field, give an "
    "empty string for it, unless the field says it is never empty. Never fill a field from general knowledge."
)
NEVER_EMPTY = "Never empty: always give a value."
LIST_LINE = 'Give the entries separated by "{sep}".'
LENGTH_LINE = "At most {n} words."
REPLY_LINE = 'Return only a JSON object on one line with the keys {keys}. Use "" for an empty field.'
QUERY_LABEL = "QUERY"

_SLOT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")


# --------------------------------------------------------------------------- prompt

def asked_fields(task: Task) -> list[str]:
    """Names of the fields the second read asks for, in spec order (venture-false fields are left out while
    config.RESPECT_VENTURE is on)."""
    return [f.name for f in task.fields if f.venture or not config.RESPECT_VENTURE]


def field_note(spec: FieldSpec) -> str:
    """One field's note, from the spec only."""
    lines = [f"FIELD: {spec.label} ({spec.name})", f"DEFINITION: {spec.definition}"]
    if spec.choices:
        if any(c.description for c in spec.choices):
            lines.append("ALLOWED VALUES:")
            lines += [f"- {c.value}: {c.description}" if c.description else f"- {c.value}" for c in spec.choices]
        else:
            lines.append("ALLOWED VALUES: " + "; ".join(spec.choice_values))
    if spec.value_type == "list":
        lines.append("LIST: " + LIST_LINE.format(sep=spec.separator))
    if spec.max_words and not spec.closed:
        lines.append("LENGTH: " + LENGTH_LINE.format(n=spec.max_words))
    if not spec.empty_allowed:
        lines.append(f"EMPTY: {NEVER_EMPTY}")
    elif spec.empty_rule:
        lines.append(f"EMPTY: {spec.empty_rule}")
    if spec.format:
        lines.append(f"FORMAT: {spec.format}")
    return "\n".join(lines)


def system_text(task: Task, fields: Sequence[str] | None = None) -> str:
    """The system message of a second read: the same for every item of the task (and field set), so the
    model server can reuse its cached prefix."""
    names = list(fields) if fields is not None else asked_fields(task)
    parts = [PREAMBLE]
    if task.evidence_rule:
        parts.append(task.evidence_rule)
    parts += [field_note(task.field(n)) for n in names]
    parts.append(REPLY_LINE.format(keys=", ".join(names)))
    return "\n\n".join(parts)


def passage_terms(task: Task, item: Item, name: str) -> list[str]:
    """The retrieval terms of one field for the second read: the field's query terms (no peers), then each token
    of the item's query that they do not already hold."""
    terms = retrieve.query_terms(task.field(name))
    for t in retrieve.tokens(item.query):
        if t not in terms:
            terms.append(t)
    return terms


def _shown(text: str, task: Task, item: Item, fields: Sequence[str]) -> str:
    """An evidence part as the second read sees it: whole when short, else the union of the fields' passages."""
    if len(text) <= int(config.WHOLE_INPUT_MAX_CHARS):
        return text
    return retrieve.union_passage(text, [passage_terms(task, item, n) for n in fields])


def _fill(template: str, values: Mapping[str, str], item_id: str) -> str:
    """One pass over the template, so a part that holds braces is copied as it is. A slot that names no part is
    an error, never left in the message."""
    def one(m: re.Match) -> str:
        name = m.group(1)
        if name not in values:
            raise KeyError(f"the user template names {name!r}, which item {item_id} lacks")
        return values[name]
    return _SLOT.sub(one, template)


def user_text(task: Task, item: Item, fields: Sequence[str] | None = None) -> str:
    """The user message of a second read: the spec's user template filled with the item's parts, each evidence
    part shown whole or as passages. The item's query is added at the end unless the message already shows the
    Task's query part (a slot of the template, or a part listed when there is no template)."""
    names = list(fields) if fields is not None else asked_fields(task)
    values = {k: str(v) for k, v in item.parts.items()}
    query_part = getattr(task, "query_part", None)
    if query_part and query_part not in values:
        values[query_part] = item.query
    for part in item.evidence_parts:
        values[part] = _shown(values[part], task, item, names)
    template = task.prompt.user if task.prompt is not None else ""
    if template:
        text = _fill(template, values, item.id)
        query_shown = bool(query_part) and query_part in _SLOT.findall(template)
    else:
        text = "\n\n".join(f"{name.upper()}:\n{values[name]}" for name in item.parts)
        query_shown = bool(query_part) and query_part in item.parts
    if item.query and not query_shown:
        text += f"\n\n{QUERY_LABEL}: {item.query}"
    return text


def build_prompt(task: Task, item: Item, fields: Sequence[str] | None = None) -> tuple[str, str]:
    """(system, user) of the second read of one item (every asked field, or `fields`)."""
    return system_text(task, fields), user_text(task, item, fields)


# --------------------------------------------------------------------------- checks

def check_value(spec: FieldSpec, value: Value, evidence_text: str) -> tuple[Value, str]:
    """A parsed second-read value after the output checks: (value, "") when it passes, ("" or the passing list
    entries, reason) when it does not. Errors pass through unchanged."""
    if isinstance(value, Error):
        return value, ""
    if isinstance(value, BadFormat):
        return "", "bad_format"
    if is_empty(value):
        return value, ""
    reason = ""
    if spec.closed:
        if isinstance(value, list):
            snapped: list[str] = []
            for entry in value:
                s = evidence.snap(str(entry), spec)
                if s is None:
                    reason = "not_in_vocabulary"
                elif s not in snapped:
                    snapped.append(s)
            value = snapped
        else:
            s = evidence.snap(str(value), spec)
            if s is None:
                return "", "not_in_vocabulary"
            value = s
    if spec.grounding == "quoted" and not is_empty(value):
        if isinstance(value, list):
            present = [e for e in value if evidence.presence([e], evidence_text, spec)[0]]
            if len(present) < len(value):
                reason = reason or "not_in_input"
            value = present
        elif not evidence.presence(value, evidence_text, spec)[0]:
            return "", "not_in_input"
    return value, reason


# --------------------------------------------------------------------------- the read

@dataclass
class SecondRead:
    """The second read of one item: what agreement uses (`values`), what the reply parsed to (`parsed`), which
    check each dropped value failed (`dropped`, one of DROP_REASONS), and the calls."""

    item_id: str
    values: dict[str, Value] = field(default_factory=dict)
    parsed: dict[str, Value] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    metas: list[CallMeta] = field(default_factory=list)
    passages: bool = False              # True when a long input was shown as passages

    @property
    def meta(self) -> CallMeta:
        """The meta of the first failed call, else of the last call (an empty CallMeta when nothing was asked)."""
        for m in self.metas:
            if m.error:
                return m
        return self.metas[-1] if self.metas else CallMeta(role=ROLE)

    @property
    def call_ids(self) -> list[str]:
        return [m.call_id for m in self.metas if m.call_id]

    @property
    def errors(self) -> list[str]:
        return [n for n, v in self.values.items() if isinstance(v, Error)]


def _max_tokens(task: Task) -> int:
    return int(config.SECOND_MAX_TOKENS or task.max_tokens)


def read_item(task: Task, item: Item, *, experiment: str = "") -> SecondRead:
    """The second read of one item, in the Task's layout, every value checked."""
    asked = asked_fields(task)
    read = SecondRead(item_id=item.id)
    read.values = {f.name: "" for f in task.fields if f.name not in asked}
    read.passages = any(len(str(item.parts[p])) > int(config.WHOLE_INPUT_MAX_CHARS) for p in item.evidence_parts)
    groups = [[n] for n in asked] if task.layout == "per_field" else ([asked] if asked else [])
    evidence_text = task.evidence(item)
    for names in groups:
        system, user = build_prompt(task, item, names)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        raw, meta = llm.chat(ROLE, messages, model=config.SECOND_MODEL, max_tokens=_max_tokens(task),
                             prompt_version=llm.sha8(system), experiment=experiment)
        read.metas.append(meta)
        parsed = task.parse(raw, names)
        for name in names:
            # a parse that gives no value for an asked field is a reply without that key, never a silent empty
            value = parsed.get(name, BadFormat("", f"the reply has no key for {name}"))
            read.parsed[name] = value
            checked, reason = check_value(task.field(name), value, evidence_text)
            read.values[name] = checked
            if reason:
                read.dropped[name] = reason
    read.values = {f.name: read.values[f.name] for f in task.fields if f.name in read.values}
    return read


def second_read(task: Task, item: Item, *, experiment: str = "") -> tuple[dict[str, Value], CallMeta]:
    """Second-read values of every field of one item (cached calls) and the meta of its call (per_field: the
    first failed call, else the last)."""
    read = read_item(task, item, experiment=experiment)
    return read.values, read.meta


def second_read_fold(task: Task, items: Sequence[Item], *, experiment: str = "",
                     reads: list[SecondRead] | None = None) -> Outputs:
    """Second-read values for every (item, field) of a fold, in item and spec order. Used by
    scripts/run_judges.py and the loop. Pass a list as `reads` to collect each item's SecondRead. Returns {}
    without any call when config.SECOND_ANSWER is off."""
    if not config.SECOND_ANSWER:
        return {}
    out: Outputs = {}
    for item in items:
        read = read_item(task, item, experiment=experiment)
        if reads is not None:
            reads.append(read)
        for name, value in read.values.items():
            out[(item.id, name)] = value
    return out


def read_summary(reads: Sequence[SecondRead]) -> dict[str, int]:
    """Counts for a fold's second read: items, calls, cached calls, items with a failed call, items shown as
    passages, and dropped values by reason."""
    out = {"items": len(reads), "calls": 0, "cached": 0, "error_items": 0, "passage_items": 0}
    out.update({f"dropped_{r}": 0 for r in DROP_REASONS})
    for read in reads:
        out["calls"] += len(read.metas)
        out["cached"] += sum(1 for m in read.metas if m.cached)
        out["error_items"] += 1 if read.errors else 0
        out["passage_items"] += 1 if read.passages else 0
        for reason in read.dropped.values():
            out[f"dropped_{reason}"] = out.get(f"dropped_{reason}", 0) + 1
    return out


# --------------------------------------------------------------------------- agreement

def agreement_class(spec: FieldSpec, output: Value, second_value: Value) -> str:
    """The class of one output against its second value (neither an Error)."""
    if isinstance(second_value, BadFormat):
        second_value = ""
    out_filled = not is_empty(output)
    second_filled = not is_empty(second_value)
    if out_filled and second_filled:
        if isinstance(output, BadFormat):
            return CONTESTED
        return AGREE if evidence.same(spec, output, second_value, lenient=True) else CONTESTED
    if out_filled:
        return ONLY_OUTPUT
    if second_filled:
        return ONLY_SECOND
    return BOTH_EMPTY


def agreement(task: Task, outputs: Outputs, second: Outputs) -> dict[Key, str]:
    """Agreement class of every output key in `outputs`. Keys whose output or second value is an Error, or that
    the second read lacks, are left out; {} when config.SECOND_ANSWER is off."""
    if not config.SECOND_ANSWER:
        return {}
    specs = {f.name: f for f in task.fields}
    out: dict[Key, str] = {}
    for key, value in outputs.items():
        if isinstance(value, Error) or key not in second:
            continue
        other = second[key]
        if isinstance(other, Error):
            continue
        spec = specs.get(key[1])
        if spec is None:
            raise KeyError(f"output key {key!r} names no field of task {task.name!r}")
        out[key] = agreement_class(spec, value, other)
    return out


def protected(agreement: Mapping[Key, str]) -> set[Key]:
    """Keys the two reads agree on ("agree"); empty when config.SECOND_ANSWER is off."""
    if not config.SECOND_ANSWER:
        return set()
    return {k for k, v in agreement.items() if v == AGREE}


def summary(agreement: Mapping[Key, str]) -> dict[str, int]:
    """Count of each agreement class (every class listed, in AGREEMENT_CLASSES order)."""
    out = {c: 0 for c in AGREEMENT_CLASSES}
    for v in agreement.values():
        out[v] = out.get(v, 0) + 1
    return out


__all__ = [
    "ROLE", "AGREE", "CONTESTED", "ONLY_OUTPUT", "ONLY_SECOND", "BOTH_EMPTY", "DROP_REASONS", "asked_fields",
    "field_note", "system_text", "passage_terms", "user_text", "build_prompt", "check_value", "SecondRead", "read_item",
    "second_read", "second_read_fold", "read_summary", "agreement_class", "agreement", "protected", "summary",
]
