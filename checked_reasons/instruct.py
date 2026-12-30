"""Instruction templates: from a rule's data to the text written into a field's rules slot.

No model writes an instruction. Each instruction kind has frozen template sentences (TEMPLATES), filled only from
the FieldSpec and from checked rule data:

    {L}  the field's label             {D}  the spec's definition       {A}  the allowed values
    {W}  the field's max_words         {lo} {hi}  the declared range    {O}  the other field's label
    {sep} the list separator           {X} {Y}  a checked label pair    {DX} {DY}  their choice descriptions
    {note} a note that at least config.MIN_SUPPORT members repeat (normalized)

The note is the only text that comes from a model, and it enters only when it recurs. Label pairs come from
members whose claim was checked, and both labels are declared choices, so they are spec text too.

Restrictive kinds (require_support, redefine, vocabulary) carry their empty-value clause in a sentence of its own,
so a recover instruction in the same block never shares a sentence with it. A sentence that permits an empty
answer is left out for a field that may not be empty (FieldSpec.empty_allowed false).

The template strings and the joining conventions are frozen together: template_sha256() must equal
TEMPLATES_SHA256, and the freeze records it.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Sequence

from . import config, critic, evidence, verdicts
from .types import BadFormat, Critique, Error, FieldSpec, Rule, Task

INSTRUCTION_KINDS: tuple[str, ...] = (
    "require_support", "narrow", "redefine", "separate", "level", "vocabulary", "format", "disambiguate",
    "recover", "complete",
)

# Kinds whose instruction can make the model answer empty (members are confirmed first: loop step 9).
CAN_EMPTY: frozenset[str] = frozenset({"require_support", "redefine", "separate"})

# Kinds whose template ends with an empty-value clause in its own sentence.
RESTRICTIVE: frozenset[str] = frozenset({"require_support", "redefine", "vocabulary"})

# The frozen sentences. A key "kind" or "kind.case" names one sentence (or one fixed group of sentences).
TEMPLATES: dict[str, str] = {
    "require_support": ("Give only what the input states for {L}. Do not infer it, guess it or complete it "
                        "from general knowledge."),
    "require_support.number": "A number that counts or measures something else is not the answer.",
    "require_support.empty": "If the input does not state it, answer with an empty value.",
    "narrow": "Answer with only the {L} itself, copied as written, without the title, heading or sentence around it.",
    "narrow.words": ("Answer with only the {L} itself, copied as written, without the title, heading or sentence "
                     "around it, in at most {W} words."),
    "redefine": "{L} must be {D}.",
    "redefine.pointer": "Give the value itself, not a reference to where it is stated.",
    "redefine.wrong_kind": "It is not {note}.",
    "redefine.implausible": "It must be a plausible value.",
    "redefine.implausible_between": "It must be a plausible value between {lo} and {hi}.",
    "redefine.implausible_min": "It must be a plausible value of at least {lo}.",
    "redefine.implausible_max": "It must be a plausible value of at most {hi}.",
    "redefine.empty": "If the input gives no such value, answer with an empty value.",
    "separate": "Do not put the {O} in {L}. {L} is: {D}.",
    "level": ("Give {L} at the level this field asks for: {D}. Do not give a part of it, one entry of several, "
              "or a larger total instead."),
    "vocabulary": "Answer with exactly one of these values, copied exactly: {A}.",
    "vocabulary.list": "Give only entries from these values, copied exactly: {A}.",
    "vocabulary.empty": "If none applies or the input does not state it, answer with an empty value.",
    "format.number": "Answer with only the number, in digits, without words or units.",
    "format.list": "Give the entries separated by '{sep}'.",
    "format.length": "Answer in at most {W} words.",
    "format.reply": "Return only the JSON object, on one line, with the keys given.",
    "format.required": "Give a value for {L} on every input; this field may not be empty.",
    "disambiguate.pair": "When the input is about what '{X}' names, answer '{X}', not '{Y}'.",
    "disambiguate.pair_described": "When the input is about {DX}, answer '{X}', not '{Y}'.",
    "disambiguate.pair_other": "Answer '{Y}' only when the input is about {DY}.",
    "disambiguate.other": ("Read the whole input before answering {L}; give the value the input states for {L}, "
                           "not a nearby value of the same kind."),
    "recover": ("The input may state {L} in other words than its name. If any part of the input states it, copy "
                "that part."),
    "recover.closed": ("The input may state {L} in other words than its name. If any part of the input states it, "
                       "answer with the allowed value it means."),
    "recover.empty": "Leave it empty only if nothing in the input addresses {L}.",
    "complete.list": "Give every entry the input states for {L}, not only the first.",
    "complete.span": "Give the whole {L}, not part of it.",
}

# The empty-value sentence of each restrictive kind.
EMPTY_SENTENCE: dict[str, str] = {
    "require_support": TEMPLATES["require_support.empty"],
    "redefine": TEMPLATES["redefine.empty"],
    "vocabulary": TEMPLATES["vocabulary.empty"],
}

SENTENCE_JOIN = " "         # sentences of one instruction
VALUES_JOIN = "; "          # allowed values in {A}, as the starting prompts list them
PAIR_JOIN = " "             # label pairs: one sentence each, on the rule's one line
FORMAT_CASES: tuple[str, ...] = ("reply", "required", "number", "list", "length")   # tie order of the sub-cases
NOTE_LEAD_INS: tuple[str, ...] = ("it is ", "it's ", "this is ", "that is ", "the value is ")
NOTE_STRIP = " \t\"'`()[]"
NOTE_TRAILING = ".;:,!?"
NOTE_NEGATIONS: tuple[str, ...] = ("not", "no", "never", "neither", "nor")   # "It is not not ..." is not written

TEMPLATES_SHA256 = "b933cd7ac68102baaac9511e98b0258045bc0c48349e126a43cd57c030d8fd98"


def _frozen_payload() -> dict:
    return {
        "templates": TEMPLATES,
        "restrictive": sorted(RESTRICTIVE),
        "sentence_join": SENTENCE_JOIN,
        "values_join": VALUES_JOIN,
        "pair_join": PAIR_JOIN,
        "format_cases": list(FORMAT_CASES),
        "note_lead_ins": list(NOTE_LEAD_INS),
        "note_strip": NOTE_STRIP,
        "note_trailing": NOTE_TRAILING,
        "note_negations": list(NOTE_NEGATIONS),
    }


def template_sha256() -> str:
    """Hash of every template string and every convention that shapes an instruction's text (frozen at F3)."""
    data = json.dumps(_frozen_payload(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- small text helpers

def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _strip_period(text: str) -> str:
    text = _one_line(text)
    return text[:-1].rstrip() if text.endswith(".") else text


def _lower_first(text: str) -> str:
    """Lower the first letter of an ordinary capitalized first word ("The", "A", "What"); leave acronyms and
    mixed-case names ("UK", "SKU", "iPhone") as written."""
    if not text:
        return text
    word = text.split(" ", 1)[0]
    if word[0].isupper() and (len(word) == 1 or word[1:].islower()):
        return text[0].lower() + text[1:]
    return text


def _clean_note(note: str) -> str:
    """The normalized form of a critic note, as majority_note counts it and as it enters an instruction."""
    text = evidence.N(note) if note else ""
    for _ in range(3):
        text = text.strip(NOTE_STRIP).rstrip(NOTE_TRAILING).strip(NOTE_STRIP)
        for lead in NOTE_LEAD_INS:
            if text.startswith(lead):
                text = text[len(lead):]
    return _one_line(text)


def majority_note(members: Sequence[Critique]) -> str:
    """The normalized note at least config.MIN_SUPPORT members give, or "".

    Notes are normalized with evidence.N, wrapping quotes and trailing punctuation are dropped, and a leading
    "it is" or "this is" is removed, so "A shipping fee." and "this is a shipping fee" count as one note. When
    several notes reach the threshold, the most frequent wins, ties by text order.
    """
    counts: Counter[str] = Counter()
    for m in members:
        key = _clean_note(m.note)
        if key:
            counts[key] += 1
    best = sorted((-n, note) for note, n in counts.items() if n >= config.MIN_SUPPORT)
    return best[0][1] if best else ""


def _choice(spec: FieldSpec, text: str) -> str | None:
    """The declared choice a label answer or claim means (evidence.snap), or None."""
    if not text or not spec.choices:
        return None
    value = evidence.snap(str(text), spec)
    return value if value in spec.choice_values else None


def _description(spec: FieldSpec, value: str) -> str:
    for c in spec.choices:
        if c.value == value:
            return _lower_first(_strip_period(c.description)) if c.description.strip() else ""
    return ""


def _pairs(members: Sequence[Critique], spec: FieldSpec) -> list[tuple[str, str]]:
    """Checked (claimed label, answered label) pairs, most frequent first, then in the spec's choice order."""
    counts: Counter[tuple[str, str]] = Counter()
    for m in members:
        if m.verdict != "contradicted" or m.status != "fault" or not m.claim_checked:
            continue
        if isinstance(m.value, (list, Error, BadFormat)):
            continue
        claimed = _choice(spec, m.should_be)
        answered = _choice(spec, str(m.value))
        if claimed is None or answered is None or claimed == answered:
            continue
        counts[(claimed, answered)] += 1
    order = {v: i for i, v in enumerate(spec.choice_values)}
    return sorted(counts, key=lambda p: (-counts[p], order[p[0]], order[p[1]]))


def pair_lines(members: Sequence[Critique], spec: FieldSpec) -> list[str]:
    """Disambiguation lines for a label field, one per checked (should_be, value) pair among the members.

    A pair counts only when the member is a contradicted fault whose claim was checked, both labels are declared
    choices of the field, and they differ. Each distinct pair gives one line (render_instruction joins them with
    PAIR_JOIN into the rule's one line of the rules slot); the lines are ordered by how many members share the
    pair, then by the spec's choice order. A choice description, when the spec has one, says what the label is
    for.
    """
    lines = []
    for x, y in _pairs(members, spec):
        dx, dy = _description(spec, x), _description(spec, y)
        if dx:
            line = TEMPLATES["disambiguate.pair_described"].format(X=x, Y=y, DX=dx)
        else:
            line = TEMPLATES["disambiguate.pair"].format(X=x, Y=y)
        if dy:
            line += SENTENCE_JOIN + TEMPLATES["disambiguate.pair_other"].format(Y=y, DY=dy)
        lines.append(line)
    return lines


# --------------------------------------------------------------------------- rendering

def _field_of(task: Task, name_or_label: str) -> FieldSpec | None:
    key = _one_line(name_or_label).casefold()
    if not key:
        return None
    for f in task.fields:
        if f.name.casefold() == key or _one_line(f.label).casefold() == key:
            return f
    return None


def _other_field(rule: Rule, spec: FieldSpec, members: Sequence[Critique], task: Task) -> FieldSpec:
    """The field a wrong_field rule names: the rule's detail, else (no detail) the most frequent checked
    other_field. A detail that names no declared field is refused, never replaced by the members' field: the
    detail is the key of "one instruction per (verdict, detail) per field", so the text must name it."""
    other = _field_of(task, rule.detail) if rule.detail else None
    if rule.detail and other is None:
        raise ValueError(f"{rule.id}: the detail {rule.detail!r} names no declared field")
    if other is None:
        counts = Counter(f.name for f in (_field_of(task, m.other_field) for m in members if m.claim_checked)
                         if f is not None)
        if counts:
            names = [f.name for f in task.fields]
            other = task.field(sorted(counts, key=lambda n: (-counts[n], names.index(n)))[0])
    if other is None or other.name == spec.name:
        raise ValueError(f"{rule.id}: a separate instruction needs another declared field, not {rule.detail!r}")
    return other


def _type_case(spec: FieldSpec) -> str:
    """The format sub-case a field's type calls for when no witness names one."""
    if spec.value_type == "number":
        return "number"
    if spec.value_type == "list":
        return "list"
    return "reply"


def _usable_case(case: str, spec: FieldSpec) -> str:
    """A format sub-case (critic.format_case's names) made fit for this field: a case the field cannot have
    ("number" on a text field, "length" with no max_words, "required" on a field that may be empty) falls back to
    the field's type case. "form" (several values, or an object, where the field takes one value) has no sentence
    of its own: on a number or list field it takes the number or list sentence, which asks for the form the field
    takes; on any other field it is "" (no sentence fits), since the type case there is the JSON reply sentence,
    which does not address it."""
    if case == "reply":
        return case
    if case == "required" and not spec.empty_allowed:
        return case
    if case == "number" and spec.value_type == "number":
        return case
    if case == "list" and spec.value_type == "list":
        return case
    if case == "length" and spec.max_words:
        return case
    if case == "form" and _type_case(spec) == "reply":
        return ""
    return _type_case(spec)


def _format_case(rule: Rule, spec: FieldSpec, members: Sequence[Critique]) -> str:
    """The format sub-case of a bad_format rule: the rule's detail when it names a case this field can have (the
    cluster detail is the witness's case), else the most frequent case among the members' witnesses, read with
    critic.format_case, the one reader of the witness formats (ties in FORMAT_CASES order), else the field's type
    case. Raises ValueError when no sentence fits: the detail, or every member's witness, is a case with no
    sentence for this field (`_usable_case` gives "")."""
    if rule.detail and _usable_case(rule.detail, spec) == rule.detail:
        return rule.detail
    if rule.detail and not _usable_case(rule.detail, spec):
        raise ValueError(f"{rule.id}: no format sentence fits the case {rule.detail!r} in field {spec.name}")
    cases = [_usable_case(critic.format_case(m.witness), spec) for m in members]
    counts = Counter(c for c in cases if c)
    if counts:
        return sorted(counts, key=lambda c: (-counts[c], FORMAT_CASES.index(c)))[0]
    if cases:
        raise ValueError(f"{rule.id}: no format sentence fits the witnesses of its members in field {spec.name}")
    return _type_case(spec)


def _range_sentence(spec: FieldSpec) -> str:
    lo = spec.number.min if spec.number is not None else None
    hi = spec.number.max if spec.number is not None else None
    if lo is not None and hi is not None:
        return TEMPLATES["redefine.implausible_between"].format(lo=evidence.format_number(lo),
                                                                 hi=evidence.format_number(hi))
    if lo is not None:
        return TEMPLATES["redefine.implausible_min"].format(lo=evidence.format_number(lo))
    if hi is not None:
        return TEMPLATES["redefine.implausible_max"].format(hi=evidence.format_number(hi))
    return TEMPLATES["redefine.implausible"]


def _definition(spec: FieldSpec, rule: Rule) -> str:
    d = _strip_period(spec.definition)
    if not d:
        raise ValueError(f"{rule.id}: field {spec.name} has no definition to fill the template with")
    return d


def instruction_kind(rule: Rule) -> str:
    """The rule's instruction kind: fixed by its verdict (verdicts.INSTRUCTION_OF); a rule that names a different
    kind is refused, so no rule can pick its own wording."""
    kind = verdicts.INSTRUCTION_OF.get(rule.verdict, "")
    if kind not in INSTRUCTION_KINDS:
        raise ValueError(f"{rule.id}: verdict {rule.verdict!r} has no instruction")
    if rule.instruction_kind and rule.instruction_kind != kind:
        raise ValueError(f"{rule.id}: verdict {rule.verdict!r} renders as {kind!r}, not {rule.instruction_kind!r}")
    return kind


def render_instruction(rule: Rule, spec: FieldSpec, task: Task) -> str:
    """The instruction text of `rule` for field `spec` (what goes after "- (<rule id>) " in the rules slot).

    Only the FieldSpec, the Task's other FieldSpecs (for the other field's label) and the rule's members in this
    field are read; never a prompt. A rule written by a person (source "person") keeps its own text. Raises
    ValueError when the rule cannot be rendered for this field (verdict ok, a vocabulary rule on a field with no
    allowed values, a separate rule with no other field, a format rule of the case "form" on a field that is
    neither a number nor a list).
    """
    if rule.source == "person":
        text = rule.instructions.get(spec.name) or next(iter(rule.instructions.values()), "")
        text = _one_line(text)
        if not text:
            raise ValueError(f"{rule.id}: a rule written by a person needs its text")
        return text
    kind = instruction_kind(rule)
    members = [m for m in rule.members if m.field == spec.name]
    label = _one_line(spec.label)
    may_empty = spec.empty_allowed
    parts: list[str] = []

    if kind == "require_support":
        parts.append(TEMPLATES["require_support"].format(L=label))
        if spec.value_type == "number":
            parts.append(TEMPLATES["require_support.number"])
        if may_empty:
            parts.append(TEMPLATES["require_support.empty"])
    elif kind == "narrow":
        if spec.max_words:
            parts.append(TEMPLATES["narrow.words"].format(L=label, W=spec.max_words))
        else:
            parts.append(TEMPLATES["narrow"].format(L=label))
    elif kind == "redefine":
        parts.append(TEMPLATES["redefine"].format(L=label, D=_lower_first(_definition(spec, rule))))
        if rule.verdict == "pointer_not_value":
            parts.append(TEMPLATES["redefine.pointer"])
        elif rule.verdict == "wrong_kind_of_thing":
            note = majority_note(members)
            if note and note.split(" ", 1)[0] not in NOTE_NEGATIONS:
                parts.append(TEMPLATES["redefine.wrong_kind"].format(note=note))
        elif rule.verdict == "implausible_value":
            parts.append(_range_sentence(spec))
        if may_empty:
            parts.append(TEMPLATES["redefine.empty"])
    elif kind == "separate":
        other = _other_field(rule, spec, members, task)
        parts.append(TEMPLATES["separate"].format(O=_one_line(other.label), L=label, D=_definition(spec, rule)))
    elif kind == "level":
        parts.append(TEMPLATES["level"].format(L=label, D=_definition(spec, rule)))
    elif kind == "vocabulary":
        if not spec.choices:
            raise ValueError(f"{rule.id}: field {spec.name} declares no allowed values")
        values = VALUES_JOIN.join(spec.choice_values)
        key = "vocabulary.list" if spec.value_type == "list" else "vocabulary"
        parts.append(TEMPLATES[key].format(A=values))
        if may_empty:
            parts.append(TEMPLATES["vocabulary.empty"])
    elif kind == "format":
        case = _format_case(rule, spec, members)
        parts.append(TEMPLATES[f"format.{case}"].format(L=label, sep=spec.separator, W=spec.max_words))
    elif kind == "disambiguate":
        lines = pair_lines(members, spec) if spec.closed else []
        if lines:
            return PAIR_JOIN.join(lines)
        parts.append(TEMPLATES["disambiguate.other"].format(L=label))
    elif kind == "recover":
        parts.append(TEMPLATES["recover.closed" if spec.closed else "recover"].format(L=label))
        if may_empty:
            parts.append(TEMPLATES["recover.empty"].format(L=label))
    elif kind == "complete":
        parts.append(TEMPLATES["complete.list" if spec.value_type == "list" else "complete.span"].format(L=label))
    return SENTENCE_JOIN.join(parts)


__all__: Sequence[str] = (
    "INSTRUCTION_KINDS", "CAN_EMPTY", "RESTRICTIVE", "TEMPLATES", "EMPTY_SENTENCE", "TEMPLATES_SHA256",
    "SENTENCE_JOIN", "VALUES_JOIN", "PAIR_JOIN", "FORMAT_CASES", "template_sha256", "majority_note",
    "pair_lines", "instruction_kind", "render_instruction",
)
