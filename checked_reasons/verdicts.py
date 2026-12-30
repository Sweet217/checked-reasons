"""The closed list of 15 verdicts and the menus offered to the critic.

A verdict names the kind of mistake an output is, so that a recurring reason can become a rule and the rule's
instruction kind can be chosen from the verdict alone. Every verdict declares:

* `question`: the one line the critic reads for it (frozen at F2, hashed by `question_sha256`);
* `kind`: "type" asks whether the value is the right kind of thing for the field (closed, checkable); "support"
  asks whether the input backs the value (such a rule may rewrite, never empty, while config.ACT_ON_SUPPORT is
  off); "recovery" adds information; None for ok;
* `settled_by`: "code" (decided by a code check with a witness, never offered to the model), "critic", or
  "code_or_critic" (code when the field declares a range, else the critic);
* `applies_to`: the field shapes it can apply to, as tokens (see `shape_tokens`);
* `instruction`: the instruction kind a rule from this verdict is rendered with (instruct.py);
* `empty_only`: offered only for empty outputs.

Menus: an empty output is offered only ok and missing_but_present; a filled one everything else that applies to
its value type and grounding (config.MENU_BY_TYPE); a code-settled verdict is never offered; config.NO_RECOVERY
removes the recovery verdicts.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from . import config
from .types import FieldSpec

VERDICT_KEYS: tuple[str, ...] = (
    "ok",
    "not_in_input",
    "wrapped_value",
    "sentence_not_value",
    "pointer_not_value",
    "wrong_kind_of_thing",
    "wrong_field",
    "implausible_value",
    "wrong_granularity",
    "uncorroborated",
    "not_in_vocabulary",
    "bad_format",
    "contradicted",
    "missing_but_present",
    "partially_extracted",
)

KIND_OF: dict[str, str | None] = {
    "ok": None,
    "not_in_input": "support",
    "wrapped_value": "type",
    "sentence_not_value": "support",
    "pointer_not_value": "type",
    "wrong_kind_of_thing": "type",
    "wrong_field": "type",
    "implausible_value": "type",
    "wrong_granularity": "support",
    "uncorroborated": "support",
    "not_in_vocabulary": "type",
    "bad_format": "type",
    "contradicted": "support",
    "missing_but_present": "recovery",
    "partially_extracted": "recovery",
}

# "code": settled by code only; "critic": by the critic; "code_or_critic": code when the field declares a range.
SETTLED_BY_OF: dict[str, str] = {
    "ok": "critic",
    "not_in_input": "code",
    "wrapped_value": "critic",
    "sentence_not_value": "critic",
    "pointer_not_value": "critic",
    "wrong_kind_of_thing": "critic",
    "wrong_field": "critic",
    "implausible_value": "code_or_critic",
    "wrong_granularity": "critic",
    "uncorroborated": "critic",
    "not_in_vocabulary": "code",
    "bad_format": "code",
    "contradicted": "critic",
    "missing_but_present": "critic",
    "partially_extracted": "critic",
}

INSTRUCTION_OF: dict[str, str] = {
    "ok": "none",
    "not_in_input": "require_support",
    "wrapped_value": "narrow",
    "sentence_not_value": "narrow",
    "pointer_not_value": "redefine",
    "wrong_kind_of_thing": "redefine",
    "wrong_field": "separate",
    "implausible_value": "redefine",
    "wrong_granularity": "level",
    "uncorroborated": "require_support",
    "not_in_vocabulary": "vocabulary",
    "bad_format": "format",
    "contradicted": "disambiguate",
    "missing_but_present": "recover",
    "partially_extracted": "complete",
}

EMPTY_ONLY: frozenset[str] = frozenset({"missing_but_present"})   # offered only for empty outputs (with ok)

RECOVERY: frozenset[str] = frozenset(k for k, v in KIND_OF.items() if v == "recovery")


@dataclass(frozen=True)
class Verdict:
    """One verdict of the closed list."""

    key: str
    question: str
    kind: str | None
    settled_by: str
    applies_to: frozenset[str]
    instruction: str
    empty_only: bool = False


# Shape tokens (see shape_tokens): a bare value type matches every field of that type; "<type>:<grounding>"
# matches only that grounding; lists add "list:<item type>" and "list:<item type>:<grounding>".
_ALL = frozenset({"span", "text", "label", "number", "list", "boolean"})
_QUOTED_VALUES = frozenset({"span:quoted", "text:quoted", "number:quoted", "list:span:quoted"})

# The question lines, frozen at F2. They are read by the critic after "- <key>: ".
QUESTIONS: dict[str, str] = {
    "ok": "the value is what this field should hold for this input",
    "not_in_input": "the input does not contain this value",
    "wrapped_value": "the value holds the answer inside other text from the input (a title, a heading, a label)",
    "sentence_not_value": "a sentence or passage where the field asks for a short value",
    "pointer_not_value": ("points to where the value is (a reference, a section or note number, a source's name), "
                          "not the value"),
    "wrong_kind_of_thing": "the wrong kind of thing for this field",
    "wrong_field": "the value belongs to another field (name it)",
    "implausible_value": "outside what this field can plausibly hold",
    "wrong_granularity": ("the input supports a different level (a part where the total is asked, one entry of "
                          "several)"),
    "uncorroborated": ("the input contains this value but does not state it as this field (a number that counts "
                       "something else; a span that does not answer the question)"),
    "not_in_vocabulary": "not one of the allowed values",
    "bad_format": "the value does not have the field's form (not a number, too many words, unparseable reply)",
    "contradicted": "the input states a different value for this field (quote it, give it)",
    "missing_but_present": "empty, and the input does state this field",
    "partially_extracted": "right but incomplete: the input states more of it",
}

APPLIES_TO: dict[str, frozenset[str]] = {
    "ok": _ALL,
    "not_in_input": _QUOTED_VALUES,
    "wrapped_value": frozenset({"span", "text", "list"}),
    "sentence_not_value": frozenset({"span", "text", "list"}),
    "pointer_not_value": frozenset({"span", "text", "list", "number"}),
    "wrong_kind_of_thing": frozenset({"span", "text", "list", "number"}),
    "wrong_field": _ALL,
    "implausible_value": frozenset({"number", "span", "text"}),
    "wrong_granularity": frozenset({"number", "list", "span", "label"}),
    "uncorroborated": _QUOTED_VALUES,
    "not_in_vocabulary": frozenset({"label", "boolean", "list:label"}),
    "bad_format": _ALL,
    "contradicted": _ALL,
    "missing_but_present": _ALL,
    "partially_extracted": frozenset({"list", "span", "text"}),
}

VERDICTS: tuple[Verdict, ...] = tuple(
    Verdict(key=k, question=QUESTIONS[k], kind=KIND_OF[k], settled_by=SETTLED_BY_OF[k], applies_to=APPLIES_TO[k],
            instruction=INSTRUCTION_OF[k], empty_only=k in EMPTY_ONLY)
    for k in VERDICT_KEYS
)

BY_KEY: dict[str, Verdict] = {v.key: v for v in VERDICTS}


def get(key: str) -> Verdict:
    """The verdict with this key (KeyError for an unknown key)."""
    return BY_KEY[key]


def kind_of(key: str) -> str | None:
    """The verdict's kind: "type", "support", "recovery", or None for ok."""
    return KIND_OF[key]


def shape_tokens(spec: FieldSpec) -> frozenset[str]:
    """The tokens a field's shape matches in `Verdict.applies_to`: its value type, "<type>:<grounding>", and for
    lists "list:<item type>" and "list:<item type>:<grounding>" (a list without an item type holds spans)."""
    out = {spec.value_type, f"{spec.value_type}:{spec.grounding}"}
    if spec.value_type == "list":
        item = spec.item_type or "span"
        out |= {f"list:{item}", f"list:{item}:{spec.grounding}"}
    return frozenset(out)


def has_range(spec: FieldSpec) -> bool:
    """True when a number field declares a minimum or a maximum (then implausible_value is settled by code)."""
    return spec.value_type == "number" and spec.number is not None and (
        spec.number.min is not None or spec.number.max is not None)


def settled_by(key: str, spec: FieldSpec) -> str:
    """Who settles this verdict on this field: "code" or "critic"."""
    side = SETTLED_BY_OF[key]
    if side == "code_or_critic":
        return "code" if has_range(spec) else "critic"
    return side


def applies(key: str, spec: FieldSpec, *, empty: bool, n_fields: int) -> bool:
    """Whether a verdict can apply to this field in this state (value type, grounding, empty or filled, and at
    least 2 fields for wrong_field).

    An empty output can be ok or missing_but_present; on a field that may not be empty, it can also be the code
    verdict that catches the empty value (not_in_vocabulary on a closed field, bad_format on any other)."""
    v = BY_KEY[key]
    if empty:
        if key in ("ok", "missing_but_present"):
            return True
        if not spec.empty_allowed:
            return key == ("not_in_vocabulary" if spec.closed else "bad_format")
        return False
    if v.empty_only:
        return False
    if key == "wrong_field" and n_fields < 2:
        return False
    return bool(v.applies_to & shape_tokens(spec))


def menu(spec: FieldSpec, *, empty: bool, n_fields: int) -> list[Verdict]:
    """The verdicts offered to the critic for one output: filtered by type, grounding and state when
    config.MENU_BY_TYPE; never a code-settled verdict; no recovery verdicts when config.NO_RECOVERY. An empty
    output gets only ok and missing_but_present.

    With config.MENU_BY_TYPE off, a filled output is offered every verdict except the empty-only ones (and
    wrong_field still needs a second field, since it must name one)."""
    out: list[Verdict] = []
    for v in VERDICTS:
        if settled_by(v.key, spec) == "code":
            continue
        if config.NO_RECOVERY and v.key in RECOVERY:
            continue
        if empty:
            if v.key not in ("ok", "missing_but_present"):
                continue
        elif config.MENU_BY_TYPE:
            if not applies(v.key, spec, empty=False, n_fields=n_fields):
                continue
        elif v.empty_only or (v.key == "wrong_field" and n_fields < 2):
            continue
        out.append(v)
    return out


def menu_keys(spec: FieldSpec, *, empty: bool, n_fields: int) -> tuple[str, ...]:
    """The keys of `menu(...)`, in list order."""
    return tuple(v.key for v in menu(spec, empty=empty, n_fields=n_fields))


def render_menu(verdicts: list[Verdict] | tuple[Verdict, ...]) -> str:
    """The menu as the critic reads it: one "- <key>: <question>" line per verdict."""
    return "\n".join(f"- {v.key}: {v.question}" for v in verdicts)


def table() -> list[dict]:
    """The verdict list as JSON data (for freezes and reports)."""
    return [{"key": v.key, "question": v.question, "kind": v.kind, "settled_by": v.settled_by,
             "applies_to": sorted(v.applies_to), "instruction": v.instruction, "empty_only": v.empty_only}
            for v in VERDICTS]


def question_sha256() -> str:
    """Hash of the keys, question lines, kinds and instruction kinds (frozen at F2), with the settling side,
    the shapes each verdict applies to and the empty-only flag."""
    data = json.dumps(table(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()
