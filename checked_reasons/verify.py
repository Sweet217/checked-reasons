"""Re-verification of a changed output.

When a staged prompt version changes an output, the new value is judged again with the machinery of a round:

1. the code checks (presence for quoted fields, vocabulary for closed fields, format and word count, declared
   ranges), each with a witness;
2. the rule's pattern, if it has one: the new value must not match it;
3. one critic call on the new value (cached by its full request), unless the field is settled by code only. An
   empty new value passes only if the critic, asked about the empty output, says ok;
4. for an output that was empty and is now filled, a contradiction check on a second window of the input
   (config.SELF_CONSISTENCY): the best ranked passage for the field that does not state the value. An input with
   one window (every input of config.WHOLE_INPUT_MAX_CHARS characters or fewer) has no second window, so the
   check is skipped, and `Reverification.contradiction` records "skipped". Silence is not contradiction: a second
   window that gives no value, or a value it does not contain, leaves the first read standing; only a different
   value counts.

The new value passes when no code verdict fires, the pattern does not match, the critic's answer parsed and is
ok, and it is not contradicted. Its agreement with the fixed second read is recomputed beside the verdict, since
the keep rule counts an agreed output that stops agreeing as a veto.

With re-verification switched off (config.REVERIFY, the CR-noreverify ablation) a changed output is not judged
again: no code check, pattern, critic or contradiction call. Every changed output that is not an Error passes,
and only its agreement is recomputed, so the keep rule counts changed targets as fixes and vetoes as the only
breaks.

A failed call is never a judgment: it is reported in `Reverification.error`, and the staging that asked for it
is refused for errors (K9) instead of counting the output as broken or unfixed.

The critic call is critic.critique() itself (the request of a round critique, so both share the response cache);
a failed call is the critique critic.call_failed() recognizes.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Sequence

from . import config, critic, evidence, llm, retrieve
from . import second as second_read
from .types import BadFormat, Critique, Error, FieldSpec, Item, Rule, Task, Value, is_empty

# The contradiction call (role "contradiction"). Its reply is {"value": "<value or empty>"}.
CONTRADICTION_SYSTEM = (
    "You check one field of a structured output against one passage of its input. State the value the passage "
    "gives for this field, copied from the passage, in as few words as the field allows. Do not explain. If the "
    "passage does not give a value for this field, answer with an empty string.\n"
    'Return only JSON on one line: {"value": "<value or empty>"}'
)


def prompt_sha256() -> str:
    """Hash of the contradiction system text (for the freeze manifests)."""
    return hashlib.sha256(CONTRADICTION_SYSTEM.encode("utf-8")).hexdigest()


@dataclass
class Reverification:
    """The outcome of re-verifying one changed output."""

    passes: bool
    critique: Critique | None = None        # the fresh critic answer (or the code verdict)
    code_verdict: Critique | None = None
    pattern_matched: bool = False
    contradicted: bool | None = None        # None when the check did not run (see `contradiction`)
    agrees: bool | None = None              # against the second read; None without one
    call_ids: list[str] = field(default_factory=list)
    error: str = ""                         # a failed call: the staging is refused for errors, nothing is judged
    critic_called: bool = False             # False when code settled it, the field is code-only, or REVERIFY is off
    # the second-window check of a newly filled output: "" (did not apply: not newly filled, or failed before),
    # "off" (SELF_CONSISTENCY or REVERIFY off), "skipped" (no second window), "clear", "contradicted", "error"
    contradiction: str = ""


# --------------------------------------------------------------------------- helpers

def _text(value: Value, spec: FieldSpec | None = None) -> str:
    if isinstance(value, list):
        sep = spec.separator if spec is not None else "; "
        return sep.join(str(v) for v in value)
    return str(value)


def pattern_matches(pattern: str, value: Value, spec: FieldSpec | None = None) -> bool:
    """Whether a rule's code pattern fires on a value (case folded search; an invalid pattern never fires;
    empty values and errors never match)."""
    if not pattern or isinstance(value, Error) or is_empty(value):
        return False
    try:
        return bool(re.search(pattern, _text(value, spec), re.I))
    except re.error:
        return False


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _call_ids(meta) -> list[str]:
    cid = getattr(meta, "call_id", "") if meta is not None else ""
    return [cid] if cid else []


def _holds(passage: str, spec: FieldSpec, value: Value) -> bool:
    """Whether a passage states the value, by the shared presence test (word bounded, numbers by value under the
    field's number format; a list when the passage states any of its entries)."""
    if isinstance(value, (Error, BadFormat)) or is_empty(value):
        return False
    if isinstance(value, list) or spec.value_type == "list":
        return any(evidence.presence(e, passage, spec)[0] for e in evidence.split_list(value, spec))
    return bool(evidence.presence(value, passage, spec)[0])


def _terms(spec: FieldSpec, item: Item | None = None) -> list[str]:
    terms = list(retrieve.query_terms(spec))
    if item is not None and item.query:
        terms += [t for t in retrieve.tokens(item.query) if t not in terms]
    return terms


def second_window(text: str, spec: FieldSpec, value: Value, item: Item | None = None) -> str | None:
    """A passage of the input other than the one the value sits in, chosen for the field.

    The candidates are the input's separate passages for the field's query terms (and the item's question), best
    first, as retrieval ranks them; the first one that does not state the value (presence, as every role tests
    it) is taken, wherever else in the input the value is written. When no passage states the value, the best
    passage is taken. None for an input with one window (every input of config.WHOLE_INPUT_MAX_CHARS characters
    or fewer) and when every passage states the value.
    """
    terms = _terms(spec, item)
    if retrieve.window_count(text, terms) < 2:
        return None
    spans = retrieve.ranked_spans(text, terms, k=max(2, len(retrieve.chunks(text))))
    if len(spans) < 2:
        return None
    for start, end in spans:
        passage = text[start:end]
        if not _holds(passage, spec, value):
            return passage
    return None


def contradiction_prompt(task: Task, item: Item, spec: FieldSpec, window: str) -> tuple[str, str]:
    """(system, user) of one contradiction call. Like every judge, it sees the spec and the input, never the
    prompt under correction."""
    lines = [f"FIELD: {spec.label} ({spec.name})", f"DEFINITION: {spec.definition}"]
    if spec.choices:
        lines.append("ALLOWED VALUES: " + "; ".join(spec.choice_values))
    if item.query:
        lines.append(f"QUESTION: {item.query}")
    lines += ["", "PASSAGE:", window, "", "Return only the JSON."]
    return CONTRADICTION_SYSTEM, "\n".join(lines)


def _number(text: str, spec: FieldSpec) -> float | None:
    integer = bool(spec.number and spec.number.integer)
    x = evidence.parse_number(text, spec.number_format, integer=integer)
    if x is not None:
        return x
    found = evidence.numbers_in(text, spec.number_format)
    return found[0] if len(found) == 1 else None


def differs(spec: FieldSpec, first: Value, other_text: str, window: str) -> bool:
    """Whether the second window's answer `other_text` states a different value than `first`.

    On a quoted field the answer must be present in the window (an answer the window does not contain is not
    evidence of anything). Numbers compare by value, labels after snapping (an answer that is no allowed value
    says nothing), lists share no entry, and text neither equals nor contains the other.
    """
    other_text = " ".join(other_text.split())
    if not other_text:
        return False
    quoted = spec.grounding == "quoted"
    if spec.value_type == "number":
        x = _number(other_text, spec)
        if x is None:
            return False
        if quoted and not evidence.presence(evidence.format_number(x), window, spec)[0]:
            return False
        try:
            return x != float(str(first))
        except ValueError:
            return False
    if spec.value_type in ("label", "boolean"):
        snapped = evidence.snap(other_text, spec)
        return snapped is not None and not evidence.same(spec, first, snapped)
    if spec.value_type == "list":
        entries = evidence.split_list(other_text, spec)
        if quoted and spec.item_type != "label":
            entries = [e for e in entries if evidence.presence(e, window, spec)[0]]
        if not entries:
            return False
        if spec.item_type == "label":
            entries = [s for s in (evidence.snap(e, spec) for e in entries) if s is not None]
            if not entries:
                return False
        mine = {evidence.N(v) for v in (first if isinstance(first, list) else evidence.split_list(str(first), spec))}
        if mine & {evidence.N(e) for e in entries}:
            return False
        return not evidence.same(spec, first, entries)
    if quoted and not evidence.presence(other_text, window, spec)[0]:
        return False
    a, b = evidence.N(_text(first, spec)), evidence.N(other_text)
    if a == b or a in b or b in a:
        return False
    return not evidence.same(spec, first, other_text)


def _contradiction(task: Task, item: Item, spec: FieldSpec, value: Value, *,
                   experiment: str = "") -> tuple[bool | None, list[str], str, str]:
    """(contradicted, or None when the check did not run; call ids; error text; the state recorded in
    Reverification.contradiction)."""
    if isinstance(value, (Error, BadFormat)) or is_empty(value):
        return None, [], "", ""
    if not config.SELF_CONSISTENCY:
        return None, [], "", "off"
    window = second_window(task.evidence(item), spec, value, item)
    if window is None:
        return None, [], "", "skipped"
    system, user = contradiction_prompt(task, item, spec, window)
    data, meta = llm.chat_json("contradiction", _messages(system, user), model=config.CONTRADICTION_MODEL,
                               max_tokens=config.CONTRADICTION_MAX_TOKENS, prompt_version=llm.sha8(system),
                               experiment=experiment)
    ids = _call_ids(meta)
    if isinstance(data, Error):
        return None, ids, str(data), "error"
    if not isinstance(data, dict):
        return False, ids, "", "clear"     # no JSON: no evidence either way, the first read stands
    other = data.get("value")
    if isinstance(other, list):
        other = spec.separator.join(str(v) for v in other)
    result = differs(spec, value, "" if other is None else str(other), window)
    return result, ids, "", "contradicted" if result else "clear"


def contradicted(task: Task, item: Item, spec: FieldSpec, value: Value, *,
                 experiment: str = "") -> tuple[bool | None, list[str]]:
    """Whether a second window states a different value; None when the input has one window (or the check is
    off, or the call failed)."""
    result, ids, error, _ = _contradiction(task, item, spec, value, experiment=experiment)
    return (None if error else result), ids


def _critic(task: Task, item: Item, spec: FieldSpec, value: Value, peers: Sequence[str], *,
            experiment: str = "") -> tuple[Critique | None, list[str], str]:
    """One judgment of a value by the round critic: (critique, call ids, error text of a failed call)."""
    crit = critic.critique(task, item, spec, value, peers=list(peers), experiment=experiment)
    ids = [crit.call_id] if crit.call_id else []
    if critic.call_failed(crit):
        return None, ids, crit.note or "the critic call failed"
    return crit, ids, ""


def agrees_with(task: Task, item_id: str, spec: FieldSpec, value: Value, second_value: Value | None) -> bool | None:
    """Agreement of one value with the second read of the same output (None without a second read)."""
    if second_value is None or not config.SECOND_ANSWER or isinstance(value, Error) \
            or isinstance(second_value, Error):
        return None
    return second_read.agreement_class(spec, value, second_value) == second_read.AGREE


# --------------------------------------------------------------------------- the check

def reverify(task: Task, item: Item, spec: FieldSpec, old_value: Value, new_value: Value, *, rule: Rule,
             peers: list[str], second_value: Value | None, experiment: str = "") -> Reverification:
    """Re-verify one changed output with the round machinery (cached critic call). The rule's pattern is
    applied as given: the caller passes a rule without one for outputs of a field the staging did not target."""
    if isinstance(new_value, Error):
        return Reverification(passes=False, error=str(new_value))
    newly_filled = (not isinstance(old_value, Error)) and is_empty(old_value) and not is_empty(new_value)
    if not config.REVERIFY:
        # not judged again (CR-noreverify): it passes, and only its agreement is recomputed
        return Reverification(passes=True, contradiction="off" if newly_filled else "",
                              agrees=agrees_with(task, item.id, spec, new_value, second_value))
    rv = Reverification(passes=False)
    rv.pattern_matched = pattern_matches(rule.pattern, new_value, spec)
    code = critic.code_checks(task, item, spec, new_value)
    if code is not None and code.status == "fault":
        rv.code_verdict = code
        rv.critique = code
    elif not rv.pattern_matched:
        crit, ids, error = _critic(task, item, spec, new_value, peers, experiment=experiment)
        rv.call_ids += ids
        if error:
            rv.critic_called = True
            rv.error = error
            return rv
        rv.critique = crit
        rv.critic_called = crit is not None and crit.settled_by == "critic"
        rv.passes = crit is not None and crit.status == "ok"
    if rv.passes and newly_filled:
        result, ids, error, state = _contradiction(task, item, spec, new_value, experiment=experiment)
        rv.call_ids += ids
        rv.contradiction = state
        if error:
            rv.error = error
            rv.passes = False
            return rv
        rv.contradicted = result
        if result:
            rv.passes = False
    rv.agrees = agrees_with(task, item.id, spec, new_value, second_value)
    return rv


__all__ = [
    "CONTRADICTION_SYSTEM", "Reverification", "agrees_with", "contradicted", "contradiction_prompt", "differs",
    "pattern_matches", "prompt_sha256", "reverify", "second_window",
]
