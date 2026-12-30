"""Code checks and the typed critic.

Order for every output: code checks first (form and word count, vocabulary for closed fields, presence for quoted
fields, declared ranges), each with a witness; then, for outputs code did not settle and fields not
`settled_by="code"`, one critic call (config.CRITIC_MODEL, temperature 0, think off, config.CRITIC_MAX_TOKENS)
that sees only the spec (never the prompt under correction) and the input. An Error value is never judged.

Critic prompt order (so the field-constant prefix is reused across calls): system preamble and the Task's
evidence rule (system message); then the field note (definition, type, allowed values, empty rule, limits, form),
the verdict menu and the peers; then the value, the item's query and the shown input. Everything before the
`VALUE:` line is the same for every item of one (field, menu state), and `critique_outputs` runs the calls of a
pass grouped that way. The user message names the field on a line `FIELD: <label> (<name>)` and the value on a
line `VALUE: <value>` (a JSON string, or `(empty)`). Reply JSON:
`{"verdict", "quote", "note", "should_be", "other_field"}`.

Shown input: inputs up to config.WHOLE_INPUT_MAX_CHARS characters are shown whole; a longer one gets a window
around the value located in the raw text (config.WINDOW_BEFORE characters before the value's start,
config.WINDOW_AFTER after it, widened to whole words) or, for an empty value or one that cannot be located, the
field's ranked passage (retrieve.py). The shown text is always cut verbatim from task.evidence(item).

Status: ok, fault or unparsed. No JSON, an unknown verdict, or a verdict that was not on the menu is unparsed,
never ok. A failed call is unparsed with the note "call failed: ...". A fault is checked only with a non-empty
quote of at most config.QUOTE_MAX_WORDS words found whole, word bounded, in the shown text (and so in the input),
and with its claims passing their code checks (should_be, other_field).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Callable, Iterable, Mapping, Sequence

from . import config, evidence, llm, retrieve, verdicts
from .types import BadFormat, CallMeta, Critique, Error, FieldSpec, Item, Key, Outputs, Task, Value, is_empty

ROLE = "critic"
CONFIRM_ROLE = "confirm"

NOTE_MAX_CHARS = 120            # the critic's note is kept up to this length (it is asked for 8 words)
WITNESS_MAX_CHOICES = 20        # a vocabulary witness lists the allowed values when there are at most this many
WIDEN_MAX_CHARS = 40            # a window edge moves at most this far to reach a word boundary
CALL_FAILED = "call failed"     # note prefix of a critique whose call returned an Error

# --------------------------------------------------------------------------- frozen prompt text (F2)

SYSTEM = (
    "You check one field of a model's structured output against the input the model was given, the way a "
    "careful second reader would. You are shown the field's definition, its allowed values and empty rule, the "
    "value the model gave, and the input. You say what kind of mistake the value is, if any.\n"
    "Rules of the check:\n"
    "- Judge only against the input shown. If the input does not state it, the value is not supported, even if "
    "it sounds plausible.\n"
    "- The field's definition is the standard: judge the value against it, not against your own idea of the "
    "field.\n"
    "- Wording does not matter. A shorter value, an abbreviation, or another way of writing the same fact is "
    "'ok'.\n"
    "- An empty value is a correct answer when the input does not state the field. Choose "
    "'missing_but_present' only when the input really states it.\n"
    "- Choose exactly one verdict from the list you are given, the most specific one that applies.\n"
    "- Quote the words of the input that justify your verdict, copied exactly, at most {quote_words} words. If "
    "nothing in the input is relevant, quote the empty string.\n"
    "- For 'contradicted' and 'missing_but_present', put in should_be the value the input states, copied from "
    "your quote (for a field with allowed values, the allowed value the input supports). For 'wrong_field', put "
    "in other_field the name of the field the value belongs to. Otherwise leave both empty.\n"
    'Return ONLY JSON: {{"verdict": "<key>", "quote": "<words of the input>", "note": "<at most 8 words>", '
    '"should_be": "<value or empty>", "other_field": "<field name or empty>"}}'
)
EVIDENCE_RULE_LINE = "THE TASK'S EVIDENCE RULE: {rule}"

LINES: dict[str, str] = {
    "field": "FIELD: {label} ({name})",
    "definition": "DEFINITION: {definition}",
    "type": "TYPE: {type}",
    "filled_assigned": ("HOW IT IS FILLED: the value is chosen to describe what the input says, so its words need "
                        "not appear in the input. Judge whether it is a faithful reading of the input; missing "
                        "wording is not a fault here. Quote the words of the input that decide it."),
    "filled_derived": ("HOW IT IS FILLED: the value is worked out from the input, so it need not appear word for "
                       "word. Judge whether the input supports it."),
    "allowed_inline": "ALLOWED VALUES: {values}",
    "allowed_header": "ALLOWED VALUES:",
    "allowed_item": "- {value}",
    "allowed_item_described": "- {value}: {description}",
    "empty": "EMPTY: {rule}",
    "empty_default": "It may be empty when the input does not state it.",
    "empty_required": "This field may not be empty.",
    "limits": "LIMITS: {limits}",
    "form": "FORM: {form}",
    "other_fields": "OTHER FIELDS OF THE OUTPUT: {fields}",
    "menu": "VERDICTS you may choose from:\n{menu}",
    "peers": "SAMPLE VALUES OF THIS FIELD IN THIS RUN'S OUTPUTS: {peers}",
    "value": "VALUE: {value}",
    "value_empty": "VALUE: (empty)",
    "query": "QUERY: {query}",
    "input_whole": "INPUT:",
    "input_window": "INPUT (part of a longer input, around the value: characters {lo} to {hi} of {n}):",
    "input_passage": "INPUT (the parts of a longer input most related to this field):",
    "end": "Return ONLY the JSON.",
}

TYPE_LINES: dict[str, str] = {
    "span:quoted": "a span copied word for word from the input",
    "span": "a short span based on the input",
    "text:quoted": "a short text copied from the input",
    "text": "a short text based on the input",
    "label": "one of the allowed values",
    "boolean": "one of the allowed values",
    "number:quoted": "a number written in the input",
    "number": "a number worked out from the input",
    "list:label": "a list of allowed values, entries separated by '{sep}'",
    "list:span:quoted": "a list of spans copied from the input, entries separated by '{sep}'",
    "list": "a list of short texts based on the input, entries separated by '{sep}'",
}

# Witness formats of the code verdicts (format_case reads them back).
WITNESS: dict[str, str] = {
    "form": "the value does not have the field's form",
    "empty_required": "empty, but this field may not be empty",
    "empty_closed": "empty, but this field must hold one of the allowed values",
    "not_number": "not a number: {text}",
    "not_integer": "not a whole number: {text}",
    "too_long": "{n} words, at most {max}",
    "not_allowed": "not one of the allowed values: {bad}; allowed: {allowed}",
    "not_allowed_many": "not one of the {count} allowed values: {bad}",
    "not_in_input": "not in the input: {missing}",
    "range": "{x} is outside the declared range ({range})",
}


def prompt_sha256() -> str:
    """Hash of every frozen string of the critic prompt and of the witness formats (part of F2)."""
    data = {"system": SYSTEM, "evidence_rule": EVIDENCE_RULE_LINE, "lines": LINES, "types": TYPE_LINES,
            "witness": WITNESS, "note_max": NOTE_MAX_CHARS, "witness_max_choices": WITNESS_MAX_CHOICES,
            "widen_max": WIDEN_MAX_CHARS}
    text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- small helpers

def _text(x: object) -> str:
    """A reply field as one line of text."""
    if x is None:
        return ""
    if isinstance(x, list):
        x = "; ".join(str(e) for e in x)
    return " ".join(str(x).split())


def _value_text(value: Value, spec: FieldSpec) -> str:
    if isinstance(value, list):
        return spec.separator.join(str(v) for v in value)
    return str(value)


def _entries(value: Value, spec: FieldSpec) -> list[str]:
    """The entries of a value: list items for a list field, else the value itself."""
    if isinstance(value, list):
        return [str(v) for v in value if str(v).strip()]
    if spec.value_type == "list":
        return [e for e in evidence.split_list(str(value), spec) if e.strip()]
    return [str(value)]


def _num(x: float) -> str:
    return evidence.format_number(x)


def _range_text(spec: FieldSpec) -> str:
    n = spec.number
    if n is None:
        return ""
    if n.min is not None and n.max is not None:
        return f"between {_num(n.min)} and {_num(n.max)}"
    if n.min is not None:
        return f"at least {_num(n.min)}"
    if n.max is not None:
        return f"at most {_num(n.max)}"
    return ""


def _quote_ok(quote: str, text: str) -> bool:
    """A quote passes when it is non-empty, at most config.QUOTE_MAX_WORDS words, and found whole, word bounded,
    in `text`."""
    if not quote or not quote.strip():
        return False
    if evidence.word_count(quote) > config.QUOTE_MAX_WORDS:
        return False
    return evidence.quote_found(quote, text)


def _verdict_key(raw: object) -> str:
    s = str(raw if raw is not None else "").strip().strip("\"'`").strip().casefold()
    return re.sub(r"[\s\-]+", "_", s)


def allowed_values(spec: FieldSpec) -> tuple[str, ...]:
    """The allowed values of a closed field: its declared choices, or yes and no for a boolean field that
    declares none (the values evidence.snap reads it with); () for an open field."""
    if spec.choices:
        return spec.choice_values
    if spec.value_type == "boolean":
        return ("yes", "no")
    return ()


def resolve_field(task: Task, text: str) -> str:
    """A field named by the critic, matched by name or label with case, spaces and underscores folded; "" when
    no declared field matches."""
    want = " ".join(str(text).replace("_", " ").split()).casefold()
    if not want:
        return ""
    for f in task.fields:
        for cand in (f.name, f.label):
            if " ".join(cand.replace("_", " ").split()).casefold() == want:
                return f.name
    return ""


# --------------------------------------------------------------------------- code checks

def code_checks(task: Task, item: Item, spec: FieldSpec, value: Value) -> Critique | None:
    """A code verdict with its witness (bad_format, not_in_vocabulary, not_in_input, implausible_value, checked
    in that order), or None when code settles nothing. Never called with an Error value.

    bad_format: a BadFormat value (its own witness), an empty value on a field that may not be empty (unless the
    field is closed: then not_in_vocabulary), a number field whose value is not a number (or not a whole number
    when the field is an integer), a span or text entry over max_words. not_in_vocabulary: an entry of a closed
    field that is not an allowed value (allowed_values: yes and no for a boolean that declares none) and does
    not snap to one. not_in_input: a quoted span, text, number or list
    of spans that the shared presence test does not find in task.evidence(item). implausible_value: a number
    outside the field's declared range."""
    if isinstance(value, Error):
        raise ValueError("an Error value is never judged")

    def fault(verdict: str, witness: str) -> Critique:
        return Critique(item_id=item.id, field=spec.name, value=value, verdict=verdict, status="fault",
                        witness=witness, settled_by="code")

    if isinstance(value, BadFormat):
        return fault("bad_format", value.witness or WITNESS["form"])
    if is_empty(value):
        if spec.empty_allowed:
            return None
        if spec.closed:
            return fault("not_in_vocabulary", WITNESS["empty_closed"])
        return fault("bad_format", WITNESS["empty_required"])

    entries = _entries(value, spec)

    # form: numbers and word limits
    numbers: list[float] = []
    if spec.value_type == "number":
        text = _value_text(value, spec)
        x = evidence.parse_number(text, spec.number_format)
        if x is None:
            return fault("bad_format", WITNESS["not_number"].format(text=json.dumps(text, ensure_ascii=False)))
        if spec.number is not None and spec.number.integer and x != int(x):
            return fault("bad_format", WITNESS["not_integer"].format(text=json.dumps(text, ensure_ascii=False)))
        numbers.append(x)
    if spec.max_words and spec.value_type in ("span", "text", "list") and not spec.closed:
        for e in entries:
            n = evidence.word_count(e)
            if n > spec.max_words:
                return fault("bad_format", WITNESS["too_long"].format(n=n, max=spec.max_words))

    # vocabulary
    allowed = allowed_values(spec) if spec.closed else ()
    if allowed:
        bad = [e for e in entries if e not in allowed and evidence.snap(e, spec) is None]
        if bad:
            shown = "; ".join(json.dumps(b, ensure_ascii=False) for b in bad)
            if len(allowed) <= WITNESS_MAX_CHOICES:
                w = WITNESS["not_allowed"].format(bad=shown, allowed="; ".join(allowed))
            else:
                w = WITNESS["not_allowed_many"].format(count=len(allowed), bad=shown)
            return fault("not_in_vocabulary", w)

    # presence
    if verdicts.applies("not_in_input", spec, empty=False, n_fields=len(task.fields)):
        present, missing = evidence.presence(value, task.evidence(item), spec)
        if not present:
            missing_text = "; ".join(json.dumps(m, ensure_ascii=False) for m in missing) if missing else \
                json.dumps(_value_text(value, spec), ensure_ascii=False)
            return fault("not_in_input", WITNESS["not_in_input"].format(missing=missing_text))

    # declared range
    if numbers and verdicts.has_range(spec):
        x = numbers[0]
        n = spec.number
        if (n.min is not None and x < n.min) or (n.max is not None and x > n.max):
            return fault("implausible_value", WITNESS["range"].format(x=_num(x), range=_range_text(spec)))
    return None


def format_case(witness: str) -> str:
    """The sub-case of a bad_format witness, for the format instruction: "reply" (not JSON, or a key missing
    from the reply), "number", "length", "required" (empty where not allowed), "list", or "form"."""
    w = (witness or "").casefold()
    if "json" in w or re.search(r"\breply\b", w):
        return "reply"
    if "number" in w:
        return "number"
    if re.search(r"\bwords?\b", w):
        return "length"
    if "empty" in w:
        return "required"
    if "separat" in w or "entries" in w or re.search(r"\blist\b", w):
        return "list"
    return "form"


# --------------------------------------------------------------------------- the shown input

_FOLD_1TO1 = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ",
})
_NUMBERISH = re.compile(r"[-+]?\d[\d.,]*")


def locate(raw: str, text: str, spec: FieldSpec | None = None) -> int:
    """Start offset of `text` in the raw input (case and spacing folded, typographic quotes and dashes read as
    ASCII, word bounded), or -1. For a number field, a number token of the input with the same value also counts.
    A value at offset 0 is found."""
    folded_raw = raw.translate(_FOLD_1TO1)
    toks = str(text).translate(_FOLD_1TO1).split()
    if toks:
        head = r"(?<!\w)" if re.match(r"\w", toks[0]) else ""
        tail = r"(?!\w)" if re.search(r"\w$", toks[-1]) else ""
        pattern = head + r"\s+".join(re.escape(t) for t in toks) + tail
        m = re.search(pattern, folded_raw, flags=re.IGNORECASE)
        if m:
            return m.start()
    if spec is not None and spec.value_type == "number":
        x = evidence.parse_number(str(text), spec.number_format)
        if x is not None:
            for m in _NUMBERISH.finditer(raw):
                y = evidence.parse_number(m.group(0).rstrip(".,"), spec.number_format)
                if y is not None and abs(y - x) < 1e-9:
                    return m.start()
    return -1


def window_bounds(raw: str, pos: int) -> tuple[int, int]:
    """(lo, hi) of the window around a value starting at `pos`: config.WINDOW_BEFORE characters before,
    config.WINDOW_AFTER after the start, each edge widened to a word boundary by at most WIDEN_MAX_CHARS."""
    lo = max(0, pos - config.WINDOW_BEFORE)
    hi = min(len(raw), pos + config.WINDOW_AFTER)
    step = 0
    while lo > 0 and not raw[lo - 1].isspace() and step < WIDEN_MAX_CHARS:
        lo -= 1
        step += 1
    step = 0
    while hi < len(raw) and not raw[hi].isspace() and step < WIDEN_MAX_CHARS:
        hi += 1
        step += 1
    return lo, hi


def _shown(task: Task, item: Item, spec: FieldSpec, value: Value,
           peers: Sequence[str] = ()) -> tuple[str, str]:
    """(shown text, header line) for one output."""
    raw = task.evidence(item)
    if len(raw) <= config.WHOLE_INPUT_MAX_CHARS:
        return raw, LINES["input_whole"]
    if not is_empty(value) and not isinstance(value, (Error, BadFormat)):
        for entry in _entries(value, spec):
            pos = locate(raw, entry, spec)
            if pos >= 0:
                lo, hi = window_bounds(raw, pos)
                return raw[lo:hi], LINES["input_window"].format(lo=lo, hi=hi, n=len(raw))
    terms = list(retrieve.query_terms(spec, list(peers)[:config.QUERY_PEERS]))
    if item.query:
        terms += [t for t in retrieve.tokens(item.query) if t not in terms]
    return retrieve.ranked_passage(raw, terms), LINES["input_passage"]


def shown_evidence(task: Task, item: Item, spec: FieldSpec, value: Value, *, peers: Sequence[str] = ()) -> str:
    """The text the critic is shown for this output, always cut verbatim from task.evidence(item). `peers` feed
    the retrieval query of the ranked passage (long inputs only)."""
    return _shown(task, item, spec, value, peers)[0]


# --------------------------------------------------------------------------- peers

def peers_from(outputs_v0: Outputs, field: str, *, exclude_item: str | None = None,
               limit: int | None = None) -> list[str]:
    """Filled values of the field from this run's v0 outputs, fixed for the run: distinct (case folded), in item
    id order, each cut to config.PEER_CHARS characters; Error and BadFormat values are skipped. At most `limit`
    values (default max(config.PEERS, config.QUERY_PEERS)): the critic is shown the first config.PEERS, and the
    first config.QUERY_PEERS feed the retrieval query of long inputs. `exclude_item` drops one item's value; the
    default keeps the list the same for every item, so the critic prompt's prefix is shared."""
    n = limit if limit is not None else max(config.PEERS, config.QUERY_PEERS)
    seen: set[str] = set()
    out: list[str] = []
    for key in sorted(k for k in outputs_v0 if k[1] == field):
        if exclude_item is not None and key[0] == exclude_item:
            continue
        v = outputs_v0[key]
        if isinstance(v, (Error, BadFormat)) or is_empty(v):
            continue
        text = "; ".join(str(e) for e in v) if isinstance(v, list) else str(v)
        text = " ".join(text.split())[:config.PEER_CHARS].strip()
        folded = text.casefold()
        if not text or folded in seen:
            continue
        seen.add(folded)
        out.append(text)
        if len(out) >= n:
            break
    return out


def peers_for(task: Task, outputs_v0: Outputs) -> dict[str, list[str]]:
    """peers_from for every field of the Task."""
    return {f.name: peers_from(outputs_v0, f.name) for f in task.fields}


# --------------------------------------------------------------------------- the prompt

def _type_line(spec: FieldSpec) -> str:
    for token in (f"list:{spec.item_type or 'span'}:{spec.grounding}" if spec.value_type == "list" else "",
                  f"list:{spec.item_type}" if spec.value_type == "list" and spec.item_type else "",
                  f"{spec.value_type}:{spec.grounding}", spec.value_type):
        if token and token in TYPE_LINES:
            return TYPE_LINES[token].format(sep=spec.separator)
    return spec.value_type


def field_note(task: Task, spec: FieldSpec, offered: Sequence[verdicts.Verdict]) -> str:
    """The field note the critic reads, from the spec only."""
    lines = [LINES["field"].format(label=spec.label, name=spec.name),
             LINES["definition"].format(definition=spec.definition),
             LINES["type"].format(type=_type_line(spec))]
    if spec.grounding == "assigned":
        lines.append(LINES["filled_assigned"])
    elif spec.grounding == "derived":
        lines.append(LINES["filled_derived"])
    if spec.choices:
        if any(c.description for c in spec.choices):
            lines.append(LINES["allowed_header"])
            for c in spec.choices:
                lines.append(LINES["allowed_item_described"].format(value=c.value, description=c.description)
                             if c.description else LINES["allowed_item"].format(value=c.value))
        else:
            lines.append(LINES["allowed_inline"].format(values="; ".join(spec.choice_values)))
    elif spec.closed and allowed_values(spec):
        lines.append(LINES["allowed_inline"].format(values="; ".join(allowed_values(spec))))
    if spec.empty_allowed:
        lines.append(LINES["empty"].format(rule=spec.empty_rule or LINES["empty_default"]))
    else:
        lines.append(LINES["empty"].format(rule=LINES["empty_required"]))
    limits: list[str] = []
    if spec.max_words and not spec.closed:
        limits.append(f"at most {spec.max_words} words")
    if spec.value_type == "number" and spec.number is not None:
        if spec.number.integer:
            limits.append("a whole number")
        if _range_text(spec):
            limits.append(_range_text(spec))
    if limits:
        lines.append(LINES["limits"].format(limits="; ".join(limits)))
    if spec.format:
        lines.append(LINES["form"].format(form=spec.format))
    if any(v.key == "wrong_field" for v in offered):
        others = "; ".join(f"{f.label} ({f.name})" for f in task.fields if f.name != spec.name)
        lines.append(LINES["other_fields"].format(fields=others))
    return "\n".join(lines)


def system_prompt(task: Task) -> str:
    """The critic's system message for a Task: the preamble and the Task's evidence rule."""
    text = SYSTEM.format(quote_words=config.QUOTE_MAX_WORDS)
    if task.evidence_rule:
        text += "\n" + EVIDENCE_RULE_LINE.format(rule=task.evidence_rule)
    return text


def _compose(task: Task, item: Item, spec: FieldSpec, value: Value, *, peers: Sequence[str], with_peers: bool,
             offered: Sequence[verdicts.Verdict]) -> tuple[str, str, str]:
    """(system, user, shown text) of one critic call."""
    shown, header = _shown(task, item, spec, value, peers)
    parts = [field_note(task, spec, offered), LINES["menu"].format(menu=verdicts.render_menu(list(offered)))]
    shown_peers = [p for p in peers if p][:config.PEERS] if with_peers else []
    if shown_peers:
        parts.append(LINES["peers"].format(peers=" | ".join(p[:config.PEER_CHARS] for p in shown_peers)))
    tail = [LINES["value_empty"] if is_empty(value)
            else LINES["value"].format(value=json.dumps(_value_text(value, spec), ensure_ascii=False))]
    if item.query:
        tail.append(LINES["query"].format(query=" ".join(item.query.split())))
    tail.append(header)
    tail.append(shown)
    user = "\n\n".join(parts) + "\n\n" + "\n".join(tail) + "\n\n" + LINES["end"]
    return system_prompt(task), user, shown


def build_prompt(task: Task, item: Item, spec: FieldSpec, value: Value, *, peers: Sequence[str] = (),
                 with_peers: bool = True) -> tuple[str, str]:
    """(system, user) of one critic call."""
    offered = verdicts.menu(spec, empty=is_empty(value), n_fields=len(task.fields))
    system, user, _ = _compose(task, item, spec, value, peers=peers, with_peers=with_peers, offered=offered)
    return system, user


# --------------------------------------------------------------------------- reading the reply

def _canonical_claim(claim: str, spec: FieldSpec) -> str:
    """The claimed value in canonical form when code can read it (an allowed value, a canonical number)."""
    if not claim:
        return claim
    if spec.closed:
        parts = evidence.split_list(claim, spec) if spec.value_type == "list" else [claim]
        snapped = [evidence.snap(p, spec) for p in parts]
        if all(s is not None for s in snapped):
            return spec.separator.join(snapped)  # type: ignore[arg-type]
        return claim
    if spec.value_type == "number":
        x = evidence.parse_number(claim, spec.number_format)
        return _num(x) if x is not None else claim
    return claim


def check_claims(critique: Critique, task: Task, spec: FieldSpec) -> bool:
    """should_be (contradicted, missing_but_present) must be given and must be word bounded inside the quote on
    a quoted field, snap to a choice on a closed field, or parse (as a whole number when the field is an
    integer) and, on a quoted number field, equal a number in the quote; for contradicted it must also differ
    from the value. other_field (wrong_field) must be a declared field other than this one. Other verdicts
    carry no claim."""
    verdict = critique.verdict
    if verdict == "wrong_field":
        names = {f.name for f in task.fields}
        return critique.other_field in names and critique.other_field != spec.name
    if verdict not in ("contradicted", "missing_but_present"):
        return True
    claim = (critique.should_be or "").strip()
    if not claim:
        return False
    quote = critique.quote or ""
    claim_value: Value
    if spec.closed:
        parts = evidence.split_list(claim, spec) if spec.value_type == "list" else [claim]
        snapped = [evidence.snap(p, spec) for p in parts]
        if not parts or any(s is None for s in snapped):
            return False
        claim_value = [str(s) for s in snapped] if spec.value_type == "list" else str(snapped[0])
    elif spec.value_type == "number":
        x = evidence.parse_number(claim, spec.number_format)
        if x is None:
            return False
        if spec.number is not None and spec.number.integer and x != int(x):
            return False
        if spec.grounding == "quoted":
            if not any(abs(x - y) < 1e-9 for y in evidence.numbers_in(quote, spec.number_format)):
                return False
        claim_value = _num(x)
    else:
        parts = evidence.split_list(claim, spec) if spec.value_type == "list" else [claim]
        parts = [p for p in parts if p.strip()]
        if not parts:
            return False
        if spec.grounding == "quoted" and not all(evidence.contains(quote, p) for p in parts):
            return False
        claim_value = parts if spec.value_type == "list" else claim
    if verdict == "contradicted" and not is_empty(critique.value) \
            and not isinstance(critique.value, (Error, BadFormat)) \
            and evidence.same(spec, critique.value, claim_value):
        return False
    return True


def parse_critique(raw: str | Error, *, task: Task, item: Item, spec: FieldSpec, value: Value, shown: str,
                   meta: CallMeta | None = None, offered: Sequence[str] | None = None, with_peers: bool = True,
                   prompt_sha8: str = "") -> Critique:
    """Typed critique from one reply: status, quote check against `shown` and the whole input, claim checks.

    `offered` is the menu the critic was given (default: the menu for this field and state). found_in_input:
    the quote passes the quote check against task.evidence(item); found_in_window: it passes against `shown`
    too (so a quote that only spans the join of two passages is never found)."""
    m = meta or CallMeta()
    base = dict(item_id=item.id, field=spec.name, value=value, model=m.served_model or m.model,
                call_id=m.call_id, settled_by="critic", prompt_sha8=prompt_sha8 or m.prompt_version,
                with_peers=with_peers)
    if isinstance(raw, Error):
        return Critique(verdict="", status="unparsed", note=f"{CALL_FAILED}: {str(raw)[:200]}", **base)
    data = llm.parse_json(raw)
    if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
        data = data[0]
    if not isinstance(data, dict):
        return Critique(verdict="", status="unparsed", note="reply is not a JSON object", **base)
    key = _verdict_key(data.get("verdict"))
    menu = tuple(offered) if offered is not None else verdicts.menu_keys(
        spec, empty=is_empty(value), n_fields=len(task.fields))
    if key not in verdicts.BY_KEY:
        return Critique(verdict="", status="unparsed", note=f"unknown verdict: {key[:40]}", **base)
    if key not in menu:
        return Critique(verdict="", status="unparsed", note=f"verdict not on the menu: {key}", **base)
    quote = _text(data.get("quote"))
    note = _text(data.get("note"))[:NOTE_MAX_CHARS]
    in_input = _quote_ok(quote, task.evidence(item))
    in_window = in_input and _quote_ok(quote, shown)
    c = Critique(verdict=key, status="ok" if key == "ok" else "fault", quote=quote, found_in_window=in_window,
                 found_in_input=in_input, note=note, **base)
    if key in ("contradicted", "missing_but_present"):
        c.should_be = _canonical_claim(_text(data.get("should_be")), spec)
    if key == "wrong_field":
        given = _text(data.get("other_field"))
        c.other_field = resolve_field(task, given) or given
    if c.status == "fault":
        c.claim_checked = check_claims(c, task, spec)
    return c


# --------------------------------------------------------------------------- status helpers

def call_failed(c: Critique) -> bool:
    """True when the critique's call returned an Error (the critique is unparsed and says why)."""
    return c.status == "unparsed" and c.note.startswith(CALL_FAILED)


def actionable(c: Critique) -> bool:
    """Whether a fault may act: Critique.checked, or, with config.QUOTE_CHECK off (CR-noquote), any fault."""
    if c.status != "fault":
        return False
    return c.checked if config.QUOTE_CHECK else True


def unchecked_reason(c: Critique) -> str:
    """Why a fault does not act: "error", "unparsed", "quote" (no quote, too long, or not found in the shown
    text) or "claim"; "" for a checked fault and for ok."""
    if c.status == "unparsed":
        return "error" if call_failed(c) else "unparsed"
    if c.status != "fault" or c.checked:
        return ""
    if not (c.quote and c.found_in_window):
        return "quote"
    return "claim"


# --------------------------------------------------------------------------- calls

def _role_settings(role: str, model: str | None) -> tuple[str, int]:
    if role == CONFIRM_ROLE:
        return model or config.CONFIRM_MODEL, config.CONFIRM_MAX_TOKENS
    return model or config.CRITIC_MODEL, config.CRITIC_MAX_TOKENS


def critique(task: Task, item: Item, spec: FieldSpec, value: Value, *, peers: Sequence[str] = (),
             with_peers: bool = True, model: str | None = None, experiment: str = "", role: str = ROLE,
             use_cache: bool = True) -> Critique:
    """Judge one output: code checks, then (if needed) one cached critic call.

    A field with settled_by "code", and an output whose menu holds only ok (an empty output under
    config.NO_RECOVERY), get an ok settled by code without a call. `role` is "critic" or "confirm" (the
    confirmation re-ask, which passes with_peers=False: the peers line is dropped, while the peers still shape
    the retrieval query of a long input, so the shown text stays the same); `use_cache=False` is for repeat
    measurements only."""
    if isinstance(value, Error):
        raise ValueError("an Error value is never judged")
    code = code_checks(task, item, spec, value)
    if code is not None:
        return code
    offered = verdicts.menu(spec, empty=is_empty(value), n_fields=len(task.fields))
    keys = tuple(v.key for v in offered)
    if spec.settled_by == "code" or keys == ("ok",):
        return Critique(item_id=item.id, field=spec.name, value=value, verdict="ok", status="ok",
                        settled_by="code", with_peers=with_peers)
    system, user, shown = _compose(task, item, spec, value, peers=peers, with_peers=with_peers, offered=offered)
    use_model, max_tokens = _role_settings(role, model)
    sha = llm.sha8(system)
    raw, meta = llm.ask(role, system, user, model=use_model, max_tokens=max_tokens, prompt_version=sha,
                        experiment=experiment, use_cache=use_cache)
    c = parse_critique(raw, task=task, item=item, spec=spec, value=value, shown=shown, meta=meta, offered=keys,
                       with_peers=with_peers, prompt_sha8=sha)
    if not c.model:
        c.model = use_model
    return c


def critique_outputs(task: Task, items: Sequence[Item], outputs: Outputs, *,
                     peers: Mapping[str, Sequence[str]], keys: Iterable[Key] | None = None,
                     model: str | None = None, experiment: str = "", role: str = ROLE, use_cache: bool = True,
                     progress: Callable[[int, int, Critique], None] | None = None) -> dict[Key, Critique]:
    """Judge many outputs (all of `outputs`, or only `keys`), critic calls grouped by (field, menu state) so the
    cached prefix is reused: field order, then filled before empty, then item order. Error outputs are skipped
    (no critique), and so are keys whose item is not in `items`. The result follows the order of the keys."""
    by_id = {it.id: it for it in items}
    item_pos = {it.id: i for i, it in enumerate(items)}
    field_pos = {f.name: i for i, f in enumerate(task.fields)}
    wanted = list(dict.fromkeys(keys if keys is not None else outputs))
    todo = [k for k in wanted if k in outputs and k[0] in by_id and k[1] in field_pos
            and not isinstance(outputs[k], Error)]
    todo.sort(key=lambda k: (field_pos[k[1]], is_empty(outputs[k]), item_pos[k[0]]))
    done: dict[Key, Critique] = {}
    for n, key in enumerate(todo, 1):
        c = critique(task, by_id[key[0]], task.field(key[1]), outputs[key], peers=peers.get(key[1], ()),
                     model=model, experiment=experiment, role=role, use_cache=use_cache)
        done[key] = c
        if progress is not None:
            progress(n, len(todo), c)
    return {k: done[k] for k in wanted if k in done}


__all__ = [
    "ROLE", "CONFIRM_ROLE", "SYSTEM", "LINES", "TYPE_LINES", "WITNESS", "CALL_FAILED", "prompt_sha256",
    "allowed_values", "resolve_field", "code_checks", "format_case", "locate", "window_bounds", "shown_evidence",
    "peers_from", "peers_for", "field_note", "system_prompt", "build_prompt", "check_claims", "parse_critique",
    "call_failed", "actionable", "unchecked_reason", "critique", "critique_outputs",
]
