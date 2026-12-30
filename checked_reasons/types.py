"""Shared data types: the contract every module of the method imports.

Nothing here calls a model or reads a file. Every type is a plain dataclass so that records, artifacts and the
cache can be written as JSON (see `to_jsonable`, `encode_value` and `decode_value`).

Conventions used across the package:

* An output is addressed by a `Key`, the pair `(item_id, field_name)`. Its string form `"item_id::field"` is used
  in JSON files; item ids never contain `"::"`, so the split is unambiguous.
* A `Value` is `""` (empty), a `str`, a `list[str]` (list fields), an `Error` (the call failed) or a `BadFormat`
  (a reply or a value that does not have the field's form). Number values are canonical decimal strings written
  by the parser (for example `"50000"` or `"12.5"`), so `float(value)` works on every parsed number.
* Read settings as `config.NAME` at call time, never `from checked_reasons.config import NAME`: conditions and
  tests override module attributes.
"""
from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Protocol, Sequence, Union, runtime_checkable

# --------------------------------------------------------------------------- closed vocabularies

ValueType = Literal["span", "text", "label", "number", "list", "boolean"]
Grounding = Literal["quoted", "derived", "assigned"]
Kind = Literal["type", "support", "recovery"]
SettledBy = Literal["critic", "code"]
Layout = Literal["joint", "per_field"]
CritiqueStatus = Literal["ok", "fault", "unparsed"]
RuleStatus = Literal["proposed", "staged", "kept", "refused", "deferred"]

VALUE_TYPES: tuple[str, ...] = ("span", "text", "label", "number", "list", "boolean")
GROUNDINGS: tuple[str, ...] = ("quoted", "derived", "assigned")
KINDS: tuple[str, ...] = ("type", "support", "recovery")
SETTLED_BY: tuple[str, ...] = ("critic", "code")
LAYOUTS: tuple[str, ...] = ("joint", "per_field")
ITEM_TYPES: tuple[str, ...] = ("span", "label")
CRITIQUE_STATUSES: tuple[str, ...] = ("ok", "fault", "unparsed")
RULE_STATUSES: tuple[str, ...] = ("proposed", "staged", "kept", "refused", "deferred")
RULE_SOURCES: tuple[str, ...] = ("induced", "person")

# Prompt variants a Task may supply: the natural starting prompt and, for experiments, a planted rendering copy.
VARIANTS: tuple[str, ...] = ("natural", "planted")

# Default archetypes (rules cluster by archetype). A FieldSpec may override with any other name.
ARCHETYPES: tuple[str, ...] = ("label", "number", "short_span", "list", "free_text")

# Pre-state classes of an output at the staging base (exclusive). AGREE is recorded beside them, since it may
# overlap FLAG, ACC or OTHER; protected = ACC or AGREE.
PRE_CLASSES: tuple[str, ...] = ("FLAG", "ACC", "OTHER", "WEAK", "ERROR")

# Agreement classes between an output and the second read of the same item and field.
AGREEMENT_CLASSES: tuple[str, ...] = ("agree", "contested", "only_output", "only_second", "both_empty")

# Transitions of one output under a staged version (decision records and Effect counters).
TRANSITIONS: tuple[str, ...] = (
    "fixed",        # a FLAG output changed and passes re-verification
    "unfixed",      # a FLAG output did not change, or changed and does not pass
    "broke",        # a protected output changed and does not pass
    "vetoed",       # an AGREE output changed to a value that no longer agrees
    "drift",        # a protected output changed, passes and still agrees: recorded, not a break
    "side_fixed",   # an output of another field (joint layout) that was faulty changed and now passes
    "side_broke",   # an output of another field that was protected changed and does not pass
    "filled",       # an empty output became filled and passes
    "emptied",      # a filled output became empty
    "changed",      # any other change (OTHER or WEAK outputs)
    "unchanged",    # same(old, new)
    "stale",        # the critiqued value is no longer the current value (dropped before staging)
    "error",        # the staging call failed: nothing changes
)

# The keep rule's checks, in the order they are evaluated and recorded (first failing check decides).
KEEP_CHECKS: tuple[str, ...] = (
    "recurrence",   # K1
    "non_vacuous",  # K2
    "disc_test",    # K3
    "fixes",        # K4
    "breaks",       # K5
    "kind",         # K6
    "floor",        # K7
    "net",          # K8
    "errors",       # K9
)
KEEP_CHECK_IDS: dict[str, str] = {f"K{i + 1}": name for i, name in enumerate(KEEP_CHECKS)}

# What the worklist records (things the method does not act on, kept for a person).
WORK_KINDS: tuple[str, ...] = (
    "needs_emptying",       # a support fault whose fix is an empty output while ACT_ON_SUPPORT is off
    "persists_under_rule",  # a fault that remains under its own rule in the same field
    "below_min_support",    # a cluster with fewer than MIN_SUPPORT checked members
    "unchecked",            # a fault without a found quote, a failed claim, or an unparsed critique
    "refused",              # a staged correction that failed a keep check
    "withheld",             # a checked fault in a field a rule may not enter (revolt guard, field not produced)
)

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


# --------------------------------------------------------------------------- values

class Error(str):
    """A failed call (transport error, refused answer, a reply cut at max_tokens). Never critiqued, never empty,
    never a reason to keep or refuse a correction."""

    def __repr__(self) -> str:
        return f"Error({str.__repr__(self)})"


class BadFormat(str):
    """Text that does not have the field's form: an unparseable reply, a number field that holds words, a value
    over the word limit. The string is the text as received; `witness` says what is wrong with it. A code check
    turns it into the verdict `bad_format`."""

    witness: str

    def __new__(cls, text: str = "", witness: str = "") -> "BadFormat":
        obj = super().__new__(cls, text)
        obj.witness = witness
        return obj

    def __repr__(self) -> str:
        return f"BadFormat({str.__repr__(self)}, witness={self.witness!r})"

    def __reduce__(self):
        return (BadFormat, (str(self), self.witness))


Value = Union[str, list[str], Error, BadFormat]
Key = tuple[str, str]
Outputs = dict[Key, Value]


def is_empty(value: Value) -> bool:
    """True for "" and [] only. Errors and BadFormat values are never empty."""
    if isinstance(value, (Error, BadFormat)):
        return False
    if isinstance(value, list):
        return len(value) == 0
    return value == ""


def key_str(key: Key) -> str:
    """The JSON form of a Key: "item_id::field"."""
    return f"{key[0]}::{key[1]}"


def parse_key(text: str) -> Key:
    """Inverse of key_str."""
    item_id, sep, name = text.rpartition("::")
    if not sep or not item_id or not name:
        raise ValueError(f"not an output key: {text!r}")
    return item_id, name


def encode_value(value: Value) -> Any:
    """A JSON-safe form of a Value that keeps Error and BadFormat distinct from plain text."""
    if isinstance(value, Error):
        return {"error": str(value)}
    if isinstance(value, BadFormat):
        return {"bad_format": str(value), "witness": value.witness}
    if isinstance(value, list):
        return [str(v) for v in value]
    return str(value)


def decode_value(data: Any) -> Value:
    """Inverse of encode_value."""
    if isinstance(data, dict):
        if "error" in data:
            return Error(data["error"])
        if "bad_format" in data:
            return BadFormat(data["bad_format"], data.get("witness", ""))
        raise ValueError(f"not an encoded value: {data!r}")
    if isinstance(data, list):
        return [str(v) for v in data]
    if data is None:
        return ""
    return str(data)


# --------------------------------------------------------------------------- the Task

@dataclass(frozen=True)
class Choice:
    """One allowed value of a label field (or of a list of labels). The description, when a spec gives one, lets
    a disambiguating instruction say what each label means."""

    value: str
    description: str = ""
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class NumberSpec:
    """Declared form of a number field. A declared range makes implausible_value a code verdict."""

    integer: bool = False
    min: float | None = None
    max: float | None = None


@dataclass(frozen=True)
class NumberFormat:
    """How numbers are written in one Task's inputs and outputs (part of its parse profile).

    Reading order, applied by the shared number parser: strip the currency and unit tokens (case folded, at the
    start or end, with or without a space), strip one trailing token of `drop_trailing`, then treat a mark in
    `group_marks` as a thousands separator (only before exactly 3 digits when `group_needs_3_digits`), then read
    `decimal_mark` as the decimal point. A leading "-" or "+" is the sign.
    """

    decimal_mark: str = "."
    group_marks: tuple[str, ...] = (",",)
    group_needs_3_digits: bool = True
    currency_tokens: tuple[str, ...] = ()
    unit_tokens: tuple[str, ...] = ()
    drop_trailing: tuple[str, ...] = ()


DEFAULT_NUMBER_FORMAT = NumberFormat()


@dataclass(frozen=True)
class ParseProfile:
    """Data a Task supplies so the shared parser needs no task code: its number format and spelling aliases per
    field (`aliases[field][canonical] = (variant, ...)`). Loaded from `tasks/<id>.parse.json`."""

    task: str
    number: NumberFormat = DEFAULT_NUMBER_FORMAT
    aliases: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict, hash=False)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ParseProfile":
        num = dict(data.get("number") or {})
        fmt = NumberFormat(
            decimal_mark=num.get("decimal_mark", "."),
            group_marks=tuple(num.get("group_marks", (",",))),
            group_needs_3_digits=bool(num.get("group_needs_3_digits", True)),
            currency_tokens=tuple(num.get("currency_tokens", ())),
            unit_tokens=tuple(num.get("unit_tokens", ())),
            drop_trailing=tuple(num.get("drop_trailing", ())),
        )
        aliases = {f: {canon: tuple(variants) for canon, variants in table.items()}
                   for f, table in (data.get("aliases") or {}).items()}
        return cls(task=str(data["task"]), number=fmt, aliases=aliases)

    def to_dict(self) -> dict[str, Any]:
        n = self.number
        return {
            "task": self.task,
            "number": {
                "decimal_mark": n.decimal_mark,
                "group_marks": list(n.group_marks),
                "group_needs_3_digits": n.group_needs_3_digits,
                "currency_tokens": list(n.currency_tokens),
                "unit_tokens": list(n.unit_tokens),
                "drop_trailing": list(n.drop_trailing),
            },
            "aliases": {f: {c: list(v) for c, v in t.items()} for f, t in self.aliases.items()},
        }


DEFAULT_NULL_WORDS: tuple[str, ...] = ("none", "n/a", "not reported", "not stated", "null", "not applicable")


@dataclass(frozen=True)
class FieldSpec:
    """One named, typed output field. The spec is the standard the judges read; the prompt is a rendering of it.

    `aliases` maps a canonical value to its spelling variants (from the choice list and the parse profile);
    `number_format` is the Task's number format, copied onto each field by the loader so every shared function
    needs only the FieldSpec. `null_words` are replies that mean empty (the loader copies the Task's list, which
    may be empty). `settled_by="code"` marks a field that only code checks (no critic call).
    """

    name: str
    label: str
    definition: str
    value_type: ValueType
    grounding: Grounding
    choices: tuple[Choice, ...] = ()
    item_type: Literal["span", "label"] | None = None
    separator: str = "; "
    max_words: int | None = None
    number: NumberSpec | None = None
    aliases: Mapping[str, tuple[str, ...]] = field(default_factory=dict, hash=False)
    archetype: str | None = None
    queries: tuple[str, ...] = ()
    venture: bool = True
    null_words: tuple[str, ...] = DEFAULT_NULL_WORDS
    empty_allowed: bool = True
    empty_rule: str | None = None
    format: str = ""
    settled_by: SettledBy = "critic"
    seed_rules: tuple[str, ...] = ()
    number_format: NumberFormat = DEFAULT_NUMBER_FORMAT

    def __post_init__(self) -> None:
        if not _NAME.match(self.name):
            raise ValueError(f"field name must match {_NAME.pattern}: {self.name!r}")
        if self.value_type not in VALUE_TYPES:
            raise ValueError(f"{self.name}: unknown value_type {self.value_type!r}")
        if self.grounding not in GROUNDINGS:
            raise ValueError(f"{self.name}: unknown grounding {self.grounding!r}")
        if self.settled_by not in SETTLED_BY:
            raise ValueError(f"{self.name}: settled_by must be one of {SETTLED_BY}, not {self.settled_by!r}")
        if self.item_type is not None and self.item_type not in ITEM_TYPES:
            raise ValueError(f"{self.name}: unknown item_type {self.item_type!r}")

    @property
    def choice_values(self) -> tuple[str, ...]:
        return tuple(c.value for c in self.choices)

    @property
    def closed(self) -> bool:
        """True when the field's values come from a closed list (labels, booleans, lists of labels)."""
        return self.value_type in ("label", "boolean") or (self.value_type == "list" and self.item_type == "label")


def derived_archetype(value_type: str, grounding: str) -> str:
    """The default archetype from type and grounding: label (label, boolean), number, short_span (a quoted span),
    list, free_text (text, or a span that is not quoted)."""
    if value_type in ("label", "boolean"):
        return "label"
    if value_type == "number":
        return "number"
    if value_type == "list":
        return "list"
    if value_type == "span" and grounding == "quoted":
        return "short_span"
    return "free_text"


def archetype_of(spec: FieldSpec) -> str:
    """The field's archetype: its declared override, else the derived default."""
    return spec.archetype or derived_archetype(spec.value_type, spec.grounding)


@dataclass(frozen=True)
class Item:
    """One input. `parts` are named texts already rendered to text; `evidence_parts` are the parts a value or a
    quote may be checked against, in declared order; `query` is an optional per-item ask shown to every role and
    never evidence."""

    id: str
    parts: Mapping[str, str] = field(hash=False)
    evidence_parts: tuple[str, ...] = ()
    query: str = ""

    def __post_init__(self) -> None:
        if not self.id or "::" in self.id:
            raise ValueError(f"item id must be non-empty and free of '::': {self.id!r}")
        missing = [p for p in self.evidence_parts if p not in self.parts]
        if missing:
            raise ValueError(f"item {self.id}: evidence parts not in parts: {missing}")


@dataclass(frozen=True)
class PromptSpec:
    """A starting prompt. For a monolithic prompt (all four tasks), `system` holds every field block with one
    `{rules:<field>}` slot per field, on its own line after the definition and empty rule and before the format
    line; `user` is the user template with one `{<part>}` slot per input part. `field_block` is the default block
    for a Task that builds its prompt from FieldSpecs instead."""

    system: str
    user: str
    field_block: str = "FIELD: {label} ({name})\nDEFINITION: {definition}\n{rules}{format}"
    layout: Layout = "joint"


# --------------------------------------------------------------------------- judgments

@dataclass
class Critique:
    """One judgment of one output: a critic answer or a code verdict.

    A fault is "checked" (it may act) only with a code witness, or with a non-empty quote found in the shown
    window and every claim (should_be, other_field) passing its code check.
    """

    item_id: str
    field: str
    value: Value
    verdict: str
    status: CritiqueStatus
    quote: str = ""
    found_in_window: bool = False
    found_in_input: bool = False
    witness: str = ""
    should_be: str = ""
    other_field: str = ""
    claim_checked: bool = True
    note: str = ""
    model: str = ""
    call_id: str = ""
    settled_by: SettledBy = "critic"
    prompt_sha8: str = ""
    with_peers: bool = True

    @property
    def key(self) -> Key:
        return (self.item_id, self.field)

    @property
    def checked(self) -> bool:
        if self.status != "fault":
            return False
        if self.witness:
            return True
        return bool(self.quote) and self.found_in_window and self.claim_checked


# --------------------------------------------------------------------------- rules and versions

@dataclass
class Rule:
    """A candidate correction: data, never generated code. Its instruction text per field is rendered from a
    frozen template (instruct.py) filled only from the FieldSpec and checked rule data.

    `members` are the checked critiques the rule rests on (its provenance: each with its quote or witness).
    `outcome[field]` holds that field's Effect (as a dict) and the keep decision.
    """

    id: str
    verdict: str
    archetype: str
    detail: str = ""
    instruction_kind: str = ""
    instructions: dict[str, str] = field(default_factory=dict)
    pattern: str = ""
    fields: list[str] = field(default_factory=list)
    members: list[Critique] = field(default_factory=list)
    status: RuleStatus = "proposed"
    outcome: dict[str, dict] = field(default_factory=dict)
    source: Literal["induced", "person"] = "induced"
    round: int = 0
    cluster_size: int = 0
    induction: dict[str, Any] = field(default_factory=dict)   # how induce.py built it (pattern test, revolt, confirm)

    @property
    def member_keys(self) -> list[str]:
        return [key_str(c.key) for c in self.members]


@dataclass
class Effect:
    """What one staging did to one field's fold, counted over every field of the re-run items (joint layout).

    The counts feed the keep checks K1 to K9; `strict_*` are the counterfactual under the literal reading
    (allowance 0, any change of a protected output a break, any emptied filled output counted for support kinds).
    """

    flag: int = 0                 # FLAG outputs of the field after the stale refresh
    accepted: int = 0             # ACC outputs of the field (K2)
    protected: int = 0            # ACC or AGREE outputs at the base, every field, counted once
    fixed: int = 0
    unfixed: int = 0
    broke: int = 0
    vetoed: int = 0
    drift: int = 0
    side_fixed: int = 0
    side_broke: int = 0
    emptied: int = 0              # filled outputs of the field emptied by this staging
    filled: int = 0               # empty outputs newly filled with a passing value
    support_emptied: int = 0      # filled outputs emptied by a support-kind rule, every field
    flag_emptied: int = 0         # FLAG outputs emptied (K6: a support rule may not)
    other_emptied: int = 0        # other filled outputs emptied, every field (K6: compared with the placebo)
    filled_before: int = 0        # filled outputs at the base, every field (denominator for other_emptied)
    changed: int = 0              # outputs that changed, every field
    stale: int = 0
    errors: int = 0
    sample_targets: int = 0       # K3: FLAG targets re-run in the discriminative sample
    sample_changed: int = 0       # K3: targets whose output changed
    sample_controls: int = 0      # K3: secure controls re-run
    sample_control_breaks: int = 0
    strict_breaks: int = 0
    strict_support_emptied: int = 0

    @property
    def net(self) -> int:
        """K8's quantity: fixes + side fixes + newly filled passing outputs - breaks - vetoes - side breaks."""
        return self.fixed + self.side_fixed + self.filled - self.broke - self.vetoed - self.side_broke


@dataclass(frozen=True)
class Allowance:
    """The break allowance of one (task, fold, variant), measured once on the placebo version against v0.

    Rates are kept as integer ratios so the allowed counts are exact: floor(breaks_v0 * n / protected_v0).
    `mode="zero"` is the strict reading (no break allowed).
    """

    task: str
    fold: str
    variant: str
    protected_v0: int
    breaks_v0: int
    filled_v0: int
    emptied_v0: int
    mode: Literal["placebo", "zero"] = "placebo"

    @property
    def break_rate(self) -> float:
        return self.breaks_v0 / self.protected_v0 if self.protected_v0 else 0.0

    @property
    def empty_rate(self) -> float:
        return self.emptied_v0 / self.filled_v0 if self.filled_v0 else 0.0

    def breaks_allowed(self, protected_now: int) -> int:
        """Breaks plus vetoes a staging may cause among `protected_now` protected outputs (K5; K3 with the
        number of controls)."""
        if self.mode == "zero" or self.protected_v0 <= 0 or protected_now <= 0:
            return 0
        return (self.breaks_v0 * protected_now) // self.protected_v0

    def emptied_allowed(self, filled_now: int) -> int:
        """Non-FLAG filled outputs a support-kind rule may empty among `filled_now` filled outputs (K6)."""
        if self.mode == "zero" or self.filled_v0 <= 0 or filled_now <= 0:
            return 0
        return (self.emptied_v0 * filled_now) // self.filled_v0


@dataclass
class PromptVersion:
    """One version of a Task's prompt. Every version after v0 adds exactly one kept instruction to one field's
    rules slot. Any version renders from `variant`, `rules_by_field` and `instructions` alone."""

    id: str
    parent: str | None
    round: int
    rule_id: str | None
    field: str | None
    rules_by_field: dict[str, list[str]] = field(default_factory=dict)
    instructions: dict[str, str] = field(default_factory=dict)       # rule id -> rendered text
    prompt_sha8: str = ""
    variant: str = "natural"
    instruction: str = ""
    block_sha8_before: str = ""
    block_sha8_after: str = ""
    effect: Effect | None = None
    members: list[Critique] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)

    def rules_for(self, field_name: str) -> list[tuple[str, str]]:
        """(rule id, instruction text) pairs of one field, in order of adoption. A text stored under
        instruction_key(rule_id, field) (one rule placed in two fields with different texts) wins over the
        plain rule id."""
        out = []
        for rid in self.rules_by_field.get(field_name, []):
            text = self.instructions.get(instruction_key(rid, field_name))
            out.append((rid, self.instructions[rid] if text is None else text))
        return out


def instruction_key(rule_id: str, field_name: str) -> str:
    """The key of PromptVersion.instructions that holds one field's own text of a rule."""
    return f"{rule_id}@{field_name}"


# --------------------------------------------------------------------------- records

@dataclass
class Decision:
    """One decision record: one staged output that was FLAG or changed."""

    run_id: str
    round: int
    rule_id: str
    base_version: str
    staged_version: str
    field: str
    item_id: str
    pre_class: str                          # one of PRE_CLASSES
    old_value: Value
    new_value: Value
    transition: str                         # one of TRANSITIONS
    staged_field: str = ""                  # the field whose block changed (differs from `field` for side effects)
    target_verdict: str = ""
    target_quote: str = ""
    target_found_in_window: bool = False
    target_found_in_input: bool = False
    target_witness: str = ""
    new_verdict: str = ""
    new_status: str = ""
    new_quote: str = ""
    new_witness: str = ""
    agree_before: bool | None = None
    agree_after: bool | None = None
    call_ids: list[str] = field(default_factory=list)
    kept: bool | None = None
    decided_by: str = ""                    # the first failing KEEP_CHECKS name, or "kept"
    strict_break: bool = False
    condition: str = ""
    fold: str = ""
    variant: str = ""
    strict_kept: bool | None = None         # the staging's decision under the strict counterfactual
    strict_decided_by: str = ""             # its first failing check under the strict reading, or "kept"
    contradiction: str = ""                 # the second-window check: "", off, skipped, clear, contradicted, error


@dataclass
class WorkItem:
    """One worklist entry: something the method recorded and did not act on."""

    kind: str                               # one of WORK_KINDS
    field: str
    verdict: str = ""
    item_id: str = ""
    rule_id: str = ""
    check: str = ""
    round: int = 0
    detail: str = ""


@dataclass(frozen=True)
class CallMeta:
    """What the client knows about one call, cached or not. `call_id` is the gateway's id."""

    role: str = ""
    model: str = ""
    call_id: str = ""
    served_model: str = ""
    fallback: bool = False
    finish_reason: str = ""
    status: int = 0
    cached: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    request_sha: str = ""
    prompt_version: str = ""
    tries: int = 0
    error: str = ""


# --------------------------------------------------------------------------- the Task protocol

@runtime_checkable
class Task(Protocol):
    """Anything whose output is a set of named, typed fields checkable against its input.

    `prompts` maps each variant (VARIANTS) the Task has to its starting PromptSpec; `prompt` is the natural one.
    `placebo` is the content-free sentence rendered as a rule in the first field's slot.
    """

    name: str
    fields: Sequence[FieldSpec]
    prompt: PromptSpec
    prompts: Mapping[str, PromptSpec]
    placebo: str
    evidence_rule: str
    task_model: str
    max_tokens: int
    layout: str
    profile: ParseProfile

    def field(self, name: str) -> FieldSpec: ...

    def items(self, split: str) -> list[Item]: ...

    def evidence(self, item: Item) -> str: ...

    def system_text(self, version: PromptVersion | None) -> str: ...

    def render(self, version: PromptVersion | None, item: Item, fields: Sequence[str] | None = None) -> list[dict]: ...

    def parse(self, raw: str | Error, fields: Sequence[str] | None = None) -> dict[str, Value]: ...


# --------------------------------------------------------------------------- JSON helpers

def to_jsonable(obj: Any) -> Any:
    """Turn dataclasses, Values, tuples and mappings into plain JSON data (Values through encode_value)."""
    if isinstance(obj, (Error, BadFormat)):
        return encode_value(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {(key_str(k) if isinstance(k, tuple) else str(k)): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


__all__ = [name for name in dir() if not name.startswith("_") and name not in {
    "annotations", "dataclass", "field", "dataclasses", "math", "re", "Any", "Literal", "Mapping", "Protocol",
    "Sequence", "Union", "runtime_checkable"}]
