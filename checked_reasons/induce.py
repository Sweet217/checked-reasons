"""From checked critiques to candidate rules: round steps 5 to 9.

A fault that occurs once is an incident; the same checked reason on at least config.MIN_SUPPORT outputs of one
archetype is a pattern a prompt can be corrected for. This module turns one round's critiques into candidate rules,
in staging order, each with its instruction rendered for every field it may enter, and records what it did not act
on in worklist entries. Nothing here changes an output or a prompt.

Steps, for the faults that may act (`acts`: a code witness, or a quote found in the shown window with every claim
passing; with config.QUOTE_CHECK off, any parsed fault):

5. Cluster by (verdict, archetype, detail). The detail is the other field for wrong_field, the format case of the
   witness for bad_format, and empty otherwise, so contradicted on a label field is one cluster whatever the label
   pair (the pairs go into the instruction text). A field that already holds an instruction for (verdict, detail)
   gets no second one: its members go to the worklist as persisting under their rule.
6. Eligibility: at least config.MIN_SUPPORT members (`support`: a reply-level format fault, which one unreadable
   reply puts on every field of its item, counts once per item); with config.RESPECT_VENTURE a field the spec
   marks as not produced never gets a rule.
7. Pattern, for type verdicts the critic settles (on filled values): one inducer call proposes a regular
   expression from distinct rejected values (the seeds) and accepted values of the same archetype. The shape test
   needs at least config.MIN_SUPPORT distinct accepted values, measures the hit rate on rejected values that did
   not seed it (at least config.HIT_RATE), allows a false fire rate of at most config.MAX_FALSE_FIRE on accepted
   values, and refuses a pure alternation of literals, a pattern that matches an empty value and a part repeated
   without bound that can match the same text in more than one way (`nested_quantifier`). The inducer is told
   that case is ignored, since patterns are matched that way. A pattern that fails, or an inducer reply that
   cannot be read, leaves the rule shapeless; the reason is recorded in `Rule.induction["pattern"]`.
8. Revolt guard, for shapeless rules: a field where the verdict covers more than config.MAX_COLUMN_REVOLT of the
   parsed critiques the verdict can apply to (empty outputs for a recovery verdict) is withheld; a rule left with
   fewer than config.MIN_SUPPORT members is dropped. Unparsed critiques are out of the denominator. A field whose
   members are all settled by code is exempt: the code witness is a deterministic detector, as a tested pattern is.
9. Confirmation, for rules whose instruction can empty an output (instruct.CAN_EMPTY) when config.CONFIRM_CLEARS:
   members of at least config.CONFIRM_MIN_WORDS words are judged again without peers (role "confirm") and kept
   only if the verdict repeats. A failed call does not confirm the member for this round.

Then the rule gets an id ("<verdict>-<archetype>-NN", unique within the round), its instruction per field
(instruct.render_instruction), and loses every field the history would not stage it in (above all the same text
refused before on the same block); a rule left with a support below config.MIN_SUPPORT is dropped. With
config.ARCHETYPE_SCOPE on, it also enters same-archetype fields with no member (`induction["transferred"]`).

Inducer reply JSON: {"pattern", "why"}.
"""
from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass, field
from re import _parser as _rx
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence

from . import config, critic, evidence, instruct, llm, verdicts, verify
from .types import (
    CallMeta,
    Critique,
    Error,
    FieldSpec,
    Item,
    Key,
    Outputs,
    Rule,
    Task,
    Value,
    WorkItem,
    archetype_of,
    encode_value,
    is_empty,
    key_str,
)

ClusterKey = tuple[str, str, str]   # (verdict, archetype, detail)

PARSED_STATUSES = ("ok", "fault")

# The inducer's instruction. It never sees the task prompt, the spec or the input: only output values.
INDUCER_SYSTEM = (
    "Each line under FLAGGED is a value that one field of a model's structured output held when a check found it "
    "wrong, every time for the same reason. Each line under PASSED is a value that a field of the same kind held "
    "when the check found it right. Write a Python regular expression that finds every FLAGGED value and no PASSED "
    "value. The expression is matched with case ignored, so it cannot tell capital letters from small ones. "
    "Describe the form of the flagged values (how long they are, how they start, which characters, digits or "
    "punctuation they carry) instead of naming the values themselves: the expression will run on values no one has "
    "seen yet. When nothing in their form tells the two lists apart, leave the pattern empty.\n"
    'Answer with JSON alone: {"pattern": "<the expression, or empty>", "why": "<a few words>"}'
)


# --------------------------------------------------------------------------- which faults may act

def code_settled(c: Critique) -> bool:
    """A code verdict: it carries a witness instead of a quote."""
    return c.settled_by == "code" or bool(c.witness)


def _declared_other_field(c: Critique, task: Task | None) -> bool:
    if not c.other_field or c.other_field == c.field:
        return False
    if task is None:
        return True
    return c.other_field in {f.name for f in task.fields}


def acts(c: Critique, task: Task | None = None) -> bool:
    """Whether a critique is a fault the method may act on: critic.actionable (Critique.checked, that is a code
    witness, or a non-empty quote found in the shown window with every claim passing; with config.QUOTE_CHECK off,
    any fault). With the quote check off, wrong_field still needs a declared other field, since its instruction
    names that field."""
    if c.status != "fault" or c.verdict == "ok" or c.verdict not in verdicts.VERDICT_KEYS:
        return False
    if isinstance(c.value, Error) or not critic.actionable(c):
        return False
    if c.verdict == "wrong_field" and not config.QUOTE_CHECK:
        return _declared_other_field(c, task)
    return True


def unchecked_reason(c: Critique, task: Task | None = None) -> str:
    """Why a critique is a fault that may not act: "error" (the critic call failed), "unparsed", "quote" (missing,
    too long, or not found whole in the shown window) or "claim"; "" for a fault that acts and for ok."""
    if c.status == "unparsed":
        return critic.unchecked_reason(c) or "unparsed"
    if c.status != "fault" or c.verdict == "ok":
        return ""
    if isinstance(c.value, Error):
        return "error"
    if c.verdict not in verdicts.VERDICT_KEYS:
        return "unparsed"
    if acts(c, task):
        return ""
    if config.QUOTE_CHECK:
        return critic.unchecked_reason(c) or "claim"
    return "claim"


_UNCHECKED_DETAIL = {
    "error": "the critic call failed, or the output is a failed call",
    "unparsed": "the critic's reply could not be read as one verdict of the menu",
    "quote": "no quote, or the quote is not found whole in the shown evidence",
    "claim": "the quote is found but a claim (should_be or other_field) fails its code check",
}


def detail_of(c: Critique) -> str:
    """The cluster detail of a fault: the other field for wrong_field; the format case of the witness for
    bad_format (critic.format_case: reply, number, length, list, ...), so each case gets its own instruction;
    else empty (contradicted on a label field does not split by label pair)."""
    if c.verdict == "wrong_field":
        return c.other_field
    if c.verdict == "bad_format":
        return critic.format_case(c.witness)
    return ""


def support(verdict: str, detail: str, members: Sequence[Critique]) -> int:
    """The recurrence count of a cluster, the number config.MIN_SUPPORT is compared with (and the rule's
    cluster_size): one per member, except that a reply-level format fault (bad_format, case "reply": the reply is
    not JSON, or lacks keys) counts once per item. One unreadable reply is the code verdict on every field of its
    item, so it is one incident however many fields of one archetype the item has."""
    if verdict == "bad_format" and detail == "reply":
        return len({c.item_id for c in members})
    return len(members)


def _rule_support(rule: Rule) -> int:
    return support(rule.verdict, rule.detail, rule.members)


def _field_index(task: Task) -> dict[str, int]:
    return {f.name: i for i, f in enumerate(task.fields)}


def _member_order(task: Task):
    index = _field_index(task)
    return lambda c: (index.get(c.field, len(index)), c.item_id)


# --------------------------------------------------------------------------- step 5 and 6

def cluster(critiques: Iterable[Critique], task: Task) -> dict[ClusterKey, list[Critique]]:
    """Group the faults that may act (`acts`; Critique.checked by default) by (verdict, archetype, detail);
    the others are left out. Members are in field order, then item id; keys in sorted order."""
    groups: dict[ClusterKey, list[Critique]] = {}
    for c in critiques:
        if not acts(c, task):
            continue
        spec = task.field(c.field)
        groups.setdefault((c.verdict, archetype_of(spec), detail_of(c)), []).append(c)
    order = _member_order(task)
    return {k: sorted(groups[k], key=order) for k in sorted(groups)}


def _cluster_name(key: ClusterKey) -> str:
    verdict, arch, detail = key
    return f"{verdict}/{arch}" + (f"/{detail}" if detail else "")


def eligible(clusters: Mapping[ClusterKey, Sequence[Critique]], task: Task) -> tuple[
        dict[ClusterKey, list[Critique]], list[WorkItem]]:
    """Clusters that may become rules, and worklist entries for the members that may not: members in a field the
    spec marks as not produced (kind "withheld", check "venture", when config.RESPECT_VENTURE), and members of a
    cluster whose support (`support`) is below config.MIN_SUPPORT (kind "below_min_support", check
    "recurrence")."""
    keep: dict[ClusterKey, list[Critique]] = {}
    work: list[WorkItem] = []
    for key, group in clusters.items():
        verdict, _, detail = key
        members = list(group)
        if config.RESPECT_VENTURE:
            out = [c for c in members if not task.field(c.field).venture]
            for c in out:
                work.append(WorkItem(kind="withheld", field=c.field, verdict=verdict, item_id=c.item_id,
                                     check="venture", detail="the spec marks this field as not produced"))
            members = [c for c in members if task.field(c.field).venture]
        if not members:
            continue
        n = support(verdict, detail, members)
        if n < config.MIN_SUPPORT:
            counted = "checked members" if n == len(members) else f"items ({len(members)} checked members)"
            for c in members:
                work.append(WorkItem(kind="below_min_support", field=c.field, verdict=verdict, item_id=c.item_id,
                                     check="recurrence",
                                     detail=f"cluster {_cluster_name(key)} has {n} {counted}, "
                                            f"fewer than {config.MIN_SUPPORT}"))
            continue
        keep[key] = members
    return keep, work


# --------------------------------------------------------------------------- step 7: pattern and shape test

def _one_line(text: str, limit: int) -> str:
    return " ".join(str(text).split())[:limit]


def build_inducer_prompt(rejected: Sequence[str], accepted: Sequence[str]) -> tuple[str, str]:
    """(system, user) of one inducer call: at most config.INDUCER_REJECTED rejected and config.INDUCER_ACCEPTED
    accepted values, each on one line and cut to config.INDUCER_VALUE_CHARS characters."""
    width = config.INDUCER_VALUE_CHARS

    def lines(values: Sequence[str], cap: int) -> str:
        shown = [_one_line(v, width) for v in values if str(v).strip()][:cap]
        return "\n".join(f"* {v}" for v in shown) if shown else "(no values)"

    user = (f"FLAGGED:\n{lines(rejected, config.INDUCER_REJECTED)}\n\n"
            f"PASSED:\n{lines(accepted, config.INDUCER_ACCEPTED)}\n\n"
            "Answer with the JSON object alone.")
    return INDUCER_SYSTEM, user


@dataclass
class Proposal:
    """One inducer answer. status: "proposed" (a pattern), "empty" (the inducer found no honest pattern),
    "unparsed" (no JSON object with a pattern), "error" (the call failed), "no_values" (no call made)."""

    pattern: str = ""
    why: str = ""
    status: str = ""
    meta: CallMeta = field(default_factory=lambda: CallMeta(role="inducer"))


def propose(rejected: Sequence[str], accepted: Sequence[str], *, experiment: str = "") -> Proposal:
    """One inducer call (cached by the full request), with the reason when no pattern comes back."""
    if not [v for v in rejected if str(v).strip()]:
        return Proposal(status="no_values", why="no rejected value to generalize from")
    system, user = build_inducer_prompt(rejected, accepted)
    data, meta = llm.chat_json("inducer", [{"role": "system", "content": system},
                                           {"role": "user", "content": user}],
                               model=config.INDUCER_MODEL, max_tokens=config.INDUCER_MAX_TOKENS,
                               experiment=experiment)
    if isinstance(data, Error):
        return Proposal(status="error", why=_one_line(str(data), 200), meta=meta)
    if not isinstance(data, dict) or "pattern" not in data or not isinstance(data["pattern"], (str, type(None))):
        return Proposal(status="unparsed", why="the inducer reply is not a JSON object with a pattern", meta=meta)
    pattern = (data.get("pattern") or "").strip()
    why = _one_line(str(data.get("why") or ""), 200)
    return Proposal(pattern=pattern, why=why, status="proposed" if pattern else "empty", meta=meta)


def propose_pattern(rejected: Sequence[str], accepted: Sequence[str], *, experiment: str = "") -> tuple[str, CallMeta]:
    """One regex proposal ("" when none or unparsed; `propose` gives the reason, which candidates() records)."""
    p = propose(rejected, accepted, experiment=experiment)
    return p.pattern, p.meta


@lru_cache(maxsize=512)
def _compiled(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


# What re.compile raises on a pattern it refuses: re.error, and OverflowError for a repeat count that is too large.
_COMPILE_ERRORS = (re.error, OverflowError, RecursionError, ValueError)


def _compile_error(pattern: str) -> str:
    """Why a pattern does not compile ("" when it does)."""
    try:
        _compiled(pattern)
    except _COMPILE_ERRORS as exc:
        return str(exc) or type(exc).__name__
    return ""


def pattern_matches(pattern: str, value: Value | str, spec: FieldSpec | None = None) -> bool:
    """Whether a rule's pattern fires on a value: verify.pattern_matches (case-insensitive search on the value as
    written, a list joined with the field's separator; never for no pattern, a pattern that does not compile, an
    Error or an empty value). The shape test searches the same way, on the values as written, so a pattern that
    passed it fires on the same values when the keep rule builds FLAG and re-verifies outputs."""
    if not pattern or _compile_error(pattern):
        return False
    return verify.pattern_matches(pattern, value, spec)


_FLAG_GROUP = re.compile(r"\(\?[aiLmsux]+(?:-[imsx]+)?[:)]")
_ANCHOR_ESCAPES = frozenset("bBAZ")


def literal_alternation(pattern: str) -> bool:
    """True for a pattern that only lists literal strings: two or more alternatives made of literal characters,
    groups and anchors, with no character class, wildcard, quantifier or class escape anywhere. Such a pattern
    memorizes values instead of describing a shape. A single literal is not refused here."""
    i, n = 0, len(pattern)
    alternation = False
    while i < n:
        ch = pattern[i]
        if ch == "\\":
            if i + 1 >= n:
                return False
            nxt = pattern[i + 1]
            if nxt.isalnum() and nxt not in _ANCHOR_ESCAPES:
                return False                      # \d, \w, \s, a back reference, \x41, ...
            i += 2
            continue
        if ch == "(":
            if pattern.startswith("(?:", i):
                i += 3
                continue
            if pattern.startswith("(?P<", i):
                end = pattern.find(">", i)
                i = end + 1 if end > 0 else n
                continue
            m = _FLAG_GROUP.match(pattern, i)
            if m:
                i = m.end()
                continue
            if pattern.startswith("(?", i):
                return False                      # look-arounds and conditionals describe context
            i += 1
            continue
        if ch == "|":
            alternation = True
        elif ch in ".*+?{}[]":
            return False
        i += 1
    return alternation


# The repeat check reads the tree the re module's own parser builds (re._parser, the module sre_parse was before
# Python 3.11), so it sees the pattern as the engine runs it: a capturing group, a flag group and a lookaround are
# nodes of their own, and the parser has already merged an alternation of single characters into one set ("(a|b)"
# is "[ab]") and taken a shared prefix out of an alternation ("(a|ab)" is "a(|b)").
_CHAR_PROBES = tuple(chr(i) for i in range(256)) + tuple("\u0101\u0416\u4e2d\u0663\u2003\u2019\u20ac")
_ALL_CHARS = frozenset(_CHAR_PROBES)
_UNBOUNDED = float("inf")


def _in_category(cat: Any, ch: str) -> bool:
    word = ch.isalnum() or ch == "_"
    known = {_rx.CATEGORY_DIGIT: ch.isdecimal(), _rx.CATEGORY_NOT_DIGIT: not ch.isdecimal(),
             _rx.CATEGORY_SPACE: ch.isspace(), _rx.CATEGORY_NOT_SPACE: not ch.isspace(),
             _rx.CATEGORY_WORD: word, _rx.CATEGORY_NOT_WORD: not word}
    return known.get(cat, True)


def _one_char_matches(op: Any, av: Any, ch: str) -> bool:
    """Whether a one-character node (a literal, ".", or a set) matches `ch` as written (case is added by the
    caller); an item of a set this reader does not know matches every character."""
    if op == _rx.LITERAL:
        return ord(ch) == av
    if op == _rx.NOT_LITERAL:
        return ord(ch) != av
    if op == _rx.ANY:
        return True
    negate = bool(av) and av[0][0] == _rx.NEGATE
    hit = False
    for iop, iav in (av[1:] if negate else av):
        if iop == _rx.LITERAL:
            hit = ord(ch) == iav
        elif iop == _rx.RANGE:
            hit = iav[0] <= ord(ch) <= iav[1]
        elif iop == _rx.CATEGORY:
            hit = _in_category(iav, ch)
        else:
            return True
        if hit:
            break
    return hit != negate


def _one_char_set(op: Any, av: Any, probes: frozenset[str]) -> frozenset[str]:
    """The probe characters a one-character node matches, with case ignored as the patterns are run."""
    return frozenset(ch for ch in probes
                     if any(len(v) == 1 and _one_char_matches(op, av, v) for v in {ch, ch.lower(), ch.upper()}))


def _named_chars(nodes: Iterable[Any]) -> frozenset[str]:
    """The characters a parsed pattern names itself: its literals and the ends of its ranges. Added to the
    probes, they let two parts that share a character outside the fixed probes (as in "[\\u03b1-\\u03c9]+" and
    "\\u03b2", Greek letters) be seen to share it."""
    out: set[str] = set()
    stack: list[Any] = [list(nodes)]
    while stack:
        x = stack.pop()
        if isinstance(x, tuple) and len(x) == 2 and (x[0] is _rx.LITERAL or x[0] is _rx.NOT_LITERAL):
            out.add(chr(x[1]))
        elif isinstance(x, tuple) and len(x) == 2 and x[0] is _rx.RANGE:
            out.update((chr(x[1][0]), chr(x[1][1])))
        elif isinstance(x, (tuple, list, _rx.SubPattern)):
            stack.extend(x)
    return frozenset(out)


@dataclass(frozen=True)
class _Span:
    """What a part of a pattern can match: its first characters, every character it can take, its shortest and
    longest length, whether its length is fixed by the text even when lo and hi differ (`forced`: branches of
    fixed length that start with different characters, as in "[A-Z]{2}|\\d{3}"), whether it can match one text in
    two ways (`ambiguous`), and whether it holds a repeat without bound whose text can be split in more than one
    way (`danger`: exponential backtracking)."""

    first: frozenset[str] = frozenset()
    chars: frozenset[str] = frozenset()
    lo: float = 0
    hi: float = 0
    ambiguous: bool = False
    danger: bool = False
    forced: bool = False

    @property
    def varies(self) -> bool:
        return self.lo != self.hi and not self.forced


def _flat(nodes: Iterable[Any]) -> list[Any]:
    """Nodes with groups opened (a capturing, flag or atomic group is the sequence it holds)."""
    out: list[Any] = []
    for op, av in nodes:
        if op == _rx.SUBPATTERN:
            out.extend(_flat(av[-1]))
        elif op == _rx.ATOMIC_GROUP:
            out.extend(_flat(av))
        else:
            out.append((op, av))
    return out


def _parts(nodes: Iterable[Any], probes: frozenset[str]) -> list[_Span]:
    return [_node_span(op, av, probes) for op, av in _flat(nodes)]


def _split_more_ways(parts: Sequence[_Span], cyclic: bool) -> bool:
    """True when the text of the parts can be split between them at more than one point. Two splits of one text
    first differ at the end of a part p that varies in length (it starts at the same point in both) and agree
    again at the end of a later part q whose length can differ (it varies, or its length depends on where it
    starts, as "(?:c|bc)" does); every part between them starts and ends at other points in the two splits. So a
    character of p belongs to a part after it up to q in the other split, the first character of q (in the split
    where q starts sooner) to a part from p up to before q, and a required part r between them cannot move when
    its first characters meet none of the parts from p up to before r (its first character, in the split where
    it starts sooner, belongs to one of those in the other split) or its characters meet none of the parts after
    r up to q (its last character, likewise). Characters can pass through the parts between, as in "a+.c.b+",
    where "aaccbb" is "aa", "c", "c", "b", "b" or "a", "a", "c", "c", "bb". With `cyclic` the parts repeat: the
    last is followed by the first of the next round, and a part by its own next copy."""
    n = len(parts)
    for i, p in enumerate(parts):
        if not p.varies:
            continue
        for j in range(i + 1, i + n + 1 if cyclic else n):
            q = parts[j % n]
            if q.lo == q.hi:
                continue
            chars = [parts[k % n].chars for k in range(i, j + 1)]      # p, the parts between, q
            if not p.chars & frozenset().union(*chars[1:]) or not q.first & frozenset().union(*chars[:-1]):
                continue
            between = ((k - i, parts[k % n]) for k in range(i + 1, j))
            if not any(r.lo > 0 and (not r.first & frozenset().union(*chars[:at])
                                     or not r.chars & frozenset().union(*chars[at + 1:])) for at, r in between):
                return True
    return False


def _sequence_span(parts: Sequence[_Span]) -> _Span:
    first: frozenset[str] = frozenset()
    for s in parts:
        first |= s.first
        if s.lo > 0:
            break
    return _Span(first=first, chars=frozenset().union(*(s.chars for s in parts)),
                 lo=sum(s.lo for s in parts), hi=sum(s.hi for s in parts),
                 ambiguous=any(s.ambiguous for s in parts) or _split_more_ways(parts, cyclic=False),
                 danger=any(s.danger for s in parts), forced=not any(s.varies for s in parts))


def _node_span(op: Any, av: Any, probes: frozenset[str]) -> _Span:
    if op in (_rx.LITERAL, _rx.NOT_LITERAL, _rx.ANY, _rx.IN):
        chars = _one_char_set(op, av, probes)
        return _Span(chars, chars, 1, 1)
    if op in (_rx.MAX_REPEAT, _rx.MIN_REPEAT, _rx.POSSESSIVE_REPEAT):
        lo, hi, body = av
        hi = _UNBOUNDED if hi == _rx.MAXREPEAT else hi
        parts = _parts(body, probes)
        inner = _sequence_span(parts)
        ambiguous = (inner.ambiguous or (hi > 1 and _split_more_ways(parts, cyclic=True))
                     or (lo < hi and inner.lo == 0 < inner.hi))
        return _Span(inner.first if hi else frozenset(), inner.chars if hi else frozenset(), lo * inner.lo,
                     hi * inner.hi if hi and inner.hi else 0, ambiguous,
                     inner.danger or (hi > 2 and ambiguous), forced=lo == hi and not inner.varies)
    if op in (_rx.BRANCH, _rx.GROUPREF_EXISTS):
        alts = av[1] if op == _rx.BRANCH else [av[1], av[2] or []]
        spans = [_sequence_span(_parts(a, probes)) for a in alts]
        clash = any(a.first & b.first or (a.lo == 0 and b.lo == 0)
                    for x, a in enumerate(spans) for b in spans[x + 1:])
        ambiguous = clash or any(s.ambiguous for s in spans)
        return _Span(frozenset().union(*(s.first for s in spans)), frozenset().union(*(s.chars for s in spans)),
                     min(s.lo for s in spans), max(s.hi for s in spans), ambiguous, any(s.danger for s in spans),
                     forced=not ambiguous and all(s.lo > 0 and not s.varies for s in spans))
    if op in (_rx.ASSERT, _rx.ASSERT_NOT):
        return _Span(danger=_sequence_span(_parts(av[1], probes)).danger)     # a lookaround takes no text
    if op == _rx.AT:
        return _Span()
    return _Span(probes, probes, 0, _UNBOUNDED)         # a back reference or a node this reader does not know


def nested_quantifier(pattern: str) -> bool:
    """True when a part repeated more than twice can match the same text in more than one way: the shape that can
    make a regular expression search take exponential time (without bound) or a high power of the text's length
    (with a bound, as "^(?:\\w+\\s?){2,5}$", which took about 23 s on one 160 character value). That is the case when the repeated part
    (case ignored, as patterns are run) holds an alternation whose branches can start with the same character or
    can both be empty, as in "(a|aa)*" or "(\\w|\\d\\d)+", or two parts whose lengths can differ, one of them free
    to vary, that can trade characters directly or through the parts between them, with no required part between
    them to stop it, counting the next round as following the last part, as in "(a+)+", "(\\w+\\s?)*",
    "(?:\\w+-\\w+)+" or "(?:a+.c.b+)+" (see `_split_more_ways`). A repeated part whose rounds a required character
    of another kind keeps apart is not refused: "(?:\\w+\\s)+\\w+", "\\d+(?:\\.\\d+)*" and "^\\w+(\\s+\\w+){4,}$" search
    in linear time. The test is conservative: a back reference, or a part of the pattern it cannot read, counts as
    matching anything, and the characters it tries are Latin-1, a few others and every character the pattern
    names. False for a pattern that does not compile (the shape test refuses it first)."""
    try:
        tree = _rx.parse(pattern, re.IGNORECASE)
        return _sequence_span(_parts(tree, _ALL_CHARS | _named_chars(tree))).danger
    except RecursionError:
        return True
    except (re.error, OverflowError, ValueError):
        return False


def _norm(text: str) -> str:
    return evidence.N(text)


def _distinct(values: Iterable[str]) -> list[str]:
    """Distinct non-empty values (one per normalized text), sorted, so a sample and a prompt do not depend on
    order. Each is kept as written (only stripped at the ends, as the task's parse leaves it), so the shape test
    searches the text verify.pattern_matches searches; of several spellings of one normalized value the smallest
    is kept."""
    seen: dict[str, str] = {}
    for v in values:
        text = str(v).strip()
        if not text:
            continue
        key = _norm(text)
        if key not in seen or text < seen[key]:
            seen[key] = text
    return sorted(seen.values(), key=lambda t: (_norm(t), t))


def split_seeds(rejected: Sequence[str], rng: random.Random) -> tuple[list[str], list[str]]:
    """(seeds shown to the inducer, held-out rejected values for the hit rate) from distinct rejected values:
    a seeded shuffle, then at most config.INDUCER_REJECTED seeds and never more than half (rounded up), so at
    least one value is held out whenever there are two or more."""
    values = _distinct(rejected)
    rng.shuffle(values)
    n_seed = min(config.INDUCER_REJECTED, (len(values) + 1) // 2)
    return sorted(values[:n_seed]), sorted(values[n_seed:])


@dataclass
class ShapeResult:
    """The shape test of one pattern, with its counts (held-out rejected and accepted values are distinct)."""

    passes: bool
    reason: str
    hits: int = 0
    held_out: int = 0
    false_fires: int = 0
    accepted: int = 0


def shape_report(pattern: str, rejected: Sequence[str], accepted: Sequence[str],
                 seeds: Sequence[str]) -> ShapeResult:
    """The shape test with its counts; see shape_test."""
    if not pattern:
        return ShapeResult(False, "no pattern")
    error = _compile_error(pattern)
    if error:
        return ShapeResult(False, f"does not compile: {error}")
    rx = _compiled(pattern)
    if rx.search("") is not None:
        return ShapeResult(False, "matches an empty value")
    if literal_alternation(pattern):
        return ShapeResult(False, "a pure alternation of literals")
    if nested_quantifier(pattern):
        return ShapeResult(False, "a repeat that can match the same text in more than one way")
    passed = _distinct(accepted)
    if len(passed) < config.MIN_SUPPORT:
        return ShapeResult(False, f"{len(passed)} distinct accepted values, fewer than {config.MIN_SUPPORT}",
                           accepted=len(passed))
    seeded = {_norm(s) for s in seeds}
    held = [v for v in _distinct(rejected) if _norm(v) not in seeded]
    if not held:
        return ShapeResult(False, "no rejected value outside the seeds", accepted=len(passed))
    hits = len([v for v in held if rx.search(v)])
    fires = len([v for v in passed if rx.search(v)])
    counts = dict(hits=hits, held_out=len(held), false_fires=fires, accepted=len(passed))
    if hits / len(held) < config.HIT_RATE:
        return ShapeResult(False, f"hits {hits} of {len(held)} held-out rejected values, below the hit rate "
                                  f"{config.HIT_RATE}", **counts)
    if fires / len(passed) > config.MAX_FALSE_FIRE:
        return ShapeResult(False, f"fires on {fires} of {len(passed)} accepted values, above {config.MAX_FALSE_FIRE}",
                           **counts)
    return ShapeResult(True, f"hits {hits} of {len(held)} held-out rejected values and {fires} of {len(passed)} "
                             f"accepted values", **counts)


def shape_test(pattern: str, rejected: Sequence[str], accepted: Sequence[str],
               seeds: Sequence[str]) -> tuple[bool, str]:
    """(passes, reason) for a proposed pattern. It must compile, must not match an empty value, must not be a
    pure alternation of literals or repeat without bound a part that can match one text in more than one way
    (`nested_quantifier`); there must be at least config.MIN_SUPPORT distinct accepted values; it must hit at
    least config.HIT_RATE of the distinct rejected values that are not among `seeds`, and fire on at most
    config.MAX_FALSE_FIRE of the accepted values."""
    r = shape_report(pattern, rejected, accepted, seeds)
    return r.passes, r.reason


def _pattern_applies(task: Task, rule: Rule) -> bool:
    """Patterns are proposed for type verdicts the critic settles on filled values; a code verdict already has a
    witness."""
    if verdicts.kind_of(rule.verdict) != "type" or rule.verdict in verdicts.EMPTY_ONLY:
        return False
    if any(verdicts.settled_by(rule.verdict, task.field(f)) == "code" for f in rule.fields):
        return False
    return bool(rule.members) and not any(code_settled(c) for c in rule.members)


def _pattern_step(task: Task, rule: Rule, critiques: Mapping[Key, Critique], *, experiment: str,
                  rng: random.Random) -> tuple[str, dict[str, Any]]:
    """(pattern or "", the record of step 7) for one rule."""
    if not _pattern_applies(task, rule):
        return "", {"status": "not_applicable",
                    "reason": "not a type verdict settled by the critic on filled values"}
    index = _field_index(task)
    rejected = _distinct(evidence.as_text(c.value, task.field(c.field)) for c in rule.members
                         if not is_empty(c.value))
    accepted = _distinct(
        evidence.as_text(c.value, task.field(c.field)) for c in critiques.values()
        if c.status == "ok" and not isinstance(c.value, Error) and not is_empty(c.value)
        and c.field in index and archetype_of(task.field(c.field)) == rule.archetype)
    seeds, held = split_seeds(rejected, rng)
    record: dict[str, Any] = {"rejected": len(rejected), "seeds": len(seeds), "held_out": len(held),
                              "accepted": len(accepted)}
    if not held:
        record.update(status="skipped", reason="fewer than 2 distinct rejected values, none left to test on")
        return "", record
    if len(accepted) < config.MIN_SUPPORT:
        record.update(status="skipped", reason=f"{len(accepted)} distinct accepted values, fewer than "
                                               f"{config.MIN_SUPPORT}")
        return "", record
    shown = accepted if len(accepted) <= config.INDUCER_ACCEPTED else sorted(
        rng.sample(accepted, config.INDUCER_ACCEPTED))
    p = propose(seeds, shown, experiment=experiment)
    record.update(status=p.status, proposed=p.pattern, why=p.why, call_id=p.meta.call_id)
    if p.status != "proposed":
        record["passed"] = False
        record["test"] = "no pattern to test"
        return "", record
    r = shape_report(p.pattern, rejected, accepted, seeds)
    record.update(passed=r.passes, test=r.reason, hits=r.hits, false_fires=r.false_fires)
    return (p.pattern if r.passes else ""), record


# --------------------------------------------------------------------------- step 8: revolt guard

def revolt_shares(rule: Rule, critiques: Mapping[Key, Critique], task: Task,
                  fields: Sequence[str] | None = None) -> dict[str, dict[str, Any]]:
    """Per field: how many parsed critiques the verdict can apply to (the denominator: unparsed critiques are
    out; a recovery verdict counts empty outputs), how many of them give the verdict, and the share."""
    n_fields = len(task.fields)
    out: dict[str, dict[str, Any]] = {}
    for name in (rule.fields if fields is None else fields):
        spec = task.field(name)
        parsed = covered = 0
        for c in critiques.values():
            if c.field != name or c.status not in PARSED_STATUSES or isinstance(c.value, Error):
                continue
            if c.status == "fault" and c.verdict not in verdicts.VERDICT_KEYS:
                continue
            hit = c.status == "fault" and c.verdict == rule.verdict
            if hit or verdicts.applies(rule.verdict, spec, empty=is_empty(c.value), n_fields=n_fields):
                parsed += 1
                covered += int(hit)
        out[name] = {"covered": covered, "parsed": parsed, "share": round(covered / parsed, 4) if parsed else 0.0}
    return out


def _revolt_exempt(rule: Rule, name: str) -> bool:
    members = [c for c in rule.members if c.field == name]
    return bool(members) and all(code_settled(c) for c in members)


def revolt_guard(rule: Rule, critiques: Mapping[Key, Critique], task: Task) -> list[str]:
    """Fields withheld from a shapeless rule: those where its verdict covers more than config.MAX_COLUMN_REVOLT
    of the parsed critiques the verdict applies to. None when config.REVOLT_GUARD is off or the rule has a
    tested pattern; a field whose members are all settled by code is never withheld."""
    if not config.REVOLT_GUARD or rule.pattern:
        return []
    shares = revolt_shares(rule, critiques, task)
    return [name for name in rule.fields
            if not _revolt_exempt(rule, name)
            and shares[name]["parsed"] and shares[name]["covered"] / shares[name]["parsed"] > config.MAX_COLUMN_REVOLT]


# --------------------------------------------------------------------------- step 9: confirmation

def _confirm_call(task: Task, item: Item, spec: FieldSpec, value: Value, *, peers: Sequence[str],
                  experiment: str) -> Critique:
    """The same critic question asked again without the peers line, as role "confirm" (config.CONFIRM_MODEL,
    config.CONFIRM_MAX_TOKENS, cached by the full request). The peers only shape the retrieval query of a long
    input, so the shown text is the one the member was judged on."""
    again = critic.critique(task, item, spec, value, peers=peers, with_peers=False, role="confirm",
                            experiment=experiment)
    again.with_peers = False
    return again


def _items_map(items: Mapping[str, Item] | Sequence[Item]) -> Mapping[str, Item]:
    if isinstance(items, Mapping):
        return items
    return {it.id: it for it in items}


def confirm(task: Task, rule: Rule, items: Mapping[str, Item], *, experiment: str = "",
            peers: Mapping[str, Sequence[str]] | None = None) -> Rule:
    """Re-critique long members without peers; keep only those whose verdict repeats.

    Runs only when config.CONFIRM_CLEARS and the rule's instruction kind can empty an output (instruct.CAN_EMPTY).
    A member is asked again when its value has at least config.CONFIRM_MIN_WORDS words and the critic settled it
    (a code verdict is deterministic). It is kept when the new answer is a fault with the same verdict and, for
    wrong_field, the same other field; a failed call does not confirm it. `peers` (the round's peers by field)
    feed only the retrieval query of long inputs. Returns a copy of the rule with the kept members, the fields
    that still have one, and `induction["confirm"]` (asked, kept, dropped, errors)."""
    out = copy.copy(rule)
    out.members = list(rule.members)
    out.fields = list(rule.fields)
    out.induction = dict(rule.induction)
    kind = rule.instruction_kind or verdicts.INSTRUCTION_OF.get(rule.verdict, "")
    if not config.CONFIRM_CLEARS or kind not in instruct.CAN_EMPTY:
        out.induction["confirm"] = {"ran": False,
                                    "reason": "confirmation off" if not config.CONFIRM_CLEARS
                                    else f"instruction kind {kind!r} cannot empty an output"}
        return out
    by_id = _items_map(items)
    kept: list[Critique] = []
    asked = 0
    dropped: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for c in rule.members:
        spec = task.field(c.field)
        if code_settled(c) or evidence.word_count(evidence.as_text(c.value, spec)) < config.CONFIRM_MIN_WORDS:
            kept.append(c)
            continue
        if c.item_id not in by_id:
            raise KeyError(f"confirm: item {c.item_id!r} of member {key_str(c.key)} is not in `items`")
        asked += 1
        again = _confirm_call(task, by_id[c.item_id], spec, c.value, peers=tuple((peers or {}).get(c.field, ())),
                              experiment=experiment)
        if critic.call_failed(again):
            errors.append({"key": key_str(c.key), "error": _one_line(again.note, 200), "call_id": again.call_id})
            continue
        if again.status == "fault" and again.verdict == c.verdict and detail_of(again) == detail_of(c):
            kept.append(c)
        else:
            dropped.append({"key": key_str(c.key), "verdict": again.verdict, "status": again.status,
                            "call_id": again.call_id})
    out.members = kept
    present = {c.field for c in kept}
    out.fields = [f for f in rule.fields if f in present or not any(m.field == f for m in rule.members)]
    out.induction["confirm"] = {"ran": True, "asked": asked, "kept": len(kept), "dropped": dropped,
                                "errors": errors}
    return out


# --------------------------------------------------------------------------- ids, history and seed rules

def _bump(rule_id: str) -> str:
    m = re.match(r"^(.*-)(\d+)$", rule_id)
    if not m:
        return rule_id + "-02"
    return f"{m.group(1)}{int(m.group(2)) + 1:0{len(m.group(2))}d}"


def _fresh_id(history: Any, verdict: str, archetype: str, taken: set[str]) -> str:
    """The history's next id for (verdict, archetype), stepped past ids already given out this round."""
    if history is not None:
        rid = history.next_rule_id(verdict, archetype)
    else:
        rid = f"{verdict}-{archetype}-01"
    while rid in taken:
        rid = _bump(rid)
    return rid


def _has_instruction(history: Any, name: str, verdict: str, detail: str) -> bool:
    return bool(history is not None and history.has_instruction(name, verdict, detail))


def _was_refused(history: Any, rule: Rule, name: str) -> bool:
    return bool(history is not None and history.was_refused(rule, name))


def _blocked(history: Any, rule: Rule, name: str) -> str:
    """Why the history would not stage `rule` in `name` on its head ("" when it would): the history's own
    blocked() when it has one (refused_before, same_text, same_verdict_detail, unrenderable, ...), else only
    "refused_before" from was_refused()."""
    if history is None:
        return ""
    check = getattr(history, "blocked", None)
    if callable(check):
        return str(check(rule, name) or "")
    return "refused_before" if _was_refused(history, rule, name) else ""


def _render(rule: Rule, spec: FieldSpec, task: Task) -> str:
    """The rule's instruction for one field, or "" when the templates cannot render it (ValueError)."""
    try:
        text = instruct.render_instruction(rule, spec, task)
    except ValueError:
        return ""
    return str(text or "").strip()


def _head_texts(history: Any, name: str) -> list[str]:
    head = getattr(history, "head", None) if history is not None else None
    if head is None or not hasattr(head, "rules_for"):
        return []
    return [text for _, text in head.rules_for(name)]


def seed_candidates(task: Task, history: Any, *, round: int, taken: set[str] | None = None) -> list[Rule]:
    """Rules a person wrote in the spec (FieldSpec.seed_rules), offered in round 1 before any induced rule and
    staged through the same checks. Provenance "person", no verdict, no members. A seed text already in its
    field's block, or refused there before, is not offered again."""
    if round > 1:
        return []
    taken = set() if taken is None else taken
    out: list[Rule] = []
    for spec in task.fields:
        if config.RESPECT_VENTURE and not spec.venture:
            continue
        for raw in spec.seed_rules:
            text = " ".join(str(raw).split())
            if not text or text in _head_texts(history, spec.name):
                continue
            arch = archetype_of(spec)
            rule = Rule(id=_fresh_id(history, "seed", arch, taken), verdict="", archetype=arch, detail="",
                        instruction_kind="", instructions={spec.name: text}, fields=[spec.name], members=[],
                        source="person", round=round, cluster_size=0,
                        induction={"seed": True})
            if _blocked(history, rule, spec.name):
                continue
            taken.add(rule.id)
            out.append(rule)
    return out


# --------------------------------------------------------------------------- the candidate list

def _stale(c: Critique, outputs: Outputs) -> bool:
    """A critique of a value that is no longer the current output (only judged where the output is known)."""
    if c.key not in outputs:
        return False
    return encode_value(outputs[c.key]) != encode_value(c.value)


def _work(kind: str, c: Critique, check: str, detail: str, round: int, rule_id: str = "") -> WorkItem:
    return WorkItem(kind=kind, field=c.field, verdict=c.verdict, item_id=c.item_id, rule_id=rule_id, check=check,
                    round=round, detail=detail)


def _transfer_fields(task: Task, rule: Rule, critiques: Mapping[Key, Critique], history: Any) -> list[str]:
    """Same-archetype fields with no member a rule may also enter when config.ARCHETYPE_SCOPE is on."""
    n_fields = len(task.fields)
    out = []
    for spec in task.fields:
        name = spec.name
        if name in rule.fields or archetype_of(spec) != rule.archetype:
            continue
        if config.RESPECT_VENTURE and not spec.venture:
            continue
        if rule.verdict == "wrong_field" and name == rule.detail:
            continue
        if not verdicts.applies(rule.verdict, spec, empty=rule.verdict in verdicts.EMPTY_ONLY, n_fields=n_fields):
            continue
        if _has_instruction(history, name, rule.verdict, rule.detail):
            continue
        probe = copy.copy(rule)
        probe.fields = [name]
        probe.members = []
        if revolt_guard(probe, critiques, task):
            continue
        out.append(name)
    return out


def _build_rule(task: Task, key: ClusterKey, members: list[Critique], critiques: Mapping[Key, Critique],
                history: Any, *, round: int, items: Mapping[str, Item], experiment: str, seed: int,
                taken: set[str], work: list[WorkItem], peers: Mapping[str, Sequence[str]] | None) -> Rule | None:
    """Steps 7 to 9 and rendering for one eligible cluster; None when the rule is dropped (worklist updated)."""
    verdict, arch, detail = key
    index = _field_index(task)
    fields = sorted({c.field for c in members}, key=lambda f: index[f])
    rule = Rule(id="", verdict=verdict, archetype=arch, detail=detail,
                instruction_kind=verdicts.INSTRUCTION_OF[verdict], fields=fields, members=list(members),
                status="proposed", source="induced", round=round,
                cluster_size=support(verdict, detail, members))
    rule.induction = {"clustered": len(members), "support": rule.cluster_size,
                      "members_by_field": {f: sum(1 for c in members if c.field == f) for f in fields}}

    # step 7: a pattern, for type verdicts the critic settles
    rng = random.Random(f"{seed}|{verdict}|{arch}|{detail}")
    rule.pattern, rule.induction["pattern"] = _pattern_step(task, rule, critiques, experiment=experiment, rng=rng)

    # step 8: the revolt guard, for shapeless rules
    if config.REVOLT_GUARD and not rule.pattern:
        shares = revolt_shares(rule, critiques, task)
        withheld = revolt_guard(rule, critiques, task)
        rule.induction["revolt"] = {"applied": True, "shares": shares, "withheld": withheld,
                                    "exempt": [f for f in rule.fields if _revolt_exempt(rule, f)]}
        if withheld:
            for c in rule.members:
                if c.field in withheld:
                    s = shares[c.field]
                    work.append(_work("withheld", c, "revolt",
                                      f"{verdict} covers {s['covered']} of {s['parsed']} parsed critiques of "
                                      f"{c.field}, above {config.MAX_COLUMN_REVOLT}", round))
            rule.members = [c for c in rule.members if c.field not in withheld]
            rule.fields = [f for f in rule.fields if f not in withheld]
            if _rule_support(rule) < config.MIN_SUPPORT or not rule.fields:
                for c in rule.members:
                    work.append(_work("below_min_support", c, "revolt",
                                      f"support {_rule_support(rule)} left after the revolt guard, fewer than "
                                      f"{config.MIN_SUPPORT}", round))
                return None
    else:
        rule.induction["revolt"] = {"applied": False,
                                    "reason": "revolt guard off" if not config.REVOLT_GUARD else "tested pattern"}

    # step 9: confirmation of long members, for rules that can empty an output
    before = list(rule.members)
    rule = confirm(task, rule, items, experiment=experiment, peers=peers)
    info = rule.induction.get("confirm", {})
    dropped = {d["key"]: d for d in info.get("dropped", [])}
    failed = {d["key"]: d for d in info.get("errors", [])}
    for c in before:
        k = key_str(c.key)
        if k in dropped:
            work.append(_work("unchecked", c, "confirm",
                              f"asked again without peers, the critic answered {dropped[k]['verdict'] or 'nothing'}",
                              round))
        elif k in failed:
            work.append(_work("unchecked", c, "confirm_error", "the confirmation call failed", round))
    if dropped or failed:
        rule.fields = [f for f in rule.fields if any(c.field == f for c in rule.members)]
        if _rule_support(rule) < config.MIN_SUPPORT or not rule.fields:
            for c in rule.members:
                work.append(_work("below_min_support", c, "confirm",
                                  f"support {_rule_support(rule)} after confirmation, fewer than "
                                  f"{config.MIN_SUPPORT}", round))
            return None

    # scope: fields with a member, plus same-archetype fields when ARCHETYPE_SCOPE is on
    transferred: list[str] = []
    if config.ARCHETYPE_SCOPE:
        transferred = _transfer_fields(task, rule, critiques, history)
        rule.fields = sorted(rule.fields + transferred, key=lambda f: index[f])
    rule.induction["transferred"] = transferred

    # id, rendered text per field, and no field the history would refuse to stage it in (above all, the same text
    # refused before on the same block, which is never staged again)
    rule.id = _fresh_id(history, verdict, arch, taken)
    rule.cluster_size = _rule_support(rule)
    blocked: dict[str, str] = {}
    for name in list(rule.fields):
        text = _render(rule, task.field(name), task)
        if not text:
            blocked[name] = "unrenderable"
            continue
        rule.instructions[name] = text
        reason = _blocked(history, rule, name)
        if reason:
            blocked[name] = reason
    rule.fields = [f for f in rule.fields if f not in blocked]
    rule.instructions = {f: t for f, t in rule.instructions.items() if f in rule.fields}
    rule.induction["blocked"] = blocked
    for c in rule.members:
        if c.field in blocked:
            reason = blocked[c.field]
            kind = {"refused_before": "refused", "same_text": "persists_under_rule",
                    "same_verdict_detail": "persists_under_rule"}.get(reason, "withheld")
            work.append(_work(kind, c, reason, f"the history would not stage {rule.id} in {c.field}: {reason}",
                              round, rule_id=rule.id))
    rule.members = [c for c in rule.members if c.field in rule.fields]
    rule.cluster_size = _rule_support(rule)
    if blocked and rule.cluster_size < config.MIN_SUPPORT:
        for c in rule.members:
            work.append(_work("below_min_support", c, "blocked",
                              f"support {rule.cluster_size} left in fields the rule may enter, fewer than "
                              f"{config.MIN_SUPPORT}", round, rule_id=rule.id))
        return None
    if not rule.members:
        return None
    taken.add(rule.id)
    return rule


def staging_key(rule: Rule, task: Task) -> tuple:
    """Largest cluster first; ties by verdict key, archetype, then the first field's position in the spec."""
    index = _field_index(task)
    first = min((index.get(f, len(index)) for f in rule.fields), default=len(index))
    return (-rule.cluster_size, rule.verdict, rule.archetype, first, rule.detail)


def candidates(task: Task, critiques: Mapping[Key, Critique], outputs: Outputs, history, *, round: int,
               items: Mapping[str, Item], experiment: str = "", seed: int | None = None,
               peers: Mapping[str, Sequence[str]] | None = None) -> tuple[list[Rule], list[WorkItem]]:
    """Candidate rules of one round, in staging order (largest cluster first; ties by verdict key, archetype,
    field order), each with rendered instructions for its fields; plus worklist entries. `history` is the
    run's prompts.PromptHistory (None: no earlier rules). `seed` (default config.SEED) seeds the inducer's
    sample; `peers` (the round's peers by field) feed only the retrieval query of a confirmation on a long
    input. In round 1, rules a person wrote in the spec come first (seed_candidates).

    Every induced rule returned has a support (`support`, its cluster_size) of at least config.MIN_SUPPORT in the
    fields it may enter, an instruction for each of its fields, and the history would stage it in each of them.
    A rule a person wrote (source "person") has no members and cluster_size 0.

    Worklist entries made here: faults that may not act ("unchecked": check "error", "unparsed", "quote" or
    "claim"; members that failed confirmation: check "confirm" or "confirm_error"), faults in a field that
    already holds their instruction ("persists_under_rule"), fields a rule may not enter ("withheld": "venture",
    "revolt", "unrenderable"), texts refused before on the same block ("refused": "refused_before"), and
    clusters too small ("below_min_support": "recurrence", "revolt", "confirm" or "blocked")."""
    seed = config.SEED if seed is None else seed
    by_id = _items_map(items)
    work: list[WorkItem] = []
    order = _member_order(task)
    listed = sorted(critiques.values(), key=order)

    for c in listed:
        why = unchecked_reason(c, task)
        if why:
            work.append(_work("unchecked", c, why, _UNCHECKED_DETAIL.get(why, why), round))

    active = [c for c in listed if acts(c, task) and not _stale(c, outputs)]
    groups = cluster(active, task)

    for key in list(groups):
        verdict, _, detail = key
        held = {c.field for c in groups[key] if _has_instruction(history, c.field, verdict, detail)}
        for c in groups[key]:
            if c.field in held:
                work.append(_work("persists_under_rule", c, "one_per_field",
                                  f"the field already holds an instruction for {verdict}"
                                  + (f" ({detail})" if detail else ""), round))
        groups[key] = [c for c in groups[key] if c.field not in held]
        if not groups[key]:
            del groups[key]

    ok, more = eligible(groups, task)
    for w in more:
        w.round = round
    work.extend(more)

    taken: set[str] = set()
    seeds = seed_candidates(task, history, round=round, taken=taken)
    rules: list[Rule] = []
    for key, members in ok.items():
        rule = _build_rule(task, key, members, critiques, history, round=round, items=by_id,
                           experiment=experiment, seed=seed, taken=taken, work=work, peers=peers)
        if rule is not None:
            rules.append(rule)
    rules.sort(key=lambda r: staging_key(r, task))
    return seeds + rules, work


__all__ = [
    "ClusterKey", "INDUCER_SYSTEM", "Proposal", "ShapeResult", "acts", "build_inducer_prompt", "candidates",
    "cluster", "code_settled", "confirm", "detail_of", "eligible", "literal_alternation", "nested_quantifier",
    "pattern_matches", "propose", "propose_pattern", "revolt_guard", "revolt_shares", "seed_candidates",
    "shape_report", "shape_test", "split_seeds", "staging_key", "support", "unchecked_reason",
]
