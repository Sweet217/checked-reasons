"""Staging one rule in one field, the keep rule (K1 to K9), and commit.

For a candidate rule r on field f and the latest committed version b, the staged version is b' = b + r in f.
`stage()` measures what b' does and decides, in this order:

1. **Stale refresh.** A member of r in f whose current value is no longer the value it judged is dropped as stale.
   A field left with no member is deferred (not refused): the loop may stage it again in a later round.
2. **Pre-state classes at b** (`pre_classes`), exclusive: FLAG (r's members in f, plus filled values of f its
   pattern matches), ACC (critic ok, parsed; empty or filled), OTHER (another checked fault), WEAK (an unchecked
   fault, an unparsed critique, or no critique), ERROR (the output at b is a failed call). AGREE (the output and
   the second read agree) is recorded beside them, since it may overlap any class. Protected = ACC or AGREE, on
   every field of the fold, counted once.
3. **K1 and K2** need no call: the cluster had at least config.MIN_SUPPORT checked members at round start and f
   still has at least config.K1_FIELD_MIN of them (1 in v1, MIN_SUPPORT in v2); f has at least config.MIN_SUPPORT
   ACC outputs.
4. **K3, the discriminative sample** (config.DISC_TEST): up to config.DISC_TARGETS FLAG targets and up to
   config.DISC_CONTROLS secure controls of f (ACC and AGREE, then ACC), drawn with the fold seed, are re-run under
   b'. It passes when at least config.HIT_RATE of the targets changed and the breaks among the controls are no
   more than the allowance for that many controls (config.K3_TEST: "floor", floor(p0 * n), in v1; "binomial", a
   one-sided exact binomial test at config.K3_ALPHA against the placebo break rate p0, in v2; see k3_allowed).
   A failing sample stops the staging (early exit).
5. **The whole fold** is re-run under b' (the sample's answers are reused, and every request is cached by its full
   request), so the staged outputs are exactly the outputs of b'. In the joint layout every field of every item
   is re-run and counted; in the per-field layout only f's calls change, so only f is re-run.
6. **Re-verification** (verify.py) of every changed output, then one transition per output (types.TRANSITIONS)
   and the Effect (below). The rule's pattern judges only outputs of f (it is a detector of f's fault); a
   changed output of another field is judged by the code checks, the critic and the contradiction check alone.
7. **K4 to K9** on the whole fold. The first failing check decides; a staging with failed calls is decided by
   "errors" whatever else failed, since its counts are incomplete.
8. **The strict counterfactual** is computed on the same measurements: no break allowed, any change of a
   protected output a break, any emptied filled output counted for a support-kind rule. It decides instead when
   the allowance is in "zero" mode (config.BREAK_ALLOWANCE "zero", the strict condition).

Transitions of one output (the first that applies):

* the new value is an Error: "error" (counted in Effect.errors unless the output was already an Error at b);
* FLAG in f: "fixed" when it changed and passes, else "unfixed";
* unchanged (evidence.same): "unchanged";
* ERROR at b: "changed" (nothing to compare against, counted nowhere);
* protected: "broke" in f or "side_broke" in another field when it fails; "vetoed" when it was AGREE and no
  longer agrees; else "filled" (empty to filled), "emptied" (filled to empty) or "drift" (recorded, not a break);
* OTHER in another field that now passes: "side_fixed"; an empty output newly filled that passes: "filled";
  a filled output emptied: "emptied"; anything else: "changed".

A FLAG output that was AGREE and changed to a value that no longer agrees counts as fixed (or unfixed) and as a
veto, so a corroborated value stays off limits.

Effect counters: fixed and unfixed (FLAG in f); broke (f) and side_broke (other fields); vetoed (every field);
drift; side_fixed; filled (non-FLAG outputs newly filled with a passing value, every field); emptied (filled
outputs of f emptied); support_emptied (filled outputs emptied by a support-kind rule, every field);
flag_emptied (FLAG outputs emptied); other_emptied (non-FLAG filled outputs emptied, every field); filled_before
(non-FLAG filled outputs at b, every field: other_emptied's population); changed; stale; errors; the sample
counts; strict_breaks (protected non-FLAG outputs that changed, plus FLAG and AGREE outputs that stopped
agreeing); strict_support_emptied. In every emptied count, K7's counts and their populations, a filled output is
a parsed one (`parsed_filled`): a BadFormat value (a missing key, unreadable text) made empty is no coverage lost.

The keep checks (types.KEEP_CHECKS):

| K1 recurrence | rule.cluster_size >= MIN_SUPPORT and f still has K1_FIELD_MIN members after the refresh |
| K2 non_vacuous | ACC outputs of f >= MIN_SUPPORT |
| K3 disc_test | sample_changed / sample_targets >= HIT_RATE and sample_control_breaks <= allowance for the controls (K3_TEST) |
| K4 fixes | fixed / flag >= HIT_RATE |
| K5 breaks | broke + side_broke + vetoed <= allowance.breaks_allowed(protected at b) |
| K6 kind | a support-kind rule with ACT_ON_SUPPORT off empties no FLAG output, and empties other filled outputs no more than allowance.emptied_allowed(filled_before) |
| K7 floor | outputs of f emptied since v0 (at b') / outputs of f filled in v0 <= COVERAGE_FLOOR |
| K8 net | fixed + side_fixed + filled - broke - vetoed - side_broke > 0 |
| K9 errors | every staging call answered |

If kept, `commit()` appends b' to the history and its outputs become current, with the fresh judgments of the
changed outputs (StageResult.critiques) and, for outputs that evidence.same calls unchanged but whose text differs,
the base judgment carried to the new text (StageResult.carried). If refused, the prompt and the
outputs stay at b. Every refusal is recorded in the history: one by a keep check is final (never staged again on
the same block), one for errors is not (prompts.NOT_FINAL_CHECKS), so the loop may stage it again. A deferral
stages nothing and records nothing.

A rule written by a person (source "person", a FieldSpec seed rule) has no members and no cluster. It is staged
like a field taken by archetype scope: recurrence holds by provenance, and the checks that need FLAG outputs (the
target part of K3, K4, K8) do not apply; K2, K5, K6, K7 and K9 do.

Decision records: one per FLAG output, changed output and new error, each with the staging's decision and its
strict counterfactual (strict_kept, strict_decided_by) and the contradiction check's state. A FLAG output the
staging never re-ran (it stopped before the output's item was run) is recorded as "unfixed", with its old value
as the new one and new_status "not_run", so it is never read as a re-run that failed. A deferral writes none.
"""
from __future__ import annotations

import dataclasses
import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from . import config, critic, evidence, llm, prompts, verdicts, verify
from .conditions import K3_TESTS
from .types import (
    KEEP_CHECKS,
    Allowance,
    BadFormat,
    Critique,
    Decision,
    Effect,
    Error,
    Item,
    Key,
    Outputs,
    PromptVersion,
    Rule,
    Task,
    Value,
    WorkItem,
    is_empty,
)

PROTECTED_CLASSES: frozenset[str] = frozenset({"ACC"})   # plus every AGREE output


# --------------------------------------------------------------------------- result

@dataclass
class StageResult:
    """What one staging of one rule in one field produced."""

    rule_id: str
    field: str
    base: PromptVersion
    staged: PromptVersion
    effect: Effect
    decisions: list[Decision] = field(default_factory=list)
    outputs: Outputs = field(default_factory=dict)      # outputs of b' on every item (empty when it stopped early)
    kept: bool = False
    decided_by: str = ""                                # first failing KEEP_CHECKS name, or "kept"
    strict_kept: bool = False                           # the decision under the strict counterfactual
    call_ids: list[str] = field(default_factory=list)
    strict_decided_by: str = ""
    checks: dict[str, bool] = field(default_factory=dict)          # every check's result (all True when kept)
    rule: Rule | None = None                                        # the rule after the stale refresh
    deferred: bool = False                                          # no member left in the field: stage later
    transferred: bool = False                                       # ARCHETYPE_SCOPE: a field with no member
    stopped_at: str = ""                                            # "", "pre_checks", "sample" or "errors"
    critiques: dict[Key, Critique] = field(default_factory=dict)   # fresh judgments of the changed outputs
    # base judgments carried to outputs whose text differs but that evidence.same calls unchanged (not judged again)
    carried: dict[Key, Critique] = field(default_factory=dict)
    targets: list[Key] = field(default_factory=list)                # the K3 sample
    controls: list[Key] = field(default_factory=list)
    strict_sample_breaks: int = 0                                   # controls that changed (strict K3)
    emptied_since_v0: int = 0                                       # K7's numerator at b'
    errors: dict[Key, str] = field(default_factory=dict)            # failed calls, by output
    recorded_refusal: bool = False                                  # history.refuse was called


# --------------------------------------------------------------------------- small helpers

def _filled(value: Value) -> bool:
    return not isinstance(value, Error) and not is_empty(value)


def parsed_filled(value: Value) -> bool:
    """A parsed, non-empty value: what the emptied counts (K6, K7, the placebo's emptied rate) and their
    populations count as filled. A BadFormat value (a missing key, text not in the field's form) is not one, so an
    empty output in its place is no coverage lost. The transitions (classify) still read BadFormat as filled."""
    return _filled(value) and not isinstance(value, BadFormat)


def _fold(text: str) -> str:
    return " ".join(str(text).split()).casefold()


def _identical(spec, a: Value, b: Value) -> bool:
    """Exact identity of two values (case and spacing folded; numbers by value). Stricter than evidence.same: a
    critique judged one exact value."""
    if isinstance(a, Error) or isinstance(b, Error):
        return False
    if isinstance(a, BadFormat) != isinstance(b, BadFormat):
        return False
    if isinstance(a, list) or isinstance(b, list):
        if not (isinstance(a, list) and isinstance(b, list)) or len(a) != len(b):
            return False
        return all(_fold(x) == _fold(y) for x, y in zip(a, b))
    if spec is not None and spec.value_type == "number" and not isinstance(a, BadFormat):
        try:
            return float(a) == float(b)
        except (TypeError, ValueError):
            pass
    return _fold(a) == _fold(b)


def _checked(crit: Critique) -> bool:
    """A checked fault (critic.actionable: with config.QUOTE_CHECK off, CR-noquote, any fault counts)."""
    return critic.actionable(crit)


def _members_in(rule: Rule, field_name: str) -> list[Critique]:
    return [m for m in rule.members if m.field == field_name]


def _same(spec, old: Value, new: Value) -> bool:
    if isinstance(old, Error) or isinstance(new, Error):
        return False
    return bool(evidence.same(spec, old, new))


def _changed(task: Task, key: Key, old: Value, new: Value) -> bool:
    """Whether a staged output differs from the base one (an output failing in both is not a change)."""
    if isinstance(old, Error) and isinstance(new, Error):
        return False
    return not _same(task.field(key[1]), old, new)


# --------------------------------------------------------------------------- refresh and classes

def refresh_stale(rule: Rule, field: str, outputs: Outputs, task: Task) -> tuple[Rule, int]:
    """Drop members whose current value differs from the critiqued one; returns (rule, number dropped).

    Only members in `field` are refreshed; members in other fields are kept for their own staging. The rule
    passed in is not changed: a copy is returned.
    """
    spec = task.field(field)
    kept: list[Critique] = []
    dropped = 0
    for m in rule.members:
        if m.field != field:
            kept.append(m)
            continue
        current = outputs.get(m.key)
        if current is None or not _identical(spec, m.value, current):
            dropped += 1
        else:
            kept.append(m)
    return dataclasses.replace(rule, members=kept, fields=list(rule.fields), instructions=dict(rule.instructions),
                               outcome=dict(rule.outcome)), dropped


def flag_keys(task: Task, rule: Rule, field: str, outputs: Outputs) -> set[Key]:
    """FLAG outputs of `field`: the rule's members there, plus the filled values its pattern matches."""
    spec = task.field(field)
    keys = {m.key for m in _members_in(rule, field) if m.key in outputs}
    if rule.pattern:
        for key, value in outputs.items():
            if key[1] == field and verify.pattern_matches(rule.pattern, value, spec):
                keys.add(key)
    return keys


def pre_classes(task: Task, rule: Rule, field: str, outputs: Outputs, critiques: Mapping[Key, Critique],
                agreement: Mapping[Key, str]) -> tuple[dict[Key, str], set[Key]]:
    """(class of every output key at the base, the AGREE keys). Protected = ACC or AGREE.

    A critique whose value is no longer the current value judges nothing now, so that output is WEAK. AGREE is
    empty when config.SECOND_ANSWER is off.
    """
    flags = flag_keys(task, rule, field, outputs)
    classes: dict[Key, str] = {}
    agree: set[Key] = set()
    for key, value in outputs.items():
        if isinstance(value, Error):
            classes[key] = "ERROR"
            continue
        if config.SECOND_ANSWER and agreement.get(key) == "agree":
            agree.add(key)
        if key in flags:
            classes[key] = "FLAG"
            continue
        crit = critiques.get(key)
        if crit is None or not _identical(task.field(key[1]), crit.value, value):
            classes[key] = "WEAK"
        elif crit.status == "ok":
            classes[key] = "ACC"
        elif crit.status == "fault" and _checked(crit):
            classes[key] = "OTHER"
        else:
            classes[key] = "WEAK"
    return classes, agree


def is_protected(cls: str, key: Key, agree: set[Key]) -> bool:
    return cls in PROTECTED_CLASSES or (cls != "ERROR" and key in agree)


# --------------------------------------------------------------------------- re-running a version

def _value_of(values: Mapping[str, Value], name: str) -> Value:
    if name in values:
        return values[name]
    return Error("the parsed reply holds no value for this field")


def run_version(task: Task, version: PromptVersion, items: Sequence[Item], *, fields: Sequence[str] | None = None,
                experiment: str = "") -> tuple[Outputs, dict[str, list[str]]]:
    """Outputs of `version` on `items` ((item, field) -> value) and the gateway call ids per item.

    Joint layout: one task call per item, every field. Per-field layout: one call per item and field, limited to
    `fields` when given. Failed calls give Error values (never an exception)."""
    names = [f.name for f in task.fields]
    sha = version.prompt_sha8 or prompts.prompt_sha8(task, version)
    out: Outputs = {}
    ids: dict[str, list[str]] = {}
    for item in items:
        if task.layout == "per_field":
            for name in (list(fields) if fields else names):
                raw, meta = llm.chat("task", task.render(version, item, [name]), model=task.task_model,
                                     max_tokens=task.max_tokens, prompt_version=sha, experiment=experiment)
                out[(item.id, name)] = _value_of(task.parse(raw, [name]), name)
                if getattr(meta, "call_id", ""):
                    ids.setdefault(item.id, []).append(meta.call_id)
        else:
            raw, meta = llm.chat("task", task.render(version, item), model=task.task_model,
                                 max_tokens=task.max_tokens, prompt_version=sha, experiment=experiment)
            values = task.parse(raw)
            for name in names:
                out[(item.id, name)] = _value_of(values, name)
            if getattr(meta, "call_id", ""):
                ids.setdefault(item.id, []).append(meta.call_id)
    return out, ids


# --------------------------------------------------------------------------- the sample

def _draw(rng: random.Random, pool: list[Key], n: int) -> list[Key]:
    if n <= 0:
        return []
    if len(pool) <= n:
        return list(pool)
    return sorted(rng.sample(pool, n))


def sample_keys(classes: Mapping[Key, str], agree: set[Key], field: str, fold_seed: int) -> tuple[
        list[Key], list[Key]]:
    """K3's sample: (up to config.DISC_TARGETS FLAG keys of the field, up to config.DISC_CONTROLS secure controls:
    ACC and AGREE first, then ACC), drawn with the fold seed from the sorted pools."""
    rng = random.Random(fold_seed)
    flag = sorted(k for k, c in classes.items() if k[1] == field and c == "FLAG")
    secure = sorted(k for k, c in classes.items() if k[1] == field and c == "ACC" and k in agree)
    acc = sorted(k for k, c in classes.items() if k[1] == field and c == "ACC" and k not in agree)
    targets = _draw(rng, flag, config.DISC_TARGETS)
    controls = _draw(rng, secure, config.DISC_CONTROLS)
    controls += _draw(rng, acc, config.DISC_CONTROLS - len(controls))
    return targets, sorted(controls)


# --------------------------------------------------------------------------- transitions

@dataclass
class Outcome:
    """What a staged version did to one output."""

    key: Key
    cls: str
    agree_before: bool | None
    old: Value
    new: Value
    changed: bool
    rv: verify.Reverification | None
    transition: str = ""
    veto: bool = False              # counted in Effect.vetoed
    strict_break: bool = False      # counted in Effect.strict_breaks
    error: str = ""                 # a new failed call (counted in Effect.errors)


def classify(key: Key, field: str, cls: str, agree_before: bool | None, old: Value, new: Value, changed: bool,
             rv: verify.Reverification | None) -> Outcome:
    """The transition of one output (see the module docstring for the order)."""
    o = Outcome(key=key, cls=cls, agree_before=agree_before, old=old, new=new, changed=changed, rv=rv)
    on_field = key[1] == field
    if isinstance(new, Error):
        o.transition = "error"
        if cls != "ERROR":
            o.error = str(new)
        return o
    if rv is not None and rv.error:
        o.transition = "error"
        o.error = rv.error
        return o
    passes = bool(rv and rv.passes)
    lost = bool(agree_before) and changed and rv is not None and rv.agrees is not True
    if cls == "FLAG":
        o.transition = "fixed" if (changed and passes) else "unfixed"
        o.veto = lost
        o.strict_break = lost
        return o
    if not changed:
        o.transition = "unchanged"
        return o
    if cls == "ERROR":
        o.transition = "changed"
        return o
    was_filled, now_filled = _filled(old), _filled(new)
    if cls == "ACC" or agree_before:
        o.strict_break = True
        if not passes:
            o.transition = "broke" if on_field else "side_broke"
        elif lost:
            o.transition = "vetoed"
            o.veto = True
        elif not was_filled and now_filled:
            o.transition = "filled"
        elif was_filled and not now_filled:
            o.transition = "emptied"
        else:
            o.transition = "drift"
        return o
    if cls == "OTHER" and not on_field and passes:
        o.transition = "side_fixed"
    elif not was_filled and now_filled and passes:
        o.transition = "filled"
    elif was_filled and not now_filled:
        o.transition = "emptied"
    else:
        o.transition = "changed"
    return o


def tally(effect: Effect, outcomes: Iterable[Outcome], field: str, kind: str | None) -> Effect:
    """Add the outcomes' counts to `effect` (in place) and return it."""
    for o in outcomes:
        if o.error:
            effect.errors += 1
        if o.transition == "error":
            continue
        t = o.transition
        if t == "fixed":
            effect.fixed += 1
        elif t == "unfixed":
            effect.unfixed += 1
        elif t == "broke":
            effect.broke += 1
        elif t == "side_broke":
            effect.side_broke += 1
        elif t == "drift":
            effect.drift += 1
        elif t == "side_fixed":
            effect.side_fixed += 1
        elif t == "filled":
            effect.filled += 1
        if o.veto:
            effect.vetoed += 1
        if o.strict_break:
            effect.strict_breaks += 1
        if o.changed and o.cls != "ERROR":
            effect.changed += 1
        if o.changed and parsed_filled(o.old) and not _filled(o.new) and not isinstance(o.new, Error):
            if o.key[1] == field:
                effect.emptied += 1
            if o.cls == "FLAG":
                effect.flag_emptied += 1
            elif o.cls != "ERROR":
                effect.other_emptied += 1
            if kind == "support":
                effect.support_emptied += 1
                effect.strict_support_emptied += 1
    return effect


# --------------------------------------------------------------------------- the keep rule

def k3_allowed(allowance: Allowance, controls: int, *, test: str | None = None, alpha: float | None = None) -> int:
    """Control breaks K3 allows among the `controls` secure controls of the discriminative sample, by K3's test
    (`test`, default config.K3_TEST) at its level (`alpha`, default config.K3_ALPHA), both read at call time.

    "floor" is allowance.breaks_allowed(controls): floor(p0 * n), with p0 = breaks_v0 / protected_v0 (v1; it is 0
    for any p0 under 1/n, so one broken control refuses). "binomial" is a one-sided exact binomial test of "the
    staging breaks controls more often than the placebo did": the largest b with P(X >= b) >= alpha for
    X ~ Binomial(controls, p0), so a count of breaks that the placebo's own rate makes likely enough is allowed
    (v2). The tail is summed in exact fractions. Both allow 0 in "zero" mode, when p0 is 0 and with no control.
    """
    test = config.K3_TEST if test is None else test
    alpha = config.K3_ALPHA if alpha is None else alpha
    if test not in K3_TESTS:
        raise ValueError(f"K3's test is one of {', '.join(K3_TESTS)}, not {test!r}")
    if test == "floor":
        return allowance.breaks_allowed(controls)
    if allowance.mode == "zero" or allowance.protected_v0 <= 0 or allowance.breaks_v0 <= 0 or controls <= 0:
        return 0
    p0 = Fraction(min(allowance.breaks_v0, allowance.protected_v0), allowance.protected_v0)
    return binomial_allowance(controls, p0, alpha)


def _fraction(x: object) -> Fraction:
    """An exact fraction of a number; a float is read as its shortest decimal (0.05 is 1/20)."""
    if isinstance(x, bool):
        raise TypeError(f"not a number: {x!r}")
    return Fraction(x) if isinstance(x, (int, Fraction)) else Fraction(str(x))


def binomial_tail(n: int, p: object, b: int) -> Fraction:
    """P(X >= b) for X ~ Binomial(n, p), exact (p a fraction, an integer ratio or a float read as a decimal)."""
    q = _fraction(p)
    if not 0 <= q <= 1:
        raise ValueError(f"a probability is between 0 and 1, not {p!r}")
    return sum((math.comb(n, k) * q ** k * (1 - q) ** (n - k) for k in range(max(b, 0), n + 1)), Fraction(0))


def binomial_allowance(n: int, p: object, alpha: object) -> int:
    """The largest b in 0..n with P(X >= b) >= alpha for X ~ Binomial(n, p); 0 when n or p is 0. Since
    P(X >= 0) = 1, some b always qualifies."""
    q, a = _fraction(p), _fraction(alpha)
    if not 0 < a < 1:
        raise ValueError(f"the test's level is between 0 and 1, not {alpha!r}")
    if not 0 <= q <= 1:
        raise ValueError(f"a probability is between 0 and 1, not {p!r}")
    if n <= 0 or q == 0:
        return 0
    tail = Fraction(0)
    for b in range(n, -1, -1):
        tail += math.comb(n, b) * q ** b * (1 - q) ** (n - b)
        if tail >= a:
            return b
    return 0


def checks(effect: Effect, rule: Rule, field: str, allowance: Allowance, *, kind: str | None,
           emptied_since_v0: int, filled_in_v0: int, transfer: bool = False, person: bool = False
           ) -> dict[str, bool]:
    """Every keep check's result, in KEEP_CHECKS order.

    `emptied_since_v0` is counted at the staged version (outputs of `field` filled in v0 and empty under b').
    `transfer` marks a field staged with no member of its own (archetype scope, or a person's rule): there the
    fix rate is undefined, so recurrence asks only for the cluster size and the fix-dependent checks (K3's target
    part, K4, K8) do not apply. `person` marks a rule a person wrote: it has no cluster, so recurrence holds by
    provenance (pass transfer=True with it). Otherwise recurrence also asks that `field` still hold at least
    config.K1_FIELD_MIN members after the refresh; a field with fewer is refused there, finally on that block, as
    by any keep check (only a field with none is deferred, in stage()). K3's controls are read by k3_allowed
    (config.K3_TEST at config.K3_ALPHA).
    """
    cluster = rule.cluster_size or len(rule.members)
    members = len(_members_in(rule, field))
    out: dict[str, bool] = {}
    out["recurrence"] = person or (cluster >= config.MIN_SUPPORT and (transfer or members >= config.K1_FIELD_MIN))
    out["non_vacuous"] = effect.accepted >= config.MIN_SUPPORT
    if config.DISC_TEST:
        hit = transfer or (effect.sample_targets > 0
                           and effect.sample_changed / effect.sample_targets >= config.HIT_RATE)
        out["disc_test"] = hit and effect.sample_control_breaks <= k3_allowed(allowance, effect.sample_controls)
    else:
        out["disc_test"] = True
    out["fixes"] = transfer or (effect.flag > 0 and effect.fixed / effect.flag >= config.HIT_RATE)
    out["breaks"] = (effect.broke + effect.side_broke + effect.vetoed) <= allowance.breaks_allowed(effect.protected)
    if kind == "support" and not config.ACT_ON_SUPPORT:
        out["kind"] = (effect.flag_emptied == 0
                       and effect.other_emptied <= allowance.emptied_allowed(effect.filled_before))
    else:
        out["kind"] = True
    if filled_in_v0 > 0:
        out["floor"] = emptied_since_v0 / filled_in_v0 <= config.COVERAGE_FLOOR
    else:
        out["floor"] = emptied_since_v0 == 0
    out["net"] = transfer or effect.net > 0
    out["errors"] = effect.errors == 0
    return {name: out[name] for name in KEEP_CHECKS}


def keep(effect: Effect, rule: Rule, field: str, allowance: Allowance, *, kind: str | None,
         emptied_since_v0: int, filled_in_v0: int, transfer: bool = False, person: bool = False
         ) -> tuple[bool, str]:
    """K1 to K9 in order; (kept, first failing check name or "kept"). A staging with errors is decided by
    "errors": its other counts are incomplete."""
    result = checks(effect, rule, field, allowance, kind=kind, emptied_since_v0=emptied_since_v0,
                    filled_in_v0=filled_in_v0, transfer=transfer, person=person)
    if not result["errors"]:
        return False, "errors"
    for name in KEEP_CHECKS:
        if not result[name]:
            return False, name
    return True, "kept"


def zero_allowance(allowance: Allowance) -> Allowance:
    """The same allowance in strict mode (no break allowed)."""
    return dataclasses.replace(allowance, mode="zero")


def strict_effect(effect: Effect, strict_sample_breaks: int) -> Effect:
    """The Effect read strictly: any change of a protected output is a break (FLAG outputs that stop agreeing
    included), any changed control breaks the sample, any emptied filled output counts for a support rule."""
    return dataclasses.replace(
        effect, broke=effect.strict_breaks, side_broke=0, vetoed=0, sample_control_breaks=strict_sample_breaks,
        flag_emptied=0, other_emptied=effect.strict_support_emptied)


# --------------------------------------------------------------------------- the placebo allowance

def measure_allowance(task: Task, *, fold: str, variant: str, v0_outputs: Outputs, placebo_outputs: Outputs,
                      critiques: Mapping[Key, Critique], agreement: Mapping[Key, str],
                      placebo_critiques: Mapping[Key, Critique], second: Outputs,
                      items: Sequence[Item] | None = None, peers: Mapping[str, Sequence[str]] | None = None,
                      experiment: str = "") -> Allowance:
    """The placebo's breaks and emptied outputs against v0 on the whole fold (once per task, fold, variant).

    Breaks are counted as a staging counts them (protected outputs at v0 that changed and fail, plus agreed
    outputs that stop agreeing). A changed output is judged by verify.reverify when `items` and `peers` are given
    (exactly as a staging judges one, contradiction check and config.REVERIFY included; a critique already made
    of the same request is a cache hit), else by its critique in `placebo_critiques`, which must judge the
    identical value (with config.REVERIFY off it passes, as in a staging). Outputs where either version is an
    Error, and outputs whose judgment failed (a call error), are left out of every count, numerators and
    denominators alike. The mode follows config.BREAK_ALLOWANCE.
    """
    spec_by = {f.name: f for f in task.fields}
    first = task.fields[0].name
    pseudo = Rule(id=config.PLACEBO_RULE_ID, verdict="", archetype="")
    usable = {k: v for k, v in v0_outputs.items()
              if not isinstance(v, Error) and k in placebo_outputs and not isinstance(placebo_outputs[k], Error)}
    classes, agree = pre_classes(task, pseudo, first, usable, critiques, agreement)
    by_id = {i.id: i for i in (items or [])}
    outcomes: list[Outcome] = []
    effect = Effect()
    for key in sorted(usable):
        old, new = usable[key], placebo_outputs[key]
        spec = spec_by[key[1]]
        cls = classes[key]
        changed = _changed(task, key, old, new)
        rv = None
        if changed:
            crit = placebo_critiques.get(key)
            sv = second.get(key) if config.SECOND_ANSWER else None
            if key[0] in by_id and peers is not None:
                rv = verify.reverify(task, by_id[key[0]], spec, old, new, rule=pseudo,
                                     peers=list(peers.get(key[1], ())), second_value=sv, experiment=experiment)
            elif crit is not None and _identical(spec, crit.value, new):
                rv = verify.Reverification(passes=(crit.status == "ok") or not config.REVERIFY, critique=crit,
                                           agrees=verify.agrees_with(task, key[0], spec, new, sv))
            else:
                raise ValueError(f"no judgment of the placebo's changed output {key[0]}::{key[1]}: pass its "
                                 "critique in placebo_critiques, or items and peers")
            if rv.error:
                continue            # a failed judgment counts nowhere, as an Error output counts nowhere
        if is_protected(cls, key, agree):
            effect.protected += 1
        if parsed_filled(old):
            effect.filled_before += 1
        agree_before = (key in agree) if config.SECOND_ANSWER and key in agreement else None
        outcomes.append(classify(key, first, cls, agree_before, old, new, changed, rv))
    tally(effect, outcomes, first, None)
    mode = "zero" if config.BREAK_ALLOWANCE == "zero" else "placebo"
    return Allowance(task=task.name, fold=str(fold), variant=variant, protected_v0=effect.protected,
                     breaks_v0=effect.broke + effect.side_broke + effect.vetoed, filled_v0=effect.filled_before,
                     emptied_v0=effect.other_emptied, mode=mode)


# --------------------------------------------------------------------------- staging

def _record(o: Outcome, *, rule: Rule, members: Mapping[Key, Critique], run_id: str, round: int,
            base: PromptVersion, staged: PromptVersion, field: str, call_ids: Sequence[str], condition: str,
            fold: str) -> Decision:
    d = Decision(run_id=run_id, round=round, rule_id=rule.id, base_version=base.id, staged_version=staged.id,
                 field=o.key[1], item_id=o.key[0], pre_class=o.cls, old_value=o.old, new_value=o.new,
                 transition=o.transition, staged_field=field, agree_before=o.agree_before,
                 agree_after=(o.rv.agrees if o.rv is not None else None), call_ids=list(call_ids),
                 strict_break=o.strict_break, condition=condition, fold=str(fold), variant=base.variant,
                 contradiction=(o.rv.contradiction if o.rv is not None else ""))
    if o.cls == "FLAG":
        m = members.get(o.key)
        if m is not None:
            d.target_verdict, d.target_quote = m.verdict, m.quote
            d.target_found_in_window, d.target_found_in_input = m.found_in_window, m.found_in_input
            d.target_witness = m.witness
        else:
            d.target_verdict, d.target_witness = rule.verdict, f"matches the rule's pattern {rule.pattern}"
    if o.rv is not None:
        c = o.rv.critique
        if o.rv.contradicted:
            d.new_verdict, d.new_status = "contradicted", "fault"
            d.new_witness = "a second window of the input states a different value"
            if c is not None:
                d.new_quote = c.quote
        elif c is not None:
            d.new_verdict, d.new_status, d.new_quote, d.new_witness = c.verdict, c.status, c.quote, c.witness
        elif o.rv.pattern_matched:
            d.new_verdict, d.new_status, d.new_witness = rule.verdict, "fault", "matches the rule's pattern"
        elif o.rv.error:
            d.new_status = "error"
        else:
            d.new_status = "ok" if o.rv.passes else ""
        d.call_ids += [cid for cid in o.rv.call_ids if cid not in d.call_ids]
    if o.error and not d.new_status:
        d.new_status = "error"
    return d


def stage(task: Task, history, rule: Rule, field: str, *, items: Sequence[Item], outputs: Outputs,
          critiques: Mapping[Key, Critique], agreement: Mapping[Key, str], second: Outputs,
          peers: Mapping[str, Sequence[str]], allowance: Allowance, fold_seed: int, run_id: str, round: int,
          emptied_since_v0: int, filled_in_v0: int, experiment: str = "", v0_outputs: Outputs | None = None,
          condition: str = "", fold: str = "") -> StageResult:
    """Stage `rule` in `field` on top of history.head and decide (history is a prompts.PromptHistory).

    `outputs`, `critiques` and `agreement` describe the head version on the fold `items`; `second` is the fixed
    second read; `peers` maps each field to the critic's peer values. `emptied_since_v0` counts the outputs of
    `field` filled in v0 and empty at the head, `filled_in_v0` the outputs of `field` filled in v0. When
    `v0_outputs` is given, K7's count at b' is exact; otherwise it is the head's count plus this staging's
    emptied outputs (an upper bound). Neither `outputs` nor the history's head change here: a kept staging is
    applied with commit(). A candidate that history.blocked() names a reason for raises ValueError (from
    history.stage), so the caller asks blocked() first.
    """
    base = history.head
    by_id = {i.id: i for i in items}
    fold_ids = set(by_id)
    order = {i.id: n for n, i in enumerate(items)}
    base_outputs: Outputs = {k: v for k, v in outputs.items() if k[0] in fold_ids}
    refreshed, stale = refresh_stale(rule, field, base_outputs, task)
    classes, agree = pre_classes(task, refreshed, field, base_outputs, critiques, agreement)
    kind = verdicts.kind_of(rule.verdict) if rule.verdict in verdicts.KIND_OF else None
    members = {m.key: m for m in _members_in(refreshed, field)}
    person = rule.source == "person" and not any(m.field == field for m in rule.members)
    transfer = bool(config.ARCHETYPE_SCOPE and not members and field in rule.fields
                    and not any(m.field == field for m in rule.members))
    memberless = transfer or person      # no FLAG output of its own: the fix rate is undefined
    deferred = not members and not memberless
    # a deferred field is not staged at all (its instruction may not even render without members)
    staged = base if deferred else history.stage(refreshed, field, base)
    if not deferred and field in refreshed.instructions:
        rule.instructions[field] = refreshed.instructions[field]
    flag = sorted(k for k, c in classes.items() if c == "FLAG")

    effect = Effect(stale=stale)
    for key, cls in classes.items():
        if key[1] == field and cls == "FLAG":
            effect.flag += 1
        if key[1] == field and cls == "ACC":
            effect.accepted += 1
        if is_protected(cls, key, agree):
            effect.protected += 1
        if cls not in ("FLAG", "ERROR") and parsed_filled(base_outputs[key]):
            effect.filled_before += 1

    result = StageResult(rule_id=rule.id, field=field, base=base, staged=staged, effect=effect, rule=refreshed,
                         transferred=transfer, emptied_since_v0=emptied_since_v0)
    seen: dict[Key, Outcome] = {}
    task_ids: dict[str, list[str]] = {}
    reverified: dict[Key, verify.Reverification] = {}
    field_pos = {f.name: n for n, f in enumerate(task.fields)}
    # the pattern detects f's fault; it never judges a side effect in another field
    side_rule = dataclasses.replace(refreshed, pattern="")

    def agree_before(key: Key) -> bool | None:
        return (key in agree) if config.SECOND_ANSWER and key in agreement else None

    def judge(keys: Sequence[Key], new_outputs: Outputs) -> list[Outcome]:
        """Re-verify the changed outputs among `keys` (critic calls grouped by field and state) and classify."""
        changed: dict[Key, bool] = {}
        for key in keys:
            old, new = base_outputs[key], new_outputs[key]
            changed[key] = _changed(task, key, old, new)
        todo = [k for k in keys if changed[k] and k not in reverified and not isinstance(new_outputs[k], Error)]
        # grouped as a round critique groups them (field order, filled before empty, item order)
        todo.sort(key=lambda k: (field_pos.get(k[1], 0), is_empty(new_outputs[k]), order.get(k[0], 0)))
        for key in todo:
            item = by_id[key[0]]
            sv = second.get(key) if config.SECOND_ANSWER else None
            reverified[key] = verify.reverify(task, item, task.field(key[1]), base_outputs[key], new_outputs[key],
                                              rule=refreshed if key[1] == field else side_rule,
                                              peers=list(peers.get(key[1], ())), second_value=sv,
                                              experiment=experiment)
        out = []
        for key in keys:
            o = classify(key, field, classes[key], agree_before(key), base_outputs[key], new_outputs[key],
                         changed[key], reverified.get(key) if changed[key] else None)
            seen[key] = o
            out.append(o)
        return out

    def finish(decided_by: str, kept: bool, strict_kept: bool, strict_by: str, check_map: dict[str, bool],
               stopped_at: str) -> StageResult:
        result.kept, result.decided_by = kept, decided_by
        result.strict_kept, result.strict_decided_by = strict_kept, strict_by
        result.checks, result.stopped_at = check_map, stopped_at
        recs: list[Decision] = []
        for key in sorted(set(flag) | {k for k, o in seen.items() if o.changed or o.error},
                          key=lambda k: (order.get(k[0], 0), k[1])):
            o = seen.get(key)
            not_run = o is None
            if not_run:        # a FLAG output the staging never re-ran: it stays as it is at the base
                o = Outcome(key=key, cls=classes[key], agree_before=agree_before(key), old=base_outputs[key],
                            new=base_outputs[key], changed=False, rv=None, transition="unfixed")
            d = _record(o, rule=refreshed, members=members, run_id=run_id, round=round, base=base, staged=staged,
                        field=field, call_ids=task_ids.get(key[0], []), condition=condition, fold=fold)
            if not_run:
                d.new_status = "not_run"
            d.kept, d.decided_by = kept, decided_by
            d.strict_kept, d.strict_decided_by = strict_kept, strict_by
            recs.append(d)
        result.decisions = recs
        result.critiques = {k: rv.critique for k, rv in reverified.items() if rv.critique is not None}
        # An output the staging calls unchanged is never judged again; when its text differs from the base, the
        # base judgment (if it judged the base value) is carried to the new text, so after a commit the output
        # keeps its class for the rest of the round instead of turning WEAK (pre_classes needs identity).
        result.carried = {}
        for key, o in seen.items():
            crit = critiques.get(key)
            spec = task.field(key[1])
            if (crit is not None and not o.changed and not isinstance(o.new, Error)
                    and not _identical(spec, o.old, o.new) and _identical(spec, crit.value, o.old)):
                result.carried[key] = dataclasses.replace(crit, value=o.new)
        result.errors = {k: o.error for k, o in seen.items() if o.error}
        ids: list[str] = []
        for item_ids in task_ids.values():
            ids += item_ids
        for rv in reverified.values():
            ids += rv.call_ids
        result.call_ids = list(dict.fromkeys(ids))
        if staged is not base:
            staged.effect = effect
            staged.checks = dict(check_map)
        outcome = {"effect": dataclasses.asdict(effect), "kept": kept, "decided_by": decided_by,
                   "strict_kept": strict_kept, "strict_decided_by": strict_by, "staged_version": staged.id,
                   "base_version": base.id, "round": round, "deferred": result.deferred}
        rule.outcome[field] = outcome
        refreshed.outcome[field] = outcome
        if kept:
            rule.status = refreshed.status = "kept"
        elif rule.status != "kept":
            rule.status = refreshed.status = "deferred" if result.deferred else "refused"
        if not kept and not result.deferred:
            history.refuse(refreshed, field, decided_by, staged)   # "errors" is not final there
            result.recorded_refusal = True
            rule.status = refreshed.status if rule.status != "kept" else rule.status
        return result

    def decide(check_map: dict[str, bool], strict_map: dict[str, bool]) -> tuple[bool, str, bool, str]:
        def first_fail(m: dict[str, bool]) -> str:
            if not m["errors"]:
                return "errors"
            return next((n for n in KEEP_CHECKS if not m[n]), "kept")
        real_by, strict_by = first_fail(check_map), first_fail(strict_map)
        if allowance.mode == "zero":
            real_by = strict_by
        return real_by == "kept", real_by, strict_by == "kept", strict_by

    k_args = dict(kind=kind, filled_in_v0=filled_in_v0, transfer=memberless, person=person)
    strict_allow = zero_allowance(allowance)

    def evaluated(m: dict[str, bool], upto: str) -> dict[str, bool]:
        """The checks evaluated before an early stop (in KEEP_CHECKS order, up to and including `upto`)."""
        names = KEEP_CHECKS[:KEEP_CHECKS.index(upto) + 1]
        return {n: m[n] for n in names}

    # 1. no member left in the field: deferred to a later round. It refuses nothing, so it writes no decision
    # record (the outputs its pattern still matches would read as K1 refusals).
    if deferred:
        result.deferred = True
        m = checks(effect, refreshed, field, allowance, emptied_since_v0=emptied_since_v0, **k_args)
        res = finish("recurrence", False, False, "recurrence", evaluated(m, "recurrence"), "pre_checks")
        res.decisions = []
        return res

    # 2. K1 and K2 need no call
    pre = checks(effect, refreshed, field, allowance, emptied_since_v0=emptied_since_v0, **k_args)
    if not (pre["recurrence"] and pre["non_vacuous"]):
        by = "recurrence" if not pre["recurrence"] else "non_vacuous"
        return finish(by, False, False, by, evaluated(pre, by), "pre_checks")

    per_field = task.layout == "per_field"
    run_fields = [field] if per_field else None
    new_outputs: Outputs = {}

    def run(item_list: Sequence[Item]) -> None:
        todo = [i for i in item_list if i.id not in task_ids]
        if not todo:
            return
        got, ids = run_version(task, staged, todo, fields=run_fields, experiment=experiment)
        new_outputs.update(got)
        for i in todo:
            task_ids[i.id] = ids.get(i.id, [])
        if per_field:
            for i in todo:
                for f in task.fields:
                    if f.name != field and (i.id, f.name) in base_outputs:
                        new_outputs[(i.id, f.name)] = base_outputs[(i.id, f.name)]

    def stop_for_errors(keys: Sequence[Key]) -> StageResult:
        """Failed task calls: record what was seen (changed outputs are not re-verified) and refuse."""
        for k in keys:
            if k in seen:
                continue
            old, new = base_outputs[k], new_outputs[k]
            o = Outcome(key=k, cls=classes[k], agree_before=agree_before(k), old=old, new=new,
                        changed=_changed(task, k, old, new), rv=None)
            if isinstance(new, Error):
                o.transition = "error"
                o.error = "" if isinstance(old, Error) else str(new)
            else:
                o.transition = "changed" if o.changed else ("unfixed" if o.cls == "FLAG" else "unchanged")
            seen[k] = o
        effect.errors = sum(1 for o in seen.values() if o.error)
        result.outputs = dict(new_outputs)
        return finish("errors", False, False, "errors", {"errors": False}, "errors")

    # 3. K3: the discriminative sample (early exit)
    strict_sample = 0
    if config.DISC_TEST:
        targets, controls = sample_keys(classes, agree, field, fold_seed)
        result.targets, result.controls = targets, controls
        sample_ids = {k[0] for k in targets + controls}
        run([i for i in items if i.id in sample_ids])
        sample_keys_all = sorted((k for k in base_outputs if k[0] in sample_ids and (k[1] == field or not per_field)),
                                 key=lambda k: (order[k[0]], k[1]))
        if any(isinstance(new_outputs[k], Error) and not isinstance(base_outputs[k], Error) for k in sample_keys_all):
            return stop_for_errors(sample_keys_all)
        outs = {o.key: o for o in judge(sample_keys_all, new_outputs)}
        effect.sample_targets = len(targets)
        effect.sample_changed = sum(1 for k in targets if outs[k].changed and outs[k].transition != "error")
        effect.sample_controls = len(controls)
        effect.sample_control_breaks = sum(1 for k in controls
                                           if outs[k].transition in ("broke", "side_broke") or outs[k].veto)
        strict_sample = sum(1 for k in controls if outs[k].changed and outs[k].transition != "error")
        result.strict_sample_breaks = strict_sample
        sample_errors = sum(1 for o in outs.values() if o.error)
        if sample_errors:
            effect.errors = sample_errors
            return finish("errors", False, False, "errors", {"errors": False}, "errors")
        m = checks(effect, refreshed, field, allowance, emptied_since_v0=emptied_since_v0, **k_args)
        sm = checks(strict_effect(effect, strict_sample), refreshed, field, strict_allow,
                    emptied_since_v0=emptied_since_v0, **k_args)
        use = sm if allowance.mode == "zero" else m
        if not use["disc_test"]:
            return finish("disc_test", False, False, "disc_test", evaluated(use, "disc_test"), "sample")

    # 4. the whole fold under b'
    run(items)
    fold_keys = sorted(base_outputs, key=lambda k: (order[k[0]], k[1]))
    if any(isinstance(new_outputs[k], Error) and not isinstance(base_outputs[k], Error) for k in fold_keys):
        return stop_for_errors(fold_keys)
    outcomes = judge(fold_keys, new_outputs)
    fresh = Effect(flag=effect.flag, accepted=effect.accepted, protected=effect.protected,
                   filled_before=effect.filled_before, stale=effect.stale,
                   sample_targets=effect.sample_targets, sample_changed=effect.sample_changed,
                   sample_controls=effect.sample_controls, sample_control_breaks=effect.sample_control_breaks)
    tally(fresh, outcomes, field, kind)
    for f in dataclasses.fields(Effect):
        setattr(effect, f.name, getattr(fresh, f.name))
    result.outputs = dict(new_outputs)

    # 5. K7's count at b'
    if v0_outputs is not None:
        emptied_now = sum(1 for k, v in v0_outputs.items()
                          if k[1] == field and k[0] in fold_ids and parsed_filled(v) and k in new_outputs
                          and not isinstance(new_outputs[k], Error) and is_empty(new_outputs[k]))
    else:
        emptied_now = emptied_since_v0 + effect.emptied
    result.emptied_since_v0 = emptied_now

    # 6. K4 to K9, and the strict counterfactual
    m = checks(effect, refreshed, field, allowance, emptied_since_v0=emptied_now, **k_args)
    sm = checks(strict_effect(effect, strict_sample), refreshed, field, strict_allow,
                emptied_since_v0=emptied_now, **k_args)
    kept, by, strict_kept, strict_by = decide(m, sm)
    return finish(by, kept, strict_kept, strict_by, sm if allowance.mode == "zero" else m, "")


# --------------------------------------------------------------------------- commit and follow-ups

def commit(history, result: StageResult) -> PromptVersion:
    """Append a kept staging to the history; its outputs become current (see next_outputs)."""
    if not result.kept:
        raise ValueError(f"rule {result.rule_id} in {result.field} was not kept ({result.decided_by}); "
                         "only a kept staging is committed")
    version = history.commit(result.staged)
    return version if version is not None else result.staged


def next_outputs(result: StageResult, outputs: Outputs) -> Outputs:
    """The current outputs after a staging: b' outputs when kept, the unchanged base outputs otherwise."""
    if result.kept:
        merged = dict(outputs)
        merged.update(result.outputs)
        return merged
    return outputs


def work_items(result: StageResult, round: int) -> list[WorkItem]:
    """Worklist entries from one staging: a refused correction with its check; for a refused support rule (with
    ACT_ON_SUPPORT off), every FLAG output its re-run emptied, whichever check refused it (it needs emptying,
    which the method may not do; a staging refused for errors gives none, since it may be staged again); for a
    kept rule, every FLAG output it left unfixed (a fault that persists under its own rule). A deferral gives
    none: the field is staged again later."""
    if result.deferred:
        return []
    rule = result.rule
    verdict = rule.verdict if rule is not None else ""
    out: list[WorkItem] = []
    e = result.effect
    if not result.kept:
        detail = (f"fixed {e.fixed}/{e.flag}, breaks {e.broke + e.side_broke}, vetoes {e.vetoed}, "
                  f"emptied {e.emptied}, net {e.net}")
        if result.decided_by == "errors":
            detail = f"{len(result.errors)} staging calls failed; the correction may be staged again"
        out.append(WorkItem(kind="refused", field=result.field, verdict=verdict, rule_id=result.rule_id,
                            check=result.decided_by, round=round, detail=detail))
        kind = verdicts.kind_of(verdict) if verdict in verdicts.KIND_OF else None
        if result.decided_by != "errors" and kind == "support" and not config.ACT_ON_SUPPORT:
            why = "the re-run emptied it; a support rule may not"
            if result.decided_by != "kind":
                why += f" (refused by {result.decided_by})"
            for d in result.decisions:
                if d.pre_class == "FLAG" and parsed_filled(d.old_value) and not _filled(d.new_value) \
                        and not isinstance(d.new_value, Error):
                    out.append(WorkItem(kind="needs_emptying", field=d.field, verdict=verdict, item_id=d.item_id,
                                        rule_id=result.rule_id, check="kind", round=round, detail=why))
    else:
        for d in result.decisions:
            if d.pre_class == "FLAG" and d.transition == "unfixed":
                out.append(WorkItem(kind="persists_under_rule", field=d.field, verdict=verdict, item_id=d.item_id,
                                    rule_id=result.rule_id, check="kept", round=round,
                                    detail="the fault remains under its own rule"))
    return out


__all__ = [
    "Outcome", "StageResult", "binomial_allowance", "binomial_tail", "checks", "classify", "commit", "flag_keys",
    "is_protected", "k3_allowed", "keep", "measure_allowance", "next_outputs", "parsed_filled", "pre_classes",
    "refresh_stale", "run_version", "sample_keys", "stage",
    "strict_effect", "tally", "work_items", "zero_allowance",
]
