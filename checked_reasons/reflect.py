"""REFLECT: a gold-free reflective prompt optimizer, the baseline the checked corrections are compared with.

It follows reflection-based prompt optimizers (textual feedback on a minibatch of failures, an edit of the
prompt, selection of the edit by a score), run locally on the same models, failures and call budget as the
correction loop. One run works on one fold of one Task and one prompt variant, for at most config.REFLECT_ROUNDS
rounds:

1. **Failures.** The outputs of the current prompt that the round's critique pass flagged (status "fault": a
   critic fault or a code verdict), before any check of the reason. Each is shown as an input excerpt (at most
   config.REFLECT_EXCERPT_CHARS characters, cut around the value when the value is found in the input), the
   item's query, the field and the value, under the line "A reviewer marked these outputs wrong:". No verdict,
   quote, note or witness is shown.
2. **Minibatches.** Up to config.REFLECT_MINIBATCHES minibatches of up to config.REFLECT_MINIBATCH_SIZE failures,
   drawn from a shuffle seeded by the fold seed and the round, dealt in turn so that two minibatches never share
   a failure and their sizes differ by at most one.
3. **Feedback and edit.** Per minibatch, one feedback call (role reflect_feedback, up to 3 reasons the
   instructions led to these outputs, config.REFLECT_FEEDBACK_MAX_TOKENS) and one edit call (role reflect_edit,
   the whole system prompt rewritten, config.REFLECT_EDIT_MAX_TOKENS), both on config.REFLECT_MODEL at
   config.EDIT_TEMPERATURE with the fold seed. The user template, which carries the input, is never edited. An
   allowed-values block of more than config.REFLECT_CARRY_VALUES_OVER values is shown to the edit call as one
   marker line and put back by code, unchanged, from the current prompt (never from the spec), so the edit does
   not spend its tokens copying it; the edit may still add its own lines to that field. A rewrite in which a
   carried block does not then stand exactly once is recorded as carry_failed and never run.
4. **Selection, gold-free.** Each candidate runs on an evaluation minibatch: the items of the failures shown,
   plus as many unflagged items, at least config.REFLECT_EVAL_MIN_ITEMS (seeded). Only outputs that changed
   (typed comparison, evidence.same) are judged again by the critic. The score is the critic's ok rate over the
   outputs that have a parsed critique under both prompts. The best candidate replaces the current prompt only
   if it beats it; otherwise the run stops. A candidate whose evaluation had a failed call is not selectable.
5. **Next round.** The items outside the evaluation minibatch are run under the new prompt and their changed
   outputs judged, so the next round's failures are the outputs of the current prompt on the whole fold.

The reflector (the feedback and edit calls) sees the spec's method keys only, as the critic does: the FieldSpecs
and the Task's evidence rule. It never sees a cue word, an expected verdict or gold.

**Budget.** CR's calls on the same fold and variant, per model (budget_from_call_log reads them from the gateway
call log, so CR runs first). Both sides count the same way: a call is one request that reached the gateway and
was answered, and a task request with its single retry at a larger max_tokens after a cut answer is one call. CR's
count is its answered lines in the call log (counted_lines merges a cut answer with its retry), so its cache hits
cost it nothing. Spent counts, in the same way, the calls REFLECT's own requests made after the shared first pass
(the starting prompt's outputs on the fold and their critiques, which the A0 and A1 blocks make with the same
requests before CR runs): an answer the cache holds from another run's call is free and counted in `cached`, and
a request repeated within the run costs one call once (its repeats are counted in `cached` too). A failed call
costs nothing on either side; an answer the client refuses (another model served it, or a fallback) is the one
case counted differently: a line for CR, free for REFLECT, since it is never cached. The calls an earlier attempt
of the same run made are read from the call log under the run's X-Experiment (logged_call_ids) and charged when
the replay takes their answers from the cache, so a run replayed from the cache takes the same decisions. Before
every step the worst case of that step is checked against what is left, so the spent counts never pass the limit:
before a round, its task calls and its feedback and edit calls; before re-judging, the exact critic calls the
changed outputs need (a candidate that does not fit is over_budget). The limit is the budget raised to a
one-round floor (floor_budget: one round of feedback and edit calls and one evaluation minibatch of
config.REFLECT_EVAL_MIN_ITEMS items, every output judged again) when CR spent less; the excess over CR's budget
is reported.

Artifacts in `out_dir` (default config.RUNS_DIR / run_id): prompt_v0.json, prompt_final.json,
reflect_rounds.jsonl (one line per round: failures, minibatches, feedback, candidates, scores, decision) and
reflect.json (the run's summary). `selection=False` with one minibatch is the variant without selection: every
rewrite is accepted (REFLECT-raw).

cr_eval.oracle builds ORACLE on the Reflector class (gold failures, gold selection); this module never reads
gold.
"""
from __future__ import annotations

import difflib
import gzip
import hashlib
import json
import os
import random
import re
import tempfile
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import cache, config, critic, evidence, llm, prompts, verdicts
from .types import (
    BadFormat,
    Critique,
    Error,
    FieldSpec,
    Item,
    Key,
    Outputs,
    Task,
    Value,
    encode_value,
    is_empty,
    key_str,
    to_jsonable,
)

CONDITION = "REFLECT"
CONDITION_RAW = "REFLECT-raw"  # without selection
FEEDBACK_ROLE = "reflect_feedback"
EDIT_ROLE = "reflect_edit"
VALUE_CHARS = 160              # a failure's value is shown up to this many characters
ELLIPSIS = "..."
EDGE_CHARS = 30                # an excerpt edge moves at most this far to reach a space
CALL_LOG_ANSWERED = 200        # call log lines counted as calls: answered by a model

# --------------------------------------------------------------------------- frozen prompt text (F3)

FEEDBACK_SYSTEM = (
    "You improve a prompt that a small language model follows to fill in fields from an input. You are "
    "shown the specification of the fields (the standard the outputs are judged by), the current prompt, and "
    "outputs the model gave under that prompt that are wrong. Explain why the prompt's instructions led to these "
    "outputs. Write about the instructions, not about single inputs. Give at most 3 reasons, one numbered line "
    "each, and nothing else."
)
EDIT_SYSTEM = (
    "You rewrite a prompt that a small language model follows to fill in fields from an input. You are "
    "shown the specification of the fields, the current prompt, and feedback on why its instructions led to "
    "wrong outputs. Rewrite the prompt's instructions so that the model avoids those mistakes. Keep every field, "
    "the output format (the line that asks for JSON and its keys) and the allowed values. A line that holds a "
    "marker such as {marker} stands for a long list of allowed values that is put back unchanged after you "
    "answer: keep that line as it is, where the list belongs. Return the whole rewritten prompt, wrapped in "
    "prompt tags as the current prompt is, and nothing else."
)
LINES: dict[str, str] = {
    "spec": "FIELD SPECIFICATION (the standard the outputs are judged by):",
    "evidence_rule": "EVIDENCE RULE: {rule}",
    "prompt": "CURRENT PROMPT:\n<prompt>\n{system}\n</prompt>",
    "failures": "A reviewer marked these outputs wrong:",
    "failures_gold": "These outputs are wrong; the right value is shown with each:",
    "output": "OUTPUT {n}",
    "input_whole": "INPUT:",
    "input_excerpt": "INPUT (excerpt):",
    "query": "QUERY: {query}",
    "field": "FIELD: {label} ({name})",
    "value": "VALUE: {value}",
    "value_empty": "VALUE: (empty)",
    "gold": "RIGHT VALUE: {value}",
    "ask_feedback": ("Give at most 3 reasons, one numbered line each, why the prompt's instructions led to these "
                     "outputs."),
    "feedback": "FEEDBACK:\n{feedback}",
    "ask_edit": "Return the whole rewritten prompt between <prompt> and </prompt>.",
}
SPEC_LINES: dict[str, str] = {
    "field": "FIELD: {label} ({name})",
    "definition": "DEFINITION: {definition}",
    "allowed_inline": "ALLOWED VALUES: {values}",
    "allowed_header": "ALLOWED VALUES:",
    "allowed_item": "- {value}",
    "allowed_item_described": "- {value}: {description}",
    "empty": "EMPTY: {rule}",
    "empty_default": "It may be empty when the input does not state it.",
    "empty_required": "It may not be empty.",
    "limits": "LIMITS: {limits}",
    "form": "FORM: {form}",
}
MARKER = "<<KEEP ALLOWED VALUES {n}>>"
MARKER_LINE = MARKER + " ({count} allowed values, put back unchanged)"


def prompt_sha256() -> str:
    """Hash of every frozen string of the feedback and edit prompts and of the marker (part of F3)."""
    data = {"feedback_system": FEEDBACK_SYSTEM, "edit_system": EDIT_SYSTEM, "lines": LINES,
            "spec_lines": SPEC_LINES, "marker": MARKER, "marker_line": MARKER_LINE, "value_chars": VALUE_CHARS,
            "ellipsis": ELLIPSIS, "edge_chars": EDGE_CHARS}
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- budgets

@dataclass
class Budget:
    """Calls a baseline may spend, or has spent.

    `critic_calls` are calls to the judge-size model (feedback, edit and re-judging count here) and `task_calls`
    calls to the task model. When `total_calls` is set it is one limit on both together (ORACLE gets CR's total
    call count); the two counts then only report how the spending split.
    """

    critic_calls: int = 0        # calls to the 8b model (feedback, edit and re-judging count here)
    task_calls: int = 0
    total_calls: int | None = None

    @property
    def total(self) -> int:
        return int(self.critic_calls) + int(self.task_calls)


def raise_to_floor(budget: Budget, floor: Budget) -> Budget:
    """The limit a run gets: the budget, each part raised to the floor's."""
    if budget.total_calls is not None or floor.total_calls is not None:
        b = budget.total_calls if budget.total_calls is not None else budget.total
        f = floor.total_calls if floor.total_calls is not None else floor.total
        return Budget(total_calls=max(int(b), int(f)))
    return Budget(critic_calls=max(int(budget.critic_calls), int(floor.critic_calls)),
                  task_calls=max(int(budget.task_calls), int(floor.task_calls)))


def floor_applied(budget: Budget, floor: Budget) -> bool:
    """True when the floor raised some part of the budget."""
    if budget.total_calls is not None or floor.total_calls is not None:
        b = budget.total_calls if budget.total_calls is not None else budget.total
        f = floor.total_calls if floor.total_calls is not None else floor.total
        return int(f) > int(b)
    return floor.critic_calls > budget.critic_calls or floor.task_calls > budget.task_calls


def excess_over(spent: Budget, budget: Budget) -> Budget:
    """What was spent beyond the budget (zero when within it)."""
    if budget.total_calls is not None:
        over = max(0, spent.total - int(budget.total_calls))
        return Budget(total_calls=over)
    return Budget(critic_calls=max(0, spent.critic_calls - int(budget.critic_calls)),
                  task_calls=max(0, spent.task_calls - int(budget.task_calls)))


def calls_per_item(task: Task) -> int:
    """Task calls one item costs: one in the joint layout, one per field in the per_field layout."""
    return len(task.fields) if task.layout == "per_field" else 1


def judged_fields(task: Task) -> int:
    """Fields the critic judges (a field settled by code only never costs a critic call)."""
    return sum(1 for f in task.fields if f.settled_by != "code")


def floor_budget(task: Task, n_items: int, *, minibatches: int | None = None, selection: bool = True) -> Budget:
    """One round: a feedback and an edit call per minibatch, and one evaluation minibatch of
    config.REFLECT_EVAL_MIN_ITEMS items (or the whole fold when smaller) for every candidate, with every one of
    its outputs judged again in the worst case. Without selection, the feedback and edit calls only."""
    mb = config.REFLECT_MINIBATCHES if minibatches is None else int(minibatches)
    if not selection:
        return Budget(critic_calls=2 * mb, task_calls=0)
    n = min(int(config.REFLECT_EVAL_MIN_ITEMS), int(n_items))
    return Budget(critic_calls=2 * mb + mb * n * judged_fields(task), task_calls=mb * n * calls_per_item(task))


def _experiment_matches(experiment: Any, prefix: str) -> bool:
    return isinstance(experiment, str) and (experiment == prefix or experiment.startswith(prefix + "/"))


def _open_log(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _log_path(path: Path | str | None) -> Path | None:
    """The call log (default config.CALL_LOG), or the same path with ".gz" when only the archived log exists."""
    p = Path(path) if path is not None else Path(config.CALL_LOG)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    return gz if p.suffix != ".gz" and gz.exists() else None


def _max_tokens(rec: Mapping[str, Any]) -> int | None:
    params = rec.get("params")
    v = params.get("max_tokens") if isinstance(params, dict) else None
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def slim_line(rec: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a call-log line that counted_lines and logged_call_ids read (the messages and the answer
    are left out, so a run's lines can be held in memory)."""
    out = {k: rec.get(k) for k in ("experiment", "status", "requested", "served", "prompt_id", "finish_reason",
                                   "messages_sha256", "call_id")}
    out["max_tokens"] = _max_tokens(rec)
    return out


def counted_lines(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """The call-log lines of one run that count as calls: answered by a model (status 200), and a task answer cut
    at max_tokens left out when the run's lines also hold its retry (the same messages to the same model at
    config.LENGTH_RETRY_FACTOR times that max_tokens), since the client makes the retry as part of the same
    request and REFLECT charges the two as one call. Records are call-log lines or slim_line() of them."""
    answered = [r for r in records if r.get("status") == CALL_LOG_ANSWERED]

    def sig(r: Mapping[str, Any], max_tokens: int | None) -> tuple:
        return (r.get("messages_sha256"), r.get("requested") or r.get("served"), max_tokens)

    def mt(r: Mapping[str, Any]) -> int | None:
        return r["max_tokens"] if "max_tokens" in r else _max_tokens(r)

    held = {sig(r, mt(r)) for r in answered if r.get("messages_sha256") and mt(r) is not None}
    out = []
    for r in answered:
        if (r.get("finish_reason") == "length" and r.get("prompt_id") in llm.LENGTH_RETRY_ROLES
                and r.get("messages_sha256") and mt(r) is not None
                and sig(r, int(mt(r) * config.LENGTH_RETRY_FACTOR)) in held):
            continue
        out.append(r)
    return out


def _run_lines(prefix: str, p: Path) -> list[dict[str, Any]]:
    """slim_line() of every line under `prefix` (X-Experiment equal to it or under it); torn lines skipped."""
    out = []
    with _open_log(p) as fh:
        for line in fh:
            if prefix not in line:
                continue
            line = line.strip()
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and _experiment_matches(rec.get("experiment"), prefix):
                out.append(slim_line(rec))
    return out


def budget_from_call_log(prefix: str, path: Path | str | None = None, *, task_model: str | None = None) -> Budget:
    """CR's calls on one fold and variant, read from the gateway call log (default config.CALL_LOG, or the same
    path with ".gz" when only the archived log exists).

    Counted: lines whose X-Experiment equals `prefix` or starts with `prefix + "/"` and that a model answered
    (status 200), a cut task answer and its retry as one (counted_lines), split by the requested model: the task
    model's (default config.TASK_MODEL) are task calls, every other model's are critic calls. Calls the client
    answered from its cache never reach the gateway, so they are not in the log and cost the run nothing, as a
    REFLECT run's answers from another run's calls cost it nothing. Lines that are not JSON (a torn last line) are
    skipped."""
    if not prefix:
        raise ValueError("an X-Experiment prefix is required")
    p = _log_path(path)
    if p is None:
        raise FileNotFoundError(f"no call log at {Path(path) if path is not None else Path(config.CALL_LOG)}")
    model = task_model or config.TASK_MODEL
    task_calls = other = 0
    for rec in counted_lines(_run_lines(prefix, p)):
        requested = rec.get("requested") or rec.get("served") or ""
        if requested == model:
            task_calls += 1
        else:
            other += 1
    return Budget(critic_calls=other, task_calls=task_calls)


def logged_call_ids(prefix: str, path: Path | str | None = None) -> set[str]:
    """The gateway call ids of the answered lines (status 200) under `prefix` in the call log (default
    config.CALL_LOG): the calls earlier attempts of a run made. Empty when there is no log."""
    p = _log_path(path)
    if p is None or not prefix:
        return set()
    return {str(r["call_id"]) for r in _run_lines(prefix, p)
            if r.get("status") == CALL_LOG_ANSWERED and r.get("call_id")}


class _Meter:
    """Spent calls against a limit."""

    def __init__(self, limit: Budget) -> None:
        self.limit = limit
        self.spent = Budget()

    def can(self, *, task: int = 0, judge: int = 0) -> bool:
        if self.limit.total_calls is not None:
            return self.spent.total + task + judge <= self.limit.total_calls
        return (self.spent.task_calls + task <= self.limit.task_calls
                and self.spent.critic_calls + judge <= self.limit.critic_calls)

    def charge(self, *, task: int = 0, judge: int = 0) -> None:
        if not self.can(task=task, judge=judge):
            raise _BudgetExhausted(f"{task} task and {judge} critic calls do not fit the limit")
        self.spent.task_calls += task
        self.spent.critic_calls += judge


class _BudgetExhausted(Exception):
    """A step that would pass the limit (the run stops with stop reason "budget")."""


# --------------------------------------------------------------------------- what the reflector is shown

def _one_line(text: str) -> str:
    return " ".join(str(text).split())


def _value_text(value: Value, spec: FieldSpec) -> str:
    if isinstance(value, list):
        return spec.separator.join(str(v) for v in value)
    return str(value)


def show_value(value: Value, spec: FieldSpec) -> str:
    """A value as the reflector reads it: one line, at most VALUE_CHARS characters, as a JSON string."""
    text = _one_line(_value_text(value, spec))
    if len(text) > VALUE_CHARS:
        text = text[:VALUE_CHARS - len(ELLIPSIS)].rstrip() + ELLIPSIS
    return json.dumps(text, ensure_ascii=False)


def excerpt(text: str, value: Value, spec: FieldSpec, cap: int | None = None) -> str:
    """At most `cap` characters (default config.REFLECT_EXCERPT_CHARS) of an input, cut verbatim. A text within
    the cap is returned whole. Otherwise, when critic.locate finds the value's first entry in the text, the cut
    holds it with a third of the window before it (else the cut is the start of the text); edges move to a
    space by at most EDGE_CHARS, and a cut edge is marked with ELLIPSIS; the marks count toward the cap."""
    cap = int(config.REFLECT_EXCERPT_CHARS if cap is None else cap)
    if len(text) <= cap:
        return text
    room = max(1, cap - 2 * len(ELLIPSIS))
    pos = -1
    if not isinstance(value, (Error, BadFormat)) and not is_empty(value):
        entries = [str(v) for v in value] if isinstance(value, list) else [str(value)]
        if spec.value_type == "list" and not isinstance(value, list):
            entries = evidence.split_list(str(value), spec) or entries
        for entry in entries:
            if entry.strip():
                pos = critic.locate(text, entry, spec)
                if pos >= 0:
                    break
    if pos < 0:
        start = 0
    else:
        start = max(0, min(pos - room // 3, len(text) - room))
    end = min(len(text), start + room)
    if start > 0:
        cut = text.find(" ", start, min(end, start + EDGE_CHARS))
        if cut >= 0 and (pos < 0 or cut < pos):
            start = cut + 1
    if end < len(text):
        cut = text.rfind(" ", max(start, end - EDGE_CHARS), end)
        if cut > start and (pos < 0 or cut > pos):
            end = cut
    piece = text[start:end].strip()
    return (ELLIPSIS if start > 0 else "") + piece + (ELLIPSIS if end < len(text) else "")


def failures(task: Task, critiques: Mapping[Key, Critique], items: Mapping[str, Item], outputs: Outputs) -> list[dict]:
    """The flagged outputs of a round as REFLECT shows them, in item then field order.

    A flagged output is one whose critique has status "fault" (a critic fault or a code verdict, checked or
    not), whose item is in `items` and whose current output is not an Error. Each failure is a dict: item_id,
    field, label, value (encoded), shown (the VALUE line's text), excerpt, whole (the excerpt is the whole input)
    and query. No verdict, quote, note or witness."""
    order = {item_id: n for n, item_id in enumerate(items)}
    field_pos = {f.name: n for n, f in enumerate(task.fields)}
    keys = [k for k, c in critiques.items()
            if c.status == "fault" and k[0] in order and k[1] in field_pos]
    keys.sort(key=lambda k: (order[k[0]], field_pos[k[1]]))
    out: list[dict] = []
    for key in keys:
        value = outputs.get(key, critiques[key].value)
        if isinstance(value, Error):
            continue
        item = items[key[0]]
        spec = task.field(key[1])
        text = task.evidence(item)
        cut = excerpt(text, value, spec)
        out.append({
            "item_id": key[0],
            "field": key[1],
            "label": spec.label,
            "value": encode_value(value),
            "shown": LINES["value_empty"] if is_empty(value) else LINES["value"].format(value=show_value(value, spec)),
            "excerpt": cut,
            "whole": cut == text,
            "query": item.query,
        })
    return out


def minibatches(failures_: Sequence[Any], *, fold_seed: int, round: int, n: int | None = None,
                size: int | None = None) -> list[list[int]]:
    """Indices into `failures_` of the round's minibatches: a shuffle seeded by (fold seed, round), its first
    n * size entries dealt in turn into n minibatches (so they are disjoint and differ in size by at most one),
    each listed in input order; empty minibatches are left out."""
    n = int(config.REFLECT_MINIBATCHES if n is None else n)
    size = int(config.REFLECT_MINIBATCH_SIZE if size is None else size)
    if n <= 0 or size <= 0:
        return []
    order = list(range(len(failures_)))
    random.Random(f"reflect-minibatch:{int(fold_seed)}:{int(round)}").shuffle(order)
    take = order[:n * size]
    return [sorted(take[i::n]) for i in range(n) if take[i::n]]


def _range_text(spec: FieldSpec) -> str:
    if spec.value_type != "number" or spec.number is None:
        return ""
    lo, hi = spec.number.min, spec.number.max
    if lo is not None and hi is not None:
        return f"between {evidence.format_number(lo)} and {evidence.format_number(hi)}"
    if lo is not None:
        return f"at least {evidence.format_number(lo)}"
    if hi is not None:
        return f"at most {evidence.format_number(hi)}"
    return ""


def field_view(spec: FieldSpec) -> str:
    """One field of the spec as the reflector reads it (method keys only)."""
    lines = [SPEC_LINES["field"].format(label=spec.label, name=spec.name),
             SPEC_LINES["definition"].format(definition=_one_line(spec.definition))]
    if spec.choices:
        if any(c.description for c in spec.choices):
            lines.append(SPEC_LINES["allowed_header"])
            for c in spec.choices:
                lines.append(SPEC_LINES["allowed_item_described"].format(value=c.value, description=c.description)
                             if c.description else SPEC_LINES["allowed_item"].format(value=c.value))
        else:
            lines.append(SPEC_LINES["allowed_inline"].format(values="; ".join(spec.choice_values)))
    if spec.empty_allowed:
        lines.append(SPEC_LINES["empty"].format(rule=_one_line(spec.empty_rule or SPEC_LINES["empty_default"])))
    else:
        lines.append(SPEC_LINES["empty"].format(rule=SPEC_LINES["empty_required"]))
    limits: list[str] = []
    if spec.max_words and not spec.closed:
        limits.append(f"at most {spec.max_words} words")
    if spec.value_type == "number" and spec.number is not None and spec.number.integer:
        limits.append("a whole number")
    if _range_text(spec):
        limits.append(_range_text(spec))
    if limits:
        lines.append(SPEC_LINES["limits"].format(limits="; ".join(limits)))
    if spec.format:
        lines.append(SPEC_LINES["form"].format(form=_one_line(spec.format)))
    return "\n".join(lines)


def spec_view(task: Task) -> str:
    """The spec of every field, with the Task's evidence rule."""
    head = [LINES["spec"]]
    if task.evidence_rule:
        head.append(LINES["evidence_rule"].format(rule=_one_line(task.evidence_rule)))
    return "\n\n".join(["\n".join(head)] + [field_view(f) for f in task.fields])


def _failure_block(n: int, f: Mapping[str, Any], *, with_gold: bool) -> str:
    lines = [LINES["output"].format(n=n), LINES["input_whole"] if f.get("whole") else LINES["input_excerpt"],
             str(f["excerpt"])]
    if f.get("query"):
        lines.append(LINES["query"].format(query=_one_line(f["query"])))
    lines.append(LINES["field"].format(label=f["label"], name=f["field"]))
    lines.append(str(f["shown"]))
    if with_gold:
        lines.append(LINES["gold"].format(value=f.get("gold", "")))
    return "\n".join(lines)


def feedback_prompt(task: Task, system: str, batch: Sequence[Mapping[str, Any]], *,
                    with_gold: bool = False) -> tuple[str, str]:
    """(system, user) of one feedback call: the spec, the current prompt (whole), the failures. With
    `with_gold` (ORACLE) each failure also shows its right value under the gold line."""
    shown = "\n\n".join(_failure_block(n, f, with_gold=with_gold) for n, f in enumerate(batch, 1))
    user = "\n\n".join([
        spec_view(task),
        LINES["prompt"].format(system=system),
        LINES["failures_gold"] if with_gold else LINES["failures"],
        shown,
        LINES["ask_feedback"],
    ])
    return FEEDBACK_SYSTEM, user


def edit_prompt(task: Task, system: str, feedback: str) -> tuple[str, str]:
    """(system, user) of one edit call: the spec, the current prompt with its long allowed-values blocks shown
    as marker lines (elide_allowed_values), the feedback."""
    user = "\n\n".join([
        spec_view(task),
        LINES["prompt"].format(system=elide_allowed_values(system)),
        LINES["feedback"].format(feedback=str(feedback).strip()),
        LINES["ask_edit"],
    ])
    return EDIT_SYSTEM.format(marker=MARKER.format(n=1)), user


# --------------------------------------------------------------------------- allowed-values blocks

_ALLOWED_HEAD = re.compile(r"^\s*allowed values\b[^:\n]*:[ \t]*(?P<rest>.*)$", re.I)
_FIELD_HEAD = re.compile(r"^\s*field:\s*(?P<label>.*?)\s*\((?P<name>[A-Za-z][A-Za-z0-9_]*)\)\s*$", re.I)
_DEFINITION = re.compile(r"^\s*definition\s*:", re.I)
_HEADING = re.compile(r"^\s*(?:[A-Z][A-Z0-9 _()/-]*:|RULES FOR\b|\{rules:)")
_MARKER_RE = re.compile(r"<<\s*KEEP\s+ALLOWED\s+VALUES\s+(\d+)\s*>>", re.I)


@dataclass(frozen=True)
class AllowedBlock:
    """One allowed-values block of a prompt: lines [start, end) of the text, its values, and the field whose
    "FIELD: <label> (<name>)" line comes before it (None when no such line does)."""

    start: int
    end: int
    lines: tuple[str, ...]
    values: tuple[str, ...]
    field: str | None
    heading: str

    @property
    def count(self) -> int:
        return len(self.values)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


def _inline_values(rest: str) -> tuple[str, ...]:
    sep = ";" if ";" in rest else ("," if "," in rest else None)
    parts = rest.split(sep) if sep else [rest]
    return tuple(p.strip() for p in parts if p.strip())


def _is_value_line(line: str) -> bool:
    s = line.strip()
    if not s or _HEADING.match(line) or _FIELD_HEAD.match(line) or _MARKER_RE.search(line):
        return False
    if _ALLOWED_HEAD.match(line):                            # another allowed-values heading starts a new block
        return False
    return not (s.endswith(".") and len(s.split()) > 3)      # a sentence ends the list


def allowed_blocks(text: str) -> list[AllowedBlock]:
    """Every allowed-values block of a prompt, in order. A block is a line that starts with "ALLOWED VALUES"
    (any case, any words before the colon). With values after the colon it is that one line (values split on
    ";", else on ","); otherwise it is the heading line and the value lines under it (a leading "- " is not part
    of a value), up to a blank line, a heading line (capital words and a colon, "RULES FOR", a rules slot), a
    "FIELD:" line, another "ALLOWED VALUES" line, a marker line or a sentence (more than 3 words ending with a
    period)."""
    lines = text.split("\n")
    out: list[AllowedBlock] = []
    field_name: str | None = None
    heading = ""
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _FIELD_HEAD.match(line)
        if m:
            field_name, heading = m.group("name"), line
            i += 1
            continue
        a = _ALLOWED_HEAD.match(line)
        if not a:
            i += 1
            continue
        rest = a.group("rest").strip()
        if rest:
            out.append(AllowedBlock(i, i + 1, (line,), _inline_values(rest), field_name, heading))
            i += 1
            continue
        j = i + 1
        values: list[str] = []
        while j < len(lines) and _is_value_line(lines[j]):
            v = lines[j].strip()
            values.append(v[2:].strip() if v.startswith("- ") else v)
            j += 1
        out.append(AllowedBlock(i, j, tuple(lines[i:j]), tuple(values), field_name, heading))
        i = j
    return out


def long_blocks(text: str) -> list[AllowedBlock]:
    """The blocks of more than config.REFLECT_CARRY_VALUES_OVER values: the ones carried by code."""
    return [b for b in allowed_blocks(text) if b.count > int(config.REFLECT_CARRY_VALUES_OVER)]


def elide_allowed_values(text: str) -> str:
    """The prompt as the edit call sees it: the n-th long block replaced by its marker line."""
    blocks = long_blocks(text)
    if not blocks:
        return text
    lines = text.split("\n")
    for n, b in reversed(list(enumerate(blocks, 1))):
        lines[b.start:b.end] = [MARKER_LINE.format(n=n, count=b.count)]
    return "\n".join(lines)


def _same_field(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return a.casefold() == b.casefold()


def _marker_lines(lines: Sequence[str], n: int) -> list[int]:
    return [i for i, line in enumerate(lines) if any(int(k) == n for k in _MARKER_RE.findall(line))]


def _insert_point(lines: Sequence[str], block: AllowedBlock) -> tuple[int, bool]:
    """Where a block goes when the edit kept neither its marker nor a list for its field: after the DEFINITION
    line of the field's section (else right after its FIELD line); at the end, with the FIELD line copied,
    when the edit has no section for the field."""
    if block.field is not None:
        for h, line in enumerate(lines):
            m = _FIELD_HEAD.match(line)
            if m and _same_field(m.group("name"), block.field):
                end = next((j for j in range(h + 1, len(lines)) if _FIELD_HEAD.match(lines[j])), len(lines))
                for j in range(h + 1, end):
                    if _DEFINITION.match(lines[j]):
                        return j + 1, False
                return h + 1, False
    return len(lines), True


_MARKER_NOTE = re.compile(r"\(\s*\d+\s+allowed values, put back unchanged\s*\)", re.I)


def _marker_rest(line: str) -> str:
    """What an edit wrote on a marker line besides the marker (and its note): kept as its own line, unless it is
    only an allowed-values heading or holds no word."""
    rest = _MARKER_NOTE.sub("", _MARKER_RE.sub("", line)).strip()
    head = _ALLOWED_HEAD.match(rest)
    if not re.search(r"\w", rest) or (head and not re.search(r"\w", head.group("rest"))):
        return ""
    return rest


def _put_back(lines: list[str], n: int, block: AllowedBlock) -> list[str]:
    marks = _marker_lines(lines, n)
    if marks:
        first = marks[0]
        rest = _marker_rest(lines[first])
        kept = [line for j, line in enumerate(lines) if j == first or j not in marks]
        first -= sum(1 for j in marks if j < first)
        before = [rest] if rest else []
        lines = kept[:first] + before + list(block.lines) + kept[first + 1:]
        start = first + len(before)
    else:
        same = [b for b in allowed_blocks("\n".join(lines)) if _same_field(b.field, block.field)]
        if same:
            start = same[0].start
            lines = lines[:same[0].start] + list(block.lines) + lines[same[0].end:]
        else:
            pos, at_end = _insert_point(lines, block)
            new = list(block.lines)
            if at_end:
                new = ([""] if lines and lines[-1].strip() else []) + ([block.heading] if block.heading else []) + new
                start = pos + len(new) - len(block.lines)
            else:
                start = pos
            lines = lines[:pos] + new + lines[pos:]
    # The field keeps exactly the carried list: any other allowed-values block of the same field goes.
    others = [b for b in allowed_blocks("\n".join(lines)) if _same_field(b.field, block.field) and b.start != start]
    for b in reversed(others):
        del lines[b.start:b.end]
    return lines


def carry_allowed_values(current_system: str, edited_system: str) -> str:
    """Put back, unchanged, every allowed-values block of the current prompt longer than the carry limit.

    The n-th long block of `current_system` replaces the line holding its marker in `edited_system` (other words
    the edit wrote on that line stay, as their own line before the block); when the marker is gone, it replaces
    the edit's allowed-values block of the same field, and when there is none it is inserted into that field's
    section (after its DEFINITION line). Any other allowed-values block of that field in the edit is removed, so
    the list is always the current prompt's, never one the edit wrote or the spec's. Short blocks are left to
    the edit."""
    blocks = long_blocks(current_system)
    if not blocks:
        return edited_system
    lines = edited_system.split("\n")
    for n, block in enumerate(blocks, 1):
        lines = _put_back(lines, n, block)
    return "\n".join(lines)


def carried(current_system: str, new_system: str) -> bool:
    """Whether every long allowed-values block of the current prompt stands in the new one exactly once, as
    whole lines. A candidate that fails this is not run (status carry_failed), so a lost list is recorded,
    never scored."""
    padded = "\n" + new_system + "\n"
    return all(padded.count("\n" + b.text + "\n") == 1 for b in long_blocks(current_system))


_TAGGED = re.compile(r"<prompt>[ \t]*\r?\n?(.*?)\r?\n?[ \t]*</prompt>", re.S | re.I)
_FENCED = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\r?\n(.*?)\r?\n[ \t]*```", re.S)


def parse_edit(reply: str) -> tuple[str | None, bool]:
    """(the rewritten prompt, whether it was tagged) from an edit reply: the text between the first <prompt> and
    </prompt>; else the inside of the first code fence; else the whole reply. None when nothing is left."""
    text = str(reply).replace("\r\n", "\n")
    m = _TAGGED.search(text)
    tagged = m is not None
    if m:
        text = m.group(1)
    else:
        f = _FENCED.search(text)
        if f:
            text = f.group(1)
    text = "\n".join(line.rstrip() for line in text.strip().split("\n"))
    return (text or None), tagged


def prompt_diff(old: str, new: str) -> dict[str, list[str]]:
    """Lines added and removed by an edit (whitespace inside a line folded), in order."""
    a = [_one_line(x) for x in old.split("\n") if x.strip()]
    b = [_one_line(x) for x in new.split("\n") if x.strip()]
    added: list[str] = []
    removed: list[str] = []
    for d in difflib.ndiff(a, b):
        if d.startswith("+ "):
            added.append(d[2:])
        elif d.startswith("- "):
            removed.append(d[2:])
    return {"added": added, "removed": removed}


def _same_prompt(a: str, b: str) -> bool:
    return _one_line(a) == _one_line(b)


# --------------------------------------------------------------------------- the run

@dataclass
class ReflectResult:
    run_id: str
    rounds: int = 0
    system_final: str = ""
    systems: list[str] = field(default_factory=list)
    spent: Budget = field(default_factory=Budget)
    out_dir: Path | None = None
    condition: str = CONDITION
    task: str = ""
    fold: str = ""
    variant: str = ""
    stop: str = ""                               # why the run ended (see Reflector.run)
    accepted: int = 0                            # rewrites that replaced the current prompt
    budget: Budget = field(default_factory=Budget)   # CR's
    floor: Budget = field(default_factory=Budget)
    limit: Budget = field(default_factory=Budget)
    excess: Budget = field(default_factory=Budget)   # spent beyond CR's budget (only under the floor)
    floor_applied: bool = False
    shared: Budget = field(default_factory=Budget)   # the first pass, shared with CR's run, not charged
    cached: Budget = field(default_factory=Budget)   # later requests answered from the cache and not charged:
    #                                                  another run's calls, or a repeat of a call this run paid for
    prompt_sha8_final: str = ""
    seconds: float = 0.0
    round_records: list[dict] = field(default_factory=list)


@dataclass
class Candidate:
    """One rewrite of a round and what became of it."""

    index: int
    batch: list[str] = field(default_factory=list)       # failure keys shown ("item::field")
    feedback: str = ""
    feedback_call: str = ""
    edit_call: str = ""
    system: str = ""
    prompt_sha8: str = ""
    tagged: bool = False
    status: str = ""          # feedback_failed, edit_failed, edit_empty, carry_failed, unchanged, duplicate,
    #                           errors, over_budget, unscored, scored, accepted_unscored
    score: Fraction | float | None = None
    base: Fraction | float | None = None
    n: int = 0                # outputs (or items) the score is over
    new_outputs: Outputs = field(default_factory=dict)
    new_critiques: dict[Key, Critique] = field(default_factory=dict)
    changed: list[Key] = field(default_factory=list)
    judge_calls: int = 0
    task_calls: int = 0

    def record(self, current: str, old_outputs: Mapping[Key, Value]) -> dict[str, Any]:
        def num(x: Any) -> Any:
            return None if x is None else round(float(x), 6)
        return {
            "index": self.index, "status": self.status, "batch": self.batch, "feedback": self.feedback,
            "feedback_call": self.feedback_call, "edit_call": self.edit_call, "tagged": self.tagged,
            "prompt_sha8": self.prompt_sha8, "system": self.system,
            "diff": prompt_diff(current, self.system) if self.system else {"added": [], "removed": []},
            "score": num(self.score), "base": num(self.base), "n": self.n,
            "task_calls": self.task_calls, "judge_calls": self.judge_calls,
            "changed": [{"key": key_str(k),
                         "old": encode_value(old_outputs[k]) if k in old_outputs else None,
                         "new": encode_value(self.new_outputs[k]),
                         "status": self.new_critiques[k].status if k in self.new_critiques else "",
                         "verdict": self.new_critiques[k].verdict if k in self.new_critiques else ""}
                        for k in self.changed if k in self.new_outputs],
        }


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_jsonable(data), ensure_ascii=False, indent=1, default=str) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(to_jsonable(r), ensure_ascii=False, default=str) + "\n" for r in rows)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class Reflector:
    """One REFLECT run. Subclasses change where failures come from and how candidates are scored (ORACLE).

    Hooks: floor_budget, start, find_failures, plan, evaluate, accept, refresh, min_round. State: `system` (the
    current prompt's system text), `outputs` (its outputs on the fold; items in `stale` still hold the outputs
    of an earlier prompt), `critiques` (of the current outputs), `peers` (from the starting prompt's outputs)."""

    condition = CONDITION
    with_gold = False

    def __init__(self, task: Task, *, items: Sequence[Item], fold: str, fold_seed: int, variant: str,
                 budget: Budget, run_id: str, out_dir: Path | None = None, experiment: str = "",
                 selection: bool = True, minibatches: int | None = None, v0_outputs: Outputs | None = None,
                 v0_critiques: Mapping[Key, Critique] | None = None,
                 peers: Mapping[str, Sequence[str]] | None = None, condition: str | None = None,
                 call_log: Path | str | None = None) -> None:
        if condition:
            self.condition = condition
        elif not selection and type(self).condition == CONDITION:
            self.condition = CONDITION_RAW
        self.task = task
        self.items = list(items)
        if not self.items:
            raise ValueError("a run needs at least one item")
        ids = [it.id for it in self.items]
        if len(set(ids)) != len(ids):
            raise ValueError("item ids repeat in the fold")
        self.by_id = {it.id: it for it in self.items}
        self.fold = str(fold)
        self.fold_seed = int(fold_seed)
        self.variant = variant
        self.run_id = run_id
        self.base = prompts.v0(task, variant)
        self.user_template = task.prompts[variant].user
        self.experiment = experiment or f"{run_id}/{self.condition}/{fold}"
        self.selection = bool(selection)
        if minibatches is None:
            minibatches = config.REFLECT_MINIBATCHES if self.selection else 1
        self.n_batches = int(minibatches)
        if self.n_batches < 1:
            raise ValueError("at least one minibatch per round")
        self.budget = budget
        self.floor = self.floor_budget()
        self.limit = raise_to_floor(budget, self.floor)
        self.meter = _Meter(self.limit)
        self.shared = Budget()
        self.cached = Budget()
        self._accounted: set[str] = set()        # call ids already charged, shared or met in the run
        self._logged: set[str] | None = None     # call ids an earlier attempt of this run made (call log)
        self.call_log = call_log                 # where they are read (default config.CALL_LOG)
        self.out_dir = Path(out_dir) if out_dir is not None else Path(config.RUNS_DIR) / run_id
        self._given_outputs = v0_outputs
        self._given_critiques = v0_critiques
        self._given_peers = peers
        self.cpi = calls_per_item(task)
        self.judged = judged_fields(task)
        self.field_names = [f.name for f in task.fields]
        self.system = ""
        self.outputs: Outputs = {}
        self.critiques: dict[Key, Critique] = {}
        self.peers: dict[str, list[str]] = {}
        self.stale: set[str] = set()
        self.systems: list[str] = []
        self.records: list[dict] = []
        self.accepted = 0
        self.mismatches = 0

    # ----------------------------------------------------------------- helpers

    def sha8_of(self, system: str) -> str:
        """The X-Prompt-Version of a prompt's task calls: as prompts.prompt_sha8 computes it for a version."""
        return prompts.sha8(system + prompts.PROMPT_JOIN + self.user_template)

    def _requests(self, system: str | None, item: Item) -> list[tuple[list[str] | None, list[dict]]]:
        if self.task.layout == "per_field":
            reqs = [([n], self.task.render(self.base, item, [n])) for n in self.field_names]
        else:
            reqs = [(None, self.task.render(self.base, item))]
        if system is None:
            return reqs
        return [(names, [{"role": "system", "content": system}, dict(msgs[-1])]) for names, msgs in reqs]

    def _costs(self, call_id: str, fresh: bool, hit: bool) -> bool:
        """Whether an answer costs a call: it came from a gateway call of this run (`fresh`: the gateway answered
        the request now and the cache kept the answer; or, for an answer taken from the cache (`hit`), an earlier
        attempt of this run made the call, logged under its X-Experiment) that the run has not met before. An
        answer the cache holds from another run's call is free, as CR's cache hits are free in its call-log
        budget. Only cache hits are looked up in the log: a failed or refused call of this attempt may already
        have its line there, and its charge must not depend on when the log is first read."""
        if call_id and call_id in self._accounted:
            return False
        if not fresh and hit and call_id:
            if self._logged is None:
                self._logged = logged_call_ids(self.experiment, self.call_log)
            fresh = call_id in self._logged
        if call_id:
            self._accounted.add(call_id)
        return fresh

    @staticmethod
    def _fresh(meta: Any) -> bool:
        """The gateway answered this request now and the cache kept the answer. A failed call is not kept and
        costs nothing, as CR's count leaves out failed lines; a refused answer (another model served it, or a
        fallback) is not kept either, while CR's count would hold its line."""
        return not meta.cached and bool(meta.request_sha) and meta.request_sha in cache.default_cache()

    def _settle(self, call_id: str, fresh: bool, *, task: bool, charge: bool, hit: bool) -> int:
        """Count one request: shared (not charged), charged, or, when `hit` (answered from the cache) and not
        charged, cached. Returns the calls charged (0 or 1); the caller checked that one fits."""
        if not charge:
            if call_id:
                self._accounted.add(call_id)
            if task:
                self.shared.task_calls += 1
            else:
                self.shared.critic_calls += 1
            return 0
        if self._costs(call_id, fresh, hit):
            return 1
        if hit and task:
            self.cached.task_calls += 1
        elif hit:
            self.cached.critic_calls += 1
        return 0

    @staticmethod
    def _new_call_ids(before: int) -> set[str]:
        """Gateway call ids of the cache entries appended since the cache held `before` entries."""
        store = cache.default_cache()
        out: set[str] = set()
        for key in list(store.keys())[before:]:
            entry = store.entry(key) or {}
            g = (entry.get("response") or {}).get("gateway")
            if isinstance(g, dict) and g.get("call_id"):
                out.add(str(g["call_id"]))
        return out

    def run_prompt(self, system: str | None, items: Sequence[Item], *, charge: bool = True) -> Outputs:
        """Outputs of a prompt (None: the starting prompt, with the same requests as every other pass of it) on
        `items`. A rewritten prompt replaces the system message and keeps the starting prompt's user message (the
        input); in the per_field layout each field's call gets the whole rewritten prompt, since a free rewrite has
        no field blocks to cut. Failed calls give Error values. Each request is checked against the budget as one
        task call before it is sent and charged when it costs a call (_costs); with `charge` false it is counted
        as shared."""
        sha = self.base.prompt_sha8 if system is None else self.sha8_of(system)
        out: Outputs = {}
        for item in items:
            for names, messages in self._requests(system, item):
                if charge and not self.meter.can(task=1):
                    raise _BudgetExhausted("1 task call does not fit the limit")
                raw, meta = llm.chat("task", messages, model=self.task.task_model,
                                     max_tokens=self.task.max_tokens, prompt_version=sha,
                                     experiment=self.experiment)
                if self._settle(meta.call_id, self._fresh(meta), task=True, charge=charge, hit=meta.cached):
                    self.meter.charge(task=1)
                values = self.task.parse(raw, names)
                for n in (names or self.field_names):
                    out[(item.id, n)] = values.get(n, Error("the parsed reply holds no value for this field"))
        return out

    def needs_call(self, key: Key, value: Value) -> bool:
        """Whether judging this output costs a critic call (the same decision critic.critique makes)."""
        if isinstance(value, Error):
            return False
        item = self.by_id[key[0]]
        spec = self.task.field(key[1])
        if critic.code_checks(self.task, item, spec, value) is not None:
            return False
        if spec.settled_by == "code":
            return False
        offered = verdicts.menu_keys(spec, empty=is_empty(value), n_fields=len(self.task.fields))
        return offered != ("ok",)

    def judge(self, outputs: Outputs, keys: Sequence[Key] | None, *, charge: bool = True,
              reserve: int = 0) -> tuple[dict[Key, Critique], int] | None:
        """Critiques of `keys` of `outputs` (all keys when None), Error outputs skipped, and the critic calls
        charged (with `charge` false: the critic requests, counted as shared). With `charge`, None (and no call)
        when the requests needed, each counted as a call, plus `reserve` do not fit the budget."""
        wanted = [k for k in (outputs if keys is None else keys) if k in outputs and k[0] in self.by_id
                  and not isinstance(outputs[k], Error)]
        need = sum(1 for k in wanted if self.needs_call(k, outputs[k]))
        if charge and not self.meter.can(judge=need + reserve):
            return None
        before = len(cache.default_cache())
        crits = critic.critique_outputs(self.task, self.items, outputs, peers=self.peers, keys=wanted,
                                        experiment=self.experiment)
        settled = [c for c in crits.values() if c.settled_by == "critic"]
        if len(settled) != need:
            self.mismatches += 1        # needs_call disagreed with the critic: recorded, tested to stay 0
        fresh = self._new_call_ids(before) if settled else set()
        charged = sum(self._settle(c.call_id, c.call_id in fresh, task=False, charge=charge,
                                   hit=bool(c.call_id) and c.call_id not in fresh and not critic.call_failed(c))
                      for c in settled)
        self.meter.spent.critic_calls += charged
        return crits, (charged if charge else len(settled))

    def eval_order(self, shown: Sequence[Mapping[str, Any]], round: int) -> tuple[list[str], int]:
        """(item ids in the order the evaluation minibatch takes them, the size it asks for). The items of the
        failures shown and the unflagged items (no fault, no Error output), each in a seeded order, are taken
        in turn, then the rest of either, then every other item. Size: the failure items plus as many unflagged
        items, at least config.REFLECT_EVAL_MIN_ITEMS, at most the fold."""
        rng = random.Random(f"reflect-eval:{self.fold_seed}:{int(round)}")
        fold_ids = [it.id for it in self.items]
        failed = list(dict.fromkeys(str(f["item_id"]) for f in shown))
        flagged = {k[0] for k, c in self.critiques.items() if c.status == "fault"}
        errored = {k[0] for k, v in self.outputs.items() if isinstance(v, Error)}
        unflagged = [i for i in fold_ids if i not in flagged and i not in errored and i not in failed]
        rng.shuffle(failed)
        rng.shuffle(unflagged)
        order: list[str] = []
        for a, b in zip(failed, unflagged):
            order += [a, b]
        k = min(len(failed), len(unflagged))
        order += failed[k:] + unflagged[k:]
        order += [i for i in fold_ids if i not in set(order)]
        want = len(failed) + min(len(failed), len(unflagged))
        want = min(len(fold_ids), max(want, int(config.REFLECT_EVAL_MIN_ITEMS)))
        return order, want

    # ----------------------------------------------------------------- hooks

    def floor_budget(self) -> Budget:
        return floor_budget(self.task, len(self.items), minibatches=self.n_batches, selection=self.selection)

    def start(self) -> None:
        """The shared first pass: the starting prompt's outputs and their critiques (not charged)."""
        self.system = self.task.system_text(self.base)
        if self._given_outputs is not None:
            missing = [(it.id, n) for it in self.items for n in self.field_names
                       if (it.id, n) not in self._given_outputs]
            if missing:
                raise ValueError(f"the given starting outputs lack {len(missing)} keys, e.g. {missing[0]}")
            self.outputs = {(it.id, n): self._given_outputs[(it.id, n)] for it in self.items
                            for n in self.field_names}
        else:
            self.outputs = self.run_prompt(None, self.items, charge=False)
        self.peers = ({k: list(v) for k, v in self._given_peers.items()} if self._given_peers is not None
                      else critic.peers_for(self.task, self.outputs))
        if self._given_critiques is not None:
            self.critiques = {k: c for k, c in self._given_critiques.items()
                              if k in self.outputs and not isinstance(self.outputs[k], Error)}
            missing = [k for k in self.outputs if k not in self.critiques and not isinstance(self.outputs[k], Error)]
            if missing:
                got = self.judge(self.outputs, missing, charge=False)
                assert got is not None
                self.critiques.update(got[0])
        else:
            got = self.judge(self.outputs, None, charge=False)
            assert got is not None
            self.critiques = dict(got[0])

    def find_failures(self) -> list[dict]:
        return failures(self.task, self.critiques, self.by_id, self.outputs)

    def min_round(self) -> Budget:
        """What the smallest round needs up front, as plan asks it: one candidate's feedback and edit calls and its
        task calls on the smallest evaluation minibatch. Its re-judging is checked once its changed outputs are
        known (judge), so no critic call is held back for outputs that may never change."""
        if not self.selection:
            return Budget(critic_calls=2, task_calls=0)
        n = min(int(config.REFLECT_EVAL_MIN_ITEMS), len(self.items))
        return Budget(critic_calls=2, task_calls=n * self.cpi)

    def plan(self, round: int, n_cand: int, shown: Sequence[Mapping[str, Any]]) -> list[Item] | None:
        """The evaluation minibatch for `n_cand` candidates, as large as the budget allows up to the size asked
        for, or None when even the smallest does not fit. What must fit is every candidate's task calls on it and
        the feedback and edit calls; the critic calls of the re-judging are checked against what is left when each
        candidate's changed outputs are known (evaluate marks a candidate that does not fit over_budget), so the
        limit is never passed and no critic call is held back for outputs that do not change. Without selection:
        [] when the feedback and edit calls fit."""
        reserve = 2 * n_cand
        if not self.selection:
            return [] if self.meter.can(judge=reserve) else None
        order, want = self.eval_order(shown, round)
        least = min(int(config.REFLECT_EVAL_MIN_ITEMS), len(self.items))
        for n in range(want, least - 1, -1):
            if self.meter.can(task=n_cand * n * self.cpi, judge=reserve):
                picked = set(order[:n])
                return [it for it in self.items if it.id in picked]
        return None

    def evaluate(self, cand: Candidate, eval_items: Sequence[Item]) -> None:
        """Run a candidate on the evaluation minibatch, judge its changed outputs, score it against the current
        prompt on the outputs both have a parsed critique for."""
        before = self.meter.spent.task_calls
        new = self.run_prompt(cand.system, eval_items)
        cand.task_calls = self.meter.spent.task_calls - before
        cand.new_outputs = new
        if any(isinstance(v, Error) for v in new.values()):
            cand.status = "errors"
            return
        changed = [k for k, v in new.items()
                   if k not in self.outputs or isinstance(self.outputs[k], Error)
                   or not evidence.same(self.task.field(k[1]), self.outputs[k], v)]
        cand.changed = changed
        got = self.judge(new, changed)
        if got is None:
            cand.status = "over_budget"
            return
        crits, calls = got
        cand.judge_calls = calls
        cand.new_critiques = crits
        if any(critic.call_failed(c) for c in crits.values()):
            cand.status = "errors"
            return
        ok_new = ok_old = n = 0
        changed_set = set(changed)
        for it in eval_items:
            for name in self.field_names:
                k = (it.id, name)
                old_c = self.critiques.get(k)
                new_c = crits.get(k) if k in changed_set else old_c
                if k not in self.outputs or isinstance(self.outputs[k], Error):
                    continue
                if old_c is None or new_c is None or old_c.status == "unparsed" or new_c.status == "unparsed":
                    continue
                n += 1
                ok_old += old_c.status == "ok"
                ok_new += new_c.status == "ok"
        cand.n = n
        if n == 0:
            cand.status = "unscored"
            return
        cand.score = Fraction(ok_new, n)
        cand.base = Fraction(ok_old, n)
        cand.status = "scored"

    def accept(self, cand: Candidate, eval_items: Sequence[Item]) -> None:
        """Make a candidate the current prompt. Items outside its evaluation minibatch become stale."""
        self.system = cand.system
        ran = {it.id for it in eval_items}
        for k, v in cand.new_outputs.items():
            self.outputs[k] = v
            if k in cand.changed:
                if k in cand.new_critiques:
                    self.critiques[k] = cand.new_critiques[k]
                else:
                    self.critiques.pop(k, None)
        self.stale = {it.id for it in self.items if it.id not in ran}

    def refresh(self) -> bool:
        """Bring the stale items up to the current prompt and judge their changed outputs; False (stop) when
        that and the smallest round do not both fit the budget."""
        if not self.stale:
            return True
        least = self.min_round()
        stale_items = [it for it in self.items if it.id in self.stale]
        if not self.meter.can(task=len(stale_items) * self.cpi + least.task_calls, judge=least.critic_calls):
            return False
        new = self.run_prompt(self.system, stale_items)
        changed = []
        for k, v in new.items():
            if isinstance(v, Error):
                self.outputs[k] = v
                self.critiques.pop(k, None)
            elif k not in self.outputs or isinstance(self.outputs[k], Error) or not evidence.same(
                    self.task.field(k[1]), self.outputs[k], v):
                changed.append(k)
            else:
                self.outputs[k] = v
        got = self.judge(new, changed, reserve=least.critic_calls)
        if got is None:
            return False
        crits, _ = got
        for k in changed:
            self.outputs[k] = new[k]
            if k in crits:
                self.critiques[k] = crits[k]
            else:
                self.critiques.pop(k, None)
        self.stale = set()
        return True

    # ----------------------------------------------------------------- one round

    def _fits_one_judge_call(self) -> None:
        if not self.meter.can(judge=1):
            raise _BudgetExhausted("1 critic call does not fit the limit")

    def propose(self, index: int, batch: Sequence[Mapping[str, Any]]) -> Candidate:
        """One feedback call and one edit call for a minibatch (both checked against the budget by plan)."""
        cand = Candidate(index=index, batch=[key_str((str(f["item_id"]), str(f["field"]))) for f in batch])
        fsys, fuser = feedback_prompt(self.task, self.system, batch, with_gold=self.with_gold)
        self._fits_one_judge_call()
        fb, meta = llm.ask(FEEDBACK_ROLE, fsys, fuser, model=config.REFLECT_MODEL,
                           max_tokens=int(config.REFLECT_FEEDBACK_MAX_TOKENS),
                           temperature=float(config.EDIT_TEMPERATURE), seed=self.fold_seed,
                           experiment=self.experiment)
        if self._settle(meta.call_id, self._fresh(meta), task=False, charge=True, hit=meta.cached):
            self.meter.charge(judge=1)
        cand.feedback_call = meta.call_id
        if isinstance(fb, Error):
            cand.status = "feedback_failed"
            cand.feedback = str(fb)
            return cand
        cand.feedback = fb.strip()
        esys, euser = edit_prompt(self.task, self.system, cand.feedback)
        self._fits_one_judge_call()
        reply, meta = llm.ask(EDIT_ROLE, esys, euser, model=config.REFLECT_MODEL,
                              max_tokens=int(config.REFLECT_EDIT_MAX_TOKENS),
                              temperature=float(config.EDIT_TEMPERATURE), seed=self.fold_seed,
                              experiment=self.experiment)
        if self._settle(meta.call_id, self._fresh(meta), task=False, charge=True, hit=meta.cached):
            self.meter.charge(judge=1)
        cand.edit_call = meta.call_id
        if isinstance(reply, Error):
            cand.status = "edit_failed"
            return cand
        text, cand.tagged = parse_edit(reply)
        if text is None:
            cand.status = "edit_empty"
            return cand
        cand.system = carry_allowed_values(self.system, text)
        cand.prompt_sha8 = self.sha8_of(cand.system)
        if not carried(self.system, cand.system):
            cand.status = "carry_failed"
        elif _same_prompt(cand.system, self.system):
            cand.status = "unchanged"
        return cand

    def round(self, r: int, fails: list[dict]) -> str:
        """One round; returns its decision: accepted, not_better, no_candidate, or budget (no candidate could be
        judged within the budget). Raises _BudgetExhausted when not even one candidate fits."""
        t0 = time.perf_counter()
        batches = minibatches(fails, fold_seed=self.fold_seed, round=r, n=self.n_batches)
        eval_items: list[Item] | None = None
        n_cand = len(batches)
        while n_cand > 0:
            eval_items = self.plan(r, n_cand, [fails[i] for b in batches[:n_cand] for i in b])
            if eval_items is not None:
                break
            n_cand -= 1
        if n_cand == 0 or eval_items is None:
            raise _BudgetExhausted("not even one candidate fits")
        batches = batches[:n_cand]
        current = self.system
        old_outputs = dict(self.outputs)
        cands: list[Candidate] = []
        for k, b in enumerate(batches):
            cand = self.propose(k, [fails[i] for i in b])
            if not cand.status and any(_same_prompt(cand.system, c.system) for c in cands if c.system):
                cand.status = "duplicate"
            cands.append(cand)
        live = [c for c in cands if not c.status]
        decision = "no_candidate"
        chosen: Candidate | None = None
        if live and not self.selection:
            chosen = live[0]
            chosen.status = "accepted_unscored"
            decision = "accepted"
        elif live:
            for c in live:
                self.evaluate(c, eval_items)
            scored = [c for c in live if c.status == "scored"]
            if scored:
                best = max(scored, key=lambda c: (c.score, -c.index))
                if best.score > best.base:
                    chosen = best
                    decision = "accepted"
                else:
                    decision = "not_better"
            elif any(c.status == "over_budget" for c in live):
                decision = "budget"
            else:
                decision = "not_better"
        record = {
            "round": r,
            "failures": [{"item_id": f["item_id"], "field": f["field"], "value": f["value"]} for f in fails],
            "minibatches": [[key_str((str(fails[i]["item_id"]), str(fails[i]["field"]))) for i in b]
                            for b in batches],
            "eval_items": [it.id for it in eval_items],
            "candidates": [c.record(current, old_outputs) for c in cands],
            "decision": decision,
            "chosen": chosen.index if chosen is not None else None,
        }
        if chosen is not None:
            self.accept(chosen, eval_items)
            self.accepted += 1
            self.systems.append(self.system)
        record["spent"] = to_jsonable(self.meter.spent)
        record["seconds"] = round(time.perf_counter() - t0, 3)
        self.records.append(record)
        return decision

    # ----------------------------------------------------------------- the whole run

    def run(self) -> ReflectResult:
        """Rounds until one keeps nothing (stop "not_better" or "no_candidate"), no failure is left
        ("no_failures"), the budget cannot pay for the next round ("budget"), or config.REFLECT_ROUNDS rounds
        ran ("rounds")."""
        t0 = time.perf_counter()
        self.start()
        self.systems = [self.system]
        stop = "rounds"
        rounds = 0
        v0_system = self.system
        for r in range(1, int(config.REFLECT_ROUNDS) + 1):
            try:
                if not self.refresh():
                    stop = "budget"
                    break
                fails = self.find_failures()
                if not fails:
                    stop = "no_failures"
                    break
                decision = self.round(r, fails)
            except _BudgetExhausted:
                stop = "budget"
                break
            rounds += 1
            self._write_rounds()
            if decision != "accepted":
                stop = decision
                break
        result = ReflectResult(
            run_id=self.run_id, rounds=rounds, system_final=self.system, systems=list(self.systems),
            spent=Budget(critic_calls=self.meter.spent.critic_calls, task_calls=self.meter.spent.task_calls),
            out_dir=self.out_dir, condition=self.condition, task=self.task.name, fold=self.fold,
            variant=self.variant, stop=stop, accepted=self.accepted, budget=self.budget, floor=self.floor,
            limit=self.limit, excess=excess_over(self.meter.spent, self.budget),
            floor_applied=floor_applied(self.budget, self.floor), shared=self.shared, cached=self.cached,
            prompt_sha8_final=self.sha8_of(self.system), seconds=round(time.perf_counter() - t0, 3),
            round_records=list(self.records),
        )
        self._write_artifacts(result, v0_system)
        return result

    # ----------------------------------------------------------------- artifacts

    def prompt_file(self, system: str, version: str) -> dict[str, Any]:
        return {"task": self.task.name, "variant": self.variant, "version": version, "condition": self.condition,
                "prompt_sha8": self.sha8_of(system), "system": system, "user_template": self.user_template}

    def _write_rounds(self) -> None:
        _write_jsonl(self.out_dir / "reflect_rounds.jsonl", self.records)

    def _write_artifacts(self, result: ReflectResult, v0_system: str) -> None:
        self._write_rounds()
        _write_json(self.out_dir / "prompt_v0.json", self.prompt_file(v0_system, "v0"))
        accepted = [rec["round"] for rec in self.records if rec["decision"] == "accepted"]
        final_version = f"r{accepted[-1]}" if accepted else "v0"
        _write_json(self.out_dir / "prompt_final.json", self.prompt_file(self.system, final_version))
        summary = {k: v for k, v in to_jsonable(result).items() if k != "round_records"}
        summary["chain"] = [{"prompt_sha8": self.sha8_of(s), "system": s} for s in result.systems]
        summary["experiment"] = self.experiment
        summary["fold_seed"] = self.fold_seed
        summary["selection"] = self.selection
        summary["minibatches"] = self.n_batches
        summary["prompt_sha256"] = prompt_sha256()
        summary["needs_call_mismatches"] = self.mismatches
        summary["settings"] = {n: getattr(config, n) for n in (
            "REFLECT_MODEL", "REFLECT_ROUNDS", "REFLECT_MINIBATCHES", "REFLECT_MINIBATCH_SIZE",
            "REFLECT_EXCERPT_CHARS", "REFLECT_EVAL_MIN_ITEMS", "REFLECT_CARRY_VALUES_OVER",
            "REFLECT_FEEDBACK_MAX_TOKENS", "REFLECT_EDIT_MAX_TOKENS", "EDIT_TEMPERATURE", "CRITIC_MODEL",
            "TASK_MODEL")}
        _write_json(self.out_dir / "reflect.json", summary)


def run_reflect(task: Task, *, items: Sequence[Item], fold: str, fold_seed: int, variant: str, budget: Budget,
                run_id: str, out_dir: Path | None = None, experiment: str = "", selection: bool = True,
                minibatches: int | None = None, v0_outputs: Outputs | None = None,
                v0_critiques: Mapping[Key, Critique] | None = None,
                peers: Mapping[str, Sequence[str]] | None = None, condition: str | None = None,
                call_log: Path | str | None = None) -> ReflectResult:
    """Run REFLECT on one fold within `budget` (raised to the one-round floor) and write its artifacts.

    `selection=False` is REFLECT-raw: every rewrite is accepted, one minibatch (one candidate) per round unless
    `minibatches` says otherwise. `v0_outputs`, `v0_critiques` and `peers` may hand over the shared first pass
    (the starting prompt's outputs on this fold, their critiques and the peers drawn from them); missing parts
    are computed through the cache. `condition` names the run in its artifacts (default "REFLECT", or
    "REFLECT-raw" without selection);
    `experiment` is the X-Experiment of every call (default "<run_id>/<condition>/<fold>", as the loop's);
    `call_log` the gateway call log an earlier attempt's calls are read from (default config.CALL_LOG)."""
    return Reflector(task, items=items, fold=fold, fold_seed=fold_seed, variant=variant, budget=budget,
                     run_id=run_id, out_dir=out_dir, experiment=experiment, selection=selection,
                     minibatches=minibatches, v0_outputs=v0_outputs, v0_critiques=v0_critiques,
                     peers=peers, condition=condition, call_log=call_log).run()


__all__ = [
    "CONDITION", "CONDITION_RAW", "FEEDBACK_ROLE", "EDIT_ROLE", "FEEDBACK_SYSTEM", "EDIT_SYSTEM", "LINES", "SPEC_LINES", "MARKER",
    "MARKER_LINE", "prompt_sha256", "Budget", "raise_to_floor", "floor_applied", "excess_over", "calls_per_item",
    "judged_fields", "floor_budget", "budget_from_call_log", "counted_lines", "slim_line", "logged_call_ids",
    "show_value", "excerpt", "failures", "minibatches",
    "field_view", "spec_view", "feedback_prompt", "edit_prompt", "AllowedBlock", "allowed_blocks", "long_blocks",
    "elide_allowed_values", "carry_allowed_values", "carried", "parse_edit", "prompt_diff", "ReflectResult", "Candidate",
    "Reflector", "run_reflect",
]
