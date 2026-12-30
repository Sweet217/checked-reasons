"""Prompt versions and their history.

A PromptHistory is the append-only chain of PromptVersion objects of one (task, variant): v0, then one version per
kept instruction. A staged version b' = b + (rule in field) is built by stage() and joins the chain only through
commit(); a refused candidate is kept apart with the check that refused it. Nothing is ever removed from the chain.

Identity and hashes:

* Version ids are "v1", "v2", ... in order of staging and never reused, so a refused staging keeps its id and the
  chain can skip numbers (v0, v1, v3). The placebo version has id "placebo" and parent "v0"; it is not in any
  chain.
* Rule ids are "<verdict>-<archetype>-NN", NN counting per (verdict, archetype) within the history.
* prompt_sha8 is the first 8 hex characters of the sha256 of the version's system text, a blank line, and the
  variant's user template (prompt_text()); it is the X-Prompt-Version of the version's task calls.
* A block hash is the sha8 of one field's block as rendered in a version (block_text()).

Any version renders from its variant, rules_by_field and instructions alone (task.system_text), so a saved history
reproduces every prompt it held, and load() checks that it does before resuming a run or carrying a final prompt to
new items. When one rule is placed in two fields with different texts, the second text is stored under
types.instruction_key(rule_id, field), which PromptVersion.rules_for reads first.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

from . import config, instruct
from .types import (
    KEEP_CHECK_IDS,
    KEEP_CHECKS,
    Critique,
    Effect,
    Item,
    PromptVersion,
    Rule,
    Task,
    decode_value,
    instruction_key,
    to_jsonable,
)

HISTORY_FORMAT = "checked-reasons/prompt-history/1"
PROMPT_JOIN = "\n\n"     # between the system text and the user template in prompt_text()

# Refusal checks that do not make a candidate final: a failed call refuses a staging for its round only.
NOT_FINAL_CHECKS: frozenset[str] = frozenset({"errors", "deferred"})

# The checks a refusal may name: a keep check (types.KEEP_CHECKS, or its K id) or a deferral.
REFUSAL_CHECKS: frozenset[str] = frozenset(KEEP_CHECKS) | NOT_FINAL_CHECKS

# What a staged version's prompt content is: commit() compares it with the content at staging time.
_SIGNATURE_FIELDS: tuple[str, ...] = ("id", "parent", "rule_id", "field", "rules_by_field", "instructions",
                                      "variant", "instruction", "prompt_sha8", "block_sha8_before",
                                      "block_sha8_after")

_ID_PART = re.compile(r"^[A-Za-z0-9_]+$")


def sha8(text: str) -> str:
    """First 8 hex characters of the sha256 of `text` (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _variant(version: PromptVersion | None) -> str:
    return version.variant if version is not None else "natural"


def prompt_text(task: Task, version: PromptVersion | None) -> str:
    """The whole prompt of a version without any item: its system text, a blank line, the user template."""
    return task.system_text(version) + PROMPT_JOIN + task.prompts[_variant(version)].user


def prompt_sha8(task: Task, version: PromptVersion | None) -> str:
    """The X-Prompt-Version of a version's task calls."""
    return sha8(prompt_text(task, version))


def block_text(task: Task, version: PromptVersion | None, field: str) -> str:
    """One field's block as rendered in a version. Uses the Task's own block() when it has one; otherwise the
    lines from "FIELD: <label> (<name>)" to the next blank line of the system text; otherwise (a prompt without
    such a heading) the field's rendered rules lines."""
    own = getattr(task, "block", None)
    if callable(own):
        return own(version, field)
    spec = task.field(field)
    text = task.system_text(version)
    head = f"FIELD: {spec.label} ({spec.name})"
    start = text.find(head)
    if start >= 0:
        end = text.find("\n\n", start)
        return text[start:] if end < 0 else text[start:end]
    rules = version.rules_for(field) if version is not None else []
    return f"{_variant(version)}:{field}\n" + "".join(f"- ({rid}) {txt}\n" for rid, txt in rules)


def block_sha8(task: Task, version: PromptVersion | None, field: str) -> str:
    return sha8(block_text(task, version, field))


def _check_variant(task: Task, variant: str) -> None:
    if variant not in task.prompts:
        raise ValueError(f"task {task.name} has no {variant!r} prompt (it has {sorted(task.prompts)})")


def v0(task: Task, variant: str = "natural") -> PromptVersion:
    """The starting version of a variant (no rules)."""
    _check_variant(task, variant)
    v = PromptVersion(id="v0", parent=None, round=0, rule_id=None, field=None, rules_by_field={},
                      instructions={}, variant=variant)
    v.prompt_sha8 = prompt_sha8(task, v)
    return v


def placebo(task: Task, variant: str = "natural") -> PromptVersion:
    """v0 plus the spec's placebo sentence as rule config.PLACEBO_RULE_ID in the first field's slot."""
    base = v0(task, variant)
    first = task.fields[0].name
    rid = config.PLACEBO_RULE_ID
    text = " ".join(task.placebo.split())
    if not text:
        raise ValueError(f"task {task.name} has no placebo sentence")
    v = PromptVersion(id="placebo", parent=base.id, round=0, rule_id=rid, field=first,
                      rules_by_field={first: [rid]}, instructions={rid: text}, variant=variant, instruction=text)
    v.block_sha8_before = block_sha8(task, base, first)
    v.block_sha8_after = block_sha8(task, v, first)
    v.prompt_sha8 = prompt_sha8(task, v)
    return v


def prompt_record(task: Task, version: PromptVersion) -> dict[str, Any]:
    """A version as a self-contained prompt file (prompt_v0.json, prompt_final.json): the rendered system text,
    the user template, the hash its task calls carry, and its rules field by field in order of adoption."""
    return {
        "task": task.name,
        "variant": version.variant,
        "version": version.id,
        "prompt_sha8": prompt_sha8(task, version),
        "template_sha256": instruct.template_sha256(),
        "system": task.system_text(version),
        "user_template": task.prompts[version.variant].user,
        "rules": [{"field": f.name, "rule_id": rid, "text": text}
                  for f in task.fields for rid, text in version.rules_for(f.name)],
    }


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.split()) == " ".join(b.split())


def _signature(version: PromptVersion) -> str:
    """The prompt content of a version as one string (see _SIGNATURE_FIELDS)."""
    data = {name: to_jsonable(getattr(version, name)) for name in _SIGNATURE_FIELDS}
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


# --------------------------------------------------------------------------- JSON forms

def _fields_of(cls: type) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def _critique_from_dict(d: Mapping[str, Any]) -> Critique:
    data = {k: v for k, v in d.items() if k in _fields_of(Critique)}
    data["value"] = decode_value(data.get("value", ""))
    return Critique(**data)


def _rule_from_dict(d: Mapping[str, Any]) -> Rule:
    data = {k: v for k, v in d.items() if k in _fields_of(Rule)}
    data["members"] = [_critique_from_dict(m) for m in data.get("members", [])]
    data["instructions"] = dict(data.get("instructions") or {})
    data["fields"] = list(data.get("fields") or [])
    data["outcome"] = {k: dict(v) for k, v in (data.get("outcome") or {}).items()}
    return Rule(**data)


def _version_from_dict(d: Mapping[str, Any]) -> PromptVersion:
    data = {k: v for k, v in d.items() if k in _fields_of(PromptVersion)}
    data["rules_by_field"] = {f: list(ids) for f, ids in (data.get("rules_by_field") or {}).items()}
    data["instructions"] = dict(data.get("instructions") or {})
    data["members"] = [_critique_from_dict(m) for m in data.get("members", [])]
    data["checks"] = dict(data.get("checks") or {})
    effect = data.get("effect")
    if effect is not None:
        data["effect"] = Effect(**{k: v for k, v in effect.items() if k in _fields_of(Effect)})
    return PromptVersion(**data)


# --------------------------------------------------------------------------- the history

class PromptHistory:
    """The version chain of one (task, variant).

    Typical use, one candidate in one field: `if not h.blocked(rule, f): s = h.stage(rule, f)`, re-run and measure
    under `s`, then `h.commit(s)` or `h.refuse(rule, f, check, s)`. stage() raises ValueError for a candidate that
    blocked() names a reason for, so a rule can never enter a field twice and a refused text is never re-staged
    on the same block.
    """

    def __init__(self, task: Task, variant: str = "natural") -> None:
        self.task = task
        self.variant = variant
        self._versions: list[PromptVersion] = [v0(task, variant)]
        # staged, not yet committed or refused: version id -> (version, rule, signature at staging time)
        self._pending: dict[str, tuple[PromptVersion, Rule, str]] = {}
        self._rules: dict[str, Rule] = {}                            # kept rules (snapshot at their last commit)
        self._rule_keys: dict[str, tuple[str, str]] = {}             # rule id -> (verdict, detail)
        self._refusals: list[dict[str, Any]] = []
        self._next_version = 1
        self._rule_counts: dict[tuple[str, str], int] = {}

    # ----------------------------------------------------------------- reading

    @property
    def head(self) -> PromptVersion:
        """The latest committed version."""
        return self._versions[-1]

    @property
    def versions(self) -> list[PromptVersion]:
        """The committed chain, v0 first (a copy of the list)."""
        return list(self._versions)

    @property
    def refused(self) -> list[Rule]:
        """One snapshot per refusal, in order: the rule as it was refused (status "refused", or "deferred" for a
        deferral), with outcome[field]["check"]."""
        return [r["rule"] for r in self._refusals]

    @property
    def refusals(self) -> list[dict[str, Any]]:
        """The refusal records: rule id, field, check, instruction text, base, staged id, block hash, round."""
        return [{k: v for k, v in r.items() if k != "rule"} | {"rule_id": r["rule"].id} for r in self._refusals]

    @property
    def rules(self) -> dict[str, Rule]:
        """The kept rules by id (each a snapshot taken at its last commit)."""
        return dict(self._rules)

    def get(self, version_id: str) -> PromptVersion:
        """A committed version, or a staged one not yet committed or refused."""
        for v in self._versions:
            if v.id == version_id:
                return v
        if version_id in self._pending:
            return self._pending[version_id][0]
        raise KeyError(f"no version {version_id!r} in the history of {self.task.name} ({self.variant})")

    def _is_committed(self, version: PromptVersion) -> bool:
        return any(v.id == version.id for v in self._versions)

    def _known_ids(self) -> set[str]:
        ids = set(self._rule_keys) | set(self._rules) | {r["rule"].id for r in self._refusals}
        for v in self._versions:
            for rids in v.rules_by_field.values():
                ids.update(rids)
        return ids

    def next_rule_id(self, verdict: str, archetype: str) -> str:
        """A new rule id "<verdict>-<archetype>-NN". Every call reserves its id, so the rules proposed in one
        round never share one."""
        for part in (verdict, archetype):
            if not _ID_PART.match(part or ""):
                raise ValueError(f"a rule id part must match {_ID_PART.pattern}: {part!r}")
        key = (verdict, archetype)
        known = self._known_ids() | {config.PLACEBO_RULE_ID}
        n = self._rule_counts.get(key, 0)
        while True:
            n += 1
            rid = f"{verdict}-{archetype}-{n:02d}"
            if rid not in known:
                break
        self._rule_counts[key] = n
        return rid

    def has_instruction(self, field: str, verdict: str, detail: str, version: PromptVersion | None = None) -> bool:
        """True when the field already holds an instruction for (verdict, detail): one per field."""
        v = version or self.head
        want = (verdict, (detail or "").strip())
        return any(self._rule_keys.get(rid) == want for rid in v.rules_by_field.get(field, []))

    def instruction_for(self, rule: Rule, field: str) -> str:
        """The text `rule` would add to `field`: rendered from the templates (instruct.render_instruction), or a
        person's own text. Raises ValueError when the rule cannot be rendered for the field."""
        return instruct.render_instruction(rule, self.task.field(field), self.task)

    def blocked(self, rule: Rule, field: str, base: PromptVersion | None = None) -> str:
        """Why `rule` cannot be staged in `field` on `base` (default head), or "" when it can.

        Reasons: unknown_field, base_not_committed, id_conflict (the id belongs to another rule or is the
        placebo's), unrenderable, duplicate_id (the rule is already in the field), same_verdict_detail (one
        instruction per (verdict, detail) per field), same_text (the field already holds this text), and
        refused_before (the same text was refused in the same field on the same block)."""
        base = base or self.head
        if field not in {f.name for f in self.task.fields}:
            return "unknown_field"
        if not self._is_committed(base):
            return "base_not_committed"
        known = self._rule_keys.get(rule.id)
        if rule.id == config.PLACEBO_RULE_ID or (known is not None and known != (rule.verdict, rule.detail.strip())):
            return "id_conflict"
        try:
            text = self.instruction_for(rule, field)
        except ValueError:
            return "unrenderable"
        if rule.id in base.rules_by_field.get(field, []):
            return "duplicate_id"
        if rule.source != "person" and self.has_instruction(field, rule.verdict, rule.detail, base):
            return "same_verdict_detail"
        if any(_same_text(t, text) for _, t in base.rules_for(field)):
            return "same_text"
        if self._refused_on(field, text, block_sha8(self.task, base, field)):
            return "refused_before"
        return ""

    # ----------------------------------------------------------------- changing

    def stage(self, rule: Rule, field: str, base: PromptVersion | None = None) -> PromptVersion:
        """b' = base (default head) + rule's instruction for `field`, appended to that field's rules slot.
        Not committed. The text is rendered now from the rule's current members and stored in
        rule.instructions[field]. Raises ValueError for a candidate blocked() refuses."""
        base = base or self.head
        reason = self.blocked(rule, field, base)
        if reason:
            raise ValueError(f"cannot stage {rule.id} in {field} on {base.id}: {reason}")
        text = self.instruction_for(rule, field)
        rule.instructions[field] = text
        rules_by_field = {f: list(ids) for f, ids in base.rules_by_field.items()}
        rules_by_field.setdefault(field, []).append(rule.id)
        instructions = dict(base.instructions)
        if rule.id not in instructions:
            instructions[rule.id] = text
        elif not _same_text(instructions[rule.id], text):
            instructions[instruction_key(rule.id, field)] = text
        vid = f"v{self._next_version}"
        self._next_version += 1
        staged = PromptVersion(
            id=vid, parent=base.id, round=rule.round, rule_id=rule.id, field=field, rules_by_field=rules_by_field,
            instructions=instructions, variant=self.variant, instruction=text,
            members=[copy.deepcopy(m) for m in rule.members if m.field == field])
        staged.block_sha8_before = block_sha8(self.task, base, field)
        staged.block_sha8_after = block_sha8(self.task, staged, field)
        staged.prompt_sha8 = prompt_sha8(self.task, staged)
        self._pending[vid] = (staged, rule, _signature(staged))
        self._rule_keys[rule.id] = (rule.verdict, rule.detail.strip())
        if rule.status != "kept":
            rule.status = "staged"
        return staged

    def commit(self, staged: PromptVersion) -> PromptVersion:
        """Append a staged version (its parent must be the head). The caller may set staged.effect,
        staged.checks and staged.members first; the version's prompt content (id, parent, rule, field, rules,
        texts, variant and hashes) must be exactly as staged, whether `staged` is the object stage() returned or
        a copy of it."""
        entry = self._pending.get(staged.id)
        if entry is None:
            raise ValueError(f"{staged.id} is not a staged version of this history")
        _, rule, signature = entry
        if _signature(staged) != signature or prompt_sha8(self.task, staged) != staged.prompt_sha8:
            raise ValueError(f"{staged.id} was changed after staging")
        if staged.parent != self.head.id:
            raise ValueError(f"{staged.id} was staged on {staged.parent}, but the head is now {self.head.id}")
        self._versions.append(staged)
        del self._pending[staged.id]
        rule.status = "kept"
        rule.outcome.setdefault(staged.field or "", {}).update({"kept": True, "version": staged.id})
        if staged.field and staged.field not in rule.fields:
            rule.fields.append(staged.field)
        self._rules[rule.id] = copy.deepcopy(rule)
        return staged

    def refuse(self, rule: Rule, field: str, check: str, staged: PromptVersion | None = None) -> None:
        """Record a refused candidate with its failed check (a KEEP_CHECKS name, a K id such as "K5", or
        "deferred"). `staged`, when given, must be this rule's pending staging in `field` (not committed, not
        refused already). A deferral leaves the rule "deferred", not "refused", and is not final."""
        check = KEEP_CHECK_IDS.get(check, check)
        if not check:
            raise ValueError("a refusal needs the check that refused it")
        if check not in REFUSAL_CHECKS:
            raise ValueError(f"{check!r} is not a keep check (one of {KEEP_CHECKS}) or 'deferred'")
        if staged is not None:
            entry = self._pending.get(staged.id)
            if entry is None:
                state = "committed" if self._is_committed(staged) else "not a pending staging"
                raise ValueError(f"cannot refuse {staged.id}: it is {state} in this history")
            if staged.rule_id != rule.id or staged.field != field:
                raise ValueError(f"{staged.id} stages {staged.rule_id} in {staged.field}, not {rule.id} in {field}")
            base_id, text, block = staged.parent or "", staged.instruction, staged.block_sha8_before
            del self._pending[staged.id]
        else:
            base_id = self.head.id
            try:
                text = self.instruction_for(rule, field)
            except ValueError:
                text = rule.instructions.get(field, "")
            block = block_sha8(self.task, self.head, field)
        outcome = {"kept": False, "check": check, "base": base_id, "staged": staged.id if staged else ""}
        rule.outcome.setdefault(field, {}).update(outcome)
        status = "deferred" if check == "deferred" else "refused"
        if rule.status != "kept":
            rule.status = status
        snapshot = copy.deepcopy(rule)
        snapshot.status = status
        snapshot.outcome = {field: copy.deepcopy(rule.outcome[field])}
        self._refusals.append({"rule": snapshot, "field": field, "check": check, "instruction": text,
                               "base": base_id, "staged": staged.id if staged else "", "block_sha8": block,
                               "round": rule.round})

    def _refused_on(self, field: str, text: str, block: str) -> bool:
        return any(r["field"] == field and r["check"] not in NOT_FINAL_CHECKS and r["block_sha8"] == block
                   and _same_text(r["instruction"], text) for r in self._refusals)

    def was_refused(self, rule: Rule, field: str, base: PromptVersion | None = None) -> bool:
        """True when the same text in the same field on the same block hash was refused before (never re-staged).
        A refusal for a failed call ("errors") is not final."""
        base = base or self.head
        try:
            text = self.instruction_for(rule, field)
        except ValueError:
            return False
        return self._refused_on(field, text, block_sha8(self.task, base, field))

    # ----------------------------------------------------------------- rendering

    def system_text(self, version: PromptVersion | None = None) -> str:
        return self.task.system_text(version or self.head)

    def render(self, item: Item, version: PromptVersion | None = None) -> list[dict]:
        return self.task.render(version or self.head, item)

    # ----------------------------------------------------------------- saving and loading

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": HISTORY_FORMAT,
            "task": self.task.name,
            "variant": self.variant,
            "template_sha256": instruct.template_sha256(),
            "versions": [to_jsonable(v) for v in self._versions],
            "rules": {rid: to_jsonable(r) for rid, r in self._rules.items()},
            "rule_keys": {rid: list(k) for rid, k in self._rule_keys.items()},
            "refusals": [to_jsonable(r) for r in self._refusals],
            "next_version": self._next_version,
            "rule_counts": [[v, a, n] for (v, a), n in sorted(self._rule_counts.items())],
        }

    def save(self, path: Path) -> None:
        """Write the history as JSON (atomically: a temporary file in the same folder, then a rename)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(self.to_dict(), ensure_ascii=False, indent=1)
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data + "\n")
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], task: Task, *, check_templates: bool = True) -> "PromptHistory":
        """Rebuild a history and check it: the chain starts at v0, each version adds exactly one rule to one
        field of its parent and holds a text for every rule it lists, and every version renders to the
        prompt_sha8 it was saved with on this Task. With `check_templates` (the default) the history must also
        have been written with the current templates (instruct.template_sha256()), since a resumed run renders
        its next rules, and compares them with the saved texts, through them."""
        if data.get("format", HISTORY_FORMAT) != HISTORY_FORMAT:
            raise ValueError(f"not a prompt history: format {data.get('format')!r}")
        if data.get("task") not in (None, task.name):
            raise ValueError(f"history of task {data.get('task')!r}, not {task.name!r}")
        saved_templates = data.get("template_sha256")
        if check_templates and saved_templates not in (None, instruct.template_sha256()):
            raise ValueError(f"history written with templates {str(saved_templates)[:12]}, not the current "
                             f"{instruct.template_sha256()[:12]}")
        variant = str(data.get("variant", "natural"))
        h = cls(task, variant)
        versions = [_version_from_dict(v) for v in data.get("versions", [])]
        if not versions or versions[0].id != "v0" or versions[0].parent is not None or versions[0].rules_by_field:
            raise ValueError("a history starts with an empty v0")
        for prev, v in zip(versions, versions[1:]):
            added = {f: ids[len(prev.rules_by_field.get(f, [])):] for f, ids in v.rules_by_field.items()}
            added = {f: ids for f, ids in added.items() if ids}
            kept_prefix = all(v.rules_by_field.get(f, [])[:len(ids)] == ids for f, ids in prev.rules_by_field.items())
            if v.parent != prev.id or not kept_prefix or list(added.items()) != [(v.field, [v.rule_id])]:
                raise ValueError(f"{v.id} does not add exactly one rule to {prev.id}")
        for v in versions:
            if v.variant != variant:
                raise ValueError(f"{v.id} is a {v.variant!r} version in a {variant!r} history")
            missing = [f"{rid} in {f}" for f, ids in v.rules_by_field.items() for rid in ids
                       if rid not in v.instructions and instruction_key(rid, f) not in v.instructions]
            if missing:
                raise ValueError(f"{v.id} lists rules without a text: {', '.join(missing)}")
            got = prompt_sha8(task, v)
            if got != v.prompt_sha8:
                raise ValueError(f"{v.id} renders to {got} on task {task.name}, not to its saved {v.prompt_sha8}: "
                                 "the task's prompt differs from the one this history was written with")
        h._versions = versions
        h._rules = {rid: _rule_from_dict(r) for rid, r in (data.get("rules") or {}).items()}
        h._rule_keys = {rid: (str(k[0]), str(k[1])) for rid, k in (data.get("rule_keys") or {}).items()}
        for rid, r in h._rules.items():
            h._rule_keys.setdefault(rid, (r.verdict, r.detail.strip()))
        h._refusals = []
        for r in data.get("refusals") or []:
            rec = dict(r)
            rec["rule"] = _rule_from_dict(rec["rule"])
            h._refusals.append(rec)
        numbers = [int(v.id[1:]) for v in versions if re.fullmatch(r"v\d+", v.id)]
        numbers += [int(r["staged"][1:]) for r in h._refusals if re.fullmatch(r"v\d+", r.get("staged") or "")]
        h._next_version = max([int(data.get("next_version", 1))] + [n + 1 for n in numbers])
        h._rule_counts = {(str(v), str(a)): int(n) for v, a, n in data.get("rule_counts") or []}
        return h

    @classmethod
    def load(cls, path: Path, task: Task, *, check_templates: bool = True) -> "PromptHistory":
        """Resume a run, or carry a final prompt to new items (checked as from_dict checks it; pass
        check_templates=False only to read the saved prompts of a history written with other templates)."""
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f), task, check_templates=check_templates)


__all__ = [
    "HISTORY_FORMAT", "PROMPT_JOIN", "NOT_FINAL_CHECKS", "REFUSAL_CHECKS", "sha8", "prompt_text", "prompt_sha8",
    "block_text",
    "block_sha8", "v0", "placebo", "prompt_record", "PromptHistory",
]
