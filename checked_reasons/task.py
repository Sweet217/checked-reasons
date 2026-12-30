"""JSON-defined Tasks: a task is data, never code.

A Task is `tasks/<id>.json` (the spec: fields, definitions, allowed values, empty rules, the starting and planted
prompts with one `{rules:<field>}` slot per field, the placebo sentence) plus `tasks/<id>.parse.json` (its number
format and spelling aliases). Items come from `data/<id>/items.jsonl` (rows of id, split, parts and optional
metadata); named splits come from the study's splits file (config.SPLITS_FILE in the data folder:
`data/splits.json` for v1, `data/splits_v2.json` for v2). No task has code of its own.

Loading rules:

* Only the method keys of a spec are read (SPEC_METHOD_KEYS, FIELD_METHOD_KEYS). The evaluation keys (`planted`,
  with its `cue_words` and `expected_verdict`, `score`, a field's `gold`) are read only by cr_eval, and the free
  text notes (SPEC_NOTE_KEYS) by no code: the parse profile holds what they say.
* A spec field's `settled_by: "code only"` is read as "code"; missing is "critic". Choices given as strings become
  `Choice(value)`. The Task's `null_words` list (it may be empty) is copied onto every field. The profile's
  aliases and number format are copied onto each field (FieldSpec.aliases, FieldSpec.number_format).
* Any path under `reference/` is refused, and an item row with a key that looks like gold is refused.

Rendering: v0 removes each slot line. A version with rules for a field fills that field's slot with

    RULES FOR <label>:
    - (<rule id>) <instruction>

in order of adoption, nowhere else. The placebo version is v0 plus config.PLACEBO_RULE_ID with the spec's placebo
sentence in the first field's slot. The planted variant renders the spec's `prompt_planted` the same way.

Parsing (`JsonTask.parse`) is deterministic: an Error gives Error on every field. The reply's object is the JSON
object it holds (fences removed; the first object that decodes), else an object whose braces were left out
('"answer": "x"'), else key lines (one 'key: value' line per field, every non-empty line naming a field). A call
that asked for one field and got none of these reads the whole reply as that field's value (a one-field reply is
its value). Any other reply gives BadFormat(reply, "reply is not JSON") on every field. Keys match a field by name
or label, with case, spaces, underscores and hyphens folded. Values are cleaned (code fences, surrounding quotes,
an echo of the field's label or definition, null words), labels are snapped onto the declared choices (an
unsnappable label is kept as written, for the code check), numbers are read with the Task's parse profile and
written canonically (BadFormat when the text is not one number), lists are split on the declared separator, and a
span or text over its word limit is BadFormat. A field the reply leaves out is BadFormat too: an empty value is
written as "".
"""
from __future__ import annotations

import copy
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from . import config, evidence
from .types import (
    DEFAULT_NULL_WORDS,
    BadFormat,
    Choice,
    Error,
    FieldSpec,
    Item,
    Key,
    NumberSpec,
    Outputs,
    ParseProfile,
    PromptSpec,
    PromptVersion,
    Value,
)

DEFAULT_EVIDENCE_RULE = (
    "Give only what the input explicitly states for this field: not inferred, not guessed, not merely plausible."
)

SLOT = "{rules:%s}"
RULES_HEADER = "RULES FOR {label}:"
RULE_LINE = "- ({rule_id}) {text}"

SPEC_METHOD_KEYS: tuple[str, ...] = (
    "id", "title", "task_type", "task_sentence", "parts", "evidence_parts", "query_part", "user_template",
    "layout", "null_words", "fields", "placebo", "prompt_base", "prompt_planted", "evidence_rule",
)
FIELD_METHOD_KEYS: tuple[str, ...] = (
    "name", "label", "definition", "value_type", "grounding", "choices", "item_type", "separator", "max_words",
    "number", "aliases", "archetype", "queries", "venture", "empty_allowed", "empty_rule", "format", "settled_by",
    "seed_rules",
)
SPEC_EVALUATION_KEYS: tuple[str, ...] = ("planted", "score")
FIELD_EVALUATION_KEYS: tuple[str, ...] = ("gold",)
SPEC_NOTE_KEYS: tuple[str, ...] = ("aliases_note", "number_note", "labels_note")

# Keys an item row may have. Anything else is refused, and so is any key below that looks like gold, at any depth
# of the row's metadata: the build step must keep every gold value out of the items.
ITEM_ROW_KEYS: tuple[str, ...] = ("id", "split", "parts", "meta")
GOLD_LOOKING_KEYS: frozenset[str] = frozenset({
    "gold", "answer", "answers", "answer_start", "answer_starts", "plausible_answers", "is_impossible",
    "label", "labels", "category", "categories", "intent", "mr", "orig_mr", "fixed", "gt_parse", "ground_truth",
    "reference", "references", "target", "targets", "expected", "truth", "solution", "correct", "score",
})

# A field block starts with this line (the prompt template of every task).
_FIELD_LINE = re.compile(r"^FIELD: (?P<label>.*) \((?P<name>[A-Za-z][A-Za-z0-9_]*)\)$")
_SLOT_LINE = re.compile(r"^\{rules:(?P<name>[A-Za-z][A-Za-z0-9_]*)\}$")
_TEMPLATE_SLOT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FENCE = re.compile(r"^```[A-Za-z0-9_-]*[ \t]*\n?|\n?[ \t]*```[ \t]*$")
_KEY_FOLD = re.compile(r"[\s_\-]+")
_RETURN_LINE = 'Return only JSON on one line with {keys}. Use "" for an empty field.'

# Booleans: a reply of JSON true/false (or the words) maps onto the declared yes/no choices.
_TRUE_WORDS = ("yes", "true")
_FALSE_WORDS = ("no", "false")


# --------------------------------------------------------------------------- paths and the gold firewall

def _under(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def refuse_reference(path: Path | str) -> Path:
    """Return the path, or raise PermissionError when it lies under the reference folder (gold)."""
    p = Path(path)
    for root in {Path(config.REFERENCE_DIR), config.REPO_ROOT / "reference"}:
        if _under(p, root):
            raise PermissionError(f"the method never reads gold: {p} is under {root}")
    return p


def method_keys(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A deep copy of the spec's method keys only (fields reduced to their method keys)."""
    out: dict[str, Any] = {}
    for k in SPEC_METHOD_KEYS:
        if k in spec:
            if k == "fields":
                out[k] = [{fk: copy.deepcopy(f[fk]) for fk in FIELD_METHOD_KEYS if fk in f} for f in spec[k]]
            else:
                out[k] = copy.deepcopy(spec[k])
    return out


def _gold_keys(obj: Any, where: str) -> list[str]:
    found: list[str] = []
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k).casefold() in GOLD_LOOKING_KEYS:
                found.append(f"{where}.{k}")
            found.extend(_gold_keys(v, f"{where}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            found.extend(_gold_keys(v, f"{where}[{i}]"))
    return found


def check_item_row(row: Mapping[str, Any], parts: Sequence[str]) -> None:
    """Refuse a row that is not exactly (id, split, parts[, meta]) with non-empty string parts, an id free of "::",
    and no gold-looking key anywhere in its metadata."""
    if not isinstance(row, Mapping):
        raise ValueError(f"item row is not an object: {row!r}")
    extra = [k for k in row if k not in ITEM_ROW_KEYS]
    if extra:
        raise ValueError(f"item row {row.get('id')!r}: keys not allowed in items: {extra}")
    item_id = row.get("id")
    if not isinstance(item_id, str) or not item_id or "::" in item_id:
        raise ValueError(f"item id must be a non-empty string free of '::': {item_id!r}")
    if not isinstance(row.get("split", ""), str):
        raise ValueError(f"item {item_id}: split must be a string")
    got = row.get("parts")
    if not isinstance(got, Mapping) or set(got) != set(parts):
        raise ValueError(f"item {item_id}: parts must be exactly {list(parts)}, got {list(got or {})}")
    for p in parts:
        if not isinstance(got[p], str) or not got[p].strip():
            raise ValueError(f"item {item_id}: part {p!r} must be a non-empty string")
    bad = _gold_keys(row.get("meta", {}), "meta")
    if bad:
        raise ValueError(f"item {item_id}: gold-looking keys in the item metadata: {bad}")


def check_item_rows(rows: Iterable[Mapping[str, Any]], parts: Sequence[str]) -> int:
    """check_item_row on every row, plus unique ids. Returns the number of rows."""
    seen: set[str] = set()
    n = 0
    for row in rows:
        check_item_row(row, parts)
        if row["id"] in seen:
            raise ValueError(f"duplicate item id {row['id']!r}")
        seen.add(row["id"])
        n += 1
    return n


def _ws(text: str) -> str:
    return " ".join(text.split())


# --------------------------------------------------------------------------- the default prompt

def default_system(task_sentence: str, fields: Sequence[Mapping[str, Any]]) -> str:
    """The starting system prompt every task uses, built from a spec's fields: the task sentence; per field FIELD,
    DEFINITION, ALLOWED VALUES (closed fields; more than 12 values one per line), EMPTY (where given), the rules
    slot, FORMAT (where given); then the reply line naming every key. Used for a spec without `prompt_base`."""
    lines = [task_sentence, ""]
    for f in fields:
        lines.append(f"FIELD: {f['label']} ({f['name']})")
        lines.append(f"DEFINITION: {f['definition']}")
        choices = [c["value"] if isinstance(c, Mapping) else str(c) for c in f.get("choices") or []]
        if choices:
            if len(choices) > 12:
                lines.append("ALLOWED VALUES (one per line):")
                lines.extend(choices)
            else:
                lines.append("ALLOWED VALUES: " + "; ".join(choices))
        if f.get("empty_rule"):
            lines.append(f"EMPTY: {f['empty_rule']}")
        lines.append(SLOT % f["name"])
        if f.get("format"):
            lines.append(f"FORMAT: {f['format']}")
        lines.append("")
    lines.append(_return_line([f["name"] for f in fields]))
    return "\n".join(lines)


def _return_line(names: Sequence[str]) -> str:
    keys = ("the key " if len(names) == 1 else "the keys ") + ", ".join(names)
    return _RETURN_LINE.format(keys=keys)


# --------------------------------------------------------------------------- field specs from spec data

def _choice(c: Any) -> Choice:
    if isinstance(c, Mapping):
        return Choice(value=str(c["value"]), description=str(c.get("description", "") or ""),
                      aliases=tuple(str(a) for a in c.get("aliases", ()) or ()))
    return Choice(value=str(c))


def _settled_by(v: Any) -> str:
    if v is None or v == "":
        return "critic"
    s = str(v).strip().casefold()
    if s in ("code", "code only"):
        return "code"
    if s == "critic":
        return "critic"
    raise ValueError(f"settled_by must be 'critic', 'code' or 'code only', not {v!r}")


def field_spec(f: Mapping[str, Any], *, null_words: Sequence[str], profile: ParseProfile) -> FieldSpec:
    """One FieldSpec from a spec field's method keys, the Task's null words and its parse profile."""
    choices = tuple(_choice(c) for c in f.get("choices") or ())
    aliases: dict[str, list[str]] = {}

    def add(canonical: str, variants: Iterable[str]) -> None:
        bucket = aliases.setdefault(canonical, [])
        for v in variants:
            if v not in bucket:
                bucket.append(v)

    for c in choices:
        if c.aliases:
            add(c.value, c.aliases)
    for canonical, variants in (f.get("aliases") or {}).items():
        add(str(canonical), [str(v) for v in variants])
    for canonical, variants in profile.aliases.get(f["name"], {}).items():
        add(str(canonical), [str(v) for v in variants])
    number = f.get("number")
    return FieldSpec(
        name=f["name"],
        label=f["label"],
        definition=f["definition"],
        value_type=f["value_type"],
        grounding=f["grounding"],
        choices=choices,
        item_type=f.get("item_type"),
        separator=f.get("separator") or "; ",
        max_words=f.get("max_words"),
        number=NumberSpec(integer=bool(number.get("integer", False)), min=number.get("min"),
                          max=number.get("max")) if isinstance(number, Mapping) else None,
        aliases={k: tuple(v) for k, v in aliases.items()},
        archetype=f.get("archetype"),
        queries=tuple(f.get("queries") or ()),
        venture=bool(f.get("venture", True)),
        null_words=tuple(null_words),
        empty_allowed=bool(f.get("empty_allowed", True)),
        empty_rule=f.get("empty_rule"),
        format=f.get("format") or "",
        settled_by=_settled_by(f.get("settled_by")),
        seed_rules=tuple(f.get("seed_rules") or ()),
        number_format=profile.number,
    )


def _fold_key(text: str) -> str:
    return _KEY_FOLD.sub("", unicodedata.normalize("NFKC", str(text)).casefold())


class _NumberLiteral(str):
    """A JSON number kept as the text the model wrote, so the Task's number format reads it ("50.000")."""


# Number literals (and NaN or Infinity) stay text; the field's parser decides what they are.
_REPLY_DECODER = json.JSONDecoder(parse_float=_NumberLiteral, parse_int=_NumberLiteral,
                                  parse_constant=_NumberLiteral)
_MAX_OPENERS = 200      # "{" positions tried by the last salvage step
# A key line: an optional bullet, the key (optionally quoted or in bold), a colon, the value.
_KEY_LINE = re.compile(r"^\s*(?:[-*]\s+)?[\"'*]*(?P<key>[^\"'*:\n]{1,80}?)[\"'*]*\s*:\s*(?P<value>.*)$")


def _line_value(text: str) -> Any:
    """A key line's value: decoded when it is JSON (a trailing comma allowed), else the text as written."""
    for candidate in (text, text[:-1].rstrip() if text.endswith(",") else None):
        if not candidate:
            continue
        try:
            value = _REPLY_DECODER.decode(candidate)
        except ValueError:
            continue
        if not isinstance(value, dict):
            return value
    return text


# --------------------------------------------------------------------------- the Task

class JsonTask:
    """A Task loaded from tasks/<id>.json and tasks/<id>.parse.json (implements types.Task).

    Attributes: name, title, fields (tuple of FieldSpec in spec order), prompt (natural PromptSpec), prompts
    ({"natural": ..., "planted": ...}), placebo, evidence_rule, task_model, max_tokens, layout, profile,
    parts, evidence_parts, query_part, spec (method keys only).
    """

    def __init__(self, spec: Mapping[str, Any], profile: ParseProfile, *, items_path: Path | None = None,
                 task_model: str | None = None, max_tokens: int | None = None,
                 splits_path: Path | None = None) -> None:
        s = method_keys(spec)
        self.spec = s
        self.name: str = str(s["id"])
        if profile.task != self.name:
            raise ValueError(f"parse profile is for {profile.task!r}, not {self.name!r}")
        self.profile = profile
        self.title: str = str(s.get("title", self.name))
        self.task_sentence: str = str(s.get("task_sentence", ""))
        self.parts: tuple[str, ...] = tuple(s["parts"])
        self.evidence_parts: tuple[str, ...] = tuple(s.get("evidence_parts") or s["parts"])
        self.query_part: str | None = s.get("query_part") or None
        if not set(self.evidence_parts) <= set(self.parts):
            raise ValueError(f"{self.name}: evidence parts {self.evidence_parts} not among parts {self.parts}")
        if self.query_part is not None and (self.query_part not in self.parts
                                            or self.query_part in self.evidence_parts):
            raise ValueError(f"{self.name}: the query part must be a part that is not evidence")
        self.layout: str = str(s.get("layout", "joint"))
        if self.layout not in ("joint", "per_field"):
            raise ValueError(f"{self.name}: unknown layout {self.layout!r}")
        nulls = s["null_words"] if "null_words" in s else list(DEFAULT_NULL_WORDS)
        self.fields: tuple[FieldSpec, ...] = tuple(field_spec(f, null_words=nulls, profile=profile)
                                                   for f in s["fields"])
        if not self.fields:
            raise ValueError(f"{self.name}: a task needs at least one field")
        self._by_name = {f.name: f for f in self.fields}
        if len(self._by_name) != len(self.fields):
            raise ValueError(f"{self.name}: duplicate field names")
        folded: dict[str, str] = {}
        for f in self.fields:
            for k in {_fold_key(f.name), _fold_key(f.label)}:
                if folded.setdefault(k, f.name) != f.name:
                    raise ValueError(f"{self.name}: fields {folded[k]!r} and {f.name!r} fold to the same key {k!r}")
        self._key_of = folded
        self.placebo: str = str(s["placebo"])
        self.evidence_rule: str = str(s.get("evidence_rule") or DEFAULT_EVIDENCE_RULE)
        user = str(s.get("user_template") or (s.get("prompt_base") or {}).get("user_template") or "")
        self.prompts: dict[str, PromptSpec] = {}
        for variant, key in (("natural", "prompt_base"), ("planted", "prompt_planted")):
            p = s.get(key)
            if p is None and variant == "natural":
                p = {"system": default_system(self.task_sentence, s["fields"]), "user_template": user}
            if p is not None:
                self.prompts[variant] = PromptSpec(system=str(p["system"]), user=str(p.get("user_template", user)),
                                                   layout=self.layout)  # type: ignore[arg-type]
        self.prompt: PromptSpec = self.prompts["natural"]
        for variant, p in self.prompts.items():
            self._check_prompt(variant, p)
        self._task_model = task_model
        self._max_tokens = max_tokens
        self.items_path = refuse_reference(items_path) if items_path is not None else None
        self.splits_path = refuse_reference(splits_path) if splits_path is not None else None
        self._rows: list[dict] | None = None
        self._items: dict[str, Item] | None = None
        self._splits: dict[str, list[str]] | None = None

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, task_id: str, *, tasks_dir: Path | None = None, data_dir: Path | None = None) -> "JsonTask":
        """Load a task by id (defaults: config.TASKS_DIR, config.DATA_DIR at call time); its named splits are the
        study's splits file in the data folder (config.SPLITS_FILE)."""
        tasks_dir = refuse_reference(Path(tasks_dir) if tasks_dir is not None else config.TASKS_DIR)
        data_dir = refuse_reference(Path(data_dir) if data_dir is not None else config.DATA_DIR)
        spec = json.loads((tasks_dir / f"{task_id}.json").read_text(encoding="utf-8"))
        if spec.get("id") != task_id:
            raise ValueError(f"tasks/{task_id}.json holds task {spec.get('id')!r}")
        profile = load_profile(task_id, tasks_dir)
        return cls(spec, profile, items_path=data_dir / task_id / "items.jsonl",
                   splits_path=data_dir / config.SPLITS_FILE)

    @property
    def task_model(self) -> str:
        return self._task_model or config.TASK_MODEL

    @property
    def max_tokens(self) -> int:
        return int(self._max_tokens or config.task_max_tokens(self.name))

    def field(self, name: str) -> FieldSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"{self.name} has no field {name!r}") from None

    @property
    def field_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    def _load_rows(self) -> list[dict]:
        if self._rows is None:
            if self.items_path is None:
                raise FileNotFoundError(f"{self.name}: no items file")
            rows = []
            with open(refuse_reference(self.items_path), encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rows.append(json.loads(line))
            check_item_rows(rows, self.parts)
            self._rows = rows
            self._items = {r["id"]: self._item(r) for r in rows}
        return self._rows

    def _item(self, row: Mapping[str, Any]) -> Item:
        parts = {p: row["parts"][p] for p in self.parts}
        query = parts[self.query_part] if self.query_part else ""
        return Item(id=row["id"], parts=parts, evidence_parts=self.evidence_parts, query=query)

    def _load_splits(self) -> dict[str, list[str]]:
        if self._splits is None:
            out: dict[str, list[str]] = {}
            if self.splits_path is not None and Path(self.splits_path).exists():
                data = json.loads(Path(refuse_reference(self.splits_path)).read_text(encoding="utf-8"))
                entry = (data.get("tasks") or {}).get(self.name) or {}
                out = {k: list(v) for k, v in (entry.get("splits") or {}).items()}
            self._splits = out
        return self._splits

    def splits(self) -> list[str]:
        """Names of the splits items() accepts: the named splits of the study's splits file, the source pools of
        the items file, and "all"."""
        rows = self._load_rows()
        pools = sorted({r.get("split", "") for r in rows if r.get("split")})
        return sorted(self._load_splits()) + [p for p in pools if p not in self._load_splits()] + ["all"]

    def items(self, split: str) -> list[Item]:
        """Items of one split, in file order: a named split of the study's splits file (v1: smoke, room, fold1 to
        fold3, heldout; v2: smoke, fold1, fold2, heldout), else a source pool of the items file, else "all"."""
        rows = self._load_rows()
        assert self._items is not None
        named = self._load_splits()
        if split in named:
            wanted = set(named[split])
            missing = wanted - set(self._items)
            if missing:
                raise ValueError(f"{self.name}: split {split!r} names {len(missing)} ids not in the items file")
            return [self._items[r["id"]] for r in rows if r["id"] in wanted]
        if split == "all":
            return [self._items[r["id"]] for r in rows]
        pool = [self._items[r["id"]] for r in rows if r.get("split") == split]
        if pool:
            return pool
        raise KeyError(f"{self.name}: unknown split {split!r} (known: {self.splits()})")

    def item(self, item_id: str) -> Item:
        self._load_rows()
        assert self._items is not None
        try:
            return self._items[item_id]
        except KeyError:
            raise KeyError(f"{self.name}: no item {item_id!r}") from None

    def evidence(self, item: Item) -> str:
        """The evidence parts in declared order (every task here has exactly one). Invariant: the rendered prompt
        contains it verbatim after whitespace normalization."""
        return "\n\n".join(item.parts[p] for p in item.evidence_parts)

    # ------------------------------------------------------------------ rendering

    def _check_prompt(self, variant: str, p: PromptSpec) -> None:
        slots = _SLOT_LINE_ALL.findall(p.system)
        names = list(self.field_names)
        if sorted(slots) != sorted(names):
            raise ValueError(f"{self.name} {variant}: the prompt must hold one rules slot per field, on its own "
                             f"line; slots {slots}, fields {names}")
        for line in p.system.split("\n"):
            if "{rules:" in line and not _SLOT_LINE.match(line):
                raise ValueError(f"{self.name} {variant}: a rules slot must be alone on its line: {line!r}")
        used = set(_TEMPLATE_SLOT.findall(p.user))
        if used != set(self.parts):
            raise ValueError(f"{self.name} {variant}: the user template must name every part once: {sorted(used)}")

    def system_text(self, version: PromptVersion | None) -> str:
        """The system prompt of a version (None is v0 natural), slots filled or removed."""
        variant = version.variant if version is not None else "natural"
        if variant not in self.prompts:
            raise KeyError(f"{self.name} has no {variant!r} prompt")
        rules_by_field = dict(version.rules_by_field) if version is not None else {}
        unknown = [f for f in rules_by_field if f not in self._by_name]
        if unknown:
            raise KeyError(f"{self.name}: rules for unknown fields {unknown}")
        out: list[str] = []
        for line in self.prompts[variant].system.split("\n"):
            m = _SLOT_LINE.match(line)
            if not m:
                out.append(line)
                continue
            spec = self.field(m.group("name"))
            rules = version.rules_for(spec.name) if version is not None else []
            if not rules:
                continue                      # v0 (or no rule yet): the slot line disappears
            out.append(RULES_HEADER.format(label=spec.label))
            for rule_id, text in rules:
                if "\n" in text or "\r" in text:
                    raise ValueError(f"rule {rule_id}: an instruction must be one line")
                out.append(RULE_LINE.format(rule_id=rule_id, text=text.strip()))
        return "\n".join(out)

    def user_text(self, item: Item, variant: str = "natural") -> str:
        """The user message: the variant's user template filled with the item's parts (one pass, so a part that
        holds braces is copied as it is)."""
        def fill(m: re.Match) -> str:
            name = m.group(1)
            if name not in item.parts:
                raise KeyError(f"{self.name}: the user template names {name!r}, which item {item.id} lacks")
            return item.parts[name]
        if variant not in self.prompts:
            raise KeyError(f"{self.name} has no {variant!r} prompt")
        return _TEMPLATE_SLOT.sub(fill, self.prompts[variant].user)

    def _blocks(self, text: str) -> tuple[list[str], dict[str, str], list[str]]:
        """Split a system text into (preamble paragraphs, field blocks by name, trailer paragraphs)."""
        paragraphs = text.split("\n\n")
        blocks: dict[str, str] = {}
        pre: list[str] = []
        post: list[str] = []
        for para in paragraphs:
            first = para.split("\n", 1)[0]
            m = _FIELD_LINE.match(first)
            if m and m.group("name") in self._by_name:
                if m.group("name") in blocks:
                    raise ValueError(f"{self.name}: two blocks for field {m.group('name')!r}")
                blocks[m.group("name")] = para
            elif blocks:
                post.append(para)
            else:
                pre.append(para)
        return pre, blocks, post

    def block(self, version: PromptVersion | None, field: str) -> str:
        """One field's block as rendered in a version (its sha8 is the block hash of a PromptVersion)."""
        self.field(field)
        _, blocks, _ = self._blocks(self.system_text(version))
        if field not in blocks:
            raise ValueError(f"{self.name}: no block for field {field!r} in the prompt")
        return blocks[field]

    def render(self, version: PromptVersion | None, item: Item, fields: Sequence[str] | None = None) -> list[dict]:
        """Messages [system, user] for one task call (joint layout: every field; per_field: `fields`)."""
        system = self.system_text(version)
        if self.layout == "per_field" and fields:
            names = [self.field(n).name for n in fields]
            pre, blocks, _ = self._blocks(system)
            system = "\n\n".join(pre + [blocks[n] for n in names] + [_return_line(names)])
        variant = version.variant if version is not None else "natural"
        return [{"role": "system", "content": system}, {"role": "user", "content": self.user_text(item, variant)}]

    # ------------------------------------------------------------------ parsing

    def _reply_object(self, raw: str) -> dict | None:
        """The reply's JSON object: the whole text (fences removed), else the outermost {...}, else the first
        object that decodes from any "{" (a reply that adds prose with braces after its object, or writes two
        objects, keeps its first object), else the object whose braces were left out ('"answer": "x"'), else
        key lines ('intent: x' then 'evidence: y', every line naming a field). None when none of these reads."""
        text = raw.strip()
        text = _FENCE.sub("", text).strip()
        data = self._json_object(text)
        if data is None:
            data = self._unbraced_object(text)
        if data is None:
            data = self._key_lines(text)
        return data

    def _json_object(self, text: str) -> dict | None:
        candidates = [text]
        a, b = text.find("{"), text.rfind("}")
        if 0 <= a < b:
            candidates.append(text[a:b + 1])
        for c in candidates:
            try:
                data = _REPLY_DECODER.decode(c)
            except ValueError:
                continue
            if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
                data = data[0]
            if isinstance(data, dict):
                return data
        seen = 0
        for i, ch in enumerate(text):
            if ch != "{":
                continue
            seen += 1
            if seen > _MAX_OPENERS:
                break
            try:
                data, _ = _REPLY_DECODER.raw_decode(text, i)
            except ValueError:
                continue
            if isinstance(data, dict):
                return data
        return None

    @staticmethod
    def _unbraced_object(text: str) -> dict | None:
        """'"answer": "x"' (or several such pairs) is an object whose braces were left out."""
        if not text.startswith('"') or '":' not in text.replace('" :', '":'):
            return None
        body = text.rstrip()
        if body.endswith(","):
            body = body[:-1]
        try:
            data = _REPLY_DECODER.decode("{" + body + "}")
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def _key_lines(self, text: str) -> dict | None:
        """One 'key: value' line per field ('Answer: x', 'intent: x' then 'evidence: y'). Every non-empty line
        must name a field of this task by name or label (folded as for JSON keys), or the reply is not read
        this way. A value that is JSON ('"x"', '12', 'null') is decoded; other text is kept as written."""
        out: dict[str, Any] = {}
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return None
        for ln in lines:
            m = _KEY_LINE.match(ln)
            name = self._key_of.get(_fold_key(m.group("key"))) if m is not None else None
            if name is None:
                return None
            out.setdefault(name, _line_value(m.group("value").strip()))   # a repeated key: the first line wins
        return out

    @staticmethod
    def _bare_value(raw: str, name: str) -> dict | None:
        """A call that asked for one field and got no object back: the reply is that field's value, as the
        value of a one-field call is read (fences removed; a JSON string, number, list or null is decoded; other
        text is kept as written and cleaned like any value). An empty reply, or one that starts an object or a
        list that does not decode, is not a value."""
        text = _FENCE.sub("", raw.strip()).strip()
        if not text or text.startswith("{"):
            return None
        try:
            value = _REPLY_DECODER.decode(text)
        except ValueError:
            if text.startswith("["):
                return None
            value = text
        if isinstance(value, dict):
            return None
        return {name: value}

    def _pick(self, data: Mapping[str, Any], spec: FieldSpec) -> tuple[bool, Any]:
        """The reply's value for a field: exact name, then exact label, then a folded match, in reply order."""
        if spec.name in data:
            return True, data[spec.name]
        if spec.label in data:
            return True, data[spec.label]
        for k, v in data.items():
            if self._key_of.get(_fold_key(k)) == spec.name:
                return True, v
        return False, None

    def parse(self, raw: str | Error, fields: Sequence[str] | None = None) -> dict[str, Value]:
        """Deterministic parse of one reply (see the module docstring)."""
        names = [self.field(n).name for n in fields] if fields else list(self.field_names)
        if isinstance(raw, Error):
            return {n: Error(str(raw)) for n in names}
        data = self._reply_object(str(raw))
        if data is None and len(names) == 1:
            data = self._bare_value(str(raw), names[0])
        if data is None:
            return {n: BadFormat(str(raw), "reply is not JSON") for n in names}
        out: dict[str, Value] = {}
        for n in names:
            spec = self.field(n)
            found, v = self._pick(data, spec)
            if not found:
                out[n] = BadFormat("", f"the reply has no key for {spec.name}")
            else:
                out[n] = parse_value(v, spec)
        return out


_SLOT_LINE_ALL = re.compile(r"^\{rules:([A-Za-z][A-Za-z0-9_]*)\}$", re.M)


# --------------------------------------------------------------------------- one value

def _clean_text(text: str, spec: FieldSpec) -> str:
    v = _FENCE.sub("", text.strip()).strip().strip("`").strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        v = v[1:-1].strip()
    if not v:
        return ""
    nv = evidence.N(v)
    if nv in {evidence.N(w) for w in spec.null_words}:
        return ""
    choices = {evidence.N(c) for c in spec.choice_values}
    if nv not in choices and nv in {evidence.N(spec.label), evidence.N(spec.name), evidence.N(spec.definition)}:
        return ""                                 # an echo of the field itself means nothing was extracted
    return v


def _boolean(text: str, spec: FieldSpec) -> str | None:
    """Map yes/true and no/false onto a boolean field's declared choices (None when it does not apply)."""
    if spec.value_type != "boolean":
        return None
    nv = evidence.N(text)
    for words, pick in ((_TRUE_WORDS, 0), (_FALSE_WORDS, 1)):
        if nv in words:
            for c in spec.choice_values:
                if evidence.N(c) in words:
                    return c
    return None


def _label(text: str, spec: FieldSpec) -> str:
    b = _boolean(text, spec)
    if b is not None:
        return b
    snapped = evidence.snap(text, spec)
    return snapped if snapped is not None else text


def _number(text: str, spec: FieldSpec) -> Value:
    integer = bool(spec.number and spec.number.integer)
    x = evidence.parse_number(text, spec.number_format, integer=integer)
    if x is not None:
        return evidence.format_number(x)
    if integer and evidence.parse_number(text, spec.number_format, integer=False) is not None:
        return BadFormat(text, "not a whole number")
    return BadFormat(text, "not a number")


def _scalar_text(v: Any) -> str | None:
    """The text of a JSON scalar (None for objects and lists)."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (str, int, float)):
        return str(v)
    return None


def parse_value(v: Any, spec: FieldSpec) -> Value:
    """One field's value from the reply's JSON value (see the module docstring)."""
    if spec.value_type == "list":
        if isinstance(v, list):
            entries = [_scalar_text(e) for e in v]
            if any(e is None for e in entries):
                return BadFormat(json.dumps(v, ensure_ascii=False), "a list entry is not a value")
            texts = [str(e) for e in entries]
        else:
            t = _scalar_text(v)
            if t is None:
                return BadFormat(json.dumps(v, ensure_ascii=False), "an object where the field takes a list")
            t = _clean_text(t, spec)
            texts = evidence.split_list(t, spec) if t else []
        out: list[str] = []
        for e in texts:
            e = _clean_text(e, spec)
            if not e:
                continue
            if spec.item_type == "label":
                e = _label(e, spec)
            out.append(e)
        return out
    if isinstance(v, list):
        if not v:
            return ""
        if len(v) > 1:
            return BadFormat(json.dumps(v, ensure_ascii=False), "several values where the field takes one")
        v = v[0]
    if isinstance(v, bool) and spec.value_type == "number":
        return BadFormat(json.dumps(v), "not a number")
    t = _scalar_text(v)
    if t is None:
        return BadFormat(json.dumps(v, ensure_ascii=False), "an object where the field takes a value")
    t = _clean_text(t, spec)
    if not t:
        return ""
    if spec.value_type in ("label", "boolean"):
        return _label(t, spec)
    if spec.value_type == "number":
        return _number(t, spec)
    if spec.max_words is not None:
        n = evidence.word_count(t)
        if n > spec.max_words:
            return BadFormat(t, f"{n} words, over the limit of {spec.max_words}")
    return t


# --------------------------------------------------------------------------- module helpers

def load_task(task_id: str) -> JsonTask:
    """JsonTask.load with the default directories."""
    return JsonTask.load(task_id)


def load_profile(task_id: str, tasks_dir: Path | None = None) -> ParseProfile:
    """Read tasks/<id>.parse.json."""
    tasks_dir = refuse_reference(Path(tasks_dir) if tasks_dir is not None else config.TASKS_DIR)
    data = json.loads((tasks_dir / f"{task_id}.parse.json").read_text(encoding="utf-8"))
    profile = ParseProfile.from_dict(data)
    if profile.task != task_id:
        raise ValueError(f"tasks/{task_id}.parse.json is the profile of {profile.task!r}")
    return profile


def check_evidence_invariant(task: JsonTask, items: Iterable[Item] | None = None) -> int:
    """Raise unless every rendered task prompt (every variant) holds the item's evidence verbatim after whitespace
    normalization. Returns the number of items checked."""
    n = 0
    for item in (task.items("all") if items is None else items):
        ev = _ws(task.evidence(item))
        if not ev:
            raise ValueError(f"{task.name} {item.id}: empty evidence")
        for variant in task.prompts:
            version = None if variant == "natural" else PromptVersion(
                id="v0", parent=None, round=0, rule_id=None, field=None, variant=variant)
            user = task.render(version, item)[1]["content"]
            if ev not in _ws(user):
                raise ValueError(f"{task.name} {item.id} ({variant}): the prompt does not hold the evidence")
        n += 1
    return n


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    """Write rows to a JSONL file through a .partial file (used by the build scripts for items; never for the
    reference, which this package does not open). Returns the row count."""
    path = refuse_reference(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    n = 0
    with open(partial, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    partial.replace(path)
    return n


def column(outputs: Outputs, field: str) -> list[tuple[str, Value]]:
    """(item id, value) pairs of one field, sorted by item id (the source of the critic's peers)."""
    return sorted(((k[0], v) for k, v in outputs.items() if k[1] == field), key=lambda kv: kv[0])


def outputs_of(item_id: str, values: Mapping[str, Value]) -> dict[Key, Value]:
    """A parsed reply as Outputs entries of one item."""
    return {(item_id, name): v for name, v in values.items()}


__all__ = [
    "DEFAULT_EVIDENCE_RULE", "SLOT", "RULES_HEADER", "RULE_LINE", "SPEC_METHOD_KEYS", "FIELD_METHOD_KEYS",
    "SPEC_EVALUATION_KEYS", "FIELD_EVALUATION_KEYS", "SPEC_NOTE_KEYS", "ITEM_ROW_KEYS", "GOLD_LOOKING_KEYS",
    "JsonTask", "load_task", "load_profile", "column", "outputs_of", "parse_value", "field_spec", "method_keys",
    "default_system", "refuse_reference", "check_item_row", "check_item_rows", "check_evidence_invariant",
    "write_jsonl",
]
