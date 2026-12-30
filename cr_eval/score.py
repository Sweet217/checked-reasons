"""Per-task scorers, run only on gold that cr_eval.reference has opened.

Gold rows are what the build scripts wrote to reference/<task>/reference.jsonl:

* squad2: {"answers": [text, ...], "answer_starts": [...], "is_impossible": bool};
* e2e and cord: {field: [value, ...]} for every field (an empty list when the item does not set the field; more
  than one value when it sets the field more than once);
* banking77: {"intent": label}.

Scoring rules (the spec's `score` key, written down before any gold was read):

* squad2: SQuAD 2.0 exact match and F1. Normalization lowercases, removes punctuation, removes the articles a,
  an and the, and collapses whitespace. A prediction takes the best score over the gold answers; an unanswerable
  question (no gold answer) is right only when the answer is empty. The item score is F1; the cell is right when
  the exact match is 1. Reported overall and split into has-answer and no-answer items.
* e2e: per-cell exact match. Labels compare after the shared snap (evidence.snap, with the task's aliases);
  names compare after the shared normalizer (case folded); names also get token F1 as a secondary score. Empty
  gold and an empty output count as right. Item exact match (every cell right) is secondary.
* banking77: intent accuracy; an output that is not one of the 77 labels is wrong. The evidence field has no
  gold: its found rate (present in the message, within its word limit) is reported instead.
* cord: per-cell numeric equality after the shared number parser with the task's profile; empty gold and an
  empty output count as right; a gold field with several values is right on any of them.
* Any other task (the generic rule): every field the gold row names is a cell; labels by snap, numbers by value,
  lists as sets of entries, text after the normalizer.

Values that are not answers, an Error (a failed call) or a BadFormat (an unparseable reply, a value without the
field's form), score as wrong everywhere: the condition produced no usable value. One exception: a squad2 answer
the parser refused only for being over the field's word limit is scored on its text, since the SQuAD 2.0 metric
has no length cut (such an answer still counts as a BadFormat in the summaries). Unusable values are counted in
the run summaries, so a scorer never hides them; so are fields missing from an output row (scored as wrong) and
gold values no output can match (a label off the choice list, a number the profile cannot read).

Item score: squad2 F1, banking77 0 or 1, every other task the share of its cells that are right.
"""
from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

from checked_reasons import evidence
from checked_reasons.types import BadFormat, Error, FieldSpec, Item, Task, Value, decode_value, parse_key

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_OVER_WORD_LIMIT = re.compile(r"^\d+ words, over the limit of \d+$")    # the parser's witness (task.parse_value)
_PUNCT = frozenset(string.punctuation)

SQUAD_FIELD = "answer"          # the one field of squad2
INTENT_FIELD = "intent"         # banking77's scored field
EVIDENCE_FIELD = "evidence"     # banking77's gold-free field


# --------------------------------------------------------------------------- SQuAD 2.0

def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation, remove the articles a, an and the, collapse whitespace."""
    s = str(text).lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def squad_tokens(text: str) -> list[str]:
    return normalize_answer(text).split()


def _exact(gold: str, pred: str) -> float:
    return float(normalize_answer(gold) == normalize_answer(pred))


def _f1(gold: str, pred: str) -> float:
    g, p = squad_tokens(gold), squad_tokens(pred)
    if not g or not p:
        return float(g == p)
    common = Counter(g) & Counter(p)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision, recall = same / len(p), same / len(g)
    return 2 * precision * recall / (precision + recall)


def squad_em_f1(prediction: str, golds: Sequence[str]) -> tuple[float, float]:
    """(exact match, F1) of one prediction against its gold answers. Gold answers that normalize to nothing are
    dropped; with none left the question is unanswerable and only an empty prediction is right."""
    usable = [g for g in golds if normalize_answer(g)]
    if not usable:
        usable = [""]
    pred = str(prediction)
    return max(_exact(g, pred) for g in usable), max(_f1(g, pred) for g in usable)


def has_answer(gold: Mapping[str, Any]) -> bool:
    """True for an answerable squad2 question (some gold answer that does not normalize to nothing)."""
    if gold.get("is_impossible"):
        return False
    return any(normalize_answer(a) for a in gold.get("answers") or [])


def is_squad_gold(gold: Any) -> bool:
    return isinstance(gold, Mapping) and "answers" in gold and "is_impossible" in gold


# --------------------------------------------------------------------------- values

def _usable(value: Value) -> bool:
    return not isinstance(value, (Error, BadFormat))


def over_word_limit(value: Value) -> bool:
    """A BadFormat the parser gave only because the text is longer than the field's word limit; its text is the
    answer as the model wrote it."""
    return isinstance(value, BadFormat) and bool(_OVER_WORD_LIMIT.match(value.witness or ""))


def _value(v: Any) -> Value:
    """Accept encoded values (as stored in pass and output files) as well as decoded ones."""
    if isinstance(v, (Error, BadFormat)):
        return v
    if isinstance(v, (dict, type(None))):
        return decode_value(v)
    if isinstance(v, list):
        return [str(x) for x in v]
    return str(v)


def _gold_list(g: Any) -> list[str]:
    if g is None:
        return []
    if isinstance(g, (list, tuple)):
        return [str(x) for x in g if str(x).strip()]
    s = str(g)
    return [s] if s.strip() else []


def _blank(value: Value) -> bool:
    if isinstance(value, list):
        return not any(str(e).strip() for e in value)
    return not evidence.N(str(value))


def _as_number(value: str, spec: FieldSpec) -> float | None:
    """An output number: the parser writes canonical decimals ("50000", "12.5"), read with float(); text in any
    other form is read with the task's profile."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return evidence.parse_number(value, spec.number_format)


def _label_right(spec: FieldSpec, value: str, golds: list[str]) -> bool:
    got = evidence.snap(value, spec)
    if got is None:
        return False                                  # an off-list label is wrong
    return any(evidence.snap(g, spec) == got for g in golds)


def _number_right(spec: FieldSpec, value: str, golds: list[str]) -> bool:
    x = _as_number(value, spec)
    if x is None:
        return False
    for g in golds:
        y = evidence.parse_number(g, spec.number_format)
        if y is not None and y == x:
            return True
    return False


def _text_key(spec: FieldSpec, text: str) -> str:
    return evidence.N(evidence.apply_aliases(text, spec))


def _text_right(spec: FieldSpec, value: str, golds: list[str]) -> bool:
    got = _text_key(spec, value)
    return any(_text_key(spec, g) == got for g in golds)


def _list_right(spec: FieldSpec, value: Value, golds: list[str]) -> bool:
    entries = evidence.split_list(value, spec)
    gold_entries: list[str] = []
    for g in golds:
        gold_entries += evidence.split_list(g, spec)

    def key(e: str) -> str:
        if spec.item_type == "label" or (spec.item_type is None and spec.choices):
            s = evidence.snap(e, spec)
            return "label:" + (s if s is not None else "\x00" + evidence.N(e))
        return "text:" + _text_key(spec, e)

    return {key(e) for e in entries} == {key(e) for e in gold_entries}


def generic_cell_right(spec: FieldSpec, value: Value, gold: Any) -> bool:
    """One cell under the generic rule: empty gold and an empty output are right; otherwise the output must be
    filled and equal some gold value by the field's type (labels after snap, numbers by value, lists as sets of
    entries, text after aliases and the normalizer)."""
    value = _value(value)
    if not _usable(value):
        return False
    golds = _gold_list(gold)
    if spec.value_type == "list":
        if _blank(value) or not golds:
            return _blank(value) and not golds
        return _list_right(spec, value, golds)
    if not golds:
        return _blank(value)
    if _blank(value):
        return False
    text = evidence.as_text(value, spec)
    if spec.value_type in ("label", "boolean"):
        return _label_right(spec, text, golds)
    if spec.value_type == "number":
        return _number_right(spec, text, golds)
    return _text_right(spec, text, golds)


def name_token_f1(prediction: Value, golds: Any) -> float:
    """Token F1 of a name (the secondary e2e score): normalized word tokens, best over the gold values; 1.0 when
    both are empty, 0.0 when only one is."""
    prediction = _value(prediction)
    if not _usable(prediction):
        return 0.0
    gl = _gold_list(golds)
    p = evidence.words(str(prediction)) if not _blank(prediction) else []
    if not gl:
        return float(not p)
    best = 0.0
    for g in gl:
        t = evidence.words(g)
        if not p or not t:
            best = max(best, float(p == t))
            continue
        common = Counter(p) & Counter(t)
        same = sum(common.values())
        if same:
            pr, rc = same / len(p), same / len(t)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


def gold_unreadable(task: Task, field: str, gold: Any) -> int:
    """Gold values of one cell that no output can match: a label that snaps to no choice, a number the task's
    profile cannot read. 0 for squad2 rows, list fields and fields without gold."""
    if is_squad_gold(gold) or not isinstance(gold, Mapping) or field not in gold:
        return 0
    spec = task.field(field)
    out = 0
    for g in _gold_list(gold[field]):
        if spec.value_type in ("label", "boolean") and evidence.snap(g, spec) is None:
            out += 1
        elif spec.value_type == "number" and evidence.parse_number(g, spec.number_format) is None:
            out += 1
    return out


# --------------------------------------------------------------------------- cells and items

def gold_fields(task: Task, gold: Any) -> tuple[str, ...]:
    """The fields of `task` that have gold in this row, in spec order."""
    if is_squad_gold(gold):
        names = [f.name for f in task.fields]
        return (SQUAD_FIELD,) if SQUAD_FIELD in names else tuple(names[:1])
    if not isinstance(gold, Mapping):
        return ()
    return tuple(f.name for f in task.fields if f.name in gold)


def cell_right(task: Task, field: str, value: Value, gold: Any) -> bool | None:
    """Whether one output is right against its item's gold row; None when the field has no gold (banking77
    evidence)."""
    value = _value(value)
    if is_squad_gold(gold):
        if field not in gold_fields(task, gold):
            return None
        if over_word_limit(value):
            text = str(value)                         # SQuAD 2.0 has no length cut: scored on its text
        elif not _usable(value):
            return False
        else:
            text = evidence.as_text(value, task.field(field))
        em, _ = squad_em_f1(text, gold.get("answers") or [])
        return em == 1.0
    if not isinstance(gold, Mapping) or field not in gold:
        return None
    return generic_cell_right(task.field(field), value, gold[field])


def score_cells(task: Task, item_id: str, values: Mapping[str, Value], gold: Any) -> dict[str, bool]:
    """Per-field right or wrong for every field with gold. A field missing from `values` scores as wrong."""
    out: dict[str, bool] = {}
    for name in gold_fields(task, gold):
        v = values.get(name, BadFormat("", "no value for this field"))
        right = cell_right(task, name, v, gold)
        if right is not None:
            out[name] = right
    return out


def squad_scores(values: Mapping[str, Value], gold: Mapping[str, Any], field: str = SQUAD_FIELD) -> tuple[float, float]:
    """(EM, F1) of one squad2 item; an unusable value scores 0 on both, except an answer over the word limit,
    which is scored on its text (the SQuAD 2.0 metric has no length cut)."""
    v = _value(values.get(field, BadFormat("", "no value for this field")))
    if over_word_limit(v):
        return squad_em_f1(str(v), gold.get("answers") or [])
    if not _usable(v):
        return 0.0, 0.0
    text = " ".join(v) if isinstance(v, list) else str(v)
    return squad_em_f1(text, gold.get("answers") or [])


def score_item(task: Task, item_id: str, values: Mapping[str, Value], gold: Any) -> float:
    """The item score: squad2 F1, banking77 intent 0 or 1, otherwise the share of the item's cells that are
    right (0.0 for an item with no scored cell)."""
    if is_squad_gold(gold):
        return squad_scores(values, gold, gold_fields(task, gold)[0])[1]
    cells = score_cells(task, item_id, values, gold)
    if not cells:
        return 0.0
    return sum(cells.values()) / len(cells)


def item_exact(task: Task, item_id: str, values: Mapping[str, Value], gold: Any) -> bool:
    """Every scored cell of the item is right (the secondary item exact match)."""
    cells = score_cells(task, item_id, values, gold)
    return bool(cells) and all(cells.values())


def evidence_found(task: Task, item: Item | str, value: Value, field: str = EVIDENCE_FIELD) -> bool:
    """banking77's evidence check (no gold): a filled value present in the message by the shared presence test
    and within the field's word limit."""
    spec = task.field(field)
    value = _value(value)
    if not _usable(value) or _blank(value):
        return False
    text = item if isinstance(item, str) else task.evidence(item)
    present, _ = evidence.presence(value, text, spec)
    if not present:
        return False
    return spec.max_words is None or evidence.word_count(evidence.as_text(value, spec)) <= spec.max_words


# --------------------------------------------------------------------------- runs

def read_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Value]]:
    """{item id: {field: value}} from pass or output rows with encoded values: one {"id", "values"} row per item
    (the task passes), or one {"key": "item::field", "value"} row per cell (the held-out outputs of
    scripts/run_night.py). An item or a cell given twice, a cell row without a value, a file that mixes the two
    forms, or a row of neither form is refused."""
    out: dict[str, dict[str, Value]] = {}
    forms: set[str] = set()
    for r in rows:
        form = "id" if "id" in r else "key" if "key" in r else None
        if form is None:
            raise ValueError(f"a row with neither an id nor a key: {sorted(r)}")
        forms.add(form)
        if len(forms) > 1:
            raise ValueError('the rows mix both forms ({"id", "values"} and {"key", "value"})')
        if form == "key":
            item_id, name = parse_key(str(r["key"]))
            if "value" not in r:
                raise ValueError(f"cell {r['key']} has no value")      # never read as an empty output
            cells = out.setdefault(item_id, {})
            if name in cells:
                raise ValueError(f"cell {r['key']} appears twice")
            cells[name] = _value(r["value"])
            continue
        item_id = str(r["id"])
        if item_id in out:
            raise ValueError(f"item {item_id} appears twice")
        out[item_id] = {k: _value(v) for k, v in (r.get("values") or {}).items()}
    return out


def score_run(task: Task, outputs: Mapping[str, Mapping[str, Value]], gold: Mapping[str, Any], *,
              items: Mapping[str, Item] | None = None) -> dict[str, Any]:
    """Every scored number of one condition on one set of items.

    `outputs` maps item ids to {field: value}; `gold` maps item ids to gold rows (every scored id needs one).
    Returns n, the mean item score, per-item scores, per-field accuracy and the precision and recall of filled
    cells, item exact match, counts of Error and BadFormat values, of scored fields missing from an output row
    and of gold values no output can match (per field), squad2's EM and F1 overall and by has-answer and
    no-answer, and banking77's evidence found rate when `items` gives the messages."""
    ids = sorted(outputs)
    missing = [i for i in ids if i not in gold]
    if missing:
        raise KeyError(f"no gold for {len(missing)} scored items (first: {missing[0]})")
    per_item: dict[str, float] = {}
    exact = 0
    errors = bad = missing_values = 0
    fields: dict[str, dict[str, int]] = {}
    squad: dict[str, list[tuple[float, float]]] = {"all": [], "has_answer": [], "no_answer": []}
    found = found_n = 0
    for i in ids:
        values, g = outputs[i], gold[i]
        for v in values.values():
            errors += isinstance(v, Error)
            bad += isinstance(v, BadFormat)
        per_item[i] = score_item(task, i, values, g)
        cells = score_cells(task, i, values, g)
        exact += bool(cells) and all(cells.values())
        for name, right in cells.items():
            f = fields.setdefault(name, {"n": 0, "right": 0, "filled": 0, "filled_right": 0, "gold_filled": 0,
                                         "missing": 0, "gold_unreadable": 0})
            if name not in values:
                f["missing"] += 1
                missing_values += 1
            f["gold_unreadable"] += gold_unreadable(task, name, g)
            v = _value(values.get(name, ""))
            filled = (_usable(v) and not _blank(v)) or (is_squad_gold(g) and over_word_limit(v))
            gold_filled = has_answer(g) if is_squad_gold(g) else bool(_gold_list(g.get(name)))
            f["n"] += 1
            f["right"] += right
            f["filled"] += filled
            f["filled_right"] += bool(filled and right and gold_filled)
            f["gold_filled"] += gold_filled
        if is_squad_gold(g):
            em_f1 = squad_scores(values, g, gold_fields(task, g)[0])
            squad["all"].append(em_f1)
            squad["has_answer" if has_answer(g) else "no_answer"].append(em_f1)
        if items is not None and task.name == "banking77" and EVIDENCE_FIELD in values and i in items:
            found_n += 1
            found += evidence_found(task, items[i], values[EVIDENCE_FIELD])
    n = len(ids)
    out: dict[str, Any] = {
        "task": task.name, "n": n, "mean": (sum(per_item.values()) / n) if n else None,
        "items": per_item, "item_exact": (exact / n) if n else None, "errors": errors, "bad_format": bad,
        "missing_values": missing_values, "fields": {},
    }
    for name, f in fields.items():
        out["fields"][name] = {
            "n": f["n"], "accuracy": f["right"] / f["n"] if f["n"] else None,
            "precision": f["filled_right"] / f["filled"] if f["filled"] else None,
            "recall": f["filled_right"] / f["gold_filled"] if f["gold_filled"] else None,
            "filled": f["filled"], "gold_filled": f["gold_filled"], "missing": f["missing"],
            "gold_unreadable": f["gold_unreadable"],
        }
    if squad["all"]:
        out["squad"] = {part: {"n": len(v), "em": sum(e for e, _ in v) / len(v) if v else None,
                               "f1": sum(x for _, x in v) / len(v) if v else None}
                        for part, v in squad.items()}
    if found_n:
        out["evidence_found"] = {"n": found_n, "found": found, "rate": found / found_n}
    return out


def field_scores(task: Task, outputs: Mapping[str, Mapping[str, Value]], gold: Mapping[str, Any],
                 field: str) -> dict[str, float]:
    """Per item, 1.0 or 0.0 for one field (squad2: that item's F1), for restoration on a planted cause's field."""
    out: dict[str, float] = {}
    for i in sorted(outputs):
        g = gold[i]
        if is_squad_gold(g):
            out[i] = squad_scores(outputs[i], g, field)[1]
            continue
        right = cell_right(task, field, outputs[i].get(field, BadFormat("", "no value")), g)
        if right is not None:
            out[i] = float(right)
    return out


__all__ = [
    "normalize_answer", "squad_tokens", "squad_em_f1", "has_answer", "is_squad_gold", "over_word_limit",
    "generic_cell_right",
    "name_token_f1", "gold_unreadable", "gold_fields", "cell_right", "score_cells", "squad_scores", "score_item",
    "item_exact", "evidence_found", "read_rows", "score_run", "field_scores", "SQUAD_FIELD", "INTENT_FIELD", "EVIDENCE_FIELD",
]
