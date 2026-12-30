"""ORACLE: reflection with gold failures and gold selection, the upper bound with labels (after the dev seal).

The same rounds as REFLECT (checked_reasons.reflect.Reflector: minibatches seeded by the fold seed, one feedback
and one edit call per minibatch at the edit temperature, long allowed-values blocks carried by code from the
current prompt), with two changes:

* Failures are the outputs of the current prompt that are wrong by dev gold, each shown with its right value
  under the line "These outputs are wrong; the right value is shown with each:".
* Selection is by the gold score on the whole fold: every candidate runs on every item of the fold, and the best
  one replaces the current prompt only if its mean item score beats the current prompt's (items whose current
  outputs hold an Error are left out of both means). No critic call is made.

Budget: CR's total call count on the same fold and variant (one limit on task and judge calls together), raised
to a one-round floor (a feedback and an edit call per minibatch and one whole-fold run per candidate) when CR
spent less; the excess is reported. The first pass of the starting prompt is shared with CR's run and not
charged.

Gold is read once, before any call, through cr_eval.reference.load_reference(kind="dev"), which refuses before
the dev opening; scoring goes through cr_eval.score (score_cells per field, score_item per item). Both can be
handed in instead (tests, re-scoring). Gold never reaches checked_reasons except as the right values written into
ORACLE's own feedback prompts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from checked_reasons.reflect import (
    LINES,
    Budget,
    Candidate,
    ReflectResult,
    Reflector,
    calls_per_item,
    excerpt,
    show_value,
)
from checked_reasons.types import Error, Item, Outputs, Task, Value, encode_value, is_empty

from . import reference as reference_mod
from . import score as score_mod

CONDITION = "ORACLE"

ScoreItem = Callable[[Task, str, Mapping[str, Value], Any], float]
ScoreCells = Callable[[Task, str, Mapping[str, Value], Any], Mapping[str, bool]]
GoldText = Callable[[Task, str, Any], str]


def _show(v: Any) -> str:
    if v is None:
        return "(not given)"
    if isinstance(v, (list, tuple)):
        vals = [str(x) for x in v if str(x).strip()]
        if not vals:
            return "(empty)"
        return " or ".join(json.dumps(x, ensure_ascii=False) for x in vals)
    if isinstance(v, bool):
        return json.dumps("yes" if v else "no")
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False) if v.strip() else "(empty)"
    return json.dumps(v, ensure_ascii=False, default=str)


def gold_text(task: Task, field: str, gold: Any) -> str:
    """The right value of one field as ORACLE shows it: the gold entry named like the field (several accepted
    values joined by "or", none as "(empty)"); for a one-field task whose gold holds a list of answers, that list."""
    if isinstance(gold, Mapping):
        if field in gold:
            return _show(gold[field])
        if len(task.fields) == 1 and "answers" in gold:
            return _show(gold["answers"])
        return "(not given)"
    if len(task.fields) == 1:
        return _show(gold)
    return "(not given)"


class OracleReflector(Reflector):
    """REFLECT with gold failures and gold selection on the whole fold."""

    condition = CONDITION
    with_gold = True

    def __init__(self, task: Task, *, gold: Mapping[str, Any], score_item: ScoreItem, score_cells: ScoreCells,
                 show_gold: GoldText = gold_text, total_calls: int, **kw: Any) -> None:
        self.gold = dict(gold)
        self.score_item_fn = score_item
        self.score_cells_fn = score_cells
        self.show_gold = show_gold
        super().__init__(task, budget=Budget(total_calls=int(total_calls)), **kw)
        missing = [it.id for it in self.items if it.id not in self.gold]
        if missing:
            raise ValueError(f"no gold for {len(missing)} items of the fold, e.g. {missing[0]}")

    # ----------------------------------------------------------------- gold

    def _values(self, outputs: Outputs, item_id: str) -> dict[str, Value]:
        return {n: outputs[(item_id, n)] for n in self.field_names if (item_id, n) in outputs}

    def _has_error(self, outputs: Outputs, item_id: str) -> bool:
        return any(isinstance(outputs.get((item_id, n)), Error) for n in self.field_names)

    def cells(self, outputs: Outputs, item_id: str) -> dict[str, bool]:
        """Right or wrong per field by gold. A field the cell scorer does not cover is not judged, except in a
        one-field task, where the item score decides (right only at 1)."""
        values = self._values(outputs, item_id)
        got = dict(self.score_cells_fn(self.task, item_id, values, self.gold[item_id]))
        if len(self.field_names) == 1 and self.field_names[0] not in got:
            got[self.field_names[0]] = float(self.score_item_fn(self.task, item_id, values,
                                                                self.gold[item_id])) >= 1.0
        return {n: bool(got[n]) for n in self.field_names if n in got}

    def mean_score(self, outputs: Outputs, item_ids: Sequence[str]) -> float:
        if not item_ids:
            return 0.0
        total = 0.0
        for i in item_ids:
            total += float(self.score_item_fn(self.task, i, self._values(outputs, i), self.gold[i]))
        return total / len(item_ids)

    # ----------------------------------------------------------------- hooks

    def floor_budget(self) -> Budget:
        mb = self.n_batches
        return Budget(total_calls=2 * mb + mb * len(self.items) * calls_per_item(self.task))

    def start(self) -> None:
        """The shared first pass: the starting prompt's outputs (not charged). No critique is needed."""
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
        self.critiques = {}
        self.peers = {}

    def find_failures(self) -> list[dict]:
        out: list[dict] = []
        for it in self.items:
            if self._has_error(self.outputs, it.id):
                continue
            right = self.cells(self.outputs, it.id)
            for name in self.field_names:
                if right.get(name, True):
                    continue
                value = self.outputs[(it.id, name)]
                spec = self.task.field(name)
                text = self.task.evidence(it)
                cut = excerpt(text, value, spec)
                out.append({
                    "item_id": it.id, "field": name, "label": spec.label, "value": encode_value(value),
                    "shown": LINES["value_empty"] if is_empty(value)
                    else LINES["value"].format(value=show_value(value, spec)),
                    "excerpt": cut, "whole": cut == text, "query": it.query,
                    "gold": self.show_gold(self.task, name, self.gold[it.id]),
                })
        return out

    def min_round(self) -> Budget:
        return Budget(total_calls=2 + len(self.items) * self.cpi)

    def plan(self, round: int, n_cand: int, shown: Sequence[Mapping[str, Any]]) -> list[Item] | None:
        if self.meter.can(task=n_cand * len(self.items) * self.cpi, judge=2 * n_cand):
            return list(self.items)
        return None

    def evaluate(self, cand: Candidate, eval_items: Sequence[Item]) -> None:
        before = self.meter.spent.task_calls
        new = self.run_prompt(cand.system, eval_items)
        cand.task_calls = self.meter.spent.task_calls - before
        cand.new_outputs = new
        if any(isinstance(v, Error) for v in new.values()):
            cand.status = "errors"
            return
        cand.changed = [k for k, v in new.items() if self.outputs.get(k) != v]
        ids = [it.id for it in eval_items if not self._has_error(self.outputs, it.id)]
        cand.n = len(ids)
        if not ids:
            cand.status = "unscored"
            return
        cand.score = self.mean_score(new, ids)
        cand.base = self.mean_score(self.outputs, ids)
        cand.status = "scored"

    def accept(self, cand: Candidate, eval_items: Sequence[Item]) -> None:
        self.system = cand.system
        self.outputs.update(cand.new_outputs)
        self.stale = set()

    def refresh(self) -> bool:
        return True


def run_oracle(task: Task, *, items: Sequence[Item], fold: str, fold_seed: int, variant: str, total_calls: int,
               run_id: str, out_dir: Path | None = None, gold: Mapping[str, Any] | None = None,
               score_item: ScoreItem | None = None, score_cells: ScoreCells | None = None,
               show_gold: GoldText = gold_text, experiment: str = "", minibatches: int | None = None,
               v0_outputs: Outputs | None = None) -> ReflectResult:
    """Run ORACLE on one dev fold within CR's total call count and write its artifacts (as REFLECT's, condition
    ORACLE). Gold defaults to cr_eval.reference.load_reference(task.name, ids, kind="dev"), read before any
    call, so a run before the dev opening fails without calling a model. Scorers default to cr_eval.score."""
    items = list(items)
    if gold is None:
        gold = reference_mod.load_reference(task.name, [it.id for it in items], kind="dev")
    return OracleReflector(
        task, gold=gold, score_item=score_item or score_mod.score_item,
        score_cells=score_cells or score_mod.score_cells, show_gold=show_gold, total_calls=total_calls,
        items=items, fold=fold, fold_seed=fold_seed, variant=variant, run_id=run_id, out_dir=out_dir,
        experiment=experiment, minibatches=minibatches, v0_outputs=v0_outputs,
    ).run()


__all__ = ["CONDITION", "gold_text", "OracleReflector", "run_oracle"]
