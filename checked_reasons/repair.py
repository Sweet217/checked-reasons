"""Witnessed Repair (WR, study v3): change only the cells a witness proves wrong; every other cell stays BASE.

WR takes the BASE outputs of one (task, variant) on the held-out split, finds the witnessed cells
(witness.witnesses), groups them into blocks keyed (field, verdict, case), and gives every block the fixed default
action of its kind. The plan reads no dev data and no gold, so WR is fold-free: one held-out run per task and
variant.

    CLEAR    the cell becomes empty                                                     no call
    REASK    one task call per (item, block) under v0 plus one rule line for the block   1 call per cell
             (instruct.render_instruction of the verdict, rule id "<verdict>-<archetype>-01"); only the
             witnessed field of the reply is read, and its new value is kept only if it is not an Error, passes
             code (witness.passes) and no witness fires on it any more (witness.still_fires); otherwise BASE
    DERIVE   the relation's derived value                                               no call
    LEAVE    the BASE value                                                             no call

Default actions (default_action): a code block on a field that may be empty, other than the bad_format "length"
case, clears; a code block on a field that may not be empty, or the length case, re-asks; a lexical block clears;
a relation block derives. A REASK block whose rule has no template sentence for the field is left (LEAVE) and
counted as "unrenderable".

REFLECT-gate (apply_source) makes no call: on each cell WR witnesses on BASE, REFLECT's held-out value is taken
when it passes code and no witness fires on it any more, else WR's value; every other cell is BASE.

The BASE-equality invariant (check_base_equal) is asserted before any output is written: the outputs have exactly
BASE's (item, field) keys, every unwitnessed cell equals BASE (types.encode_value), and every witnessed cell holds
BASE's value or the value its action produced. A run that fails it raises and writes nothing.

A held-out run (run_heldout) reads BASE only from the sealed BASE run's outputs_heldout.jsonl: the seal beside it
must record that file's sha256, and the run's manifest records the sha256 of both.

No gold is read here; the module never imports the evaluation package.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import apply, conditions, config, prompts, witness
from .records import read_jsonl
from .types import (BadFormat, Critique, Error, Item, Key, Outputs, PromptVersion, Rule, Task, Value, archetype_of,
                    decode_value, encode_value, is_empty, key_str, parse_key, to_jsonable)
from .witness import Relation, Witness

CLEAR, REASK, DERIVE, LEAVE = "CLEAR", "REASK", "DERIVE", "LEAVE"
ACTIONS: tuple[str, ...] = (CLEAR, REASK, DERIVE, LEAVE)
SOURCES: tuple[str, ...] = ("template", "reflect")
PLAN_FORMAT = "checked-reasons/repair-plan/1"
FUNNEL_FORMAT = "checked-reasons/repair-funnel/1"
HELDOUT_FORMAT = "checked-reasons/heldout/1"
SEAL_FILE = "seal.json"
BASE_OUTPUTS = "outputs_heldout.jsonl"
RUN_FILES: tuple[str, ...] = ("prompt_final.json", "plan.json", "funnel.json", BASE_OUTPUTS, "manifest.json")

# outcomes of one witnessed cell
OUTCOMES: tuple[str, ...] = ("cleared", "derived", "left", "kept", "error", "fails_code", "still_fires",
                             "unrenderable", "reflect", "fallback")

BlockKey = tuple[str, str, str]      # (field, verdict, case)


class RepairError(Exception):
    """A repair run that cannot go on: BASE is not the sealed file, its keys do not match, or the BASE-equality
    invariant fails."""


@dataclass
class RepairResult:
    """What one repair did. `outputs` holds every BASE key; `witnessed` the witness of each witnessed cell;
    `produced` the value each witnessed cell's action produced (its BASE value when the action kept it);
    `cells` one record per witnessed cell; `blocks` one record per block, in order."""

    outputs: Outputs
    witnessed: dict[Key, Witness]
    produced: dict[Key, Value]
    cells: list[dict[str, Any]] = dc_field(default_factory=list)
    blocks: list[dict[str, Any]] = dc_field(default_factory=list)
    calls: int = 0
    source: str = "template"


# --------------------------------------------------------------------------- blocks and the default plan

def block_key(w: Witness) -> BlockKey:
    """The block of a witnessed cell: (field, verdict, case)."""
    return (w.field, w.verdict, w.case)


def block_kind(key: BlockKey) -> str:
    """code, lexical or relation, from the block's verdict."""
    return witness.kind_of_verdict(key[1])


def default_action(task: Task, key: BlockKey) -> str:
    """The fixed default action of a block (the plan of WR)."""
    name, _verdict, case = key
    kind = block_kind(key)
    if kind == "lexical":
        return CLEAR
    if kind == "relation":
        return DERIVE
    spec = task.field(name)
    if spec.empty_allowed and case != "length":
        return CLEAR
    return REASK


def default_plan(task: Task, keys: Sequence[BlockKey]) -> dict[BlockKey, str]:
    """Every block's default action."""
    return {k: default_action(task, k) for k in keys}


def _empty(task: Task, name: str) -> Value:
    return [] if task.field(name).value_type == "list" else ""


def block_rule(task: Task, key: BlockKey, members: Sequence[Critique] | Sequence[tuple[str, Value, str]]) -> Rule:
    """The template rule of a REASK block: verdict and archetype from the block's field, the bad_format case as
    its detail, the block's cells as its members (code critiques with their witness text). Rule id
    "<verdict>-<archetype>-01", as the loop names a first rule of that verdict."""
    name, verdict, case = key
    if block_kind(key) != "code":
        raise ValueError(f"block {key}: only a code block has a template rule")
    spec = task.field(name)
    archetype = archetype_of(spec)
    crits: list[Critique] = []
    for m in members:
        if isinstance(m, Critique):
            crits.append(m)
        else:
            item_id, value, note = m
            crits.append(Critique(item_id=item_id, field=name, value=value, verdict=verdict, status="fault",
                                  witness=note, settled_by="code"))
    return Rule(id=f"{verdict}-{archetype}-01", verdict=verdict, archetype=archetype, detail=case, fields=[name],
                members=crits, round=1, cluster_size=len(crits))


def block_prompt(task: Task, variant: str, key: BlockKey, rule: Rule) -> PromptVersion:
    """v0 of the variant plus the rule's one line in the block's field. Raises ValueError when the rule has no
    template sentence for the field."""
    hist = prompts.PromptHistory(task, variant)
    return hist.stage(rule, key[0])


# --------------------------------------------------------------------------- reading and checking BASE

def _rows_by_item(items: Sequence[Item], outputs: Outputs, names: Sequence[str]) -> dict[str, dict[str, Value]]:
    return {i.id: {n: outputs[(i.id, n)] for n in names} for i in items}


def _ordered_keys(task: Task, items: Sequence[Item]) -> list[Key]:
    names = [f.name for f in task.fields]
    return [(i.id, n) for i in items for n in names]


def _check_keys(task: Task, items: Sequence[Item], base_outputs: Outputs) -> None:
    want = set(_ordered_keys(task, items))
    have = set(base_outputs)
    if want != have:
        missing = sorted(want - have)[:3]
        extra = sorted(have - want)[:3]
        raise RepairError(f"BASE does not hold exactly the items' cells: {len(want - have)} missing "
                          f"{[key_str(k) for k in missing]}, {len(have - want)} extra {[key_str(k) for k in extra]}")


def _enc(v: Value) -> str:
    return json.dumps(encode_value(v), ensure_ascii=False, sort_keys=True)


def check_base_equal(task: Task, base_outputs: Outputs, outputs: Outputs, witnessed: Mapping[Key, Any] | set[Key],
                     produced: Mapping[Key, Value] | None = None) -> dict[str, int]:
    """Assert the BASE-equality invariant; raise RepairError on any break. The outputs hold exactly BASE's
    (item, field) keys, every cell not in `witnessed` equals its BASE cell (the same encoded value), and, when
    `produced` is given, every witnessed cell holds its BASE value or its produced value."""
    names = {f.name for f in task.fields}
    unknown = sorted(k for k in base_outputs if k[1] not in names)[:3]
    if unknown:
        raise RepairError(f"BASE holds cells of fields the task does not have: {[key_str(k) for k in unknown]}")
    if set(outputs) != set(base_outputs):
        missing = sorted(set(base_outputs) - set(outputs))[:3]
        extra = sorted(set(outputs) - set(base_outputs))[:3]
        raise RepairError(f"the outputs do not hold BASE's keys: missing {[key_str(k) for k in missing]}, "
                          f"extra {[key_str(k) for k in extra]}")
    wk = set(witnessed)
    stray = sorted(wk - set(base_outputs))[:3]
    if stray:
        raise RepairError(f"witnessed cells that BASE does not hold: {[key_str(k) for k in stray]}")
    changed = 0
    for key, b in base_outputs.items():
        o = outputs[key]
        same = _enc(o) == _enc(b)
        changed += int(not same)
        if same:
            continue
        if key not in wk:
            raise RepairError(f"unwitnessed cell {key_str(key)} changed: {encode_value(b)!r} -> {encode_value(o)!r}")
        if produced is not None and _enc(o) != _enc(produced.get(key, b)):
            raise RepairError(f"witnessed cell {key_str(key)} holds neither BASE nor its action's value")
    return {"cells": len(base_outputs), "witnessed": len(wk), "changed": changed}


def read_outputs(path: Path | str) -> Outputs:
    """Outputs from a {"key", "value"} JSON-lines file; a cell given twice or a row without a value is refused."""
    out: Outputs = {}
    for row in read_jsonl(Path(path)):
        if "key" not in row or "value" not in row:
            raise RepairError(f"{path}: a row without a key or a value")
        key = parse_key(str(row["key"]))
        if key in out:
            raise RepairError(f"{path}: cell {row['key']} appears twice")
        out[key] = decode_value(row["value"])
    return out


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _shown(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(Path(config.REPO_ROOT).resolve()).as_posix()
    except ValueError:
        return str(path)


def sealed_outputs(path: Path | str, *, require_seal: bool = True) -> tuple[Outputs, dict[str, Any]]:
    """A sealed run's outputs_heldout.jsonl and its provenance (C6): the run, the file's sha256 and the sha256 of
    the seal beside it, which must record that same file hash."""
    p = Path(path)
    if p.name != BASE_OUTPUTS:
        raise RepairError(f"{p}: a repair reads only a run's {BASE_OUTPUTS}")
    if not p.is_file():
        raise RepairError(f"{p}: no such file")
    digest = sha256_file(p)
    info: dict[str, Any] = {"run": p.parent.name, "path": _shown(p), "sha256": digest, "seal_sha256": None}
    seal = p.parent / SEAL_FILE
    if seal.is_file():
        try:
            recorded = (json.loads(seal.read_text(encoding="utf-8")).get("files") or {}).get(BASE_OUTPUTS)
        except (OSError, json.JSONDecodeError) as e:
            raise RepairError(f"{seal}: does not read ({e})") from None
        if recorded != digest:
            raise RepairError(f"{p}: its seal records sha256 {recorded}, the file has {digest}")
        info["seal_sha256"] = sha256_file(seal)
    elif require_seal:
        raise RepairError(f"{p.parent.name} is not sealed: a repair reads only a sealed run's outputs")
    return read_outputs(p), info


# --------------------------------------------------------------------------- applying the plan

def _cell_record(key: Key, w: Witness, action: str, base: Value, new: Value, outcome: str,
                 call_ids: Sequence[str] = ()) -> dict[str, Any]:
    return {"key": key_str(key), "kind": w.kind, "verdict": w.verdict, "case": w.case, "action": action,
            "base": encode_value(base), "new": encode_value(new), "outcome": outcome, "call_ids": list(call_ids)}


def witnessed_cells(task: Task, items: Sequence[Item], base_outputs: Outputs,
                    relations: Sequence[Relation] | None = None) -> dict[Key, Witness]:
    """Every witnessed cell of BASE, in item and field order."""
    names = [f.name for f in task.fields]
    rows = _rows_by_item(items, base_outputs, names)
    out: dict[Key, Witness] = {}
    for item in items:
        for name, w in witness.witnesses(task, item, rows[item.id], relations).items():
            out[(item.id, name)] = w
    return out


def _blocks(task: Task, witnessed: Mapping[Key, Witness]) -> dict[BlockKey, list[Key]]:
    order = {f.name: i for i, f in enumerate(task.fields)}
    by: dict[BlockKey, list[Key]] = {}
    for key, w in witnessed.items():
        by.setdefault(block_key(w), []).append(key)
    return dict(sorted(by.items(), key=lambda kv: (order[kv[0][0]], kv[0][1], kv[0][2])))


def _reask(task: Task, version: PromptVersion, items: Sequence[Item], name: str, *, experiment: str
           ) -> tuple[Outputs, dict[str, list[str]]]:
    """One task call per item under `version`, through the task passes' own path (apply.run_version: the
    gateway client and the response cache)."""
    fields = [name] if task.layout == "per_field" else None
    return apply.run_version(task, version, items, fields=fields, experiment=experiment)


def apply_plan(task: Task, items: Sequence[Item], variant: str, base_outputs: Outputs,
               plan: Mapping[BlockKey, str] | None = None, *, experiment: str,
               relations: Sequence[Relation] | None = None) -> RepairResult:
    """WR on `items`: every witnessed cell of BASE gets its block's action (`plan`, else the default action);
    every other cell stays BASE. REASK makes one task call per (item, block) with `experiment` as its
    X-Experiment. The invariant is checked before the result is returned."""
    _check_keys(task, items, base_outputs)
    names = [f.name for f in task.fields]
    rows = _rows_by_item(items, base_outputs, names)
    by_id = {i.id: i for i in items}
    rels = witness.load_relations() if relations is None else tuple(relations)
    witnessed = witnessed_cells(task, items, base_outputs, rels)
    blocks = _blocks(task, witnessed)
    produced: dict[Key, Value] = {}
    cells: list[dict[str, Any]] = []
    block_rows: list[dict[str, Any]] = []
    calls = 0
    for key, keys in blocks.items():
        action = (plan or {}).get(key) or default_action(task, key)
        if action not in ACTIONS:
            raise RepairError(f"block {key}: unknown action {action!r} (one of {', '.join(ACTIONS)})")
        name = key[0]
        brow: dict[str, Any] = {"field": name, "verdict": key[1], "case": key[2], "kind": block_kind(key),
                                "action": action, "cells": len(keys)}
        if action == REASK:
            members = [(iid, base_outputs[(iid, f)], witnessed[(iid, f)].note) for iid, f in keys]
            try:
                rule = block_rule(task, key, members)
                version = block_prompt(task, variant, key, rule)
            except ValueError as e:
                for k in keys:
                    produced[k] = base_outputs[k]
                    cells.append(_cell_record(k, witnessed[k], action, base_outputs[k], base_outputs[k],
                                              "unrenderable"))
                brow.update(unrenderable=str(e))
                block_rows.append(brow)
                continue
            block_items = [by_id[iid] for iid, _ in keys]
            new, ids = _reask(task, version, block_items, name, experiment=experiment)
            calls += len(block_items)
            brow.update(rule_id=rule.id, instruction=version.instruction, prompt_sha8=version.prompt_sha8)
            for k in keys:
                iid = k[0]
                w = witnessed[k]
                v = new.get(k, Error("the re-ask returned no value for this field"))
                if isinstance(v, Error):
                    outcome = "error"
                elif not witness.passes(task, by_id[iid], name, v):
                    outcome = "fails_code"
                elif witness.still_fires(task, by_id[iid], name, v, rows[iid], w, rels):
                    outcome = "still_fires"
                else:
                    outcome = "kept"
                value = v if outcome == "kept" else base_outputs[k]
                produced[k] = value
                cells.append(_cell_record(k, w, action, base_outputs[k], value, outcome, ids.get(iid, [])))
        else:
            for k in keys:
                w = witnessed[k]
                if action == CLEAR:
                    value, outcome = _empty(task, name), "cleared"
                elif action == DERIVE:
                    if w.derived is None:
                        raise RepairError(f"block {key}: DERIVE needs a relation witness with a derived value")
                    value, outcome = w.derived, "derived"
                else:
                    value, outcome = base_outputs[k], "left"
                produced[k] = value
                cells.append(_cell_record(k, w, action, base_outputs[k], value, outcome))
        block_rows.append(brow)
    outputs: Outputs = {k: base_outputs[k] for k in _ordered_keys(task, items)}
    outputs.update(produced)
    check_base_equal(task, base_outputs, outputs, witnessed, produced)
    return RepairResult(outputs=outputs, witnessed=witnessed, produced=produced, cells=cells, blocks=block_rows,
                        calls=calls, source="template")


def apply_source(task: Task, items: Sequence[Item], base_outputs: Outputs, wr_outputs: Outputs,
                 reflect_outputs: Outputs, *, relations: Sequence[Relation] | None = None) -> RepairResult:
    """REFLECT-gate (no call): on each cell WR witnesses on BASE, REFLECT's held-out value when it is there, is
    not an Error, passes code and no witness fires on it any more; else WR's value. Every other cell is BASE.
    WR's outputs must hold BASE's keys and equal BASE on every unwitnessed cell."""
    _check_keys(task, items, base_outputs)
    names = [f.name for f in task.fields]
    rows = _rows_by_item(items, base_outputs, names)
    by_id = {i.id: i for i in items}
    rels = witness.load_relations() if relations is None else tuple(relations)
    witnessed = witnessed_cells(task, items, base_outputs, rels)
    check_base_equal(task, base_outputs, wr_outputs, witnessed)
    produced: dict[Key, Value] = {}
    cells: list[dict[str, Any]] = []
    counts: dict[BlockKey, dict[str, int]] = {}
    for key, keys in _blocks(task, witnessed).items():
        c = counts.setdefault(key, {"reflect": 0, "fallback": 0})
        for k in keys:
            iid, name = k
            w = witnessed[k]
            rv = reflect_outputs.get(k)
            take = (rv is not None and not isinstance(rv, Error) and witness.passes(task, by_id[iid], name, rv)
                    and not witness.still_fires(task, by_id[iid], name, rv, rows[iid], w, rels))
            value = rv if take else wr_outputs[k]
            outcome = "reflect" if take else "fallback"
            c[outcome] += 1
            produced[k] = value
            cells.append(_cell_record(k, w, "SOURCE", base_outputs[k], value, outcome))
    block_rows = [{"field": k[0], "verdict": k[1], "case": k[2], "kind": block_kind(k), "action": "SOURCE",
                   "cells": c["reflect"] + c["fallback"], **c} for k, c in counts.items()]
    outputs: Outputs = {k: base_outputs[k] for k in _ordered_keys(task, items)}
    outputs.update(produced)
    check_base_equal(task, base_outputs, outputs, witnessed, produced)
    return RepairResult(outputs=outputs, witnessed=witnessed, produced=produced, cells=cells, blocks=block_rows,
                        calls=0, source="reflect")


def without_lexical(task: Task, items: Sequence[Item], base_outputs: Outputs, outputs: Outputs, *,
                    relations: Sequence[Relation] | None = None) -> Outputs:
    """WR without the lexical witness, derived from WR's outputs with no call: BASE restored on every cell whose
    witness on BASE is lexical (a lexical witness is only ever the cell's one witness, by priority)."""
    _check_keys(task, items, base_outputs)
    witnessed = witnessed_cells(task, items, base_outputs, relations)
    check_base_equal(task, base_outputs, outputs, witnessed)
    out = dict(outputs)
    for k, w in witnessed.items():
        if w.kind == "lexical":
            out[k] = base_outputs[k]
    return out


# --------------------------------------------------------------------------- records

def funnel(task: Task, result: RepairResult) -> dict[str, Any]:
    """Gold-free counts of one repair: witnessed cells by kind and block, actions, outcomes, re-ask calls, cells
    changed against BASE."""
    by_kind: dict[str, int] = {}
    actions: dict[str, int] = {}
    outcomes: dict[str, int] = {}
    for c in result.cells:
        by_kind[c["kind"]] = by_kind.get(c["kind"], 0) + 1
        actions[c["action"]] = actions.get(c["action"], 0) + 1
        outcomes[c["outcome"]] = outcomes.get(c["outcome"], 0) + 1
    blocks = []
    for b in result.blocks:
        row = dict(b)
        mine = [c for c in result.cells
                if parse_key(c["key"])[1] == b["field"] and c["verdict"] == b["verdict"] and c["case"] == b["case"]]
        row["outcomes"] = {}
        for c in mine:
            row["outcomes"][c["outcome"]] = row["outcomes"].get(c["outcome"], 0) + 1
        blocks.append(row)
    changed = sum(1 for c in result.cells if c["new"] != c["base"])
    items = len({k[0] for k in result.outputs})
    return {"format": FUNNEL_FORMAT, "task": task.name, "source": result.source, "items": items,
            "cells": len(result.outputs), "witnessed": len(result.cells), "by_kind": by_kind, "actions": actions,
            "outcomes": outcomes, "calls": result.calls, "changed": changed,
            "errors_in_outputs": sum(1 for v in result.outputs.values() if isinstance(v, Error)),
            "blocks": blocks}


def plan_record(task: Task, variant: str, result: RepairResult, *, source: Mapping[str, Any] | None = None
                ) -> dict[str, Any]:
    """plan.json: the blocks seen with their action (and REASK's rule and prompt hash), or REFLECT-gate's
    source runs."""
    out: dict[str, Any] = {"format": PLAN_FORMAT, "task": task.name, "variant": variant, "plan": "default",
                           "source": result.source, "blocks": [dict(b) for b in result.blocks]}
    if source:
        out["sources"] = dict(source)
    return out


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(json.dumps(to_jsonable(data), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _outputs_rows(task: Task, items: Sequence[Item], outputs: Outputs) -> list[dict[str, Any]]:
    return [{"key": key_str(k), "value": encode_value(outputs[k])} for k in _ordered_keys(task, items)]


def _summary(task: Task, outputs: Outputs) -> dict[str, Any]:
    by_field: dict[str, dict[str, int]] = {}
    for f in task.fields:
        by_field[f.name] = {"filled": 0, "empty": 0, "errors": 0, "bad_format": 0}
    for (_iid, name), v in outputs.items():
        d = by_field[name]
        if isinstance(v, Error):
            d["errors"] += 1
        elif is_empty(v):
            d["empty"] += 1
        else:
            d["filled"] += 1
            d["bad_format"] += int(isinstance(v, BadFormat))
    total = {k: sum(d[k] for d in by_field.values()) for k in ("filled", "empty", "errors", "bad_format")}
    return {"total": total, "by_field": by_field}


def run_heldout(task: Task, variant: str, *, base_path: Path | str, out_dir: Path | str, run_id: str,
                condition: str = "WR", items: Sequence[Item] | None = None, experiment: str | None = None,
                source: str | None = None, wr_path: Path | str | None = None,
                reflect_path: Path | str | None = None, require_seal: bool = True,
                extra: Mapping[str, Any] | None = None, relations: Sequence[Relation] | None = None
                ) -> dict[str, Any]:
    """One repair run on the held-out split, written to `out_dir` (which must hold none of RUN_FILES).

    BASE is read only from `base_path`, a sealed BASE run's outputs_heldout.jsonl (C6). `source` (default
    config.REPAIR_SOURCE): "template" is WR (apply_plan, re-asks under `experiment`, default
    "<run_id>/heldout"); "reflect" is REFLECT-gate (apply_source, no call), which reads WR's and REFLECT's sealed
    held-out outputs from `wr_path` and `reflect_path`. Items default to BASE's items in file order; given items
    must match BASE's keys exactly. Writes prompt_final.json (the variant's v0 record), plan.json, funnel.json,
    outputs_heldout.jsonl and manifest.json (with the BASE file's sha256 and seal hash) after the invariant
    holds, and returns the manifest."""
    src = source or config.REPAIR_SOURCE
    if src not in SOURCES:
        raise RepairError(f"unknown repair source {src!r} (one of {', '.join(SOURCES)})")
    out = Path(out_dir)
    present = [n for n in RUN_FILES if (out / n).exists()]
    if present:
        raise RepairError(f"{out} already holds {', '.join(present)}: a repair run is never written twice")
    started = _now()
    base, base_info = sealed_outputs(base_path, require_seal=require_seal)
    if items is None:
        items = [task.item(i) for i in dict.fromkeys(k[0] for k in base)]      # type: ignore[attr-defined]
    items = list(items)
    _check_keys(task, items, base)
    sources: dict[str, Any] = {"base": base_info}
    if src == "template":
        result = apply_plan(task, items, variant, base, experiment=experiment or f"{run_id}/heldout",
                            relations=relations)
    else:
        if wr_path is None or reflect_path is None:
            raise RepairError("REFLECT-gate needs WR's and REFLECT's held-out outputs")
        wr, wr_info = sealed_outputs(wr_path, require_seal=require_seal)
        wr_manifest = Path(wr_path).parent / "manifest.json"
        if wr_manifest.is_file():
            recorded = (json.loads(wr_manifest.read_text(encoding="utf-8")).get("base") or {}).get("sha256")
            if recorded is not None and recorded != base_info["sha256"]:
                raise RepairError(f"{wr_info['run']} repaired another BASE (sha256 {recorded}, not "
                                  f"{base_info['sha256']})")
        refl, refl_info = sealed_outputs(reflect_path, require_seal=require_seal)
        sources.update(wr=wr_info, reflect=refl_info)
        result = apply_source(task, items, base, wr, refl, relations=relations)
    check = check_base_equal(task, base, result.outputs, result.witnessed, result.produced)
    out.mkdir(parents=True, exist_ok=True)
    v0 = prompts.v0(task, variant)
    record = prompts.prompt_record(task, v0)
    _write_json(out / "prompt_final.json", record)
    _write_json(out / "plan.json", plan_record(task, variant, result, source=sources))
    _write_json(out / "funnel.json", funnel(task, result))
    rows = _outputs_rows(task, items, result.outputs)
    tmp = out / (BASE_OUTPUTS + ".partial")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, out / BASE_OUTPUTS)
    manifest: dict[str, Any] = {
        "format": HELDOUT_FORMAT, "run_id": run_id, "task": task.name, "condition": condition, "variant": variant,
        "split": "heldout", "items": len(items),
        "items_sha256": hashlib.sha256("\n".join(i.id for i in items).encode("utf-8")).hexdigest(),
        "source": {"kind": "repair", "repair_source": src, **sources},
        "base": base_info, "prompt_sha8": record.get("prompt_sha8"),
        "config_sha256": conditions.config_sha256(),
        "task_model": getattr(task, "task_model", ""), "outputs": _summary(task, result.outputs),
        "errors": sum(1 for v in result.outputs.values() if isinstance(v, Error)),
        "repair": {"witnessed": check["witnessed"], "changed": check["changed"], "calls": result.calls,
                   "base_equal": True},
        "status": "finished", "started": started, "finished": _now(),
        "experiment": (experiment or f"{run_id}/heldout") if src == "template" else "",
    }
    if extra:
        manifest.update(dict(extra))
    _write_json(out / "manifest.json", manifest)
    return manifest


__all__ = [
    "CLEAR", "REASK", "DERIVE", "LEAVE", "ACTIONS", "SOURCES", "OUTCOMES", "PLAN_FORMAT", "FUNNEL_FORMAT",
    "HELDOUT_FORMAT", "RUN_FILES", "BlockKey", "RepairError", "RepairResult", "block_key", "block_kind",
    "default_action", "default_plan", "block_rule", "block_prompt", "check_base_equal", "read_outputs",
    "sha256_file", "sealed_outputs", "witnessed_cells", "apply_plan", "apply_source", "without_lexical", "funnel",
    "plan_record", "run_heldout",
]
