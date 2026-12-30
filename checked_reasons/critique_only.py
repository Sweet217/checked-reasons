"""Judge a run's v0 outputs with any critic and act on nothing.

Measures the detector before letting it act: the same code checks, critic prompt, windows and peers as the loop's
round 1, with any critic model (a smaller one, the task model itself, a larger one), and no rules, no staging and
no task call. The outputs come from a run folder the loop wrote (`outputs_v0.jsonl`, without the rows a later
round answered again); the peers are taken from those same outputs, as the loop takes them. Every critic call is
cached by its full request, so the critic model is part of the key and two critics never share an answer.

    uv run python -m checked_reasons.critique_only --task e2e --run-dir results/runs/<run_id> --split fold1 \\
        --critic-model qwen3:32b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

from . import config, critic, records
from .types import Critique, Error, Item, Key, Outputs, Task, decode_value, is_empty, key_str, parse_key, to_jsonable

OUTPUT_FILE = "critiques_only.jsonl"
SEAL_FILE = "seal.json"


def read_v0_outputs(run_dir: Path) -> Outputs:
    """The v0 outputs as the loop's round 1 had them (outputs_v0.jsonl). A row with "refreshed" set is an answer a
    later round got for a call that failed in round 1 (an Error there, judged by nothing); such rows are skipped,
    so the outputs and the peers taken from them are exactly round 1's."""
    path = Path(run_dir) / "outputs_v0.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: critique_only reads a loop run's v0 outputs")
    out: Outputs = {}
    for row in records.read_jsonl(path):
        if row.get("refreshed"):
            continue
        out[parse_key(row["key"])] = decode_value(row["value"])
    return out


def critique_only(task: Task, run_dir: Path, *, items: Sequence[Item], critic_model: str,
                  experiment: str = "", out_path: Path | None = None, only_filled: bool = False,
                  log: Callable[[str], None] | None = None) -> dict[Key, Critique]:
    """Critique the v0 outputs stored in `run_dir` with `critic_model`; write critiques_only.jsonl there.

    `out_path` writes elsewhere (required when the run is sealed, since a file added to a sealed folder breaks
    its seal). `only_filled` judges filled outputs only. Outputs of items not in `items` and failed calls are
    skipped. The critic calls run grouped as the loop groups them; the judgments are returned by key, in the
    order of the stored outputs."""
    run_dir = Path(run_dir)
    if out_path is None:
        if (run_dir / SEAL_FILE).exists():
            raise ValueError(f"{run_dir.name} is sealed; pass out_path to write the judgments outside it")
        out_path = run_dir / OUTPUT_FILE
    outputs = read_v0_outputs(run_dir)
    peers = critic.peers_for(task, outputs)
    ids = {i.id for i in items}
    keys = [k for k, v in outputs.items() if k[0] in ids and not isinstance(v, Error)
            and not (only_filled and is_empty(v))]
    say = log or (lambda s: None)
    say(f"{critic_model}: judging {len(keys)} outputs of {run_dir.name}")

    def progress(n: int, total: int, c: Critique) -> None:
        if n == total or n % 100 == 0:
            say(f"  {n}/{total}")

    crits = critic.critique_outputs(task, items, outputs, peers=peers, keys=keys, model=critic_model,
                                    experiment=experiment, progress=progress)
    rows = []
    for k, c in crits.items():
        row = {"key": key_str(k), "critic_model": critic_model}
        row.update(to_jsonable(c))
        row["checked"] = c.checked
        rows.append(row)
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".partial")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return crits


def main(argv: Sequence[str] | None = None) -> int:
    from .task import JsonTask

    ap = argparse.ArgumentParser(description="Judge a loop run's v0 outputs with any critic; act on nothing.")
    ap.add_argument("--task", required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--split", required=True, help="the split the run used (its items are judged)")
    ap.add_argument("--critic-model", default=None, help=f"default {config.CRITIC_MODEL}")
    ap.add_argument("--out", type=Path, default=None, help=f"default <run-dir>/{OUTPUT_FILE}")
    ap.add_argument("--only-filled", action="store_true")
    ap.add_argument("--gateway", default=None, help=f"default {config.GATEWAY_URL}")
    ap.add_argument("--experiment", default="")
    args = ap.parse_args(argv)
    task = JsonTask.load(args.task)
    model = args.critic_model or config.CRITIC_MODEL
    experiment = args.experiment or f"{Path(args.run_dir).name}/critique_only/{args.split}"
    with config.override({"GATEWAY_URL": args.gateway} if args.gateway else {}):
        crits = critique_only(task, args.run_dir, items=task.items(args.split), critic_model=model,
                              experiment=experiment, out_path=args.out, only_filled=args.only_filled,
                              log=lambda s: print(s, file=sys.stderr, flush=True))
    faults = sum(1 for c in crits.values() if c.status == "fault")
    print(json.dumps({"judged": len(crits), "faults": faults, "critic_model": model}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
