# Checked Reasons

Prompt correction without gold labels. Checked Reasons automates the reasoning behind each correction to a prompt:

1. it finds failures in a model's outputs;
2. it gives each failure a typed reason checked against the input (a verdict from a closed list plus a verbatim
   quote, or a code witness);
3. a reason that recurs becomes a rule;
4. the rule is written into the prompt as an instruction, in the field's rules slot;
5. the affected items are re-run and re-verified;
6. the correction is kept only if it fixes what it targeted and breaks no more than a content-free edit breaks.

The product is a versioned prompt: every kept correction is one new version, no output is ever patched, so the
final prompt runs unchanged on items the loop never saw. The judges read the task's spec and the input, never the
prompt they correct. Gold labels are opened in three steps, once each: a small room sample before the loop is
frozen, the dev folds after the main-tier dev runs (folds 1 and 2, the 32 runs of `results/frozen/dev_seal.json`)
are sealed, and the held-out split after the held-out runs are sealed. The other dev runs (fold 3, the ablations,
ORACLE and the tier 2 and 3 conditions) are in no stage seal; every call they made came after the dev opening.

## Scope: what "any task" means here

The method runs on any task whose output can be written as named, typed fields (span, short text, label, number,
list, boolean) and whose fields can be checked against an input the model was shown: extraction, slot filling,
span QA, closed-label classification, numbers from text. A new task needs only data: a task spec (fields,
definitions, allowed values, empty rules, the starting prompt with one rules slot per field) and a parse profile
(number format and spelling aliases).

It does not cover, and this repository makes no claim about, three kinds of task. The first is open generation
(summaries, translation, code), where no closed verdict or quote check decides a fault. The second is answers that
come from world knowledge or multi-step reasoning rather than the input: the input holds no quote that settles
them, so their faults are seldom "checked" and the method mostly records them in the worklist. The third is
multi-turn or tool-using agents. Long inputs are supported by the code (retrieval, a second window) but never ran
here: `data/splits.json` (`long_inputs`) records no input over `WHOLE_INPUT_MAX_CHARS` in any dev split, and
held-out outputs are never critiqued. The evidence here is four short-input tasks, with one task model in the main
conditions and models of one family throughout. "Any task" is the design goal; "these four kinds of task" is what
is measured.

## Tasks

| Id | Task type | Dataset | Output fields |
|---|---|---|---|
| squad2 | span QA with unanswerable questions | SQuAD 2.0 dev set | answer (a span, may be empty) |
| e2e | slot extraction from a short text | E2E NLG, cleaned | name, near (names); eatType, food, priceRange, customerRating, area (labels); familyFriendly (yes/no) |
| banking77 | closed-label classification with a grounded reason | Banking77 | intent (77 labels); evidence (a quote, checked by code) |
| cord | number extraction | CORD v2 receipts | subtotal, service, tax, total, cash, change (amounts); items (count) |

The specs and starting prompts in `tasks/` were written from each dataset's public documentation before any item,
gold value or model output was seen, except that the cord spec and planted prompt were changed at the smoke check
by the spare rule fixed beforehand (decision D11); their hashes are in `tasks/FROZEN.sha256`. Data credits and
licenses: [ATTRIBUTION.md](ATTRIBUTION.md).

## Layout

- `checked_reasons/`: the method (standard library only). It never imports `cr_eval` and never opens `reference/`.
- `cr_eval/`: scoring, statistics and audits; the only code that reads gold, and only through its three openings.
- `tasks/`: task specs, parse profiles, prompts, the conditions and the planted causes, frozen hashes.
- `scripts/`: downloads, builds, freezes, runs, scoring.
- `data/`: the split ids (`splits.json`), the download log and the sha256 of every download.
- `reference/`: the opening markers only; the gold stays local.
- `results/`: the run records (`runs/`), the freezes, seals and analysis record (`frozen/`), the compressed gateway
  call log (`calls/`), the night's queue (`night/`), the run logs (`run/`), the measured budget (`budget/`), the
  room gate result (`room_gate.json`) and the runs and freezes set aside at the restart (`superseded/`,
  `frozen/superseded/`).
- `paper/`: the paper's source (`parts/`) and its build (`build.py`, `figures.py`).
- `notes/`: the engineering log, the decisions and the pre-registration, dated.
- `tests/`: the test suite (a stub model server, no real model).

## Status

The runs ended on 2026-12-29. 295 of the 313 run folders in `results/runs/` are sealed. Each of their `seal.json`
files holds the sha256 of every other file in the folder and the range of the run's lines in the call log (first
and last line, times and call ids), with the hash of the log up to the seal. The stage seals list 32 dev runs
(`results/frozen/dev_seal.json`) and 157 held-out runs (`heldout_seal.json`). The other 18 folders carry no run
seal: the shared first passes (A0, A1 and their fold3 copies, which `seal.py run` cannot seal since they write no
prompt file), the room run (its passes are hashed in `reference/room_opened.json`) and the smoke checks (smoke,
smoke-cord-spare-trial, judge-smoke, judge-smoke-planted, the eight loop-smoke folders and
reflect-smoke.e2e.planted). The held-out analysis is written down in
`notes/preregistration.md`, and the sha256 of that file and of the analysis script (`scripts/make_figdata.py`)
were recorded in `results/frozen/analysis.json` at 2026-12-29 23:22 UTC, after the dev opening and before the
held-out one. When this repository was made public, on 2026-12-30, the held-out answers had not been opened:
their opening marker (`reference/opened.json`) and the scores and figure data that need them (`results/scores/`,
`results/figdata/`) do not exist yet. The paper in `paper/` is a draft until they do.

Records written during the runs keep the absolute paths of the machine they ran on. They are left as written: the
sealed records because their seals hash every file, and the unsealed ones (the run logs in `results/run/` and a few
files in the unsealed folders) so that every record stays as the runs wrote it.

## Running it

```
uv sync
uv run pytest
```

The tests never call a model: they use a stub server. The tests that need the built data
(`data/<task>/items.jsonl`) skip until it is rebuilt (below).

Every model call goes through [gatewise](https://github.com/Sweet217/gatewise), a local OpenAI-style gateway in
front of Ollama. The runs used its public commit 1f94ea0: F1 (`results/frozen/F1.json`, `environment.gatewise`)
marks that checkout as having uncommitted changes, but its hashes of `gateway/*.py`, `pyproject.toml` and `uv.lock`
match that commit. The client's default address is `CR_GATEWAY_URL` (default `http://localhost:8000`). The run
scripts (`scripts/run_night.py`, `run_task_passes.py`, `run_judges.py`) ignore it: they use the experiment instance
on port 8100, which `scripts/gateway_experiment.sh` starts (decision D8 in `notes/decisions.md`), take `--gateway`
to change it, and refuse port 8000 unless `--allow-live-gateway` is given.

In the main conditions the task model is qwen2.5:1.5b and the critic and the other judges are qwen3:8b. Three tier
3 conditions change one role (`tasks/conditions.json`): J1.5 makes the critic and the confirmation qwen2.5:1.5b,
J32 makes them qwen3:32b, and SELF8 (with its held-out runs and BASE-SELF8) makes the task model qwen3:8b.

No item file or reference file is in the repository (the Data paragraph of decision D2); the run records and the
call log do quote the inputs, see [ATTRIBUTION.md](ATTRIBUTION.md). To rebuild the data, `scripts/fetch_data.py`
and `scripts/fetch_cord.py` download the pinned sources into `raw/`, and the `scripts/build_<task>.py` scripts
write `data/` and `reference/` from them; each script's docstring gives its command. `scripts/fetch_cord.py` needs
pyarrow (the runs used 20.0.0), which the uv environment does not hold: run it with a Python 3.11 or later that
has pyarrow. The fetch scripts record their own fetch times in `data/downloads.json`, so restore the committed file
(`git checkout data/downloads.json`) before checking, and check the downloads with
`shasum -a 256 -c data/RAW.sha256`. Then `scripts/make_splits.py --check` recomputes the splits, and
`scripts/freeze.py check F1 F2 F3` compares every frozen file with its hash (the scripts recorded under
`provenance` are hashed but not compared). On a clean rebuild all three freezes check.

`scripts/seal.py status` checks every run seal and both stage seals against the records and the call log (it reads
the `.gz`). It prints FAILED lines but always exits 0; `scripts/seal.py verify <run_id>` gives an exit code.

## License

MIT for the code, see [LICENSE](LICENSE). The datasets keep their own licenses, and the run records in `results/`
that quote them are shared under those licenses: see [ATTRIBUTION.md](ATTRIBUTION.md).
