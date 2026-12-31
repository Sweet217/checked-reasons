# Study v3: the run book

The exact command sequence for study v3 (Witnessed Repair, `notes/v3-preregistration.md`): the checks, the pilot
in a session of its own, the freezes and the record, one night, the openings and the analysis, with time estimates
from v2's measured per-call times. Every command runs from the repository folder, and every command of the study
starts with `CR_STUDY=v3`: a command without it is a v1 command and reads and writes v1's files. Nothing here reads
gold before its opening, and every step after the freezes is checked by the scripts themselves (each refuses with
its reason).

```
cd ~/job-applications/checked-reasons
```

Keep the lid open and the machine on power for the pilot and the night. The runners start `caffeinate -i`, which
keeps the machine from idle sleep, not from a closed lid.

## Where v3's files go

| What | v2 | v3 |
|---|---|---|
| runs, freezes, stage seals, queue, cache | `results/v2/` | `results/v3/` |
| pilot records (tracked, committed before F1) | none | `results/v3/pilot/` |
| call log | `results/v2/calls/v2.jsonl` | `results/v3/calls/v3.jsonl` |
| gateway script | `scripts/gateway_experiment.sh` | `scripts/gateway_experiment_v3.sh` |
| splits | `data/splits_v2.json` | `data/splits_v3.json` |
| conditions | `tasks/conditions_v2.json` | `tasks/conditions_v3.json` |
| planted prompts and causes | `tasks/<task>.json`, `tasks/planted_registry.json` | `tasks/v3/planted/`, `tasks/v3/PLANTED.sha256`, `tasks/v3/planted_registry.json` |
| witnesses' relation, near-duplicate list | none | `tasks/v3/relations.json`, `tasks/v3/cord_neardup.json` |
| opening markers | `reference/v2/` | `reference/v3/` (`dev_opened.json`, `opened.json`) |
| pid and log files | `results/v2/run/` | `results/v3/run/` |

v3's settings are the "v3" row of `_STUDIES` in `checked_reasons/config.py`: the tasks e2e, banking77 and cord (no
squad2), folds 1 and 2 (`FOLD_SEEDS` 1, 2), `SPLIT_SEED` 3, v2's K1 and K3 settings (not used by WR), the witness
settings (`REPAIR_VERDICTS`, `REPAIR_LEXICAL`, `REPAIR_RELATIONS`, `REPAIR_SOURCE`), REFLECT's rounds budget
(`REFLECT_BUDGET` "rounds", `REFLECT_BUDGET_ROUNDS` 3) and v3's planted prompts (`PLANTED_PROMPTS` "v3/planted").

## The queue

`CR_STUDY=v3 uv run python -I scripts/run_night.py --plan` prints it: 46 jobs, one night, tier 1 only. In priority
order, so a night that runs out of time cuts REFLECT before WR:

| Block | Jobs | Runs |
|---|---|---|
| S | `smoke` | the smoke check on v1's smoke ids: v0 natural and v0 planted, no placebo; parse failures at most 5% and every answer in v3's call log (the pilot's cached answers count) |
| A0 | `A0` | the dev task passes of folds 1 and 2, v0 only, each variant a task has, and the 99 R0 task repeats (33 per task) |
| A1 | `A1` | the critiques of those v0 outputs only (no second read, no placebo, no R0 judge repeats); REFLECT's first round reads them from the cache |
| H0 | 5 | BASE natural of each task and BASE planted of e2e and cord, on the held-out split |
| H | 5 + 10 + 10 | WR on each task and variant (kind repair_fixed, on the sealed BASE outputs), then REFLECT on each task, fold and variant with the rounds budget, then the held-out run of each REFLECT run |
| G | 10 | REFLECT-gate (kind reflectgate, derived, no call) on each task, fold and variant |
| seal | 3 | the dev stage seal (the 10 REFLECT dev runs), the dev opening, and last the held-out stage seal (30 held-out runs) |

banking77 has no planted variant: its planted causes and their spares failed the pilot (pre-registration, section
10; `PLANTED_TASKS` in `checked_reasons/config.py`).

Every job waits for what it reads: A0 and H0 for the smoke, A1 for A0, WR for its BASE run, REFLECT for A1 (not
for WR), a REFLECT held-out run for its dev run, REFLECT-gate for its REFLECT held-out run, WR and BASE. A failed
smoke check therefore stops every later call. Once the held-out stage is sealed or its gold is open, every v3
held-out job is refused.

## Before the night (once)

1. **The code is final and the gates pass.** The tests, then the dry run of the queue and both earlier studies'
   freeze checks:

   ```
   PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider
   CR_STUDY=v3 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider
   CR_STUDY=v3 uv run python -I scripts/run_night.py --plan    # 46 jobs; the held-out seal expects 30 runs
   CR_STUDY=v2 python3 -I -B scripts/freeze.py check           # F1 ok, F2 ok, F3 ok
   CR_STUDY=v1 python3 -I -B scripts/freeze.py check           # only the known failures
   ```

   v1's check on main fails F1 on `checked_reasons/task.py` and `scripts/gateway_experiment.sh` and F3 on
   `checked_reasons/apply.py`, `checked_reasons/conditions.py`, `cr_eval/__init__.py` and `cr_eval/reference.py`,
   and nothing else (v1 checks at tag `v1`). `tests/test_run_night_v3.py` runs the v3 queue to both stage seals
   with stubbed models (`test_a_synthetic_three_task_queue_reaches_both_seals`), which is the dry run of the seals.

2. **The splits, the near-duplicate list and the planted files reproduce.** Each reads ids and inputs only and
   writes nothing:

   ```
   CR_STUDY=v3 uv run python -I scripts/make_splits.py --check   # data/splits_v3.json: reproduced exactly
   CR_STUDY=v2 uv run python -I scripts/make_splits.py --check   # v2's file is unchanged
   uv run python -I scripts/neardup_v3.py --check                # tasks/v3/cord_neardup.json (10 receipts)
   python3 -I -B scripts/build_planted_v3.py --check             # planted prompts: ok, with the two sha256
   ```

   The planted system prompts' sha256 must be e2e 83fc972a... and cord 6795d0c7...
   (full values in the pre-registration, section 10).

3. **The design records the pre-registration cites are committed** under `notes/results/`: the blind draft of the
   planted causes and the two reach probes that `tasks/v3/planted_registry.json` names in its draft note
   (pre-registration, sections 4.3 and 15). They are read, never run.

4. **The experiment gateway on port 8100, writing v3's call log.** Port 8100 must be free: an instance still
   running for v2 would answer the health check and write v2's log (stop it first; its pid is in
   `results/v2/run/gateway8100.pid`). Redis and Ollama run as for the live gateway on port 8000, which is never
   touched.

   ```
   CR_STUDY=v3 sh scripts/gateway_experiment_v3.sh --print | grep GATEWISE_CALL_LOG  # results/v3/calls/v3.jsonl
   mkdir -p results/v3/run
   CR_STUDY=v3 nohup sh scripts/gateway_experiment_v3.sh > results/v3/run/gateway8100.log 2>&1 &
   echo $! > results/v3/run/gateway8100.pid
   curl -s http://127.0.0.1:8100/healthz
   ```

   v3 has its own copy of the script, which accepts only `CR_STUDY=v3`: with it unset or set to another study it
   exits 2 before it reads or writes anything. Started, it writes `results/v3/run/gateway8100.json` (the gateway's
   pid, the study, the port and the call log), and the pilot, the preflight and the night refuse unless that record
   names v3, port 8100 and `results/v3/calls/v3.jsonl` and its pid is the running gateway that listens on the port
   (or its parent). The gateway stays up for the pilot and the night.

5. **The pilot, in a session of its own, before F1.** It runs every v3 arm on the effect split only (v1's smoke,
   room and fold-3 ids: 74 e2e, 110 banking77 and 74 cord items), with experiment names under "pilot/", and
   writes `results/v3/pilot/` (never `results/v3/runs/`). It refuses any other split and any study but v3, and it
   reads no gold.

   ```
   CR_STUDY=v3 uv run python -I scripts/pilot_v3.py --dry-run     # the steps and their call caps; no call
   CR_STUDY=v3 nohup uv run --offline python -I -u scripts/pilot_v3.py > results/v3/run/pilot.log 2>&1 &
   tail -f results/v3/run/pilot.log
   cat results/v3/pilot/effect_check.json                         # each cause: its count, at least 3; parse failures
   ```

   Per task and variant: BASE, WR, a one-round REFLECT and its final prompt, REFLECT-gate; then the planted effect
   check per task. It writes `results/v3/run/pilot.pid` itself, so a night started meanwhile waits for it; do not
   write it by hand. It resumes: a step whose folder holds a finished manifest is found done.

   Estimate, from v2's per-call times: about 0.5 to 1 h (the BASE passes about 0.1 h, the five one-round REFLECT
   runs about 0.25 h, their final prompts about 0.1 h; WR and REFLECT-gate almost nothing). If every one-round
   REFLECT spent its whole cap (`--dry-run`: e2e 112 task and 900 critic calls per variant, banking77 148 and 152,
   cord 112 and 788), it would take about 3 h.

   After it: only code bugs may be fixed, each logged in `notes/decisions.md`. A cause whose effect check fails is
   replaced by its spare once, by hand: write the spare's `prompt_edit` into the registry and make it the active
   cause, add a rule for its own effect check to `EFFECT_RULES` in `scripts/pilot_v3.py`, rebuild with
   `python3 -I -B scripts/build_planted_v3.py` and check it with `--check`, move that task's planted pilot folders
   aside (rename, never delete) and run the pilot again with `--tasks <task>`. A spare that fails too is dropped: set
   it inactive in the registry, and take a task left with no cause out of `PLANTED_TASKS` in
   `checked_reasons/config.py`.
   Either way the pre-registration (sections 9 and 10) names the change before the record. Then the pilot's
   records are committed.

6. **The pre-registration and the analysis script are final.** The record (step 8) fixes their sha256, so any
   change after it needs `--deviation` at the analysis or refuses it (see "When something goes wrong").

7. **The three freezes, into `results/v3/frozen/`.** Ollama must be up (the probe reads its version, tags and the
   model metadata; it loads no model).

   ```
   CR_STUDY=v3 python3 -I -B scripts/freeze.py F1 --dry-run --no-probe    # writes nothing
   CR_STUDY=v3 uv run python scripts/freeze.py F1
   CR_STUDY=v3 uv run python scripts/freeze.py F2
   CR_STUDY=v3 uv run python scripts/freeze.py F3
   CR_STUDY=v3 uv run python scripts/freeze.py check F1 F2 F3 --probe
   CR_STUDY=v2 python3 -I -B scripts/freeze.py check                      # still F1 ok, F2 ok, F3 ok
   CR_STUDY=v1 python3 -I -B scripts/freeze.py check                      # still only the known failures
   ```

   They are v2's three layers with v3's files. F1 adds `checked_reasons/studytask.py`, the planted files
   `tasks/v3/planted/*.json` and their hash list `tasks/v3/PLANTED.sha256` (which F1's build verifies), hashes
   `data/splits_v3.json` with both earlier splits files, and takes the gateway settings from
   `CR_STUDY=v3 scripts/gateway_experiment_v3.sh --print`. F2 adds `checked_reasons/witness.py` and
   `tasks/v3/relations.json`. F3 adds `checked_reasons/repair.py`, `tasks/v3/planted_registry.json` and
   `tasks/conditions_v3.json`; its config hash fixes the v3 settings, and its thresholds list the new ones. As in
   v2, F3 has no input from any run, so it is written right after F2.

8. **The analysis record, before any run of v3.** The analysis script refuses it once v3 has a run folder, a night
   queue or a stage seal (the pilot's folder is not a run folder):

   ```
   CR_STUDY=v3 uv run python -I scripts/make_figdata.py --record
   ```

   A skipped record cannot be made later. The preflight and the night, before any call, refuse unless
   `results/v3/frozen/analysis.json` reads, names v3 and holds its copy of the freezes.

9. **The preflight** (reads only): no other runner, caffeinate, the experiment gateway healthy and not the live
   one, its start record naming v3's call log (step 4), the live gateway idle, nothing else on Ollama, the model
   digests as in F1, F1 to F3 check, the analysis record (step 8), 1 GB free.

   ```
   CR_STUDY=v3 uv run python -I scripts/run_night.py --preflight
   ```

## The night

Keep the laptop's lid open and the power in: `caffeinate -i`, which the runner starts, does not stop the sleep of a
closed lid (the first pilot lost four hours to it). Start it by 21:00. The runner stops starting jobs at 07:00 (`--stop-at HH:MM`, or `none`), and a job that is
running is never cut.

```
NIGHT=$(date +%Y-%m-%d)
CR_STUDY=v3 nohup uv run --offline python -I -u scripts/run_night.py --night "$NIGHT" \
    > results/v3/run/night.log 2>&1 &
tail -f results/v3/run/night.log
```

Do not write the night's own pid into `results/v3/run/`: the runner waits for every live runner named there, and
it would wait for itself. To split it as v2 did, run `--blocks S A0 A1 H0` first and the whole queue after; the
whole queue finds the done jobs done.

Estimates from v2's per-call times (the dry run of `plan_v3`; every block without the cache):

| Block | Work | Expected | If every REFLECT dev run spent its whole cap |
|---|---|---|---|
| S | 10 items x 2 prompts x 3 tasks (mostly answered from the pilot's cache) | 0.01 h | 0.01 h |
| A0 | 2 x 72, 2 x 120 and 2 x 72 dev items, each variant a task has, plus R0 | 0.19 h | 0.19 h |
| A1 | the critiques of A0's v0 outputs | 1.97 h | 1.97 h |
| H0 | 2 x 400, 1 x 600 and 2 x 84 held-out items | 0.38 h | 0.38 h |
| H, WR | 5 runs; calls only for re-asks (banking77 intent and evidence, e2e near) | 0.07 h | 0.07 h |
| H, REFLECT dev | 10 runs; expected per run e2e 0.111 h, banking77 0.045 h, cord 0.126 h | 1.13 h | about 17.2 h (per run e2e 1.97, banking77 0.38, cord 1.95) |
| H, REFLECT held-out | 10 runs on the whole held-out split; 0 s when the final prompt is still v0 | 0.78 h | 0.78 h |
| G and the seals | derived, no call; the dev opening | under 1 min | under 1 min |
| **the night** | | **about 4.5 h** | **about 21 h** |

The hours were estimated with banking77's planted variant still in the plan, so the night should take a little less.

REFLECT's caps for three rounds at v3's dev sizes are 330 task and 2,652 critic calls on e2e, 474 and 486 on
banking77, 330 and 2,322 on cord. They are a hard upper bound that is not expected to bind; if the night reaches
07:00 first, it stops starting jobs, and the same command the next evening (same `--night`) finds every done job
done and goes on from the cut, REFLECT's held-out runs of fold 2 and block G last.

## After the night: the seals, the held-out opening and the analysis

```
CR_STUDY=v3 uv run python -I scripts/run_night.py --night "$NIGHT" --plan    # every job done
CR_STUDY=v3 uv run python scripts/seal.py status                              # every run and both stages verify
CR_STUDY=v3 uv run python -I scripts/open_reference.py status                 # dev open, heldout not yet
CR_STUDY=v3 uv run python -I scripts/make_figdata.py --check --out ../v3-check    # gold-free; the BASE-equality gate
CR_STUDY=v3 uv run python -I scripts/open_reference.py check heldout          # what would refuse; writes nothing
CR_STUDY=v3 uv run python -I scripts/open_reference.py heldout                # reference/v3/opened.json, once
CR_STUDY=v3 uv run python -I scripts/make_figdata.py --night "$NIGHT"        # results/v3/figdata/
```

The dev opening is a job of the queue (`reference/v3/dev_opened.json`), after the dev stage seal. The held-out
opening is made by hand, once, after the held-out stage seal. The gold-free check runs the BASE-equality gate
before anything else: a WR or REFLECT-gate run that fails it, or whose recorded BASE sha256 differs from the sealed
BASE file, refuses the analysis in both modes, with or without `--deviation`. The default mode of
`make_figdata.py` then needs both openings, the record made before the first v3 night queue started, the freezes and
their files as the record found them (or a deviation, below), the seals verifying, and the queue stopped. With more
than one night, it reads every night queue of v3.

## When something goes wrong

* **Resume after a stop, a crash or a failed job.** Run the same command again with the same `--night`. Every done
  job is found done, every call made before is answered from the cache, and a folder left by an interrupted job is
  moved aside (never deleted).
* **Stop the night now.** `pkill -INT -f scripts/run_night.py`: the queue state is saved and the running job is
  recorded as interrupted. Prefer the stop time.
* **One job again.** `CR_STUDY=v3 uv run --offline python -I -u scripts/run_night.py --night "$NIGHT" --only <job id>`
  (its dependencies must be done). `--only` with no job id and `--blocks` with no block name are refused.
* **The pilot or the night refused the gateway** ("no start record of the experiment gateway", or "not this
  study's call log"): the instance on port 8100 was not started with `scripts/gateway_experiment_v3.sh` and
  `CR_STUDY=v3` as in step 4. Stop it and start it again as in step 4; nothing was called.
* **The night refused for want of the record** ("no analysis record"): step 8 was skipped. The night refused before
  any call and wrote no queue, so make the record as in step 8 and start the night again.
* **The night refused the conditions file** (it overrides a place or path setting, such as `STUDY_TASKS`,
  `PLANTED_TASKS`, `PLANTED_REGISTRY`, `PLANTED_PROMPTS` or `REPAIR_RELATIONS`): the file is not the frozen one. Restore it; F3's
  check reports the change.
* **The smoke check failed.** Nothing after it ran. Read `results/v3/runs/smoke/smoke_check.json`. On parse
  failures, the parser files are the only ones a freeze lets change (`CR_STUDY=v3 uv run python scripts/freeze.py
  amend F1 <file> --reason "..."`), and the analysis then runs with `--deviation` and the reason. On the call log
  ("not in the call log"), the gateway writes another log: stop it, start it as in step 4, move aside (rename, do
  not delete) `results/v3/cache/` and `results/v3/runs/smoke/`, and run the night again.
* **A WR or REFLECT-gate run failed its BASE-equality check.** It raised before writing its outputs and is not
  sealed. The check is the method's invariant, so this is a bug in `checked_reasons/repair.py` or
  `checked_reasons/witness.py`, files F2 and F3 compare: such a change cannot be analyzed as v3. Log it in
  `notes/decisions.md` and report v3 as stopped.
* **REFLECT ran past the stop time.** The cut order leaves WR whole. Run the same command the next evening.
* **The held-out seal refused.** When the missing runs are done (the refusal names them):
  `CR_STUDY=v3 uv run python -I scripts/seal.py heldout --all --expect results/v3/night/$NIGHT/heldout_expect.json`.
* **A pause for another runner.** While a pid file in `results/v3/run/` (not `gateway*`) names a live process of
  this repository's scripts (the pilot's `pilot.pid` among them), the night waits for it and logs every 5 minutes
  (`--no-wait` refuses instead).
* **v1's options.** `--tiers 2`, `--tiers 3`, `--d-tier2` and `--call-log` are refused under v3, as under v2.
* **A fix after the record.** As in v2 (docs/V2-RUNBOOK.md, "A fix after the record", and the pre-registration,
  section 16): a freeze taken again after the record (move the old `results/v3/frozen/F<n>.json` aside to
  `results/v3/frozen/superseded/`, never delete it, and take every later layer again too) and a provenance file
  that changed may pass, only with `--deviation "<reason>"`, and every output's header lists each. A change to a
  file or setting a freeze compares (the witnesses, the repair code, the planted files, the relations file, the
  registry, the conditions file, the config hash, the scorers, the task files and the data) refuses the analysis
  even with `--deviation`.
* **The budget model.** `scripts/budget.py` models v1's plan and refuses under any other study; the estimates here
  are v3's, from v2's per-call times.
