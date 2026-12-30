# Study v2: the run book

The exact command sequence for study v2, over two nights, with time estimates from v1's measured rates. Every
command runs from the repository folder and starts with `CR_STUDY=v2`: a command without it is a v1 command and
reads and writes v1's files. Nothing here reads gold before its opening, and every step after the freezes is
checked by the scripts themselves (each refuses with its reason).

```
cd ~/job-applications/checked-reasons
```

Each night has its queue in `results/v2/night/<night>/queue.json`, named by the date it starts (`NIGHT1` and
`NIGHT2` below; `--night` names it). Night 2 runs the whole queue and finds night 1's jobs done. A run of some jobs
only (`--only`, `--blocks`) records only those jobs, so the analysis reads every night queue of v2 in the order
they started: a job is done when any night recorded it done, and any other job has the status of the last night
that recorded one (notes/v2-preregistration.md, section 5). Rerun a job under the night it belongs to
(`--night "$NIGHT2"`) when you can, so its queue stays whole. Two nights that start on the same date share one
queue folder, which works the same way. `R_NIGHT_HOURS` adds up the span of every night queue.

## Where v2's files go

| What | v1 | v2 |
|---|---|---|
| runs, freezes, stage seals, queue, cache | `results/` | `results/v2/` |
| call log | `results/calls/night1.jsonl` | `results/v2/calls/v2.jsonl` |
| splits | `data/splits.json` | `data/splits_v2.json` |
| conditions | `tasks/conditions.json` | `tasks/conditions_v2.json` |
| opening markers | `reference/` | `reference/v2/` (`dev_opened.json`, `opened.json`) |
| pid and log files of the night | `results/run/` | `results/v2/run/` |

The settings that differ (config.py, one row per study): v2 has folds 1 and 2 only (`FOLD_SEEDS` 1, 2), its own
split seed (2), K1 at field level (`K1_FIELD_MIN` 3, equal to `MIN_SUPPORT`), K3's binomial control test
(`K3_TEST` binomial, `K3_ALPHA` 0.05), and the openings dev (folds 1 and 2) and heldout, with no room opening.

## The queue

`CR_STUDY=v2 uv run python -I scripts/run_night.py --plan` prints it (114 jobs). In priority order, so a night that
runs out of time cuts the descriptive D runs before the held-out runs of the confirmatory B and C:

| Block | Jobs | Runs |
|---|---|---|
| S | `smoke` | the smoke check on v1's smoke ids: 10 items x 3 prompts x 4 tasks; then the task role's parse failures over the whole smoke at most 5%, and every smoke answer found in v2's call log |
| A0 | `A0` | the dev task passes of folds 1 and 2 (v0 and placebo, both variants) and the 100 R0 task repeats, drawn from those dev passes (v1 drew them from its held-out and dev passes) |
| A1 | `A1` | the judges on folds 1 and 2 and the R0 judge repeats |
| H0 | 12 | the BASE and PLACEBO held-out passes: BASE natural, BASE planted, PLACEBO natural per task |
| B | 16 | CR on every task, fold and variant |
| C | 16 | REFLECT on the same, its budget read from its CR run's lines in the call log, with the floor of one round |
| H | 32 | the held-out run of every B and C run, on the whole held-out split |
| D | 16 | CR-floorK3 (v2 with K3's v1 floor rule) on the same |
| H | 16 | the held-out run of every D run |
| seal | 3 | the dev stage seal, the dev opening, and last the held-out stage seal |

Every dev and held-out job waits for what it reads: A0 and H0 for the smoke, A1 for A0, CR for A1, REFLECT for its
CR run, CR-floorK3 for A1 and its CR run, a held-out run for its dev run. A failed smoke check therefore stops every
later call. CR-floorK3 waits for CR because the response cache has no run in its key: run first, it would answer
CR's calls up to its first different K3 decision from the cache, and CR's call log lines (REFLECT's budget) would be
short.
A held-out run whose final prompt is still v0 is answered from H0's cache (no call); the queue records
`prompt_changed` for each held-out run. The held-out seal expects the 60 held-out runs (12 + 48), and the dev seal
waits for the 48 dev runs.

## Before night 1 (once)

1. **Everything the study runs is final.** The freezes hash the code, the tasks, the data and the settings as they
   are, and the analysis record fixes the run scripts (`scripts/run_night.py`, `scripts/seal.py`,
   `scripts/score_all.py`), a copy of what each freeze holds and `notes/v2-preregistration.md`, which must exist.
   A change after the record needs `--deviation` at the analysis, or refuses it (see "When something goes wrong").
   The tests pass:

   ```
   PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider
   CR_STUDY=v2 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest -q -p no:cacheprovider
   ```

   Every test starts as v1 whatever `CR_STUDY` is, and the v2 tests set v2's settings themselves, so the suite
   passes the same both ways.

2. **The three freezes, into `results/v2/frozen/`.** Ollama must be up (the probe reads its version, tags and the
   model metadata; it loads no model).

   ```
   CR_STUDY=v2 uv run python scripts/freeze.py F1
   CR_STUDY=v2 uv run python scripts/freeze.py F2
   CR_STUDY=v2 uv run python scripts/freeze.py F3
   CR_STUDY=v2 uv run python scripts/freeze.py check F1 F2 F3 --probe
   ```

   They are v1's three layers with v2's files. F1: the task specs, prompts and parse profiles, `data/splits_v2.json`
   and the items, the reference files (hashes only), the client and parser, the experiment gateway's settings as
   `CR_STUDY=v2 scripts/gateway_experiment.sh --print` gives them (its call log is v2's), the gatewise commit, the
   Ollama version and service settings, and the model digests. F2: the judge layer, unchanged from v1's list. F3:
   the config hash with v2's settings (the thresholds include `K1_FIELD_MIN`, `K3_TEST` and `K3_ALPHA`), the
   templates, the loop, REFLECT, `tasks/conditions_v2.json`, the planted registry and the scorers. **How F3 maps:**
   v1's F3 also hashed the room gate result, which came from a room pass after F1, so v1 wrote F3 the next
   evening. v2 has no room gate, so F3 has no input from any run: it is written right after F2, before any call,
   and nothing in it is skipped but the room gate file.

3. **The analysis record, before any run of v2.** The analysis script refuses it once v2 has a run folder, a
   night queue or a stage seal, so it is made now, after the three freezes:

   ```
   CR_STUDY=v2 uv run python -I scripts/make_figdata.py --record
   ```

   A skipped record cannot be made later. So the preflight (step 5) and the night itself, before any call, refuse
   unless `results/v2/frozen/analysis.json` reads, names v2 and holds its copy of the freezes ("no analysis
   record"), and the analysis refuses without it even with `--deviation`: the copy is what a freeze taken again is
   checked against.

4. **The experiment gateway on port 8100, writing v2's call log.** Port 8100 must be free: an instance still
   running for v1 would answer the health check and write v1's log (stop it first; its pid is in
   `results/run/gateway8100.pid`). Redis and Ollama run as for the live gateway on port 8000, which is never
   touched.

   ```
   CR_STUDY=v2 sh scripts/gateway_experiment.sh --print | grep GATEWISE_CALL_LOG   # ends in results/v2/calls/v2.jsonl
   mkdir -p results/v2/run
   CR_STUDY=v2 nohup sh scripts/gateway_experiment.sh > results/v2/run/gateway8100.log 2>&1 &
   echo $! > results/v2/run/gateway8100.pid
   curl -s http://127.0.0.1:8100/healthz
   ```

   The call log file appears with the first call. Started with `CR_STUDY=v2`, the script first writes
   `results/v2/run/gateway8100.json`: the gateway's pid, the study, the port and the call log it exported. The
   preflight, and the night itself before any call, refuse unless that record names v2, port 8100 and
   `results/v2/calls/v2.jsonl`, its pid is still a running gateway, and the process listening on port 8100 is that
   pid or its child (the script execs `uv run`, whose python child serves the port); an instance started without
   `CR_STUDY=v2`
   writes no such record, so it is refused before the smoke. The night never waits for a pid file whose name
   starts with `gateway` (a service). The smoke check confirms it once more: every smoke answer must be in v2's
   log, or the smoke fails before any dev or held-out call.

5. **The preflight** (reads only): no other runner, caffeinate, the experiment gateway healthy and not the live
   one, its start record naming v2's call log (step 4), the live gateway idle, nothing else on Ollama, the model
   digests as in F1, F1 to F3 check, the analysis record (step 3), 1 GB free.

   ```
   CR_STUDY=v2 uv run python -I scripts/run_night.py --preflight
   ```

## Night 1: smoke, first pass, BASE and PLACEBO held-out passes

```
NIGHT1=$(date +%Y-%m-%d)
CR_STUDY=v2 nohup uv run --offline python -I -u scripts/run_night.py --night "$NIGHT1" --blocks S A0 A1 H0 \
    > results/v2/run/night1.log 2>&1 &
tail -f results/v2/run/night1.log
```

Do not write the night's own pid into `results/v2/run/`: the runner waits for every live runner named there, and
it would wait for itself. It stops starting jobs at 07:00 (`--stop-at HH:MM` or `none` to change it). After it:

```
CR_STUDY=v2 uv run python -I scripts/run_night.py --night "$NIGHT1" --plan    # smoke, A0, A1 and H0 done
cat results/v2/runs/smoke/smoke_check.json                                     # passed, parse share, call log
```

Estimates from v1's per-item rates (seconds per item; the first pass per item of one task and fold, both variants,
A0 and A1 together; a held-out pass per item and pass):

| Step | Items | v1 rate (s per item) | Estimate |
|---|---|---|---|
| smoke | 120 calls | 0.39 to 0.86 per call (v1: 120 calls in 1 min 14 s) | 1 to 2 min |
| first pass, squad2 | 2 x 90 | 6.4 to 10.4 | 0.32 to 0.52 h |
| first pass, e2e | 2 x 72 | 32.0 to 32.9 | 1.28 to 1.32 h |
| first pass, banking77 | 2 x 120 | 6.5 to 6.9 | 0.43 to 0.46 h |
| first pass, cord | 2 x 72 | 31.9 to 38.5 | 1.28 to 1.54 h |
| BASE and PLACEBO held-out passes, squad2 | 3 x 385 | 0.40 | 0.13 h |
| BASE and PLACEBO held-out passes, e2e | 3 x 400 | 0.84 (planted up to 1.16) | 0.28 to 0.32 h |
| BASE and PLACEBO held-out passes, banking77 | 3 x 600 | 0.42 (planted up to 1.05) | 0.21 to 0.32 h |
| BASE and PLACEBO held-out passes, cord | 3 x 400 | 0.84 | 0.28 h |
| **night 1** | | | **about 4.3 to 5.0 h** |

The R0 repeats (100 task, 100 critic and 50 second-read calls) add a few minutes; a model load adds about 1.5 s to
the first call after Ollama's idle unload.

## Night 2: CR, REFLECT, CR-floorK3, held-out runs, seals, dev opening; then the held-out opening

The gateway from night 1 is still up (or started again as in step 4 before night 1). Then:

```
CR_STUDY=v2 uv run python -I scripts/run_night.py --preflight
NIGHT2=$(date +%Y-%m-%d)
CR_STUDY=v2 nohup uv run --offline python -I -u scripts/run_night.py --night "$NIGHT2" \
    > results/v2/run/night2.log 2>&1 &
tail -f results/v2/run/night2.log
```

The whole queue: night 1's jobs are found done, then B, C, the held-out runs of B and C, D, the held-out runs of D,
the dev seal (`results/v2/frozen/dev_seal.json`),
the dev opening (`reference/v2/dev_opened.json`) and the held-out seal (`results/v2/frozen/heldout_seal.json`). The
dev seal waits for every dev run to be sealed or to have failed tonight; the held-out seal refuses while an
expected held-out run is missing. Start it by 21:00, or pass `--stop-at none`: the high estimate is longer than a
night to 07:00.

| Step | Work | v1 rate | Expected | High |
|---|---|---|---|---|
| CR | 4 runs per task: 360, 288, 480, 288 dev items | 0.29, 2.62, 1.79, 6.83 s per dev item | 1.0 h | 2 h (v2's K1 and K3 may stage more) |
| REFLECT | the same runs | 0.76, 4.95, 1.26, 7.3 s per dev item | 1.2 h | 2.5 h (its budget follows CR's calls) |
| CR-floorK3 | the same runs | up to CR's | 0 to 0.5 h (CR's calls up to the first different K3 decision are in the cache) | 1 h |
| held-out runs | 48 runs; 0 s when the prompt is still v0 | 158, 332, 252, 320 s per changed run (385, 400, 600, 400 items at 0.41, 0.83, 0.42, 0.80 s) | 1.0 to 1.5 h (v1: 14 of 32 changed) | 3.5 h (all 48 changed) |
| seals, dev opening | | | under 1 min | |
| **night 2** | | | **about 3.5 to 4.5 h** | **about 9 h** |

After night 2:

```
CR_STUDY=v2 uv run python -I scripts/run_night.py --night "$NIGHT2" --plan    # every job done
CR_STUDY=v2 uv run python scripts/seal.py status                               # every run and both stages verify
CR_STUDY=v2 uv run python -I scripts/open_reference.py status                  # dev open, heldout not yet
CR_STUDY=v2 uv run python -I scripts/open_reference.py check heldout           # what would refuse; writes nothing
CR_STUDY=v2 uv run python -I scripts/open_reference.py heldout                 # reference/v2/opened.json
CR_STUDY=v2 uv run python -I scripts/make_figdata.py --night "$NIGHT2"         # results/v2/figdata/
```

The analysis record is not made here: v2's record comes before any run (step 3 before night 1), and
`make_figdata.py --record` refuses it once a v2 run exists. The default mode of `make_figdata.py` then needs both
openings, the record made before the first v2 night queue started (so before any run), the freezes and their files
as the record found them (or a deviation, below), the seals verifying, and the queue stopped.

## When something goes wrong

* **Resume after a stop, a crash or a failed job.** Run the same command again with the same `--night`. Every done
  job is found done, every call made before is answered from the cache, and a folder left by an interrupted job
  is moved aside (never deleted).
* **Stop a night now.** `pkill -INT -f scripts/run_night.py`: the queue state is saved and the running job is
  recorded as interrupted. Prefer the stop time: a job that is running is never cut by it.
* **One job again.** `CR_STUDY=v2 uv run --offline python -I -u scripts/run_night.py --night "$NIGHT2" --only <job id>`
  (its dependencies must be done). `--max-jobs N` stops after N jobs. Under a new `--night` it works as well: the
  analysis reads every night queue, and that night's queue holds this job only.
* **The night refused the gateway** ("no start record of the experiment gateway", or "not this study's call
  log"): the instance on port 8100 was not started as in step 4. Stop it and start it again as in step 4; nothing
  was called.
* **The night refused for want of the record** ("no analysis record"): step 3 was skipped. The night refused before
  any call and wrote no queue, so make the record as in step 3 and start the night again.
* **The smoke check failed on parse failures.** Nothing after it ran. Read `results/v2/runs/smoke/smoke_check.json`
  and the pass files in `results/v2/runs/smoke/passes/`. The task layer is v1's, whose smoke passed at 3.3%, so a
  failure here points at the model or the gateway first. The parser files are the only ones a freeze lets change
  (`CR_STUDY=v2 uv run python scripts/freeze.py amend F1 <file> --reason "..."`); the record fixed their hashes, so
  the analysis then runs with `--deviation` and the reason. The smoke answers are parsed again from the cache.
* **The smoke check failed on the call log** ("not in the call log"): the gateway writes another log (started
  without `CR_STUDY=v2`). Stop it, start it as in step 4, and move aside (rename, do not delete)
  `results/v2/cache/` and `results/v2/runs/smoke/`, since their answers carry the call ids of the calls that went to
  the other log; then run night 1 again. The smoke's lines in v1's log come after every v1 seal's range, so v1's
  seals still check.
* **The held-out seal refused.** When the missing runs are done (the refusal names them):
  `CR_STUDY=v2 uv run python -I scripts/seal.py heldout --all --expect results/v2/night/$NIGHT2/heldout_expect.json`.
* **A pause for another runner.** While a pid file in `results/v2/run/` (not `gateway*`) names a live process of
  this repository's scripts, the night waits for it and logs every 5 minutes (`--no-wait` refuses instead).
* **v1's tiers.** `--tiers 2`, `--tiers 3` and `--d-tier2` are refused under v2: its queue is tier 1 only. So is
  `--call-log` (v2's log is the one the gateway's start record names), `--blocks` with no block name and `--only`
  with no job id (each would run the whole queue, held-out seal included).
* **A fix after the record.** The record is made before night 1, so any change after it shows at the analysis. Only
  two kinds may pass, and only with `--deviation "<reason>"` (notes/v2-preregistration.md, section 13): a freeze taken
  again after the record (move the old `results/v2/frozen/F<n>.json` aside to `results/v2/frozen/superseded/`, never
  delete it), and a provenance file that changed. Taking F1 or F2 again means taking every later layer again too (F2
  and F3 after F1, F3 after F2), each moved aside first, since a later layer records the earlier one's sha256. The
  provenance files are the ones a freeze records and never compares: for F1 `scripts/fetch_*.py`,
  `scripts/build_*.py`, `scripts/make_splits.py`, `scripts/run_task_passes.py`, `scripts/freeze.py`, `pyproject.toml`
  and `uv.lock`; for F2 `scripts/run_judges.py`; for F3 `scripts/run_night.py`, `scripts/score_all.py`,
  `scripts/open_reference.py`, `scripts/seal.py`, `scripts/report_reasons.py` and `scripts/budget.py`. Without
  `--deviation` the analysis refuses and names each change; with it, every output's header lists each one under
  "deviations" (the file or freeze, its old and new sha256) with the reason. An F1 taken again also lists each part of
  the environment its probe read that differs from the record's copy (the Ollama version, a model's digest, the
  gatewise code hash, its `pyproject.toml` or `uv.lock`, the Ollama service settings), with its old and new value. A
  change to a file or setting a freeze compares (the loop, `checked_reasons/apply.py`, the conditions file, the
  templates, the config hash, the scorers, the task files and the data) refuses the analysis even with `--deviation`,
  also when a freeze was taken again over it: it would change the method being tested. Such a change cannot be
  analyzed as v2; log it in notes/decisions.md and report v2 as stopped.
* **The budget model.** `scripts/budget.py` models v1's plan and refuses under `CR_STUDY=v2`; the estimates here
  are v2's, from v1's measured rates.
