# Pre-registration of the analysis of study v2

Study v2 runs the method of "Checked Reasons" again, with three changes, on fresh items. This file states its
analysis as `scripts/make_figdata.py` implements it under `CR_STUDY=v2`. It is modeled on
`notes/preregistration.md`, the pre-registration of study v1, and keeps v1's rules wherever this file does not
say otherwise. Where it refers to "v1's section n", it means that file.

This file was written on 2026-12-30, after v1's held-out opening (2026-12-30 08:25:08Z, `reference/opened.json`)
and before any run of v2. Before any v2 run, `results/v2/frozen/analysis.json` records the sha256 of this file and
of the script (section 13). No v2 dev or held-out output existed when this file was written, and v2's dev and
held-out gold had not been opened (there is no marker under `reference/v2/`).

All times are local (UTC-6) unless they end in Z.

## 1. Why v2 exists

v1 finished with its held-out results (README, "Results"). Its main-tier CR runs kept 3 corrections in 16 dev
runs, all on fold 2. So "CR helps" failed on both variants, since it needs a gain on each fold and fold 1 kept
nothing. "CR does no harm" held on the natural prompts and failed on the planted ones, where one e2e rule hurt 13
of 250 items of its fold. "CR beats REFLECT" held on the planted prompts and not on the natural ones.

The dev records of v1, read without gold, show where the loop stopped. The 16 main-tier CR dev runs (tier 1,
folds 1 and 2) staged 49 candidate rules that were not deferred. 3 were kept and 46 refused: 38 by K3 (the
discriminative sample), 5 by K4, 2 by K5 and 1 by K6 (each run's `history.json`). v2 changes three things, each
chosen from these dev records, not from v1's held-out items:

1. **Larger, fresh dev folds and a fresh held-out split.** In v1, 27 of the 49 stagings had three or fewer FLAG
   targets in the staged field, so K3's sample (up to `DISC_TARGETS` = 12 targets) read most rules on very few
   items. v1's folds held 24 items for e2e and cord and 60 for squad2 and banking77. v2's folds hold 72 for e2e and
   cord, 90 for squad2 and 120 for banking77 (section 2).
2. **K3's control test.** In v1, K3 allowed floor(p0 x n) control breaks among the n controls, where p0 is the run's
   placebo break rate. That allowance was 0 on every cord and e2e run, so a single control break among 12 refused a
   staging there, since p0 was below 1/12 on every one of those runs (at most 7/169). In v2 K3's control part
   refuses a staging only when its control breaks are unlikely under p0: a one-sided exact binomial test at
   `K3_ALPHA` = 0.05 (`config.K3_TEST` = "binomial", `apply.k3_allowed`). The test is in `checked_reasons/apply.py`,
   which F3 hashes and nothing may amend, not in the parser files F1 lets be amended after a smoke check
   (`checked_reasons/types.py` is v1's file unchanged).
3. **K1 at field level.** In v1 a rule passed K1 with one checked member left in the staged field after the refresh
   (`K1_FIELD_MIN` = 1). Of the 27 stagings above, 17 had fewer than three checked members (and FLAG targets) in the
   staged field, 11 of them only one. In v2 the staged field must still hold `MIN_SUPPORT` (3) checked members
   (`K1_FIELD_MIN` = 3), the support the rule's recurrence already needs. A staging whose field keeps one or two is
   refused by K1, and the refusal is final on that field's block, as any K1 refusal is in v1. Only a field with no
   checked member left is deferred, as in v1, which the flag audit and the planted accounting read as a staging
   whose every member went stale (`cr_eval/audit.py`, `cr_eval/planted.py`); deferring the new cases too would count
   them there as stale when they were not.

Every other threshold, prompt, template, model and rule of the method is v1's, and none was tuned on v2's items.
The settings that differ are the "v2" row of `_STUDIES` in `checked_reasons/config.py`. The conditions are
`tasks/conditions_v2.json`: v1's, with K1_FIELD_MIN 1 kept for CR-norecur and CR-none, plus CR-floorK3 (section 7).

v2 also runs less than v1: no room gate (v1's gate, on the same task model, left all four natural arms open), no
fold 3, none of v1's six ablations, no ORACLE, no PLACEBO planted and no tier 2 or 3 conditions. These scope choices
were made after v1's held-out opening; they decide which rows exist and change no rule of the method or of the
tests.

## 2. Splits and sizes

`data/splits_v2.json` (sha256 38c06004fb2e8ca993f980dd6c3d870bb2b34ace40f9943760c62b9eeb49902b), written once by
`scripts/make_splits.py --study v2` with `SPLIT_SEED` = 2 from ids and inputs only, never from gold. v1's split
draws used `SEED` (0), so no v1 split was drawn with seed 2. v1's `FOLD_SEEDS` (1, 2, 3) seed
the loop's samples within a fold, a different draw, and v2 keeps 1 and 2 for that. The file records the sha256 of
the `data/splits.json` it was drawn against (`v1_splits`). v2's F1 refuses to freeze when the two disagree, and
hashes both files.

| Task | fold1 | fold2 | heldout | Drawn from |
|---|---|---|---|---|
| squad2 | 90 | 90 | 385 | one question per free paragraph: set A for the folds, every free paragraph of set B held out |
| e2e | 72 | 72 | 400 | the free devel pool for the folds, the free test pool held out |
| banking77 | 120 | 120 | 600 | the free train pool for the folds, the free test pool held out |
| cord | 72 | 72 | 400 | the free train receipts on both sides (v1 held out all of validation and test) |

* "Free" means in no v1 split and with no evidence text equal to a v1 split item's. For squad2 a paragraph that
  holds a v1 item or repeats a v1 passage is not free. No v2 dev or held-out item is a v1 item or shows a v1 input.
  The file records, per pool, how many candidates each exclusion removed and the ids left out for showing a v1
  input (`v1_exclusions`), and the ids dropped for an input shared across v2's two sides (`same_input_excluded`).
* The smoke split is v1's (10 items per task, the same ids). v2 has no room split and no fold 3
  (`FOLD_SEEDS` = 1, 2). Long inputs (over 2,400 characters, read with a second window): one in squad2's fold 2 and
  five in its held-out split, none elsewhere.

## 3. v1's held-out results were seen, and the fresh split

v1's held-out results were open before v2 was designed. The changes of section 1 were chosen from v1's dev
records, but whoever chose them had seen v1's held-out numbers, so v1's held-out split can no longer test them
fairly. v1's dev gold had also been open since 2026-12-28 23:27:32, and its dev-gold analyses (funnel, flag
precision, dev accounting) had been seen; the counts in section 1 are gold-free, but the choice was not blind to
them. v2 therefore draws a held-out split that no one has seen: its items are in no v1 split, its gold is read
only through `cr_eval.reference` after v2's own held-out opening (section 14), and that opening comes after every
v2 run is sealed and after the record. The confirmatory tests of v2 are read on that split only.

One path from v1's held-out split to v2's remains. An e2e item's gold is a meaning representation, and the same
meaning representation can come back with another text. The sensitivity row of section 9 reads the e2e rows
without those items.

v1's held-out results stand as v1 reported them. They are not pooled with v2's, are not used as a prior or a bar for
any v2 test, and are not replaced by v2. A side-by-side of v1's and v2's numbers is descriptive, never a test. The
only v1 gold v2 reads is v1's held-out e2e gold, for section 9.

## 4. Where the rules live

* As in v1's section 1: tests, intervals and claim rules in `cr_eval/stats.py`, item scores in `cr_eval/score.py`,
  the flag audit and dev accounting in `cr_eval/audit.py`, planted judgments and restoration in
  `cr_eval/planted.py`, all hashed by v2's F3 (`results/v2/frozen/F3.json`). The script implements none of them
  again. `BOOTSTRAP_RESAMPLES` = 10000, `SEED` = 0, `HARM_MAX_SHARE` = 0.05, `RESTORATION_MIN_DAMAGE` = 0.05,
  `ROUNDS` = 3 and `MIN_SUPPORT` = 3, as in v1.
* The plan is `scripts/run_night.py` under `CR_STUDY=v2`: tier 1 only, every task, both variants, folds 1 and 2.
  Its blocks run in this order: S (the smoke check), A0 and A1 (the shared first pass and the R0 repeats), H0 (the
  12 fixed-prompt held-out runs, BASE natural, BASE planted and PLACEBO natural of each task, which make the
  held-out task passes), B (CR), C (REFLECT), H for B and C (the held-out run of each B and C run, on the whole
  held-out split), D (CR-floorK3), H for D, then the dev seal, the dev opening and the held-out seal. A night that
  runs out of time cuts from the end, so the descriptive D runs are cut before the held-out runs of the
  confirmatory B and C. Each CR-floorK3 run waits for A1 and for its CR run: the response cache has no run in its
  key, so a CR-floorK3 run made first would answer CR's calls up to its first different K3 decision from the
  cache, and CR's lines in the call log, which are REFLECT's budget, would be short.
* R0 repeats `R0_CALLS` (100) of A0's own task requests, as in v1. v2's A0 runs the dev passes of folds 1 and 2
  only (the held-out task passes run in H0), so v2's R0 is drawn from the dev passes of folds 1 and 2, where
  v1's was drawn from its held-out and dev passes.
* The script reads the study's row of `STUDIES` in `scripts/make_figdata.py`: the pre-registration it fixes (this
  file), when the record is made (before any run), the plans the queue may come from (tier 1 without `--d-tier2`),
  the earlier study of the sensitivity row (v1), that keys without an input are left out (section 8), how
  `values.json` rounds (section 11), and that `--deviation` also lets through a freeze taken again and a changed
  provenance file (section 13). Its v2 constants are `FLOOR_K3` = "CR-floorK3", `MR_TASK` = "e2e", `MR_COMPS` =
  CR_BASE and CR_REFLECT, and `MR_TOKEN` = "NEWMR".
* Every path is v2's: runs, seals, freezes, the queue and the call log under `results/v2/`, opening markers under
  `reference/v2/`, outputs in `results/v2/figdata/`. Nothing of v1's results is read, except v1's held-out gold of
  e2e for section 9.

## 5. Units, scores and usable runs

As v1's section 2. The unit is the held-out item, scored by `score.score_run`. A run is used only when its queue
status is done and its seal verifies. A held-out run must be listed in v2's held-out stage seal with its seal's
sha256, and a held-out run of a dev run's prompt must name that dev run's seal in its manifest. A main-tier dev run
whose dev gold an analysis reads must be listed in v2's dev stage seal. Every other run is left out and named.
The queue runs over two nights (night 1 is blocks S, A0, A1 and H0), and a later night may run only some jobs
again (`--only`, `--blocks`). The analysis reads every night queue of v2 (`results/v2/night/*/queue.json`) in the
order they started (`make_figdata.queue_jobs`): a job counts as done when any night recorded it done, with the
record of the night that ran it (a later "found done", or a later record that is not done, does not replace it),
and any other job has the status of the last night that recorded one. Each coverage row names its night. A queue
that does not read, or has no start time, refuses the analysis.

## 6. Differences, pooling and families

Every difference is a minus b, item by item, on the items both runs scored, as in v1's section 3. Pooling over
folds 1 and 2 and the equal-weight rows across tasks are v1's section 4. There is no fold 3, so there is no fold-3
row and no row pooling folds 1 to 3.

| a minus b | Folds | Role |
|---|---|---|
| CR minus BASE | 1 and 2 pooled | confirmatory (P, PT) |
| CR minus REFLECT, same task, fold and variant | 1 and 2 pooled | confirmatory (S, ST) |
| REFLECT minus BASE | 1 and 2 pooled | descriptive |
| PLACEBO minus BASE, natural | none (fold-free) | descriptive |
| CR minus CR-floorK3 | 1 and 2 pooled | descriptive (section 7) |
| BASE planted minus BASE natural | none | descriptive: the planted damage |

The Holm families are v1's families P, S, PT.nat, PT.pla, ST.nat and ST.pla, with the same members in the same
order and adjusted the same way (`stats.holm`). v2 runs none of v1's six ablations, so it has no A family.

| Family | Members, in input order | m |
|---|---|---|
| P | CR minus BASE natural, all tasks; CR minus BASE planted, all tasks | 2 |
| S | CR minus REFLECT natural, all tasks; CR minus REFLECT planted, all tasks | 2 |
| PT.nat, PT.pla | CR minus BASE of the variant, pooled over folds 1 and 2: squad2, e2e, banking77, cord | 4 each |
| ST.nat, ST.pla | CR minus REFLECT of the variant, pooled: squad2, e2e, banking77, cord | 4 each |

Six families hold 20 tests. A member that did not run enters with p = 1, and the family keeps its size. v2 has no
room gate, so every natural arm is open and every natural test is a member. The check `p_holm8` and
R_PT_HOLM8_CHANGES are kept as in v1.

The claim rules are v1's section 6, unchanged, on folds 1 and 2:

* **Helps:** the pooled lower bound of CR minus BASE is above 0, and the mean difference of each of folds 1 and 2
  is above 0. Per variant across tasks and per task and variant.
* **Does no harm:** in every (task, fold) case of CR minus BASE on folds 1 and 2, hurt items are no more than
  helped items, and hurt is at most 5% of that fold's held-out items. Per variant, the eight cases of the four
  tasks; per task, its two.
* **Beats REFLECT:** the pooled lower bound of CR minus REFLECT is above 0, per variant across tasks and per task
  and variant.

A claim is read only from a complete row (v1's section 7). The Holm p is printed beside each claim.

## 7. CR-floorK3 (descriptive)

CR-floorK3 is CR with every v2 setting but one: K3 reads its controls by v1's floor rule (`K3_TEST` = "floor").
It runs on every task, both variants and folds 1 and 2, with its own held-out runs. So CR minus CR-floorK3 is the
held-out score that the binomial K3 test bought, given v2's folds and K1. A positive difference means CR scored
higher.

* Rows: per task, variant and fold, pooled over folds 1 and 2, and across tasks with equal weight, as CR minus
  REFLECT is pooled. If the plan had run CR-floorK3 on fold 1 only, the comparison would be that fold alone.
* It is in no Holm family, has no p key and no claim. Its rows carry family "descriptive".
* Keys: R_<TASK>_<V>_CR_FLOORK3_DIFF, _LO and _HI in points, and _N, _HELPED and _HURT, with <TASK> one of the four
  tasks or ALL and <V> NAT or PLA. Its pooled held-out score is R_<TASK>_<V>_CRFLOORK3_SCORE.
* Gold-free counts beside CR's: R_CRFLOORK3_KEPT_N (kept corrections in its fold 1 and 2 dev runs) and
  R_CRFLOORK3_RUNS_WITH_KEPT_K of R_CRFLOORK3_RUNS_WITH_KEPT_N.

## 8. Other descriptive rows, and what v2 does not run

* **PLACEBO minus BASE** on the natural prompts, fold-free, as in v1. PLACEBO planted is not in v2's plan, so it
  has no planted row.
* **REFLECT minus BASE**, the cluster check of v1's section 9 (squad2 by article, e2e by meaning representation),
  the planted causes and restoration of v1's section 10, the dev-gold analyses of v1's section 11 and the other
  measures of v1's section 12 are computed as in v1, from v2's runs. In v2 the dev-gold analyses are specified
  before any run, so, unlike v1's, they are blind.
* **The smallest significant difference** of v1's section 8, for CR minus BASE planted, with m = 4. There are no
  ablation keys.
* **Keys without an input.** Where v1 wrote "not run" for a key whose condition never ran, v2 leaves the key out
  of `values.json` and lists it, with its reason, under "absent" in `values_meta.json`. That covers the keys that
  need fold 3, the room gate's keys, and the keys of every condition of the conditions file that v2's plan does not
  run: ORACLE, the six ablations and the keys they share, CR-nosplit's restoration, and the tier 2 and 3
  conditions. A planned key whose run did not finish still reads "not run" with its reason, as in v1.

## 9. The e2e sensitivity row without v1's meaning representations

* **Items left out.** The v2 held-out e2e items whose meaning representation is also the meaning representation
  of one of v1's 250 held-out e2e items. A meaning representation is the canonical JSON of the item's held-out gold
  record (`mr_key`, the same key as the cluster check's).
* **When and how it is read.** Only in the default mode, after v2's held-out opening, through `cr_eval.reference`:
  v2's gold for the items the rows compare, and v1's held-out gold of e2e under v1's settings (v1's splits file
  and markers), which v1's own held-out opening released. Nothing is read from the reference files before then,
  and the count of shared items is not known before then.
* **Rows.** CR minus BASE and CR minus REFLECT on e2e, both variants, pooled over folds 1 and 2, computed again on
  the remaining items with the same pooling and the same claim rules (for "does no harm", each fold's hurt and
  helped counts and its 5% bar on the remaining items). Each row also gives the full row's claim and whether the
  claim reads differently without the items.
* **Role.** Descriptive. The rows are in no family and change no test and no claim; the claims are the full rows'.
  If v1's held-out gold does not read, the rows read "not run" with the reason, and the main rows are unaffected.
* **Keys.** R_E2E_MR_SHARED_K of R_E2E_MR_SHARED_N (items left out of the items compared), R_E2E_MR_SHARED_PCT,
  R_E2E_<V>_CR_BASE_NEWMR_DIFF, _LO, _HI, _N, _HELPED, _HURT, _HELPS and _NOHARM,
  R_E2E_<V>_CR_REFLECT_NEWMR_DIFF, _LO, _HI, _N, _HELPED, _HURT and _BEATS, and R_MR_CLAIMS_CHANGED (rows whose
  claim reads differently). `paired.json` holds the rows under "mr_sensitivity".

## 10. Rows that did not run

As v1's section 7. A row is complete when its planned inputs are all there: a fold row needs items, a pooled row
needs folds 1 and 2, and a row across tasks needs a complete row for every task. A row that is not complete is
still written with a reason naming the missing part, enters its family with p = 1, and carries no claim.

## 11. Outputs

`scripts/make_figdata.py` writes `results/v2/figdata/`: the outputs of v1 (coverage, paired, scores, planted,
funnel, flag precision, ablations, corrections, runs, cost, calls helped, R0) and `values.json`,
`values_raw.json` and `values_meta.json`. Each header also gives "study": "v2" and the tiers of the plan.
`--check --out DIR` writes the gold-free outputs outside `results/`, as in v1.

`R_NIGHT_HOURS` is the sum, over every night queue of v2, of the hours from its `started` to its `stopped` time
(v1's was the one night's span). It is left out, with its reason, when a night queue has no stopped time (one
without a start time refuses the analysis, section 5). `cost.json` lists each night with its span.

`values.json` shows points, shares, ratios, hours, rates and non-integer counts rounded a half away from zero after
reading the value to 9 decimals (the paper's `fixed()`); v1's `values.json` used Python's `format()` rounding. p
values keep three significant digits, as in v1. Claims read the raw values (`values_raw.json`), never the display.

## 12. What is frozen, and when

| Order | What | Where to check |
|---|---|---|
| 1 | The splits file, the conditions file and the code of v2. | `data/splits_v2.json`, `tasks/conditions_v2.json`; the freezes |
| 2 | This file and the script, final. | their sha256 in the record |
| 3 | v2's freezes F1 (task layer), F2 (judge layer) and F3 (loop layer), all three before any run. | `results/v2/frozen/F1.json`, `F2.json`, `F3.json` |
| 4 | The record: the script's sha256 and this file's, the three freeze hashes, the hashes of the files F1 lets change, of the plan's scripts (`scripts/run_night.py`, `scripts/seal.py`, `scripts/score_all.py`, for information; they are also F3 provenance files, see section 13) and of the study's call log as it stands, a copy of what each freeze compares and records (`freeze_contents`, section 13), and its own time. | `results/v2/frozen/analysis.json` |
| 5 | Night 1: blocks S, A0, A1 and H0. | `results/v2/night/<night>/queue.json` `started` |
| 6 | Night 2: the whole queue, which finds night 1's jobs done; the dev seal, the dev opening, the held-out seal. | its `queue.json`; `results/v2/frozen/dev_seal.json`, `heldout_seal.json`; `reference/v2/dev_opened.json` |
| 7 | The held-out opening, once (section 14). | `reference/v2/opened.json` `opened_at` |
| 8 | The analysis. | `results/v2/figdata/` |

## 13. The record and deviations

* `CR_STUDY=v2 uv run python -I scripts/make_figdata.py --record` writes `results/v2/frozen/analysis.json` once,
  after the three freezes and before any run of v2. The night runner and its preflight refuse to start unless it
  reads, names v2 and holds `freeze_contents`, since the record cannot be made once a v2 run exists.
* It is refused once any v2 gold is open (dev or held-out), when the record exists, when an audit file or figure
  data of v2 exists, when a stage seal of v2, a night queue of v2 or a run folder in `results/v2/runs/` exists,
  before F1, F2 and F3 are all taken, when this file does not exist, and when a frozen file no longer has its
  freeze hash or the settings differ from F3's config hash. v1's openings do not refuse it.
* The analysis runs once, after v2's dev and held-out openings. Five record problems refuse it: a record that does
  not name the script's own sha256, a record not older than the start of every night queue of v2, a file F1 lets
  change that differs from its recorded hash, a record without this file's sha256, and this file differing from
  it. Figure data that already exists also refuses it.
* `--deviation TEXT` lets these six through, as in v1 (whose seven also hold a missing record): an earlier
  `results/v2/figdata/` is moved aside, and the problems and the text go into the header of every output.
* v2's record comes before any run, so a fix between the nights would otherwise leave v2 without an analysis (v1
  took F3 again on its own night, D23). So, unlike v1, `--deviation` also lets through two changes outside the
  method being tested: a freeze taken again after the record (its sha256 differs from the record's) and a
  provenance file whose sha256 differs from the record's copy. The provenance files are the ones a freeze records
  and never compares: for F1 the fetch and build scripts (`scripts/fetch_*.py`, `scripts/build_*.py`),
  `scripts/make_splits.py`, `scripts/run_task_passes.py`, `scripts/freeze.py`, `pyproject.toml` and `uv.lock`; for
  F2 `scripts/run_judges.py`; for F3 `scripts/run_night.py`, `scripts/score_all.py`, `scripts/open_reference.py`,
  `scripts/seal.py`, `scripts/report_reasons.py` and `scripts/budget.py`. Without `--deviation` each of them
  refuses the analysis. With it, each is listed under "deviations" in the header of every output
  (`values_meta.json` and `coverage.json` among them) with what changed, its freeze, the file (for a freeze, its
  `F<n>.json`), the old sha256 and the new one, beside the record problems and the text as the reason. A file F1
  lets change that differs from the record is listed the same way. A freeze taken again keeps the old file in
  `results/v2/frozen/superseded/` (moved aside, never deleted), so the two can be compared. Of what it holds
  besides its method part, its provenance is listed as above, and so is each part of the environment F1's probe
  read that F1's check compares: the Ollama version, each model's digest, the gatewise code hash, its
  `pyproject.toml` and `uv.lock`, and the Ollama service settings. Each that differs from the record's copy is
  listed as kind "environment" with its name and its old and new value (F1's settings also pin the Ollama version
  and the model digests, so a change of the pins is a change of settings, below). The rest (its time, the hashes
  of the earlier freezes and the rest of what the probe read, such as the gatewise commit) is not compared.
* The rest refuses even with `--deviation`. A record that does not exist or does not read refuses it, because the
  record holds the copy of what each freeze compares, so without it a freeze taken again cannot be told from a
  change of the method. And each of these refuses it, because each would change the method being tested: a file a
  freeze compares (the loop, `checked_reasons/apply.py`, the conditions file, the scorers, the task files, the
  data and every other file of a freeze's "files" outside `reference/`, whose files the openings check) without
  its freeze hash, settings that differ from F3's config hash, and a freeze taken again after the record whose
  compared files (the reference hashes included), list of amendable files or settings (the config hash and the
  templates' hash among them) differ from the record's copy (`freeze_contents`). So do a stage seal that does not
  verify and a queue of the night read (`--night`, or the one that started last) that has not stopped.

## 14. The single held-out opening

v2's held-out gold is opened once, by hand, after the held-out seal: `scripts/open_reference.py heldout` under
`CR_STUDY=v2`, which writes `reference/v2/opened.json` and releases only the ids of v2's held-out split. No v2
held-out output is scored before it (the gold-free `--check` reads the outputs only to count and parse them), and
no gold of v2's ids, dev or held-out, is read before it by any person or script (the dev opening only releases
v2's dev gold; an e2e meaning representation that is also one of v1's held-out items' gold was read in v1, sections
3 and 9). After it the analysis runs once (section 13). A second opening, a second analysis without `--deviation` or
a change of this file after the record would each be reported as a deviation.
