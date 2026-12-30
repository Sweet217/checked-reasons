# Pre-registration of the analysis

This file states the analysis of "Checked Reasons: Automating the Reasoning Behind Prompt Corrections Without Gold
Labels" as `scripts/make_figdata.py` implements it.

This file was written on 2026-12-29, after the dev opening and before the held-out opening. Dev gold had been
open since 2026-12-28 23:27:32, and the night's queue had stopped at 11:00:53 (section 14). Before the held-out
opening, `results/frozen/analysis.json` records the sha256 of this file and of the script (section 15). A reader
can check each result of the paper against this file, the script and the functions it calls.

All times are local (UTC-6) unless they end in Z. Section numbers of the form 5.4 refer to the design plan, which
is kept outside this repository.

## 1. Where the rules live

* Tests, intervals and claim rules: `cr_eval/stats.py`. Item scores: `cr_eval/score.py`. Flag audit and dev
  accounting: `cr_eval/audit.py`. Planted judgments and restoration: `cr_eval/planted.py`. All four are hashed by
  F3 (`results/frozen/F3.json`). The script calls them and implements none of them again.
* Settings, from `checked_reasons/config.py`, whose values F3's config hash fixes:
  * `BOOTSTRAP_RESAMPLES = 10000` and `SEED = 0`: every bootstrap below draws 10,000 resamples with seed 0.
  * `HARM_MAX_SHARE = 0.05`: the share of held-out items the "does no harm" claim allows to be hurt.
  * `RESTORATION_MIN_DAMAGE = 0.05`: restoration is reported only when the planted damage is at least 5 points.
  * `ROUNDS = 3`: kept corrections are counted per round, rounds 1 to 3.
  * `MIN_SUPPORT = 3`: a planted cause counts as found when at least this many checked round-1 faults on its field
    carry one of its expected verdicts.
* Every threshold was fixed in the code, mostly in `checked_reasons/config.py`, before any data of this study was
  read, and none was tuned on these tasks.
* Constants of the plan, from `scripts/run_night.py`. `TASKS` gives the task order: squad2, e2e, banking77, cord.
  `ABLATIONS` gives the ablation order: CR-noquote, CR-norecur, CR-nodisc, CR-noreverify, CR-nosplit, CR-norevolt.
  `HELDOUT_SUBSAMPLE` gives the ablation subsamples: 250 held-out items for squad2 and banking77, 150 for e2e and
  cord.
* Constants of the script: `MINSIG_ALPHA = 0.05`, `MINSIG_SHARES` of 5, 10 and 20 percent and `MINSIG_NOTE`
  (section 8); `BASE_ABLATIONS` = CR-noreverify and CR-nodisc and `ABL_CR_BASE` (section 3); `MCNEMAR_NOTE`
  (section 10); `CR_ONLY_ROW` = "CR+CR-only" (section 12).
* Percentile intervals take the 2.5 and 97.5 percentiles of the resampled statistic, with linear interpolation at
  position q x (n - 1) of the sorted values. Wilson intervals use z = 1.959963984540054.

## 2. Units, scores and usable runs

* The unit is the held-out item. `score.score_run` gives its score: F1 for squad2, 1 or 0 for banking77, and the
  share of cells right for e2e and cord. e2e and cord also get rows per field, and squad2 gets rows for the items
  with and without an answer.
* Held-out gold is read only through `cr_eval.reference`, after the held-out opening. Dev gold is read the same
  way with `kind="dev"`. The script opens no file under `reference/` itself.
* A run is used only when its queue status is done and `seal.verify_run` finds no problem. A held-out run, the
  fold-free BASE and PLACEBO runs included, must also be listed in the held-out stage seal with its seal's sha256.
  A held-out run of a dev run's prompt must also name, in its manifest, the sha256 of that dev run's `seal.json`,
  and that dev run's seal must verify. Any other run is left out and named with its problem. It is never
  repaired.
* A main-tier dev run (tier 1, folds 1 and 2) whose dev gold an analysis of section 11 reads must also be listed
  in the dev stage seal (`dev_seal_problem`). Those analyses are the funnel, flag precision, the protected outputs,
  dev accounting (of the kept corrections and of the ablation dev nets) and the strict reading's won and lost.
* A run the dev seal does not list is left out of them by name, and its dev gold is not read. The reason is
  "<run>: not in the dev stage seal", or "<run>: the dev stage is not sealed" when there is no dev seal.
  Gold-free counts keep the run: kept corrections, strict refusals and worklists. `--check` writes a note for such
  a run.
* The default mode has already checked, through `seal.verify_stage`, that each listed run's seal still has the
  digest the dev seal records, so membership is the check. Tiers 2 and 3 ran after the dev opening, so no dev
  seal can list them, and they are not checked.

## 3. Differences and their direction

Every difference is a minus b, item by item, on the items both runs scored (`stats.paired(base=b, other=a)`). A
positive difference means a scored higher. Items in only one of the two runs are counted (`only_base`,
`only_other`) and not compared, and a run is never padded. An item is helped when its difference is above
1e-12, hurt when it is below -1e-12, and unchanged otherwise.

| a minus b | Folds | Items | Role |
|---|---|---|---|
| CR - BASE | 1 and 2 pooled; 3 apart | full held-out split | confirmatory (P, PT) |
| CR - REFLECT, same task, fold and variant | 1 and 2 pooled; 3 apart | full | confirmatory (S, ST) |
| CR - CR-x, for the six ablations | 1 | the CR-x subsample | confirmatory (A) |
| REFLECT - BASE | 1 and 2 pooled; 3 apart | full | descriptive |
| PLACEBO - BASE | none (fold-free) | full | descriptive |
| ORACLE - BASE | 1 | full | descriptive |
| C - BASE and C - CR, C in CR-none, REFLECT-raw, CR-zerobreak, CR-goldflags | 1, planted | full | descriptive |
| C - BASE and C - CR, C in CR-noveto, CR-nofloor, J1.5, J32 | 1, planted | subsample | descriptive |
| SELF8 - BASE-SELF8 | 1, planted | subsample | descriptive |
| BASE planted - BASE natural | none | full | descriptive: the planted damage, negative when the causes hurt |
| CR-noreverify - BASE, CR-nodisc - BASE | 1 | the CR-x subsample | descriptive |
| CR - BASE on the ablation items | 1 | the items the ablation runs scored | descriptive |

BASE and PLACEBO are fold-free: one held-out run per task and variant. CR - CR-x is positive when removing the part
costs held-out score. The dev net of an ablation (section 11) is taken in the other order, CR-x minus CR, so
matching signs in one ablation row do not mean agreement.

* **CR-x - BASE.** Keys, planted variant, for the two ablations of `BASE_ABLATIONS`: R_<TASK>_ABL_<X>_BASE_DIFF,
  _LO and _HI in points, and _N, _HELPED and _HURT. <X> is the ablation's name without "CR-", in capitals, such
  as NOREVERIFY.
* **CR - BASE on the ablation items** (`ABL_CR_BASE`, `abl_cr_base`). CR is the fold-1 held-out run the ablations
  are compared with. It is scored only on the items the usable ablation held-out runs scored. That is the seeded
  subsample of `night.subsample_items`, the same for every ablation of a task.
  * An ablation run that does not read is named in `items_left_out`. When the usable ablation runs scored
    different item sets, the row has no numbers and says so.
  * The row is `stats.paired_summary` on those items. Its family is "descriptive", so it has no Holm p and no
    claim. It has no p key and is not in `paired.json`. `ablations.json` holds it as `heldout_cr_base` of each
    per-task ablation row, for both variants.
  * Keys, planted variant: R_<TASK>_ABL_CR_BASE_DIFF, _LO and _HI in points, and _N, _HELPED and _HURT.
  * So "CR-x hurts more items than CR" is read as R_<TASK>_ABL_<X>_BASE_HURT beside R_<TASK>_ABL_CR_BASE_HURT, on
    the same items. It is a description, not a test.

## 4. Per fold, pooled over folds, and across tasks

* **Per fold** (`stats.paired_summary`): n, the mean difference, its 95% percentile interval over item resamples,
  helped, hurt, unchanged, and the exact two-sided sign test on helped against hurt.
* **Pooled over folds 1 and 2**, per task and variant: each item's differences are averaged over the folds that
  scored it (`stats.pool_folds`). Since BASE is fold-free, its scores repeat in both folds. The interval is
  `stats.bootstrap_mean` over the pooled values. Helped, hurt and unchanged are counted on the pooled values, and
  p is `stats.sign_test` on those counts. The two per-fold means are kept for the claim rules.
* **Fold 3** (tier 2) is a replication. It has its own rows and a sensitivity row that pools folds 1 to 3. It never
  enters a family or a claim.
* **Across tasks** (rows "ALL"), with equal weight: the point is the mean of the four task means. The interval is
  `stats.stratified_bootstrap_mean`, which resamples items within each task. p is the sign test on helped and hurt
  summed over the tasks. The fold means for the claim rules are, per fold, the plain mean over the tasks of the
  per-fold mean differences.
* Natural rows pool the tasks whose natural arm the room gate left open. The gate (`results/room_gate.json`,
  hashed by F3) ran before the loop layer was frozen and left all four natural arms open.

## 5. Holm families (the confirmatory tests)

Each family is adjusted on its own with Holm's step-down method (`stats.holm`), its members in the order below.
The size of a family is fixed: a member that did not run enters with p = 1 (section 7). The p of each member is the
sign test of its row. The script reports the adjusted p. Where a count of tests below a level is needed
(R_PT_HOLM8_CHANGES, R_ABL_TESTS_BELOW05), the level is 0.05. The claims of section 6 rest on the bootstrap
interval, the fold means and the per-fold helped and hurt counts as plan 5.5 fixes them, not on the Holm p; the
Holm-adjusted p is printed beside each claim.

| Family | Members, in input order | m |
|---|---|---|
| P (primary) | CR - BASE natural, all tasks; CR - BASE planted, all tasks | 2 |
| S (key secondary) | CR - REFLECT natural, all tasks; CR - REFLECT planted, all tasks | 2 |
| PT.nat | CR - BASE natural, pooled over folds 1 and 2: squad2, e2e, banking77, cord | 4 |
| PT.pla | CR - BASE planted, pooled: squad2, e2e, banking77, cord | 4 |
| ST.nat | CR - REFLECT natural, pooled: squad2, e2e, banking77, cord | 4 |
| ST.pla | CR - REFLECT planted, pooled: squad2, e2e, banking77, cord | 4 |
| A.<task>.<variant> | CR - CR-noquote, CR-norecur, CR-nodisc, CR-noreverify, CR-nosplit, CR-norevolt; fold 1, on the CR-x subsample | 6 |

There are eight A families, one per task and variant: A.squad2.natural, A.squad2.planted, A.e2e.natural,
A.e2e.planted, A.banking77.natural, A.banking77.planted, A.cord.natural and A.cord.planted. In all, 14 families
hold 68 tests. A natural test that the room gate had closed would not be a member, since the gate ran before F3.
None was closed.

* **The reading of "per task".** The plan says "per task, the same with Holm over the four tasks". This is read as
  one family of four per comparison and variant. As a check, each per-task row of CR - BASE and CR - REFLECT also
  carries `p_holm8`, Holm over its eight task and variant rows. The text uses `p_holm`. R_PT_HOLM8_CHANGES counts
  the CR - BASE rows where the two readings disagree at 0.05.
* **The ablations.** The planted ablations of e2e and banking77 were planned for the main tier. They ran in tier 2,
  after the dev opening, like every other ablation. Their code reads no gold. The subsamples are small (section 8),
  so the plan lets the ablation questions rest mostly on the dev nets of section 11, with the held-out test as a
  check.
* **Everything else is descriptive.** That covers ORACLE, PLACEBO, REFLECT - BASE, fold 3 and the rows pooling
  folds 1 to 3, and the tier-2 conditions other than the six ablations. It also covers tier 3 (J1.5, J32, SELF8),
  CR-x - BASE, CR - BASE on the ablation items, the planted rows, the dev-gold analyses and every gold-free
  measure. Such rows carry family "descriptive" and no Holm p.

## 6. Claim rules

The rules are those of `cr_eval/stats.py`, fixed in F3.

* **Helps** (`claim_helps`): the pooled lower bound is above 0, and the mean difference of each of folds 1 and 2
  is above 0. Per variant over all tasks, the bound and fold means are those of section 4, across tasks. Per task
  and variant, they are the pooled row's.
* **Does no harm** (`claim_no_harm`): take every (task, fold) case of CR - BASE on folds 1 and 2. In each, hurt
  items are no more than helped items, and hurt is at most `HARM_MAX_SHARE` of that fold's held-out items,
  compared exactly. Per variant, the cases are the eight of the open tasks. Per task, they are its two fold cases.
  A fold without data enters with n = 0, which fails the claim.
* **Beats REFLECT** (`claim_beats`): the pooled lower bound of CR - REFLECT is above 0, per variant across tasks
  and per task and variant.

"Helps" and "does no harm" are read on the CR - BASE rows of P and PT, and "beats REFLECT" on the CR - REFLECT
rows of S and ST. These claims rest on the bootstrap interval, the fold means and the per-fold helped and hurt
counts as plan 5.5 fixes them, not on the Holm p of section 5; the Holm-adjusted p is printed beside each claim.
REFLECT - BASE rows also carry "helps", as a description only. A claim is read only from a complete row
(section 7). A null is reported with its interval, next to PLACEBO - BASE.

## 7. Rows that did not run, or ran on only some folds or tasks

* A row is complete when its planned inputs are all there. A fold row needs items. A pooled row needs both folds 1
  and 2. An across-task row needs a complete row for every open task.
* A row that is not complete is still written, with its numbers if it has any and a reason that names the missing
  part. In its family it enters with p = 1, the family keeps its size, and the reason says so. It carries no claim
  ("beats REFLECT" reads false, and "helps" and "does no harm" fail). It gets no cluster check. Its values.json
  keys read "not run", with the reason in values_meta.json.
* A planned row with no usable run is written with n = 0, every number null and the reason
  "<job id>: <status>, <reason>". Tables print "not run" and name the job.
* Known when this file was written, from `results/night/2026-12-28/queue.json`: every tier-1 and tier-2 job is
  done, so every family member has its runs, provided the seal checks of section 2 pass. Five tier-3 jobs were
  stopped by the clock: `e2e.fold1.planted.J32.heldout`, `banking77.fold1.planted.J32` and
  `cord.fold1.planted.J32` with their held-out runs. J32 - BASE and J32 - CR therefore have numbers for squad2
  only. Their e2e, banking77 and cord rows are written with n = 0 and the job's reason, and their across-task rows
  are not complete. R_J32_TASKS_K counts tasks with a usable J32 dev run (squad2 and e2e), not tasks with
  held-out results.
* The four TT-repair jobs (`<task>.fold1.planted.TT-repair`) have no runner in this repository. The queue marked
  them stopped; the analysis reads them as skipped, with that reason. They have no rows.
* Descriptive counts over runs (sections 11 and 12) sum over the usable runs, and each output names the runs it
  left out. A key that needs one record from every run or kept correction it counts (a worklist, a strict
  decision, a round, a floor flag) reads "not run" with the reason when one of them lacks it. The protected
  outputs follow the flag audit's runs, and a run whose AGREE set is left out (section 11) is named and left out
  of the AGREE counts only.

## 8. Smallest significant difference (no gold)

Take n held-out items, of which d are discordant. Find the smallest helped count k, with the other d - k hurt,
whose two-sided sign test is below the bar (`minsig_split`). The smallest significant difference is then
(2k - d) / n, given in points (100 times that value). d is 5, 10 and 20 percent of n, rounded half up in integers,
so d = (pct x n + 50) // 100. The search starts above d / 2, so only positive differences count.

* **Two bars.** The plain keys use `MINSIG_ALPHA` = 0.05, the bar before Holm's adjustment. The keys with suffix
  _H use the Holm bar: 0.05 divided by the size m of the test's Holm family (`family_size_of`). That is the bar
  the strongest test in its family must clear.
* **Family size.** m is 4 for the per-task CR - BASE tests of a variant (PT.nat, PT.pla) and 6 for the CR - CR-x
  tests of a task and variant (A.<task>.<variant>). m comes from the plan, so a planned test that did not run
  still counts. A natural test the room gate closed is in no family, so its row would have m = 0 and no Holm
  values. None was closed.
* n comes from the held-out outputs files, with no gold. For CR - BASE it is the union of the items each of folds 1
  and 2 shares with BASE. For an ablation it is the items CR fold 1 shares with the CR-x subsample run. In the
  default mode each row also carries the paired row's n (`paired_n`) and whether the two agree (`n_agrees`).
* The gold-free check of 2026-12-29 found n = 400 for squad2 and banking77, 250 for e2e and 200 for cord, in both
  variants. Every ablation has n = 250 for squad2 and banking77 and 150 for e2e and cord.
* Keys, planted variant: R_MINSIG_<TASK>_D05, _D10 and _D20 before Holm's adjustment, and R_MINSIG_<TASK>_D05_H,
  _D10_H and _D20_H at the Holm bar. The ablation keys are the same with R_MINSIG_ABL_<TASK>, from the smallest n
  over the task's planted ablations. Natural rows are written without keys. Each row holds `holm_m`, `holm_alpha`,
  `splits` and `splits_holm`, and the block holds "unit": "points" and "reading", which is `MINSIG_NOTE`.
* **Reading** (`MINSIG_NOTE`), wherever the value is stated: the difference at which the sign test first reaches
  the bar if that share of items changed by a whole item score each. It is a threshold, not power. Items that move
  by part of a score (e2e and cord cells, squad2 F1, items pooled over two folds) can reach the bar with a smaller
  mean difference. Values are in points.
* So the value is exact only where every discordant item moves by a whole score. That holds for banking77 only in
  rows of a single fold, such as its ablation rows. Pooled over two folds, a banking77 item can move by half, so
  its main rows are not exact. The sign test reads only directions, and a null is bounded by its interval, not by
  this value.

## 9. The cluster check (sensitivity)

* Clusters: for squad2, the article of each held-out item (`meta.article_index`, else `meta.article`); for e2e,
  the meaning representation, the canonical JSON of the item's held-out gold record.
* For the pooled per-task rows of squad2 and e2e (CR - BASE, CR - REFLECT and REFLECT - BASE, both variants),
  `stats.cluster_bootstrap_mean` resamples whole clusters and gives `cluster_lo` and `cluster_hi`.
* Each row says whether its claim ("beats REFLECT" for CR - REFLECT, "helps" otherwise) reads differently with the
  cluster lower bound. R_CLUSTER_CLAIMS_CHANGED counts such rows.
* stats.py has no clustered stratified bootstrap, so the across-task rows get no cluster check. The check changes
  no test and no claim; it is reported beside them.

## 10. Planted causes

The registry (`tasks/planted_registry.json`, hashed by F3) has eight active causes. CR may act on seven: SQ-D3,
E2E-D1, E2E-D4, B77-D1, B77-D6, CORD-D2 and CORD-D3. SQ-D5 is the split test, whose right fix CR may not make
while ACT_ON_SUPPORT is off. CORD-D5 is inactive (decision D11).

* **Restoration leads the planted results.** It is one gold-based measure for every condition: (corrected -
  planted) / (clean - planted), on the per-item scores of the cause's field. Planted is BASE on the planted
  variant and clean is BASE on the natural variant. `planted.restoration_interval` gives the point and an item
  bootstrap interval over the items scored under all three prompts. No value is reported when the damage is below
  `RESTORATION_MIN_DAMAGE`, and resamples below it are left out and counted.
* Two causes share a field in squad2 (`answer`) and in banking77 (`intent`), so restoration is one number per
  field. The six groups are squad2.answer, e2e.priceRange, e2e.near, banking77.intent, cord.total and cord.tax.
* Conditions: CR and REFLECT pooled over folds 1 and 2 (per-fold rows for the appendix), ORACLE on fold 1, and
  CR-nosplit on its fold-1 subsample for squad2.answer.
* **BASE on the natural prompt is the ceiling** of restoration, reported beside it. In the planted setting the
  spec is right by construction, so rendering the prompt again from the spec undoes every cause. CR appends rules
  instead, because a deployed prompt carries edits nobody tracked against any spec, and rendering again would
  discard them.
* **Naming is descriptive, not a test.** CR names a cause when a kept rule carries one of the cause's expected
  verdicts, which the author wrote from CR's own closed verdict list. REFLECT must name it in words. So the
  comparison favors CR. Judgments are read by code from the dev run records (`planted.judge_run`), with no gold
  and no human reading.
  * Trials are (cause, fold) pairs of the seven causes CR may act on, on folds 1 and 2: up to 14 for CR and for
    REFLECT. ORACLE has fold 1 only, so up to 7. The named rate is k of n trials judged, with a Wilson interval.
    CR's found, proposed and kept rates are also k of n trials judged, each with a Wilson interval:
    R_PLANTED_CR_FOUND_K, _N, _LO and _HI, and the same for PROPOSED and KEPT. With no trial judged they read
    "not run". CR's fold-3 trials are reported apart. The trials of one cause on folds 1 and 2 are not
    independent, so the Wilson intervals of these trial rates describe the counts and test nothing.
  * The exact McNemar test of CR against REFLECT, on trials judged for both, is computed twice: with REFLECT's
    `named` reading and with its stricter `named_scoped` reading (decision D21). Its b, c and p are reported and
    labeled descriptive (`mcnemar_role`, `MCNEMAR_NOTE`). It is in no family and carries no claim.

## 11. Analyses that read dev gold (descriptive, not blind)

The runs are the 16 main-tier CR dev runs: four tasks, folds 1 and 2, both variants. The ablation nets also read
the fold-1 CR-x runs. A main-tier run is read here only when the dev stage seal lists it (section 2). The dev
seal lists all 32 main-tier dev runs (16 CR and 16 REFLECT), so the gold-free check of 2026-12-29 left none of
the 16 CR runs out. Dev gold was open while these analyses were designed (section 14). Every share is k of n with
a Wilson interval.

* **Funnel.** Every round-1 flag (status fault or unparsed) is tagged by `audit.funnel` with the first check that
  stopped it, in `audit.FUNNEL_ORDER`, or "kept". Per bucket: k flags truly wrong of n flags with gold, summed over
  runs, and the chance line, the runs' chance weighted by their flags with gold. An empty bucket reads "0 of 0".
* **Flag precision against chance** (`audit.flag_precision`), per verdict and per kind, for all flags and for
  checked flags. Precision is flagged outputs truly wrong over flagged outputs. Chance is the wrong share of the
  same population: filled outputs for verdicts that can empty an output, empty outputs for recovery verdicts. Lift
  is precision over chance, with `stats.bootstrap_statistic` over (run, item) units.
* **Protected outputs.** Round-1 outputs CR protected as ok (critique status ok at the round-1 base), and outputs
  the second read agreed with (AGREE), each with the share right by dev gold. Right is judged as the funnel judges
  it, and error outputs and outputs without gold are left out of n. The AGREE set is read from the fold's second
  read and is used for a run only when its agreement counts equal the round-1 counts in the run's manifest. A run
  that fails this match is named and left out of the AGREE counts. Each count is k right of n with gold, summed
  over the runs of the task, or of all four tasks for the pooled key. Keys: R_PROTECTED_RIGHT_* and
  R_AGREE_RIGHT_* pooled, R_<TASK>_PROTECTED_RIGHT_* and R_<TASK>_AGREE_RIGHT_* per task.
* **Dev accounting** per kept rule (`audit.dev_accounting`): dev outputs won, lost, neutral and unchanged, and
  outputs without gold.
* **Strict reading.** Each decision record also stores the strict counterfactual: the decision with no break
  allowed, any change of a protected output counting as a break. It is read at each staging on the path the run
  took, so it is not a run under the strict rule (that run is CR-zerobreak). R_STRICT_KEPT_N counts the kept
  corrections of the 16 runs. R_STRICT_REFUSE_K counts those the strict reading would refuse, with no gold.
  R_STRICT_REFUSE_LO and R_STRICT_REFUSE_HI give the Wilson interval of R_STRICT_REFUSE_K of R_STRICT_KEPT_N. They
  read "not run", naming the corrections, when a kept correction has no strict decision, and "0 of 0" when
  nothing was kept. R_STRICT_REFUSED_WON and R_STRICT_REFUSED_LOST give their dev outputs won and lost, from runs
  the dev seal lists.
* **Ablation dev nets.** For a dev item, net = won - lost over the run's kept rules. Per ablation, task and
  variant, delta_net sums net(CR-x) - net(CR) over the fold-1 dev items, an item with no decision counting 0. Its
  interval is `stats.bootstrap_statistic` over the items. The figure rows pool e2e and banking77, the two planted
  ablation tasks planned for the main tier, drawing units from both tasks' items without stratifying by task.

## 12. Other descriptive measures

Gold-free unless stated.

* Coverage: every planned job with its status and reason, per tier.
* Scores per condition with item bootstrap intervals (held-out gold); pooled CR and REFLECT scores average each item
  over folds 1 and 2. Rows per field for e2e and cord, and with and without an answer for squad2.
* Held-out attribution by field for e2e and cord (held-out gold): the field scores against BASE of the same
  variant, a field with a kept rule attributed to its rules together. Several rules on one field are not split,
  since leave-one-out has no runner. CR-norecur gets the same rows, kept apart from CR's.
* Drift and break rates of kept rules: changed protected outputs that still pass, and K3 control breaks. Also the
  placebo break rate on the protected outputs of v0. Each is pooled k of n over the main tier.
* Prompt growth in words, final prompt minus v0, for every CR and REFLECT dev run.
* REFLECT's calls against CR's matched budget, in two scopes of usable REFLECT runs. REFLECT-raw rows are written
  but not counted in either.
  * Every REFLECT run, all folds and tiers: R_REFLECT_BUDGET_RUNS_N, R_REFLECT_OVER_BUDGET_N,
    R_REFLECT_EXCESS_CALLS and R_REFLECT_FLOOR_N.
  * The main tier, tier 1 on folds 1 and 2: R_REFLECT_MAIN_BUDGET_RUNS_N, R_REFLECT_MAIN_OVER_BUDGET_N,
    R_REFLECT_MAIN_EXCESS_CALLS and R_REFLECT_MAIN_FLOOR_N. These are the 16 runs the confirmatory CR - REFLECT
    rows read. The text cites the main-tier keys and names their scope.
  * The over-budget share of each scope has a Wilson interval: R_REFLECT_OVER_BUDGET_LO and _HI (k
    R_REFLECT_OVER_BUDGET_N of n R_REFLECT_BUDGET_RUNS_N), and R_REFLECT_MAIN_OVER_BUDGET_LO and _HI.
  * `runs.json` holds both scopes, the main one as "main" in `reflect_budget.summary`. Keys of a scope with no
    usable run read "not run".
  * The budget has two parts, task calls and critic calls, as `reflect.excess_over` reads it. A run is over budget
    when either part is over, and the excess sums both parts' overruns. The floor raises each part of a run's
    limit, so a run can be over CR's budget and still within its own limit.
  * Totals (decision w). A run can be over budget in one part and still spend no more calls in all than CR. So
    each scope also counts the runs whose total, task and critic calls together, is above CR's total:
    R_REFLECT_OVER_TOTAL_N and R_REFLECT_MAIN_OVER_TOTAL_N, with Wilson intervals (_LO, _HI). The calls by which
    those totals exceed CR's are summed in R_REFLECT_TOTAL_EXCESS_CALLS and R_REFLECT_MAIN_TOTAL_EXCESS_CALLS.
  * Zero budgets (decision x). A run whose CR budget is 0 calls, because CR made no call of its own, has a limit
    set by the floor alone. R_REFLECT_ZERO_BUDGET_N and R_REFLECT_MAIN_ZERO_BUDGET_N count those runs, and
    R_REFLECT_ZERO_BUDGET_EXCESS_CALLS and R_REFLECT_MAIN_ZERO_BUDGET_EXCESS_CALLS sum their excess (the
    two-part excess above). `runs.json` names the runs in `zero_budget`.
* Worklist entries per kind of `types.WORK_KINDS`, summed over the main-tier CR runs (R_WORKLIST_<KIND>_N).
* Kept corrections per round over the main-tier CR runs (R_KEPT_ROUND<r>_N, r from 1 to 3).
* Cost per model from the call log up to the held-out seal: calls, failures, tokens and wall time. Cache hits are
  not logged, so they are not counted.
* Calls per helped item: a condition's own dev-run calls over folds 1 and 2, over its helped items against BASE on
  those folds (held-out gold). An answer served from the cache costs 0 calls. Keys, CR and REFLECT per variant:
  R_ALL_<V>_<C>_CALLS_PER_HELPED, with <V> NAT or PLA.
* The shared first pass (`shared_prefixes`): A0's BASE and PLACEBO passes and A1's judge passes on folds 1 and 2,
  without R0 and without held-out passes. It is charged to neither method's own calls. R_SHARED_FIRST_PASS_CALLS
  counts its calls. R_ALL_CR_SHARED_CALLS_PER_HELPED adds all of it to CR's calls of both variants, over CR's
  helped items of both variants.
* **The shared pass by stage** (`shared_stage`, `shared_split`). The stage comes from the call log's experiment
  label.
  * Both methods read v0's task outputs (A0 BASE) and their critiques (A1 BASE-<variant>): R_SHARED_BOTH_CALLS.
  * Only CR reads the placebo pass (A0 PLACEBO, A1 PLACEBO-<variant>) and the second read (A1 SECOND):
    R_SHARED_CR_ONLY_CALLS.
  * The two keys are counted per prefix as R_SHARED_FIRST_PASS_CALLS counts them, so they add up to it. If a label
    names no stage, both keys read "not run" with that reason, and no stage is guessed.
  * Both keys count every call made under their labels. That includes a pass made again under a later prompt,
    whose first outputs no run reads, so each key can exceed what the methods read. The stage follows the label
    only: a cached answer can serve a row file of the other stage. The gold-free check found 2 such calls, logged
    under A1 PLACEBO-natural on fold 2 and also recorded in the planted v0 critique files of cord and e2e, so
    R_SHARED_CR_ONLY_CALLS counts 2 calls that both methods read.
  * Calls tied to no run (decision y), one count per stage.
  * R_SHARED_BOTH_UNATTRIBUTED_CALLS (the sum of `unattributed_both`): A0 BASE and A1 BASE-<variant> calls whose
    call id no v0 row file of their own job, fold and, for A1, variant records. Those files are A0's
    `passes/<task>.<fold>.<variant>.v0.jsonl` for A0 BASE and A1's `critiques/<task>.<fold>.<variant>.v0.jsonl`
    for A1 BASE-<variant>. An A0 BASE id in either variant's file of its fold is recorded.
  * R_SHARED_CR_ONLY_UNATTRIBUTED_CALLS (the sum of `unattributed`): the CR-only calls charged to no run. Those
    are placebo calls whose call id no matching placebo row file records, or more than one records, and
    second-read calls whose prompt version is none of the tasks' second-read prompts. A second read is judged by
    its prompt version only, since the second-read row files carry no call id.
  * Each count reads "not run", naming why, when its own stage's inputs fail: a missing or unreadable row file of
    that stage (v0 files for the both stage, placebo files for the CR-only stage), a prefix of that stage whose
    counted lines differ from its call count, or, for the CR-only stage, the second-read prompts. A failure of one
    stage leaves the other's count as it is. Both read "not run" when the call log is not usable, a label names no
    stage, or A0 or A1 is not usable.
  * The gold-free check found 48 such A0 BASE calls, 24 per fold, all under one prompt version that no recorded
    pass carries, and no A1 BASE call that no file records.
* **CR-only calls charged to CR runs.** A placebo call goes to (task, fold, variant) when A0's
  `passes/<task>.<fold>.<variant>.placebo.jsonl` or A1's `critiques/<task>.<fold>.<variant>.placebo.jsonl` records
  its call id. A row file counts only for its own job's labels (A0's passes for A0, A1's critiques for A1), and a
  call id that two matching files record names no one run, so it is charged to none. A second-read call goes to
  (task, fold) when its prompt version is `llm.sha8` of one of the task's second-read system texts. If two tasks
  share a second-read prompt version, nothing is charged and the reason names the version; the four tasks'
  versions differ.
  * This needs A0 and A1 usable, and the counted lines of each CR-only prefix must equal its call count, or nothing
    is charged.
  * A call no row file records is charged to no run and counted in `unattributed`. An example is a pass under an
    earlier prompt, whose outputs no run reads. The gold-free check found 48 such A0 PLACEBO calls, 24 per fold.
  * Rows "CR+CR-only" (`CR_ONLY_ROW`) hold CR's own calls plus the CR-only calls charged to its runs of folds 1 and
    2, over CR's helped items. Keys: R_<TASK>_<V>_CR_CRONLY_CALLS_PER_HELPED and R_ALL_<V>_CR_CRONLY_CALLS_PER_HELPED.
  * A second read serves both variants of its task and fold, so it is in both variants' rows. These rows are not
    added across variants.
* R0: flip rates of temperature-0 answers under repeats, k of n with Wilson intervals.
* Room gate keys, read from the gate's recorded result.

## 13. Expectations (plan 5.4), not tests

These directions were written before the night. They are expectations, not tests, and none has a claim rule.

* CR restores most of the damage of the causes it may act on, and names them. The plan said six such causes;
  after decision D11 there are seven.
* On natural prompts, CR changes little and hurts fewer items than REFLECT.
* CR-noreverify and CR-nodisc keep more rules and hurt more items. The CR-x - BASE rows, read beside CR - BASE on
  the same subsample items (section 3), and the kept counts of the ablation rows bear on this.
* CR-nosplit acts on the split test where the floor allows. The plan named SQ-D5 and CORD-D5; CORD-D5 was replaced
  at the smoke check, so this concerns SQ-D5.
* CR-norecur keeps rules that do not carry over to held-out items. The gold-free records show that the eight
  CR-norecur runs kept no correction, so no field row will carry a kept rule, and this expectation has nothing to
  test.
* CR-noquote is close to CR with an 8b critic.
* PLACEBO is near zero.

## 14. Timeline

Each row names where to check it: a file time, `results/night/2026-12-28/queue.json` or `results/frozen/*.json`.
A file's modification and birth times show only its last change and its last full rewrite, so for a file edited
up to the record they show only that the edit came before the record, not when the work began.

| When | What | Where to check |
|---|---|---|
| 2026-12-28 15:21:42 | The design plan, which fixed the families, the claim rules, the pooling and the expectations, was last changed. | the plan's file time (kept outside this repository) |
| 2026-12-28 15:46:22 | `checked_reasons/config.py` last changed. | its file time; F3's config hash |
| 2026-12-28 15:54:05 to 15:55:22 | The five downloads. | `data/downloads.json` |
| 2026-12-28 16:54:38 | `cr_eval/stats.py` last changed. | its file time; its hash in F3 |
| 2026-12-28 19:11:40 | F1, the task layer (the first F1, 17:23:17, is superseded). | `results/frozen/F1.json`, `created_at` 01:11:40Z |
| 2026-12-28 19:23:46 | F2, the judge layer. | `F2.json`, 01:23:46Z |
| 2026-12-28 19:24:42 | The room sample opened and the room gate recorded. | `reference/room_opened.json`, `results/room_gate.json` |
| 2026-12-28 19:49:32 | The night's queue started. | `queue.json` `started` |
| 2026-12-28 21:51:17 | F3, the loop layer, taken again after the stop of 21:10 (decision D23). | `F3.json`, 03:51:17Z; the F3 of 19:34 is superseded |
| 2026-12-28 21:54:35 | The queue resumed. | `queue.json` `resumed` |
| 2026-12-28 23:27:31 | The dev stage seal, over the 32 main-tier dev runs (16 CR and 16 REFLECT). | `results/frozen/dev_seal.json`, 05:27:31Z |
| 2026-12-28 23:27:32 | Dev gold opened. | `queue.json` job `dev_opening`; `reference/dev_opened.json` |
| 2026-12-29 11:00:53 | The queue stopped and the held-out stage seal was made, over 157 runs. | `queue.json` `stopped`; `heldout_seal.json`, 17:00:53Z |
| 2026-12-29, after the dev opening | This analysis was specified, and `scripts/make_figdata.py` and its tests were written. All were changed up to the record. | the file times of the script and of `tests/test_make_figdata_*.py`; their modification and birth times (stat) show only the last change and the last full rewrite, after the queue's stop, and precede `recorded_at` |
| 2026-12-29, after the queue's stop | This file was first written, after the dev opening and the queue's stop. It was edited up to the record. | its modification and birth times, which precede `recorded_at` |
| after this file | The record: this file's sha256, the script's, and its own time. | `results/frozen/analysis.json` `recorded_at` |
| after the record | The held-out opening, whose marker records its own time. | `reference/opened.json` `opened_at` |

* The stop time was 07:00, checked before each job, and a running job runs to its end. One job ran past it:
  `e2e.fold1.planted.J32` started at 06:25:02 and ended at 11:00:47, so the queue stopped at 11:00:53. The power
  log records a lid-closed sleep from 03:31:56, with only short maintenance wakes until 11:00:24, so the squad2
  and e2e J32 dev runs ran across it (notes/engineering-log.md, 2026-12-29).
* Dev gold was opened after the dev seal, before this script was written. So the analyses of section 11 were
  designed while dev gold was open, and they are not blind. Apart from ORACLE and CR-goldflags, which read dev gold
  inside their runs by design, no dev-gold measure of this analysis had been computed when this file was
  written. `--record` refuses when `results/scores/` holds an audit file or `results/figdata/` exists, and it
  stores both facts.
* The held-out tests of section 5 are the confirmatory ones. The held-out gold stays closed until after the record.

## 15. The record and deviations

* `--record` writes `results/frozen/analysis.json` once, before the held-out opening. It holds the sha256 of the
  script and of this file, and the F1, F2 and F3 hashes. It also holds the two stage-seal hashes, the hashes of the
  files F1 lets change, the queue's stop time, and its own time.
* It is refused once the held-out gold is open, when the record exists, and when an audit file or figure data
  exists. It is also refused before both stage seals and the queue's stop, and when this file does not exist. It
  is refused when a frozen file no longer has its freeze hash, or the settings differ from F3's config hash. The
  frozen files checked here are every code, task, settings and data file F1 to F3 hash, apart from the files
  under `reference/`, which the openings check, and the files F1 lets change, which are checked against the
  record instead.
* The analysis runs once, after the dev and held-out openings. Six record problems refuse it: no record, a record
  that does not name the script's own sha256, a record not older than the held-out opening's marker, a file F1
  lets change that differs from its recorded hash, a record without this file's sha256, and this file differing
  from it. Figure data that already exists also refuses it.
* `--deviation TEXT` lets these seven through, and only these. An earlier `results/figdata/` is then moved aside,
  never overwritten. The record problems and the text go into the header of every output file, and the paper
  states them. The rest refuses even then: freeze or stage-seal hashes that differ from the record, a frozen file
  without its freeze hash, settings that differ from F3's config hash, a stage seal that does not verify, and a
  queue that has not stopped.
