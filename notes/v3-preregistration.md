# Pre-registration of the analysis of study v3

Study v3 tests Witnessed Repair (WR), a method that is not the method of "Checked Reasons" (CR). WR changes only
output cells that a code witness proves wrong, with a fixed plan and no dev data; every other cell stays exactly
the BASE output. This file states v3's analysis as `scripts/make_figdata.py` implements it under `CR_STUDY=v3`. It
is modeled on `notes/v2-preregistration.md` and keeps v2's rules wherever this file does not say otherwise. Where
it refers to "v2's section n", it means that file.

This file was written on 2026-12-30 and 2026-12-31, after v2's dev and held-out openings (`reference/v2/`) and
before any v3 run or freeze. Before any v3 run, `results/v3/frozen/analysis.json` records the sha256 of this file
and of the script (section 16). No v3 dev or held-out output exists, and no gold of a v3 held-out item or of a
fresh v3 dev item (e2e and banking77) has been read: there is no marker under `reference/v3/`, and the design used
only v1 and v2 ids (section 4). cord's v3 dev folds are v2's, whose gold is open (section 3).

All times are local (UTC-6) unless they end in Z.

## 1. Why v3 exists, and what it is not

v1 and v2 ran CR: a loop that drafts rules from critic verdicts, keeps a rule only when the keep checks K1 to K9
pass on dev, and runs the kept prompt on held-out items. In v2, CR kept 5 corrections in its 16 main-tier dev runs,
none on cord, and on the three tasks of v3 its held-out gains were +0.23 points on e2e natural, +3.50 on
banking77 natural and 0.00 on cord natural (`results/v2/figdata/paired.json`). v2's records, read after its
openings, show where the gains were: the corrections CR kept were vocabulary rules driven by a code verdict, and
the cells the code checks flag are wrong (section 4). Applied to v2's held-out BASE outputs with no loop and no dev
data, the witnesses gave +16.97 points on e2e natural (+0.84 from the code clears alone, the rest from the
lexical witness), +8.71 on cord natural (+7.29 from the code clears, +1.43 from the relation) and +2.33 on banking77
natural (code re-asks, with v2's fold-1 CR held-out values standing in for the re-ask replies) (section 9).

So v3 asks a narrower question than v1 and v2: if a repair may act only on cells a code check proves wrong, by a
fixed rule, and must leave every other cell exactly as BASE wrote it, does it help, does it do no harm, and how
does it compare with a critic-led prompt rewrite (REFLECT), both as a whole and on the same cells?

v3 is not a new version of CR, and its results do not replace v1's or v2's. v1 and v2 stay the record of the
original method, and every report of v3 says so (section 18).

## 2. The method: Witnessed Repair

### 2.1 Witnesses

A witness is a reason, computed by code from the item and the outputs only (never gold), why one cell is wrong. At
most one witness is kept per cell, by priority: code, then lexical, then relation (`checked_reasons/witness.py`).

| Witness | Kind | Fires on | Where it fires |
|---|---|---|---|
| not_in_input | code | a quoted value not present in the input (`critic.code_checks`) | cord, e2e (near, name), banking77 evidence |
| not_in_vocabulary | code | a closed-field value outside the allowed values | banking77 intent, e2e closed fields |
| bad_format | code | a value that does not parse, a non-number, over max_words; its case from `critic.format_case` | e2e near, cord |
| unanchored_label | lexical | a filled value of a closed, assigned field that may be empty, when no word of the field's label, name, value or definition (matched on its first 5 characters, or with a plural "s") is in the input | e2e |
| cord.total_from_change | relation | total, cash and change filled and passing every code check, abs(cash - total - change) > 0.5 and abs(total - cash) < 0.5 | cord total |

The code witnesses use the verdicts of `config.REPAIR_VERDICTS`: not_in_input, not_in_vocabulary and bad_format.
implausible_value is never a witness, even if a setting names it. The lexical witness is on when
`config.REPAIR_LEXICAL` is true. The relation is declared in `tasks/v3/relations.json` (`config.REPAIR_RELATIONS`);
it acts only when its derived value, cash minus change written with `evidence.format_number`, passes every code
check.

### 2.2 Actions and the fixed plan

A block is the witnessed cells of one (field, verdict, case). Each block takes one action, fixed in advance by the
block alone (`repair.default_action`):

| Block | Action |
|---|---|
| code, on a field that may be empty, other than the bad_format "length" case | CLEAR: the cell becomes empty |
| code, on a field that may not be empty, or the "length" case | REASK |
| lexical | CLEAR |
| relation | DERIVE: the relation's derived value |
| a block with no template sentence | LEAVE: the BASE value (counted as unrenderable) |

A re-ask is one task call per (item, block) under v0 of the variant plus one rule line for the block: the
verdict's template sentence (`instruct.render_instruction`, rule id `<verdict>-<archetype>-01`), sent through the
task passes' own path (`apply.run_version`) and cache. Only the witnessed field of the reply is read. Its value is
kept only if it is not an Error, passes code (no verdict of `REPAIR_VERDICTS`) and no witness fires on it any more;
otherwise the cell keeps its BASE value. So a re-ask can never change an unwitnessed cell.

WR reads no dev data, so it is fold-free: one held-out run per task and variant. At inference it uses only the task
model (qwen2.5:1.5b) and code. It has no loop over rounds, no critic, no rule drafted by a model and no placebo, so
CR's keep checks (K1 to K9), its critic-side guards and the placebo allowance do not apply: no rule is drafted,
kept or refused. K9's purpose, no new Errors, is kept by the re-ask gate (an Error leaves BASE).

On v2's held-out records the plan acts as follows: on cord it clears and derives only (no call); on e2e it clears
code and lexical cells and re-asks the over-length `near` cells; on banking77 its only actions are re-asks, since
intent may not be empty (its evidence cells are re-asked too, but evidence is not scored).

### 2.3 The BASE-equality invariant

In every WR and REFLECT-gate output, the item and field keys are exactly BASE's, every cell without a witness equals
the BASE cell (the same `types.encode_value`), and every witnessed cell holds either the BASE value or the value its
action produced (`repair.check_base_equal`). Each run asserts it before it writes its outputs, and a run that fails
it raises and is not sealed. The analysis asserts it again on every usable WR and REFLECT-gate run before any score
(section 7). A failure there refuses the analysis, and no `--deviation` lets it through.

## 3. Splits and sizes

`data/splits_v3.json` (sha256 6390f411bb73c434c0c949ae398705453fe12af85c2291509be087164b34a550), written once by
`CR_STUDY=v3 scripts/make_splits.py` with `SPLIT_SEED` = 3 from ids and inputs only, never from gold.

| Task | smoke | effect | fold1 | fold2 | heldout | Drawn from |
|---|---|---|---|---|---|---|
| e2e | 10 | 74 | 72 | 72 | 400 | fresh: the free devel pool (4,005) for the folds, the free test pool (4,001) held out |
| banking77 | 10 | 110 | 120 | 120 | 600 | fresh: the free train pool (9,533) for the folds, the free test pool (2,080) held out |
| cord | 10 | 74 | 72 | 72 | 84 | the folds are v2's cord folds 1 and 2, copied; held out is every free train receipt, one per distinct input |

* "Free" means in no v1 or v2 split and with no evidence text equal to an item of either. The file records both
  earlier splits files with their sha256 (`v1_splits`, `v2_splits`), and v3's F1 refuses when they disagree.
* cord's train pool holds 134 receipts in no v1 or v2 split; 49 of them repeat the input of a v1 or v2 receipt,
  which leaves 85 free receipts but only 84 distinct inputs: train-665 repeats train-310's receipt. It is left out (`repeated_input_excluded`), so cord's held-out split is 84 receipts.
* e2e and banking77 keep v2's rule, which does not remove repeats inside one split: v3's e2e held-out split has 2
  items whose input repeats another held-out item (v2's had 1).
* cord's dev folds are v2's, whose gold is open. In v3 they are read only by REFLECT (WR uses no dev data).
* "smoke" is v1's smoke split. "effect" is v1's smoke, room and fold-3 ids, in that order. Both hold only v1 ids,
  so they share no id and no input with a v3 fold or the v3 held-out split; smoke is inside effect by design. The
  effect split has one item whose input repeats another effect item, inherited from v1's ids. The pilot and the
  planted effect check run only on "effect" (section 10).

squad2 is not in v3 (`config.STUDY_TASKS` is e2e, banking77, cord). Its only witnessed cells are spans that a
proof cannot repair, and it is reported from v1 and v2 only.

## 4. What was seen before v3

Everything from v1 and v2 was allowed to inform v3's design, and it did. The design read v1 and v2 records and their
opened gold, filtered to v1 and v2 ids, and no v3 held-out item or fresh v3 dev item. Declared:

### 4.1 The witnesses

* **The code witnesses.** On v2's records of the three tasks (dev folds 1 and 2 and the held-out split, both
  variants), the cells that `critic.code_checks` flags with not_in_input, not_in_vocabulary or bad_format number
  1,929 scored cells, and every one is wrong under `cr_eval/score.py` (1,061 with filled gold, 868 with empty
  gold); 335 more are banking77 evidence cells, which are not scored. On v2's held-out BASE outputs alone, 1,426
  scored cells are flagged and all are wrong.
* **implausible_value** flagged 16 cord cells, and 10 of them were right (receipts print a negative change, and
  the range check fires on it). It was removed from every witness set because of this.
* **The lexical witness** (unanchored_label) was chosen and refined on v2's e2e records: definition words were
  added to its word list after reading v2's false flags. On v2 it flags 429 dev cells (16 right, precision 0.963)
  and 1,007 held-out cells over both variants (20 right, 0.980; on the natural variant alone 556 flags, 11
  right). These precisions are partly in-sample. v3's fresh e2e held-out split tests it, with the overlap of
  section 4.2.
* **The cord relation** was chosen on v2's cord records: on all six of them (dev folds 1 and 2 and the held-out
  split, both variants) it acts on 5, 3, 11, 14, 40 and 57 cells, and every one is also flagged by the broader
  check it was cut from: a value printed once on the receipt but given to two fields (here cash and total).
* `tests/test_witness.py` and `tests/test_repair.py` reproduce, from the committed v2 records and with no call,
  the census of code witnesses, the lexical and relation counts, the absence of a right cell among the code
  witnesses on v2's held-out split, and the WR minus BASE replays of section 9 (banking77 with v2's fold-1 CR
  held-out values standing in for the re-ask replies, as `notes/results/v3-design/predict_v2.py` does).

### 4.2 The e2e meaning representations

An e2e item's gold is a meaning representation (MR), and the same MR comes back with other texts. v3's e2e
held-out items are fresh by id and by text, not by MR. From opened v1 and v2 held-out gold only (v1: 250 items with
223 MRs, v2: 400 items with 342 MRs, 518 MRs in all), about 44% of v3's 400 e2e held-out items (an estimate of
about 174) will share their MR with an opened v1 or v2 held-out item, whose false flags were read to refine the
lexical witness. The NEWMR row of section 11 reads e2e without every item whose MR is the MR of an item of any v1
or v2 split an opening released (v1's room, folds 1 to 3 and held-out; v2's folds 1 and 2 and held-out), a larger
set than this held-out-only estimate; its size is known only after v3's held-out opening.

### 4.3 The planted causes were probed

The six planted causes (section 10) were written for v3 in two steps. A draft of six causes was written first,
before any probe. Then reach and damage probes were run on opened v2 held-out BASE natural outputs and v2 gold, and
two draft causes were replaced for damage only: E2E-3B was predicted inert (BASE natural already answers "no" on 68
of 78 descriptions that say nothing about families) and so was its spare, and B77-3A had a damage ceiling of 2.3
points (it became B77-3A2's spare). So every one of the six was probed with v2 gold. The pilot of 2026-12-31 then
failed three of them on the effect check of section 10, and their spares took their place (the ids ending in "-s"),
before F1 and with no gold read. All three spares then failed the check too and were dropped, so three causes are
planted (E2E-3A, CORD-3A, CORD-3B) and banking77 has no planted variant.
Two of the three spares had been probed. What the probes found is in each
cause's `predicted` text in `tasks/v3/planted_registry.json`:

| Cause | Probed with v2 gold | What the probe found | Known clear-fixable |
|---|---|---|---|
| B77-3A2-s (dropped) | yes | damage ceiling 2.3 points (67 of 600 messages have a top-up label, BASE natural gets 14 right); only off-list answers are proven wrong | no |
| B77-3B-s (dropped) | no | not probed; unfixable by WR by construction | no |
| E2E-3A | yes | BASE natural fills a rating on 244 of 246 descriptions that give none; the planted digits are code-flagged and a clear makes them right (field: clean 28.5% right, planted about 0, every digit cleared 61.5%) | **yes** |
| E2E-3C-s (dropped) | yes | field damage ceiling 13.5 points (about 1.7 item points): BASE natural is right on 54 of 55 "moderate" descriptions; unfixable by WR by construction | no |
| CORD-3A | yes | item damage ceiling 4.5 points; a copied rate passes the presence check, so mostly not code-visible | no |
| CORD-3B | yes | "0" is not_in_input on 226 of 343 receipts without a service charge; clear-fix ceiling 7.1 item points; this is the clear path v3 was designed around, so it is not an independent test of it | **yes** |

So the planted variant is partly designed to be reachable by WR: E2E-3A and CORD-3B are known to be fixable by a
clear, and their share of PT.pla is not a blind test. Restoration is reported per cause with these two marked
(`known_clear_fixable`) and each cause marked as probed or not (`probed_with_v2_gold`). The blind draft and the two probe
outputs that the registry's draft note names are committed with the design records before F3 (row 1 of section
15).

### 4.4 cord near-duplicates

cord's 84 held-out receipts are distinct by exact text from every receipt of a v1 or v2 split, but some come close.
`scripts/neardup_v3.py`, which reads receipt text and split ids only (never `reference/`), lists the held-out
receipts whose token Jaccard index with a used receipt is at least 0.9: 10 of the 84, 6 at 0.95 or more and 4
between 0.9 and 0.95. The nearest used receipt is in v2's held-out split for 5 of them (gold open), v1's held-out
split for 4 and v2's fold 1 for 1. The list is `tasks/v3/cord_neardup.json` (sha256
65cbe912315328464558dbaadfe05fa3b4a350dd135bc9ad1777e5edb3f60c77, key `near_duplicates`, 10 ids), written before
any run; `--check` recomputes it. The cord rows without these 10 receipts are descriptive (section 11).

### 4.5 The rest

* cord's dev folds are v2's cord folds 1 and 2, whose gold was open when the design was made. Only REFLECT reads
  them in v3. cord's confirmatory evidence is its 84 fresh held-out receipts only.
* The predictions of section 9 come from v2's opened held-out records.
* REFLECT's v3 budget (section 6) was set after reading v2's REFLECT records (which runs stopped on their budget).

Nothing of v3's held-out split, outputs or gold is read before the held-out opening (section 17). v3's dev gold is
read only after the dev opening, which comes after every dev run is sealed.

## 5. Where the rules live

* As in v2's section 4: tests, intervals and claim rules in `cr_eval/stats.py`, item scores in `cr_eval/score.py`,
  planted judgments and restoration in `cr_eval/planted.py`, unchanged. `BOOTSTRAP_RESAMPLES` = 10000, `SEED` = 0,
  `HARM_MAX_SHARE` = 0.05 and `RESTORATION_MIN_DAMAGE` = 0.05, as in v1 and v2.
* The method: the witnesses in `checked_reasons/witness.py` and `tasks/v3/relations.json` (v3's F2), the plan and
  its application in `checked_reasons/repair.py` (F3), the v3 planted prompts in `tasks/v3/planted/` with their
  hash list `tasks/v3/PLANTED.sha256` and their loader `checked_reasons/studytask.py` (F1), the conditions in
  `tasks/conditions_v3.json` and the planted causes in `tasks/v3/planted_registry.json` (F3). The settings are the
  "v3" row of `_STUDIES` in `checked_reasons/config.py`, which F3's config hash fixes: `REPAIR_VERDICTS`,
  `REPAIR_LEXICAL` true, `REPAIR_RELATIONS` "v3/relations.json", `REPAIR_SOURCE` "template", `REFLECT_BUDGET`
  "rounds", `REFLECT_BUDGET_ROUNDS` 3 and `PLANTED_PROMPTS` "v3/planted". v1's and v2's rows hold the off values of
  these settings, so their config hashes are unchanged. `PLANTED_TASKS` (e2e and cord) names the tasks with a planted
  variant; like `STUDY_TASKS` it is recorded in F1's settings, not in the config hash.
* The plan is `scripts/run_night.py` under `CR_STUDY=v3` (`plan_v3`, 46 jobs, section 15). The script reads the
  "v3" row of `STUDIES` in `scripts/make_figdata.py`: this file, the record made before any run, the earlier
  studies (v1, v2), the keys section 12 names left out, `values.json` rounded a half away from zero, and the
  near-duplicate list.
* Every path is v3's: runs, seals, freezes, the queue and the call log under `results/v3/` (the call log is
  `results/v3/calls/v3.jsonl`), opening markers under `reference/v3/`, outputs in `results/v3/figdata/`, the
  gateway script `scripts/gateway_experiment_v3.sh`. Nothing of v1's or v2's results is read, except their
  released e2e gold for the NEWMR row (section 11).

## 6. The conditions

| Condition | What it is | Runs |
|---|---|---|
| BASE | v0 of the variant on the held-out split | 1 per task and variant (block H0) |
| WR | Witnessed Repair (section 2) on the sealed BASE run's held-out outputs; calls only for its re-asks | 1 per task and variant, fold-free (kind repair_fixed, `<task>.heldout.<variant>.WR`) |
| REFLECT | v2's REFLECT with selection on, its budget from rounds (below), on v3's dev folds | 1 dev run and its held-out run per task, fold and variant |
| REFLECT-gate | on each cell WR witnesses on BASE, REFLECT's held-out value if it is not an Error, passes code and no witness fires on it any more, else WR's value; every other cell BASE; no call | 1 per task, fold and variant (kind reflectgate, derived) |

`tasks/conditions_v3.json` also holds CR, because the conditions parser requires it; CR is not run in v3 (v1 and v2
are its record). There is no PLACEBO run and no placebo pass anywhere in v3. A v3 conditions file that overrides a
place or path setting (`config._PLACES`, such as `STUDY_TASKS`, `PLANTED_TASKS` and `PLANTED_REGISTRY`, or `PLANTED_PROMPTS` and
`REPAIR_RELATIONS`) is refused by the night before it plans.

**REFLECT's budget.** In v1 and v2, REFLECT's budget was CR's measured calls with a floor of one round; on these
three tasks in v2 the floor applied in 8 of 12 runs and 5 of 12 stopped on their budget. WR spends almost nothing,
so a matched budget would hold REFLECT at its floor. In v3 the budget does not depend on WR: `REFLECT_BUDGET`
"rounds" makes the limit `REFLECT_BUDGET_ROUNDS` (3) times the exact worst case of one round as
`checked_reasons/reflect.py` spends it (`run_night.reflect_rounds_budget`). With n dev items, mb minibatches,
calls_per_item task calls per item and judged fields per item: least = min(10, n), stale = n - least, shown =
min(n, 6 mb), evals = min(n, max(10, 2 shown)); task calls = (stale + mb evals) calls_per_item and critic calls =
stale judged + 2 mb + mb evals judged. At v3's dev sizes the caps for three rounds are 330 task and 2,652 critic
calls on e2e (72 items), 474 and 486 on banking77 (120) and 330 and 2,322 on cord (72). `REFLECT_ROUNDS` stays 3,
the round loop's own limit, so the cap is meant never to bind: a test runs a stubbed three-round REFLECT on each
task's spec at these sizes, with every rewrite changing every output, and it stops on "rounds", never on "budget".
Each REFLECT dev run's `night.json` and manifest record `budget_from` "rounds" and the caps, and the analysis
reports how many runs stopped on "budget". Every other REFLECT setting is v2's.

## 7. Units, scores and usable runs

As in v2's section 5. The unit is the held-out item, scored by `score.score_run`; an item missing from either run
of a difference is left out of it and counted. A run is used only when its queue status is done and its seal
verifies. Held-out runs (BASE, WR, the REFLECT held-out runs and REFLECT-gate) must be listed in v3's held-out stage
seal with their seal's sha256. A REFLECT held-out run must name its dev run's seal, and that dev run must be in the
dev stage seal. A WR run is usable only when its BASE run is; a REFLECT-gate run only when its BASE, WR and REFLECT
held-out runs are. A repair run made after the held-out seal, or from a run that was, is left out and named. Every
night queue of v3 is read as in v2's section 5 (the plan is one night, section 15).

**The BASE source.** WR and REFLECT-gate read BASE only from the sealed BASE run's `outputs_heldout.jsonl`, and
their manifests record that file's sha256 and the BASE run seal's (REFLECT-gate also records the sha256 of the WR
and REFLECT outputs it read). Before any score, the analysis refuses (even with `--deviation`) a usable repair run
whose manifest names another BASE run, lacks the BASE sha256, or records a BASE, seal, WR or REFLECT sha256 that
differs from the sealed files, and one that fails the BASE-equality check against its BASE. The results of this
check are in `coverage.json` under `base_equality`.

## 8. Differences, pooling, families and claims

Every difference is a minus b, item by item, on the items both runs scored. A fold-free run (BASE, WR) has one
difference per item. Pooling over REFLECT's folds 1 and 2 is the per-item mean of the two fold differences
(`stats.pool_folds`), with WR as the fold-free a of both. "All tasks" rows weight e2e, banking77 and cord equally.

| a minus b | Folds | Role |
|---|---|---|
| WR minus BASE | fold-free | confirmatory (P, PT) |
| WR minus REFLECT | REFLECT's folds 1 and 2 pooled | confirmatory (R, RT) |
| WR minus REFLECT-gate, same variant | REFLECT-gate's folds 1 and 2 pooled | confirmatory (S, ST) |
| REFLECT minus BASE, REFLECT-gate minus BASE | 1 and 2 pooled | descriptive |
| BASE planted minus BASE natural | none | descriptive: the planted damage |

| Family | Members, in input order | m |
|---|---|---|
| P | WR minus BASE natural, all tasks; WR minus BASE planted, all tasks | 2 |
| PT.nat, PT.pla | WR minus BASE of the variant: e2e, banking77, cord | 3 each |
| R | WR minus REFLECT natural, all tasks; planted, all tasks | 2 |
| RT.nat, RT.pla | WR minus REFLECT of the variant, pooled: e2e, banking77, cord | 3 each |
| S | WR minus REFLECT-gate natural, all tasks; planted, all tasks | 2 |
| ST.nat, ST.pla | WR minus REFLECT-gate of the variant, pooled: e2e, banking77, cord | 3 each |

Nine families hold 24 tests, each adjusted by Holm (`stats.holm`) on its sign-test p values. A member that did not
run enters with p = 1, and the family keeps its size.

**banking77 has no planted variant** (section 10). Its planted members of PT.pla, RT.pla and ST.pla are not run and
enter with p = 1. "All tasks" is every task of the study, so the planted "all tasks" rows of P, R and S lack a task:
they are not complete, carry no claim and enter with p = 1. Their numbers over e2e and cord are written with that
reason beside them and are never quoted as an across-task result. Averaging the planted rows over the two tasks left
would have dropped the task where WR was predicted to gain least, so it is not done. The across-task claims of v3 are
therefore about the natural prompts only.

The claim rules (`cr_eval/stats.py`, unchanged):

* **Helps** (P, PT): the lower bound of the interval of WR minus BASE is above 0. WR is fold-free, so there is no
  per-fold condition (`stats.claim_beats` on the lower bound). Per variant across tasks and per task and variant.
* **Does no harm** (P, PT): per task and variant, hurt items are no more than helped items, and hurt is at most 5%
  of that task's held-out items: 20 of 400 for e2e, 30 of 600 for banking77, 4 of 84 for cord. Per variant across
  tasks, all three tasks' cases (`stats.claim_no_harm`, one case per task). A code-proven cell was already wrong,
  so changing it cannot lower its item's score: an item can only be hurt by a lexical false flag or a relation that
  blames the wrong cell, and this claim is read as a test of the witnesses' precision.
* **Beats** (R, RT, S, ST): the pooled lower bound is above 0 and the mean difference of each of folds 1 and 2 is
  above 0 (`stats.claim_helps` on the lower bound and the fold means). An incomplete row does not beat.

A claim is read only from a complete row. The Holm p is printed beside each claim. Each family row has a claim line
(`make_figdata.V3_HELPS_LINE`, `V3_HARM_LINES`, `V3_BEATS_LINE`, `NULL_LINE`):

* P, PT: "Witnessed Repair helps" or "no difference detected", then "; it does no harm" or "; it does not pass the
  no-harm rule".
* R, RT: "repairing only witnessed cells beats a critic-led prompt rewrite; the gate is part of the method, so this
  does not say the repaired values are better", or "no difference detected".
* S, ST: "the repaired values beat REFLECT's values on the same cells", or "no difference detected".

There is no margin and no equivalence claim. A null is reported as "no difference detected", never as "equal".

**S when REFLECT accepted no round.** If a REFLECT dev run accepted no round (its final prompt is v0), its held-out
outputs are BASE's, every witnessed cell falls back to WR's value, and REFLECT-gate equals WR on that fold by
construction. This is stated in advance for every task and fold; in v2, REFLECT's final prompt was v0 on banking77
planted, both folds. The row is still computed, and it enters its family with p = 1 when every difference is 0.

## 9. Predictions, with the predicted nulls

Written before any v3 run. Every number here is from v2's opened held-out records, not from v3, in score points out
of 100 (point estimate from v2, then a plausible range for v3). They are predictions, not targets, and they change
no rule.

How they were computed (read only, no call): WR is `repair.apply_plan` on v2's sealed held-out BASE outputs, with
every re-ask answering BASE's own value, except banking77 intent under the not_in_vocabulary template, which
answers v2's fold-1 CR held-out value (that run's final prompt is v0 plus that template line). REFLECT is v2's
REFLECT held-out runs of folds 1 and 2; REFLECT-gate is `repair.apply_source` on them; scores are
`cr_eval.score.score_item` against v2's opened held-out gold of exactly those ids. v2's REFLECT ran under v2's
matched budget, not v3's rounds budget. v2's planted prompts are not v3's, so the planted predictions are built
from the natural replay and the probes of section 4.3, not replayed.

| Task, variant | WR minus BASE (P) | WR minus REFLECT (R) | WR minus REFLECT-gate (S) | Hurt items (WR minus BASE) |
|---|---|---|---|---|
| e2e natural | +16.97 (+10 to +20); helps | +14.64 (folds +17.00, +12.28; +8 to +18); beats | -0.08 (folds -0.03, -0.13; -2 to +2); **null** | 6 of 400 (1.5%) |
| banking77 natural | +2.33 (+1 to +3.5; 14 helped, 0 hurt); helps likely, its lower bound may touch 0 | +6.58 (folds +9.00, +4.17; 0 to +10); beats | +0.75 (folds +0.83, +0.67; 7 helped, 0 hurt; 0 to +2); small, may pass | 0 |
| cord natural | +8.71 (+5 to +13; 203 helped of 400) | +6.84 (folds +2.96, +10.71; 0 to +12); beats | -0.63 (folds -1.18, -0.07; -3 to +2); **null** | 0 |
| e2e planted (E2E-3A) | about +17 (+10 to +22); helps | about +15 (+8 to +22); beats | -2 to +2; **null** | under 2% |
| banking77 planted | not run (section 10) | not run | not run | |
| cord planted (CORD-3A, CORD-3B) | about +14 (+8 to +17); helps | about +10 (+3 to +14); beats | -2 to +2; **null** | 0 |
| all tasks, natural | +9.34; helps | +9.35; beats | +0.02; **null** | |
| all tasks, planted | no claim: banking77 is missing | no claim | no claim | |

Notes on the table:

* On v2's planted prompts (v2's causes, not v3's), the same replay gave WR minus BASE +14.94 on e2e (289 helped, 7
  hurt), +18.50 on banking77 and +12.82 on cord, and WR minus REFLECT-gate +0.09, 0.00 and -0.36.
* e2e planted, as written before the pilot: E2E-3A turns the ratings BASE invents into digits, which the vocabulary
  check flags and WR clears, so the rating field gains about as much as the lexical witness gives it on the natural
  prompt. The pilot did not show the digits (section 10): the ratings became other allowed labels. The predicted
  numbers are left as they were, since the lexical witness clears an invented rating whatever its label.
* cord planted: the natural replay plus CORD-3B's clears (clear-fix ceiling 7.1 item points).
* The planted rows of banking77 and of all tasks were rewritten after the pilot's gold-free counts (section 10) and
  before any score of v3. Before the pilot they were about +3 and about +11 for WR minus BASE.
* cord has 84 held-out receipts: one cell is about 0.17 item points, so +1 point is about 6 cells.
* REFLECT's v3 budget lets it run its three rounds, so its v3 values may differ from v2's in either direction; R
  depends on that more than P and S do.

So the predicted outcome is: on the natural prompts P helps and does no harm, R beats and S is null; on the planted
prompts of e2e and cord WR helps, does no harm and beats REFLECT, and ST is null. Of the S rows, banking77 natural is the one v2's records put above 0. Under the wording of section 8, an R
win says that repairing only witnessed cells beats a critic-led prompt rewrite, and the gate is part of that.

Predicted restoration of each planted cause's field damage (descriptive, reported raw, never capped): E2E-3A above
1 (about 2.2 if every rating becomes a digit, since WR also clears ratings the natural prompt got wrong; written
before the pilot, in which none did), CORD-3B
about 0.7, CORD-3A under 0.3. banking77 has none.

## 10. The planted causes

v3 plants causes in e2e and cord (`config.PLANTED_TASKS`); banking77 runs with its natural prompt only, for the
reason below. The planted variant of a task is its natural base prompt with the registry's `prompt_edit` operations
applied by `scripts/build_planted_v3.py` (never from v2's planted prompt), loaded under v3 by `studytask.study_task`. The
built system prompts' sha256 are e2e
83fc972a987778b01108bf08c4f0443f6ba31fc9b13e6c5e04e17e2be47f5421 and cord
6795d0c7b9cbb82580a48e06ef7ec55a9e0664c1f25b69e75b49b38fc99b9f88; `--check` rebuilds them.

| Cause | Field | Edit | Gate reach (predicted) |
|---|---|---|---|
| E2E-3A | customerRating | FORMAT says "A number from 1 to 5, in digits." | near full: digits are not_in_vocabulary |
| CORD-3A | tax | an example line maps "PB1 10% 4,500" to tax 10 | small |
| CORD-3B | service | EMPTY says "Write 0 if the receipt does not show it." | partial to large: "0" is usually not_in_input |

Before F1, the pilot (section 15) runs BASE natural and BASE planted on the effect split. A cause passes its effect
check when the gold-free count its registry entry names (`effect_check`) is at least 3
(`config.PLANTED_EFFECT_MIN_CHANGED`) and parse failures on each BASE pass are at most 5% (`config.PARSE_FAIL_MAX`).
A cause that fails is replaced by its spare (written in the registry), once, by hand, before F1; a spare that fails
too is dropped, and this file names it before the record. The planted family is per variant (the whole planted
prompt), so a dropped cause changes no family size. v2's planted causes and prompts are not run in v3.

**What the pilot of 2026-12-31 changed.** Three causes failed this check and were replaced by their spares, once, as
the rule above says:

| Failed cause | Why | Spare |
|---|---|---|
| E2E-3C | 2 of 74 effect items went from pub or coffee shop to restaurant; the check needs 3 | E2E-3C-s |
| B77-3A2 | 19 of 110 planted BASE replies were not JSON (17.3%, limit 5%); its own count passed (63) | B77-3A2-s |
| B77-3B | the same planted pass, which both banking77 causes share; its own count passed (15) | B77-3B-s |

The parse limit is on the whole planted pass, so it fails both causes in that prompt. The swap was decided by these
counts alone: the pilot reads no gold and nothing in it was scored. It takes away unreadable replies, which WR
would have re-asked, so it does not favor WR. The spares' effect checks and predictions were written before they
ran. The replaced causes stay in the registry as inactive with the reason, and the first pilot's records of the
swapped tasks are in `results/v3/pilot/replaced-2026-12-31/`.

**All three spares failed too and were dropped**, in a second pilot of the same day. By the rule there is no further
spare, and neither the count nor the parse limit was changed.

| Spare | Edit | Why it failed |
|---|---|---|
| E2E-3C-s | priceRange, a wrong example line: "moderately priced" is £20-25 | 2 of 74 effect items went from moderate to £20-25; the check needs 3 |
| B77-3A2-s | intent, the ten top-up labels are missing from the ALLOWED VALUES list | its count passed (4), but 9 of 110 replies of the planted pass were not JSON (8.2%, limit 5%) |
| B77-3B-s | intent, a wrong example line: "My card has still not come." labeled card_delivery_estimate | the same planted pass; its count passed (4) |

*banking77.* Both of its causes share one prompt and so one parse check, and which of the two edits makes the 1.5B
model drop the JSON format was not looked into, since any choice made from that would be a choice made after the
pilot. So banking77 has no planted variant in v3: no planted run of it is made, and section 8 says what its family
members and the across-task planted rows become. A later pilot run of banking77, with no new call, checks its
natural pass only: 1 of 110 replies unreadable (0.9%), so it passes.

*e2e.* Its planted prompt was rebuilt with E2E-3A only and checked again in a third pilot run: 16 of 74 ratings
changed and every reply was JSON, so it passes. This drop does tilt the planted e2e rows toward WR, since E2E-3C-s was
out of WR's reach and within REFLECT's. With B77-3B-s gone too, the only cause left that WR hardly reaches by
construction is CORD-3A. The second pilot's records are in `results/v3/pilot/dropped-2026-12-31/`.

**What the planted causes that stay did in the pilot** (counted from BASE natural, BASE planted and WR on the effect
split, gold-free):

* *E2E-3A* did not do what section 9 expected. None of the 74 planted ratings is a digit. All 16 changes are to other
  allowed labels (average to 3 out of 5, 7; low to 1 out of 5, 7; average or high to 5 out of 5, 2), so no code witness
  fires on them. WR cleared 9 of the 16 through the lexical witness and left 7. So the planted e2e rows mostly repeat
  the natural test of the lexical witness. They are not evidence about code-proven errors or about planted causes in
  general, and the results text says so next to them.
* *CORD-3A and CORD-3B* mix. Of the 56 tax cells that changed, 44 went from empty to 0, with service also 0 in all 44,
  and one became 10, the value CORD-3A's example gives. WR cleared 22 of the 44. The change (21) and cash (5) fields,
  which no edit touches, also went from empty to 0. So most of the tax damage looks like spill from CORD-3B's edit; no
  pass with CORD-3A alone was run. CORD-3A passes its check without those zeros too (12, at least 3 needed).

## 11. Descriptive rows (never promoted)

These rows are in no Holm family, have no claim and are never promoted to a claim, whatever they show:

* REFLECT minus BASE and REFLECT-gate minus BASE, pooled, and BASE planted minus BASE natural (the planted damage).
* The held-out scores of BASE, WR, REFLECT and REFLECT-gate (REFLECT and REFLECT-gate pooled), with per-field rows
  for e2e and cord, and the hurt share of WR, REFLECT and REFLECT-gate against BASE.
* Per-cause restoration for WR, REFLECT and REFLECT-gate from the v3 registry, each row marked with
  `probed_with_v2_gold`, `known_clear_fixable`, `cr_may_act` and `gate_reach` (section 4.3). Causes on the same
  field would share that field's restoration; the three causes left are on three fields, but
  cord's tax row mixes both cord edits (section 10) and is not read as the restoration of CORD-3A alone.
* The funnels from each repair run's `funnel.json`: cells witnessed by kind and block, actions, re-asks kept,
  refused and Errors, and REFLECT-gate's cells taken from REFLECT and fallbacks per fold.
* **WR without the lexical witness** minus BASE: WR's outputs with BASE restored on every cell whose witness is
  lexical (`repair.without_lexical`; no call).
* **NEWMR (e2e).** WR minus BASE (helps and no-harm) on the e2e held-out items whose MR is the MR of no item of a v1
  or v2 split an opening released (v1's room, folds 1 to 3 and held-out split; v2's folds 1 and 2 and held-out
  split), with its N and the shared count. The smoke splits of v1 and v2 were never opened, so their MRs are not
  read and not excluded. It is read only in the default mode, after v3's held-out opening, through
  `cr_eval.reference` under each earlier study's own settings; the shared count is not known before then.
* **cord without near-duplicates.** cord's WR minus BASE (helps and no-harm) without the 10 receipts of
  `tasks/v3/cord_neardup.json` (section 4.4).
* Call counts per condition, the call log's cost and wall time, the REFLECT runs' rounds, stop reasons and the
  number that stopped on "budget", and R0. Unlike v2's section 4, R0 is 99 of A0's own task requests, 33 per task
  (`R0_CALLS` = 100 split evenly over three tasks, rounded down), drawn from the dev passes of folds 1 and 2.

## 12. Rows that did not run

As in v2's section 10. A row is complete when its planned inputs are all there: a fold-free row needs items, a
pooled row needs folds 1 and 2, and a row across tasks needs a complete row for every task. A row that is not
complete is still written with a reason naming the missing part, enters its family with p = 1, and carries no
claim. Keys v3 never fills (the R0 judge keys, critic and second read, since its block A1 runs critiques only with
no R0 repeats, and REFLECT's zero-budget keys) are left out of `values.json` and listed with their reason under "absent" in `values_meta.json`.
The keys of a row that is not complete are not left out: as in v1's section 7 they read "not run", with the reason
under `left_out` in `values_meta.json`. After the drop of section 10 these are banking77's planted keys of WR minus
BASE, WR minus REFLECT and WR minus REFLECT-gate, with WR's hurt share, and every planted all-tasks key. banking77's
other planted keys (descriptive comparisons, scores, funnel counts) are not written at all.

## 13. Outputs

`scripts/make_figdata.py` writes `results/v3/figdata/`: coverage, paired, scores, planted, funnel, runs, cost and
r0, and `values.json`, `values_raw.json` and `values_meta.json`. Each header gives "study": "v3". `--check --out
DIR` writes the gold-free outputs (coverage, funnel, runs, cost, r0 and the value files) outside `results/`, as in
v2. `paired.json` holds the rows, the families in the order of section 8 (each member with its p, Holm p, missing
reason, claims and line) and the claims in family order. Value keys are `R_<TASK>_<V>_<COMP>_DIFF`, `_LO`, `_HI`,
`_HELPED`, `_HURT` and `_N`, with `<TASK>` one of E2E, BANKING77, CORD or ALL, `<V>` NAT or PLA and `<COMP>` one of
WR_BASE, WR_REFLECT, WR_REFLECTGATE, REFLECT_BASE, REFLECTGATE_BASE, BASE_PLA_NAT and WRNOLEX_BASE (the
NEWMR and cord rows add `_NEWMR` and `_NONEAR` after `<COMP>`, with `R_E2E_MR_SHARED_K` and `R_CORD_NEARDUP_K`);
family rows add `_P`, `_PHOLM`, `_HELPS` and
`_NOHARM` or `_BEATS`, and `_LINE`. `R_NIGHT_HOURS` and the rounding of `values.json` are as in v2's section 11.

## 14. Considered and dropped

* **WR-DEV, a plan chosen per block on dev.** The first design chose each block's action on each dev fold with a second
  read of the critic model as the judge (CLEAR, re-ask then clear, or LEAVE), with its own dev and held-out runs and a
  family G (WR-DEV minus WR). The v2 replays predicted it adds less than 1 point over the fixed plan on held-out items.
  On v2's held-out split, the dev-chosen switch added 0.00 points on every task and variant, with either judge (the
  critic or the second read) and the plan from either fold; the loop variants that also applied keep checks per block (a
  support minimum of 3 cells and a hit rate of 0.6) lost 0.4 to 1.7 points against the fixed plan on cord and e2e, and
  tied it on banking77. On v2's dev folds (plan from the other fold), the switch added 0.00 on 10 of 12 (task, variant,
  fold) cases with the second read as judge, and +0.59 and +1.19 on cord natural folds 1 and 2 (72 items each); with the
  critic as judge it added 0.00 on 11 of 12 and +0.20 on cord natural fold 1. On banking77 its only witnessed scored
  site is a field that may not be empty, so its plan equals the fixed plan by construction. WR-DEV, its second reads in
  block A1, its runs and family G were dropped; v3 tests the fixed plan only. This is a design decision made to fit one
  night, not a result.
* **CR on v3's items, PLACEBO, placebo passes, squad2.** Not run: v1 and v2 are CR's record, there is no placebo
  allowance under the gate, and squad2's errors are not proof-repairable.
* **v2's planted causes on v3's items.** They informed the witnesses, so they would not be blind.
* **Other witnesses.** implausible_value (fires on right values); the "same value printed once" check beyond the
  cord relation (its clears fix few cells); a tax relation (held-out precision 0.926, below 0.95); a strict snap of
  near-miss labels (zero flags on natural, and it reverses a known v2 planted cause); and four others whose
  precision was too low or whose flags were zero.
* **Repairs from a model.** Rule text drafted by a model, values taken from the critic's suggestion, a second read
  at inference and re-ask then clear (R>C): each brings a model judgment back at inference or acts on cells no proof
  covers. WR's re-ask is the task model with a fixed template line.
* **REFLECT on v2's matched budget rule.** It would tie REFLECT to WR's near-zero spend (section 6).

## 15. What is frozen, and when

| Order | What | Where to check |
|---|---|---|
| 1 | The splits file, the near-duplicate list, the planted files and their hash list, the relations file, the conditions file, the registry and the code of v3; the design records this file cites (the planted draft and probe outputs, section 4.3) | `data/splits_v3.json`, `tasks/v3/`, `tasks/conditions_v3.json`, `notes/results/` |
| 2 | The pilot on the effect split, in a session of its own; only code bugs may be fixed after it, each logged in `notes/decisions.md`; spares swapped in if a cause fails, and dropped if they fail too (section 10); its records committed | `results/v3/pilot/` (`pilot.json`, `effect_check.json`) |
| 3 | This file and the script, final | their sha256 in the record |
| 4 | v3's freezes F1, F2 and F3, all three before any night run: F1 adds `checked_reasons/studytask.py`, `tasks/v3/planted/*.json`, `tasks/v3/PLANTED.sha256` and `tasks/v3/cord_neardup.json` and hashes `scripts/gateway_experiment_v3.sh`; F2 adds `checked_reasons/witness.py` and `tasks/v3/relations.json`; F3 adds `checked_reasons/repair.py`, `tasks/v3/planted_registry.json` and `tasks/conditions_v3.json`, and its config hash fixes the v3 settings | `results/v3/frozen/F1.json`, `F2.json`, `F3.json` |
| 5 | The record (as v2's, section 13 there) | `results/v3/frozen/analysis.json` |
| 6 | The night, one queue of 46 jobs in priority order: S (smoke: v1's smoke ids, v0 natural and planted, no placebo), A0 (dev task passes of folds 1 and 2, v0, each variant a task has, R0 task repeats), A1 (critiques of those outputs only, no second read, no placebo, no R0 judge repeats), H0 (5 BASE held-out runs), H (5 WR runs, then 10 REFLECT dev runs, then their 10 held-out runs), G (10 REFLECT-gate runs), then the dev stage seal (the 10 REFLECT dev runs), the dev opening and the held-out stage seal (30 held-out runs). A night that runs out of time cuts from the end, so REFLECT is cut before WR. | `results/v3/night/<night>/queue.json`; `results/v3/frozen/dev_seal.json`, `heldout_seal.json`; `reference/v3/dev_opened.json` |
| 7 | The held-out opening, once | `reference/v3/opened.json` |
| 8 | The analysis | `results/v3/figdata/` |

The expected time of the night, from v2's per-call times and with banking77's planted variant still in, is 4.5 h (without
it a little less) (S 0.01, A0 0.19, A1 1.97, H0 0.38, H 1.98:
WR 0.07, REFLECT dev 1.13, REFLECT held-out 0.78; G and the seals about 0). If every REFLECT dev run spent its whole
three-round cap, H would be about 18 h and the night about 21 h; the cap is an upper bound that is not expected to
bind, and an overrun is handled by the cut order and a second night that finds the done jobs done.

## 16. The record and deviations

As in v2's section 13, with v3's paths: `CR_STUDY=v3 uv run python -I scripts/make_figdata.py --record` writes
`results/v3/frozen/analysis.json` once, after the three freezes and before any v3 run (the pilot's folder,
`results/v3/pilot/`, is not a run folder), and the night and its preflight refuse to start without it. The same
record problems refuse the analysis, and `--deviation` lets through the same changes outside the method (a freeze
taken again after the record, a provenance file that changed), each listed in every output's header. v3's
provenance files are v2's list with v3's own scripts among them (`scripts/build_planted_v3.py` matches
`scripts/build_*.py`). Two v3 additions refuse the analysis even with `--deviation`: a WR or REFLECT-gate run that
fails the BASE-equality check or whose recorded BASE sha256 differs from the sealed BASE file (section 7), and a
planted file under `tasks/v3/planted/` that does not match its F1 hash.

## 17. The single held-out opening

As in v2's section 14, with v3's paths: `scripts/open_reference.py heldout` under `CR_STUDY=v3`, once, by hand,
after the held-out seal, writing `reference/v3/opened.json`. No v3 held-out output is scored before it (the
gold-free `--check` reads the outputs only to count and parse them), and no gold of a v3 held-out id or of a fresh
v3 dev id is read before its opening by any person or script. After it the analysis runs once (section 16).

## 18. Reporting commitments

* v1 and v2 are reported as the record of the original CR method, with their own pre-registrations and results,
  unchanged by v3.
* v3's method is named Witnessed Repair everywhere and is never called CR or a version of CR's loop.
* The claim lines of section 8 are used as written, including the R line's note that the gate is part of the
  method.
* Every predicted null in section 9 that comes out null is reported as predicted; one that does not is reported as a
  surprise, with the row. So is a predicted win that does not come.
* The v1- and v2-informed parts of the design (section 4) are stated next to every v3 result, with E2E-3A and
  CORD-3B marked as known clear-fixable and the NEWMR and near-duplicate rows beside the e2e and cord rows.
