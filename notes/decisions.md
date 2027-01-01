# Decisions

Numbered. Each gives the decision, why, what else was considered, what failed, and its status. "Default" means the
work proceeds on it until I confirm or change it; a change is a new dated line under the decision.

## D1. No gold in the loop (2026-12-28)

**Decision.** The method reads no gold label, labeled example, label prior or validation split. Gold lives in
`reference/`, which only `cr_eval` opens, and only after the run it scores is sealed (dev gold after the dev
opening, held-out gold after the held-out opening, the room sample's gold after the room opening).

**Why.** The claim is prompt correction without gold labels. Any gold in the loop, even for selection, would turn
the method into an optimizer that learns from labels, and make its comparison with a gold-using baseline meaningless.

**Alternatives.** A small labeled split for selecting corrections: that is the ORACLE condition, run separately and
after the dev seal, as an upper bound.

**Enforced by.** `checked_reasons` never imports `cr_eval` (a test walks every module's imports); the task loader
refuses paths under `reference/` and reads only a spec's method keys; the reference loader refuses gold before
its opening.

**Status.** Fixed.

## D2. Four public tasks (2026-12-28)

**Decision.** squad2 (SQuAD 2.0 dev set: span QA with unanswerable questions), e2e (E2E NLG, cleaned: slots from a
short description), banking77 (Banking77: one of 77 intents, with a quoted reason checked by code) and cord (CORD
v2: amounts from a receipt's text).

**Why.** Four input shapes and four value types, and the error kinds differ: answering what the input does not
answer; mapping words onto a closed vocabulary and inventing unmentioned values; a valid label that is the wrong
one; a number in the input that is not the one asked. A method that only learns "leave it empty" would help one
task and not the others.

**Alternatives.** Intent detection with out-of-scope messages, booking dialogues, slots from dialogues, and long
contracts (the only option that exercises retrieval and the second-window check). Kept as backups.

**Data.** Every source URL is pinned to a commit or revision (ATTRIBUTION.md). Default: the repository holds item
ids, build scripts and the sha256 of every downloaded file, not the data. Alternative: commit the derived subsets
with attribution (the squad2 and e2e subsets would stay CC BY-SA 4.0).

**Status.** Done. The five downloads were fetched on 2026-12-28 between 15:54:05 and 15:55:22
(`data/downloads.json`, `data/RAW.sha256`), and the night ran on these four tasks. The data rule is still the
default: the repository holds ids, build scripts and raw hashes, not the data (`.gitignore`).

**2026-12-29.** Status corrected: it still said that no file had been downloaded. The `.gitignore` comment on
derived data cites "decision D8"; the rule is the Data paragraph of this decision (D8 is the gateway instance).

**2026-12-30.** The repository went public with the data rule unchanged: no item file and no gold file
(`reference/<task>/`) is committed; of `reference/`, only the two opening markers are. The run records and the
compressed call log are committed. They quote the items' text and the label lists, and ORACLE's feedback requests
in the call log show dev gold values (after the dev opening), so ATTRIBUTION.md now says which license covers a
record that quotes a dataset. The `.gitignore` comment now cites the Data paragraph of this decision.

## D3. Task model and critic (2026-12-28)

**Decision.** The prompt under correction is qwen2.5:1.5b's. The critic, confirmation, inducer, second read and
contradiction check use qwen3:8b, temperature 0, thinking off.

**Why.** A judge that is a different, larger model than the one it judges does not share its confident mistakes;
the small task model makes the many re-runs about three times faster; and it leaves room to improve (published
zero-shot Banking77 accuracy of Qwen2.5-1.5B-Instruct on the full test set is 0.415,
https://arxiv.org/abs/2607.27421).

**Alternatives.** qwen3:8b as the task model, judged by itself, and a 32b critic: both later conditions.

**Status.** Default.

## D4. The spec is the standard, the prompt a rendering (2026-12-28)

**Decision.** Each task has a spec (field definitions, allowed values, empty rules) and a starting prompt rendered
from it. The critic and the second reader see only the spec and the input, never the prompt they correct. A planted
variant edits a rendering copy of the prompt, never the spec.

**Why.** The method changes the prompt. A judge that read the current prompt could validate the method's own rules
by reading them back.

**Alternatives.** Judges that read the current prompt: rejected as circular.

**Status.** Fixed.

## D5. The verdict list (2026-12-28)

**Decision.** A closed list of 15 verdicts, each with a kind (type: is this the right kind of thing for the field;
support: does the input back it; recovery: adds information), the side that settles it (code or critic) and an
instruction kind. Presence, vocabulary and format are settled by code with a witness and never offered to the
model; menus are filtered by value type, grounding and whether the output is empty. A critic fault acts only with
a verbatim quote found in the text it was shown, and with its claims checked by code.

**Why.** A closed list makes reasons countable and checkable, and code settles what code can.

**Alternatives.** Free-text reasons: that is what the REFLECT baseline uses.

**Status.** Fixed; the question lines are frozen with hashes before the first critic call.

## D6. Template instructions (2026-12-28)

**Decision.** A correction's text is rendered from a frozen template per instruction kind, filled only from the
spec and checked rule data (the only model text allowed is a note that at least three members repeat). It is
written only into the field's rules slot, after the definition and empty rule and before the format line; one
instruction per verdict and detail per field.

**Why.** Auditable and bounded, and it separates the value of checked reasons from the value of a model's wording.

**Alternatives.** A model that writes the instruction: that is what REFLECT tests.

**Status.** Fixed; templates are frozen with hashes before the first staged re-run.

## D7. The keep rule and the placebo allowance (2026-12-28)

**Decision.** A correction is kept in a field only if it passes nine checks in order: recurrence, non-vacuous,
the discriminative sample, fixes, breaks, kind, coverage floor, net effect, no errors. A correction may break no
more protected outputs than a content-free sentence of the same length breaks: the placebo's break rate is
measured once per task, fold and prompt variant, and applied to the protected outputs at the staging base. Every
decision record also stores the strict counterfactual (no break allowed, any change of a protected output a
break), and the strict reading runs as its own condition.

**Why.** A small model's answers move under any edit. A rule that allowed no change at all on outputs that were
right would refuse almost every edit, including good ones; the placebo measures what any edit costs.

**Alternatives.** The strict reading as the primary rule.

**Thresholds.** Their origin is stated in one sentence: "Every threshold was fixed in the code, mostly in
`checked_reasons/config.py`, before any data of this study was read, and none was tuned on these tasks." The
file time of `checked_reasons/config.py` (2026-12-28 15:46:22) is earlier than the first download (15:54:05).

**Status.** Fixed. The keep rule ran as written under F3. CR-zerobreak, the strict reading run as its own
condition, ran on fold 1 planted for the four tasks (tier 2). The analysis also counts the strict counterfactual of
every kept correction (D25).

**2026-12-29.** The threshold sentence is settled (D24, a'). It replaces the wording proposed on 2026-12-28, which
is withdrawn.

**2026-12-29.** A stale comment in a frozen file. At `checked_reasons/config.py` line 36, the comment on
`MAX_FALSE_FIRE` says "the allowance of CR-zerobreak". That is wrong. `MAX_FALSE_FIRE` is only the shape test's
limit on false fires among accepted values (`induce.shape_test`). CR-zerobreak sets `BREAK_ALLOWANCE` to "zero"
(`tasks/conditions.json`). F3's config hash freezes the settings and the file stays as it ran, so the correction
is recorded here.

## D8. The gateway instance (2026-12-28)

**Decision.** Every model call goes through the local gateway. The client's default is the running instance on
port 8000. The long runs use a second, experiment instance on port 8100 next to it (same Ollama, its own key
prefix, a one-model chain, large buckets, one call in flight, call log with bodies), and the instance on 8000 is
left idle. The client refuses any answer whose served model differs from the request or that came from a fallback.

**Why.** The running instance's buckets would hold the long runs to under half speed, and its fallback chain could
serve a different model than the one asked for.

**Alternatives.** Restart the running instance with large buckets.

**Status.** Default.

## D9. Staged freezes (2026-12-28)

**Decision.** Three freezes, each written as `results/frozen/F<n>.json` with the code commit and hashes: F1 the task
layer (specs, prompts, parse profiles, splits and items, task-model request settings, client and parser, gateway
and Ollama settings, model digests) before any task-model call on dev or held-out items; F2 the judge layer
(verdicts, critic and second-read prompts, code checks, windows, peers, max_tokens per role) before any critic or
second-read call; F3 the loop layer (thresholds, templates, keep rule, sampling, ordering, the baseline's prompts,
conditions, the list of planted causes, scorers, the room gate result) before any staged re-run. A later layer never
changes an earlier one. Every run writes a seal.

**Why.** Task-model calls can start while the later layers are still being built, and the full-request cache means
an early call is reused later; no later layer can reach back.

**Alternatives.** One freeze before everything: it would hold every call until the last part is built.

**Status.** Default.

## D10. Parse profiles (2026-12-28)

**Decision.** Number format and spelling aliases are per-task data in `tasks/<id>.parse.json`, written from the
specs' free-text notes before any data was read, hashed in `tasks/PARSE.sha256`; the spec files are not edited.

- Default (squad2, banking77, and the number format of e2e): "." is the decimal mark; "," is a group mark only
  before exactly 3 digits; no currency or unit tokens; no aliases. So "1,234" is 1234, "3.125" is 3.125, "-3.5" is
  -3.5, and "1,23" is not a number.
- cord: "," and "." are both group marks before exactly 3 digits; "Rp" and "IDR" are dropped; a trailing ",00",
  ",-" or ".00" is dropped. So "50.000", "50,000" and "Rp 50.000,-" all read 50000.
- e2e: "city center" is read as "city centre" (area) and "coffeeshop" as "coffee shop" (eatType); case is folded by
  the normalizer. No meaning-level aliases (such as "expensive" for "high"): those are for the method to find or not.
- banking77: label strings stay exactly as shipped, so no aliases; in particular nothing maps plain words onto the
  underscored labels.

**Why.** Without the profile, the shared parser would have to hard-code one dataset's receipt conventions and
another's spellings, which is task code in the method.

**Alternatives.** One rule for every task that drops any separator before exactly 3 digits: it would read "3.125"
as 3125. A default where "," is a group mark anywhere: it would read "1,23" as 123.

**Status.** Fixed at F1 with the specs.

## D11. The cord planted arm after the smoke check (2026-12-28)

**Decision.** CORD-D5 (the item count may never be empty) is replaced by its listed spare CORD-D3 (a sentence after
the tax field's EMPTY line: "Copy the whole printed line that holds the tax."; expected verdict bad_format, settled by
code; kind type; CR may act). CORD-D2 (total defined as the amount handed over) stays. The cord spec's two
expected-verdict notes now use the closed list's key (`uncorroborated`), as `tasks/planted_registry.json` already
did. The registry keeps CORD-D5 with `active: false` and the reason, and adds CORD-D3 with `replaces: CORD-D5`.

**Why.** The rule fixed before any data was read: a planted cause that changes its field on fewer than 3 of the 10
smoke items is replaced by its listed spare, never tuned. On the smoke split CORD-D5 changed the item count on 0 of
10 receipts (the natural prompt already fills it on every one) and CORD-D2 changed the total on 1 of 10 (most smoke
receipts were paid with the exact amount). CORD-D3 changed the tax on 7 of 10 (four empty taxes read as "0", one as
7000, two amounts changed), measured with the final planted prompt (CORD-D2 and CORD-D3 together; an earlier
trial with both spares gave 6 of 10). CORD-D2's spare CORD-D2b (subtotal defined as the final amount of the bill)
changed the subtotal on 1 of 10 in that trial, so swapping it would change the spec for no gain; CORD-D2 has no
second spare and stays, recorded as a cause that did nothing on the smoke split. The spare as listed had no cue
words; its five ("only the number", "only the amount", "digits only", "not the whole line", "without the label")
were written at the swap from the cause's own wording, after the smoke trial and before any dev or held-out output
under it existed.

**Consequences.** Per fold, cord now has 2 causes CR may act on (CORD-D2, CORD-D3) and no split test, so the plan's
"6 causes CR may act on, 2 split tests" becomes 7 and 1 (SQ-D5). The swap changed `tasks/cord.json`,
`tasks/prompts/cord.planted_prompt.txt` and `tasks/FROZEN.sha256` after the first F1 (17:23), so F1 was taken
again at 19:11; the first F1 is kept in `results/frozen/superseded/` with the reason. The only other change in the
new F1 is the cord parse profile (D12).
The A0 passes on the cord planted prompt (held-out and both folds, v0 and placebo: 296 calls) were run again under
the new prompt before F2; no critic or second-read call had been made on dev or held-out items.

**Status.** Done at the smoke check. The night ran with CORD-D2 and CORD-D3 under the registry frozen at F3, so no
other spare enters this study.

**2026-12-29.** Status updated after the night; it said that another spare could still be swapped in. As
`paper/parts/04-tasks.html` says, both cord changes (this swap and the "Rp." token of D12) came after the first
F1, and the parser change of D12 came before it.

## D12. Parse fixes found at the smoke check (2026-12-28)

**Decision.** Two changes to how replies are read, both before F2, both re-parsed from cached replies at no cost:

1. `task.parse` reads three more reply shapes after its JSON steps, in this order: an object whose braces were
   left out (`"answer": "x"` inside a fence); one key line per field (`answer: x`; every non-empty line must name a
   field); and, only when the call asked for one field, the whole reply as that field's value, cleaned like any
   value (an echo of the field name or a null word reads empty, and the word limit still applies). An empty reply,
   or one that opens an object or a list that does not decode, stays bad_format. A multi-field reply without keys
   (banking77's placebo: a label on one line and words on the next) stays bad_format: reading lines by position
   would guess at a structure the reply does not state.
2. The cord parse profile drops the currency token "Rp." as well as "Rp" and "IDR" ("Rp. 50.000" is 50000). The
   receipts print "Rp." 59 times, in 21 of the 1,000 receipts, and without it a copied amount was bad_format.

**Why.** On the smoke split 28 of 120 task replies (23%) held their answer in one of these shapes and were
bad_format on every field, against the 5% limit per role; after the fix 4 of 120 (3.3%). A0 as a whole: 152 of
5,094 task replies (3.0%) are not JSON, 144 of them on banking77's natural placebo prompt (see D15).

**Status.** Fixed, both before F2 (19:23). Change 1 went in before the first F1 (17:23:17), so before any task
call on dev or held-out items; the smoke replies were parsed again from the cache. Change 2 came after the first
F1, so it is in the second F1 (19:11), with the cord swap of D11.

**2026-12-29.** Status reworded to agree with D11 and `paper/parts/04-tasks.html`. It said only that the second F1
holds both changes, which read as if both came after the first F1.

## D13. Contract changes made while building (2026-12-28)

Each is backward compatible; each piece's entry in the engineering log gives the detail.

- `types.instruction_key(rule_id, field)` and `PromptVersion.rules_for(field)`: a rule staged in several fields of
  an archetype keeps one text per field (`<rule_id>@<field>`), read first; the plain key keeps the first field's.
- `types.Rule.induction` (a JSON-ready record of the pattern step, revolt shares, confirmation, blocked and
  transferred fields) and `WORK_KINDS` gains `withheld` (a checked fault in a field a rule may not enter).
- `types.Decision` gains `strict_kept`, `strict_decided_by` and `contradiction` (defaulted, at the end); its
  `new_status` may be `not_run` (a flagged output a refused staging never re-ran).
- `task.SPEC_METHOD_KEYS` gains `evidence_rule`.
- `evidence.same(..., lenient=False)`: the default reading decides "unchanged" while staging; `lenient=True` (a
  value found inside the other, a token subset, two lists sharing an entry) decides agreement between the output
  and the second read.
- `types.py` may be amended after F1 like `task.py` and `evidence.py` (a reason and a logged line), because the
  parser returns its value types.
- `PromptHistory.refuse` accepts only keep-check names, `errors` and `deferred`; `load` refuses a history written
  with other templates.
- `cache.refusal()` is the one acceptance check of an answer; the cache stores only answers the client accepts.

**Status.** In the code and its tests.

## D14. Choices in induction the plan left open (2026-12-28)

**Decision.** (1) A field whose rule members are all settled by code (they carry a witness) is exempt from the revolt
guard. (2) bad_format clusters split by the witness's format case (reply, number, length, required, list, form).
(3) A bad_format cluster of the reply case counts once per item for MIN_SUPPORT, since one reply that is not JSON
gives the verdict on every field of its item. (4) Rules written by a person (seed rules, no members) are staged with
recurrence held by provenance; the checks that need flagged members (the target part of K3, K4, K8) are left out,
and K2, the control part of K3, K5, K6, K7 and K9 decide them. No task uses seed rules.

**Why.** (1) Without it, a planted cause that puts not_in_vocabulary on most of a field (E2E-D1, B77-D1) could never
be corrected, though code has proved every member. (2) One instruction per (verdict, detail) per field, and the
format templates have one sentence per case. (3) Otherwise one unreadable reply on a six-field item would reach
MIN_SUPPORT alone.

**Status.** Default; frozen at F3.

## D15. The placebo on banking77 (2026-12-28)

**Finding, no change.** The content-free placebo sentence breaks banking77's output format on the natural prompt:
in A0, 112 of 400 held-out replies (28%) and 16 of 60 on each dev fold are not JSON (a label on one line and words
on the next), against 1 on each of the same passes without the placebo sentence. The placebo is fixed before any
data, so it stays, and the parser does not read lines by position (D12). Consequence: banking77's natural
allowances measured on the placebo (breaks for K3 and K5, emptied outputs for K6) will be large (the loop smoke
measured 12 breaks of 18 protected outputs), so on that arm the keep rule leans on K4 (fix rate), K8 (net) and the
re-verification of each change. CR-zerobreak (tier 2) shows the strict reading. The parse rule of 5% per role
holds for the task role as a whole (3.0% over A0), not for this one pass.

**Status.** Reported in the results next to every banking77 natural decision.

## D16. One lane, and nothing else on the task model while a block runs (2026-12-28)

**Decision.** LANES stays 1. The night refuses to share the experiment gateway's task-model lane with a runner
started by hand: `run_night.py` waits (or with `--no-wait` refuses) while a pid file in `results/run/` (other than
the gateway's) names a live process of this repository's scripts, and the preflight reports it. The A0 job counts
as done only when every held-out and dev pass of folds 1 and 2 exists under the current prompt of its task, holds
no failed call a new attempt could change (an answer cut at max_tokens is cached as it is), and the R0 repeats
exist; when it runs again it repeats only what is missing (cache hits otherwise) and never makes a second set of R0
repeats.

**Why.** The experiment gateway admits one call in flight per model. While A0 ran, a second process's task-model
calls got 429 on all 5 tries (10 of 10 failed in one smoke re-run), so two runners on the 1.5b lane do not mix.
Calls on different models do run together, but they share the GPU. The judge smoke (qwen3:8b) and A0 overlapped
for 12.1 minutes (17:41 to 17:53): 541 task calls and 213 judge calls (173 critic, 40 second read). In that window
A0's task calls slowed from 0.42 to 1.03 s (banking77), 0.85 to 2.19 s (cord) and 0.84 to 2.37 s (e2e), and the
critic calls from 2.49 to 3.47 s. The same calls one after the other at their solo seconds take 715 s plus the
second reads (40 calls, solo time not measured: 40 to 130 s at 1.0 to 3.26 s each), against 728.5 s of wall time,
so the two together did 0.98 to 1.16 times the work of one lane, about 1.1 at the planning figure for the second
read. That is under the 20% gain LANES=2 needs, and two lanes would also need two task-model slots.

**Status.** Default.

## D17. Block D opens tier 2 (2026-12-28)

**Decision.** The night runs with `--d-tier2`: the six planted ablations of e2e and banking77 (block D) run first in
tier 2, after the dev opening, labeled as tier 2.

**Why.** The rule fixed with the budget: D runs inside the main tier only if the seconds measured on the smoke put
the whole main tier under 8 hours. `scripts/budget.py --measured` (the planning model of calls, priced with the mean
gateway seconds of answered calls in A0, the room passes, the planted judge smoke, the loop smoke and one REFLECT
smoke run, all made with nothing else on the GPU) gives 9.50 h for the main tier: A0 0.90, R0 0.12, A1 1.44, B 2.70,
C 3.26, D 1.07. The planning figures gave 8.64 h. The difference is mostly the critic on squad2 (4.17 s per call
against 2.3; its prompts carry whole paragraphs), the reflection edit call (20.5 s against 10; 509 reply tokens), and
cord's critic (2.52 s against 2.4). A0 and R0 are done, so the night's remaining main tier is about 7.5 h (A1, B, C
and the R0 judge repeats) and fits the window before 07:00; with D it would be about 8.6 h. Tier 2 then starts
with D (1.07 h) and goes on until the stop time.

**Measured seconds per call** (results/budget/measured.json): task model squad2 0.37, e2e 0.92, banking77 0.56,
cord 0.95 (n 1,066 to 1,771 each); critic on a filled value squad2 4.17, e2e 2.04, banking77 1.98, cord 2.52 (n 13
to 57); critic on an empty value e2e 1.56, cord 1.92; reflection feedback 5.88 and edit 20.52 (n 2 each). The second
read and the inducer keep their planning figures: the clean judge smoke answered its second reads from the cache,
and no smoke cluster needed the inducer (every smoke candidate came from a code-settled verdict).

**Status.** Default for this night; `scripts/budget.py --measured` re-prices it from any later call log.

## D18. REFLECT's budget: taken after CR's first pass, counted as CR's (2026-12-28)

**Decision.** (1) Every CR loop job depends on its fold's judge job: A1 for folds 1 and 2, and for fold 3 (tier 2)
the new A1.fold3, after the new A0.fold3, each in a run folder of its own. CR therefore never makes the shared
first pass itself, and REFLECT's budget, read from CR's call log, never absorbs it. (2) REFLECT's plan() and
refresh() reserve only the task calls and the next round's feedback and edit calls, not the worst case of judging
again every field of every evaluation item. judge() and propose() still check each call before it is made, so the
limit is never passed, and the one-round floor is unchanged. (3) One counting rule for both sides: a call is one
request that reached the gateway under the run's own id and was answered, and a task request with its single
length retry is one call. An answer from another run's call is free and recorded in reflect.json's `cached`; a
failed or refused call costs nothing; a replay of the same run is charged as its first attempt.

**Why before any loop ran.** Block C's claim is "the same budget", and the budget is read from CR's call log: once
a CR run has logged its calls, its count, and every REFLECT run priced from it, is fixed. At 20:51 the night had A0
done and A1 running, and no CR, REFLECT or ORACLE run had started, so the fix changes no number made tonight. Under
the old code fold 3 always gave REFLECT CR's first pass free (about two task calls per item plus a fold of
critiques and the second read), and on e2e and cord REFLECT would have selected on 10 of 24 evaluation items and
stopped with about half its critic budget unspent: one bias toward REFLECT and one against it, neither of which a
later reading could undo.

**Alternatives.** Charging REFLECT for its cache hits (the old rule): it then pays for requests CR got free.
Keeping the worst-case reservation: safe, but it measures REFLECT on a smaller evaluation set than its budget allows.

**Consequences.** reflect.py is F3 code, so F3 is taken again before a loop job runs; run_night.py is provenance.
A candidate may now spend its task calls and then be over_budget when its changed outputs are judged, so a round at
the floor is no longer sure to judge both candidates (to check: over_budget candidates in reflect_rounds.jsonl of
the e2e and cord REFLECT runs). A refused answer stays the one case counted differently (a status-200 line for CR,
free for REFLECT).

**Status.** In the code and its tests; frozen at the next F3.

## D19. The keep rule and the loop records: seven fixes before the first staging (2026-12-28)

**Decision.** (1) After a commit within a round, an output whose text changed but that evidence.same calls
unchanged keeps its base judgment for the rest of the round (no new call). (2) A BadFormat value is not a filled
output in any emptied count or its population (K6, K7, the floor counts, the placebo allowance); the transitions,
and so K8, are unchanged. (3) A deferral writes no decision record, and the evaluation readers (the funnel and the
planted judgment) read a deferred outcome as "stale", the bucket plan 5.3 item 3 names, not as a K1 refusal. (4) A
refused support rule with ACT_ON_SUPPORT off lists every FLAG output its re-run emptied as needs_emptying,
whichever check refused it (a staging refused for errors lists none). (5) A round with no commit whose only error
refusals were answers cut at max_tokens stops with no_commit. (6) Critique rows also carry "acts" (whether the
fault acted under the run's settings), and the manifest summary counts with the same test. Planted "found" stays
on "checked", as plan 4.5 defines it. (7) critique_only judges round 1's v0 outputs (rows marked refreshed are
skipped).

**Why before any loop ran.** Keep decisions are made only in loop runs, and each fix changes how a staging is
decided or recorded (1, 2, 4, 5) or what the reports read of it (3, 6, 7). Fixed before the first staging, every
CR condition of the night is decided by one rule; fixed later, the conditions on either side of the change would
differ in their keep rule. Fix 1 matters most: without it a later staging of the round could change an accepted
output without the change counting as a break. Fix 2 keeps a correct format fix from being refused as coverage
lost. Fix 5 saves night time on rounds that could only repeat the same refusal.

**Alternatives.** For (2), also changing classify: that would move K8's credit, which the plan ties to the
transitions. For (6), switching "found" to "acts" under CR-noquote: that changes a pre-registered definition, and
the column already lets the report show both.

**Consequences.** apply.py, loop.py and critique_only.py are F3 code, and cr_eval/audit.py and cr_eval/planted.py
are F3 scorers. The decisions_roundN.jsonl files gain no rows for deferrals, and critiques_roundN.jsonl a column.

**Status.** In the code and its tests; frozen at the next F3.

## D20. Induction: the repeat check, the case sentence and the "form" case (2026-12-28)

**Decision.** (1) The shape test refuses a part repeated without bound only when it can match the same text in
more than one way: an alternation whose branches can start alike or both be empty, or two parts of varying length
that can trade characters, read from the re module's own parse tree with case ignored and every character the
pattern names tried. It no longer refuses every nested unbounded quantifier. A part repeated more than twice under a bound is refused on the same test (added before the restart, see D23). (2)
The inducer is told that patterns are matched with case ignored. (3) A bad_format "form" cluster on a field that is
neither a number nor a list renders no instruction and goes to the worklist as withheld (unrenderable), instead of
taking the JSON reply sentence.

**Why before any loop ran.** The inducer is called only inside loop runs, so no rule of tonight had been induced
under the old check. The old check refused the linear shapes the inducer is asked for (words with spaces between,
numbers with a decimal part) and passed alternations that backtrack exponentially on a long value; nothing that
runs a pattern has a time limit, so one such pattern could have stalled a run in the shape test, in FLAG or in
re-verification. The "form" sentence did not address its fault and could have counted B77-D1 as named by its
verdict alone. Fixed after some loop runs, CR conditions would have run under two shape tests.

**Alternatives.** A time limit on each search: the re module has none, and a thread or process per search costs
more than the check. Leaving bounded repeats unchecked: rejected before the restart, because `^(?:\w+\s?){2,5}$` takes
about 23 s on a 160-character value with no match (polynomial, not exponential), and nothing that runs a pattern has a
time limit. A repeat of at most two rounds stays allowed: its cost is at most quadratic.

**Consequences.** The inducer request text changed, so no inducer answer cached earlier is reused (no inducer call
had been made tonight). No template text changed, so the template hash is the one F3 recorded. induce.py and
instruct.py are F3 code. The revolt denominator (judged not a bug) stays as the plan words it.

**Status.** In the code and its tests; frozen at the next F3.

**2026-12-29.** Where the bounded-repeat limit came from, and when. It came from a timing test of the code, not
from data: in the pre-run review, `^(?:\w+\s?){2,5}$` took about 23 s on one 160-character value with no match
(engineering log, "2026-12-28, later: pre-run review fixes"). It went in between the stop at 21:10 and the restart
at 21:54 (D23). By then the first runs had read dev inputs: A0's task passes (dev and held-out inputs), A1's
critiques and the three loop jobs of D23. No gold of the dev folds or the held-out split had been opened (only the
room sample's, for the gate); dev gold was opened at 23:27:32, after the dev seal. So "Why before any loop ran" holds for parts (1) to (3) as first made. For this limit it holds
only in that every loop result the study uses ran under it, since the three loop jobs ran again under the new code.
In the code it is `hi > 2 and ambiguous` in `induce.nested_quantifier`, tested by
`test_a_bounded_repeat_that_can_split_text_more_than_one_way_is_refused`.

## D21. Scoring: the planted removal, the held-out reader and long squad2 answers (2026-12-28)

**Decision.** (1) The automatic planted judgment of REFLECT and ORACLE keeps plan 4.5 item 1's reading (`named`:
an added or changed sentence holding a cue word, or the planted sentence removed), but the planted sentence counts
as removed only when no sentence of the final prompt is a near-copy of it (token Jaccard without function words at
SAME_JACCARD, as evidence.same reads it). A stricter reading is reported beside it as `named_scoped`: a changed
sentence in the cause's field block or a task-wide paragraph, not a near-copy of the planted sentence, holding a
cue word that block did not hold at v0. `stopped_by` follows `named`, and the blind check stays primary for the
claim. (2) score.read_rows also reads the night's held-out rows (one per cell), and a held-out score is named after
its run folder. (3) On squad2, an answer over the 30-word limit is scored on its text with SQuAD EM and F1, and is
still counted as a BadFormat.

**Why before any loop ran.** These are scoring rules, so they are fixed before any result they score exists: no
REFLECT or ORACLE run had been judged, no held-out file had been scored, and the held-out reference stays sealed.
Under the old removal rule a changed comma counted as removing the planted sentence, so REFLECT's automatic named
rate would have come close to "touched the planted line", biasing the CR vs REFLECT McNemar toward REFLECT. Without
the reader no held-out number of blocks B, C and D could be scored, and each held-out score would have replaced
the one before. squad2's score key is SQuAD 2.0 EM and F1, which has no length cut. The scoped reading is reported,
not made primary, because that would change a pre-registered rule.

**Alternatives.** The scoped reading as the primary `named` (the first version of the fix): refused for that
reason. Removal by exact text (the old rule): counts punctuation as removal.

**Consequences.** cr_eval/planted.py and cr_eval/score.py are F3 scorers; score_all.py is provenance. A negated
planted sentence (Jaccard 4/6) counts as kept, not removed; the blind check reads the diff. squad2 held-out F1
moves slightly where answers run long (6, 10 and 17 of 400 in natural BASE, natural PLACEBO and planted BASE), so
the planted damage that restoration divides by changes a little; the room gate result is unchanged.

**Status.** In the code and its tests; frozen at the next F3.

## D22. Confirmed findings left as they are, because their layer already ran (2026-12-28)

**Decision.** Three confirmed minor findings are not fixed tonight. Their code is in F1's parser or F2's critic,
both frozen and in use before the review: A0's task passes were parsed under F1, and A1's critic calls run under F2.

1. critic.py:509 (F2). Boolean claims are not read as the parser reads booleans: a should_be of "true" or "false"
   on e2e familyFriendly does not snap to "yes" or "no", so such a fault is recorded unchecked (claim) and never
   acts. Likely effect: none or close to none. It is the safe direction, the critic is shown "ALLOWED VALUES: yes;
   no", and none of the 821 critic replies cached at the time of the review had true or false in should_be.
2. evidence.py:474 (F1 parser). Number presence keeps the sign, so a positive amount that a receipt prints with a
   minus sign ("Cash CHANGE -4,500") is not in the input, while the negative value is below the field's minimum:
   no value of that field can pass the code checks on such a receipt. Likely effect tonight: none. The signed field
   lines in cord are on held-out receipts, whose outputs are never critiqued or re-verified; the signed lines on
   dev receipts are discount lines, and cord has no discount field.
3. evidence.py:327 (F1 parser). The stem step of snap turns an off-list answer whose first five characters pick
   out one choice into that choice. In banking77's cached dev passes there are about 14 such wrong neighbors on
   fold 1 and 11 on fold 2 ("change personal details" to change_pin, "contact support" to contactless_not_working);
   on e2e the only stem snaps are "moderately priced" to "moderate", which are right. Likely effect: a score changes
   only when the neighbor is the gold label (an off-list label is wrong anyway), and the same parser serves every
   condition, so no comparison is biased. CR loses the not_in_vocabulary witness on those outputs, which slightly
   shrinks the B77-D1 vocabulary cluster in every condition alike. The stem step is the plan's pre-registered rule
   (taken only when one choice matches).

**Why.** A0's outputs were parsed, and A1's critiques made, with this code. A parse amendment (allowed for
evidence.py) re-parses the stored passes, so A1's critiques would judge values that are no longer the outputs; a
critic change needs a new F2 and new critic calls. Either would mix two versions of the first pass in one night,
for effects that are none or small and the same in every condition.

**For a later run.** (1) Map yes or true, and no or false, onto the declared choices before snap, as task._boolean
does. (2) Compare by absolute value when the field's minimum is at least 0, in _number_present and in the
quoted-number branch of check_claims. (3) Refuse the stem step for an answer holding "_", and for plain words ask
that the answer with its spaces read as underscores equal the choice or be a word-bounded prefix of it. (2) and (3)
re-parse every stored pass under an F1 amendment; (1) needs a new F2.

**Status.** Open; reported with the results.

## D23. The night was stopped at the first loop job and restarted under a new F3 (2026-12-28)

**What happened.** The fixes of D18 to D21 were made in a copy of the repo while A1 ran, so the night kept its code.
A watcher was set to stop the night (SIGINT) when the first block B job started. It checked the log every 3 s, and
the first two B jobs finished inside that gap: squad2.fold1.natural.CR (round 1: 60 judgments, 0 candidates, stopped
with no_candidates, no version committed) and its held-out run under v0. The third, squad2.fold1.planted.CR, was
interrupted at 21:10 after its round-1 judgments (2 candidates), before any keep decision.

**Decision.** Those three run folders move to `results/superseded/2026-12-28T21-10/` (kept, not deleted) and the
three jobs run again under the new code. The F3 of 19:34 moves to `results/frozen/superseded/`, with the reason in
its README, and F3 is taken again over the fixed files. A0 and A1 stand: no F1 or F2 file changed.

**Why.** Every loop result of the night then comes from one version of the loop code. The natural squad2 run never
staged a rule, so the old and new code give the same result there, but a run record should not need that argument.
The re-runs cost almost nothing: their task and critic requests are the same, so they come from the cache.

**Also added before the restart.** The bounded-repeat refusal of D20 (a test in tests/test_induce.py).

**Status.** Done at the restart; the night log records the new start.

## D24. Decisions on the paper's text (2026-12-28 and 2026-12-29)

**Decision.** Choices about what the paper says and how, one or two lines each. a to m were made on 2026-12-28;
a', n and o on 2026-12-29, with a' in place of a.

- **a.** The origin of the thresholds is stated in one fixed sentence, wherever the paper states it. Replaced by a'.
- **a'.** That sentence is now: "Every threshold was fixed in the code, mostly in `checked_reasons/config.py`, before
  any data of this study was read, and none was tuned on these tasks." The file path is set as code.
- **b.** No blind human check of naming. Naming is read by code only, the paper says that no human reading was
  done, and Table VI is the automatic reading.
- **c.** The sentence that the code, records and log are public at github.com/Sweet217/checked-reasons stays.
  I publish the repository before the paper goes out.
- **d.** Three references were added to `paper/refs.html`, each checked against its source.
- **e.** Tables are numbered by first mention.
- **f.** Results prose waits for scoring: the R_*_TEXT placeholders stay placeholders until the held-out scores
  exist.
- **g.** The loop of one run is given as a boxed Algorithm 1 in the Method section.
- **h.** The Introduction states research questions RQ1 to RQ4, and Setup states the expected directions as
  expectations, not tests.
- **i.** The hardware is stated: Setup A gives the models, the machine and the runtime.
- **j.** The paper says that the parts for long inputs (retrieval, the window around a located value, the
  second-window contradiction check) never ran in these experiments.
- **k.** A design-choices table goes in the appendix, and `notes/test-ids.md` gives one line per test id.
- **l.** TT-repair was not run: it has no runner in this repository, and the paper says so.
- **m.** The sentence that names the gatewise gateway appears at most twice in the paper.
- **n.** Planted naming is descriptive, not a test. CR names a cause when a kept rule carries one of the cause's
  expected verdicts, which I wrote from CR's own closed verdict list, while REFLECT must name it in words.
  So the comparison favors CR. The McNemar numbers are still reported, labeled descriptive. Restoration, one
  gold-based measure for both, leads the planted results, with BASE on the natural prompt reported as its ceiling.
- **o.** Why CR corrects by appending rules instead of rendering the prompt again from the spec: a deployed prompt
  carries edits nobody tracked against any spec, and rendering again would discard them. In the planted setting
  the spec is right by construction, which is why BASE natural is the ceiling for restoration.

**Why.** These settle the text before the results exist, so that the results prose only fills in numbers. a' says
only what the code and its file times show. n and o answer a review of the draft: it found that the naming test
favors CR, and that the paper did not say why the prompt is not simply rendered again.

**Alternatives.** For n, keeping McNemar as a pre-registered test with the bias stated: rejected, since a test
whose two sides are read by different rules does not compare the methods. For c, a conditional sentence until the
repository is public, an option a review raised: rejected, since I publish before the paper goes out.

**Status.** In the paper's parts as of 2026-12-29, except f, which waits for the scoring.

## D25. Analysis changes before the record (2026-12-29)

**Decision.** `scripts/make_figdata.py` changed in five ways before `--record` fixes its sha256.
`notes/preregistration.md` states the result, and the engineering log of 2026-12-29 lists each fault and fix.

1. **Partial rows.** A pooled row missing fold 1 or 2, or an across-task row missing an open task, is not
   complete. It keeps its numbers and its reason, enters its Holm family with p = 1, carries no claim and no
   cluster check, and its keys read "not run". Why: a number from one fold or from some tasks is not the planned
   test, but under the pooled or all-task label it would read as one. On the real night J32 would have shown
   squad2's number as all tasks.
2. **Frozen files hashed again.** `--record` and the default mode hash every frozen file again, apart from the
   files under `reference/`, which the openings check (D26 added the data files), and compare the settings with
   F3's config hash. A difference is refused, even with `--deviation`. F1's amendable files and the
   pre-registration are fixed by the record. Why: the hashes of F1.json to F3.json alone do not show a later edit
   to a file they list, and such an edit could move every interval and claim.
3. **New measures**, each with its reason:
   - REFLECT's calls against CR's matched budget, run by run: the paper says REFLECT ran at CR's budget, and this
     shows where the budget floor let it spend more.
   - The strict reading of every kept correction, with the dev outputs won and lost by those it would refuse. The
     placebo allowance is a claim of the paper, and this shows what the allowance lets through.
   - Worklist entries by kind: what the method leaves for a person is part of its reach.
   - Kept corrections per round: plan 5.3 item 2 asks for them.
   - Round-1 protected and AGREE outputs right by dev gold: the break check (K5) assumes that protected outputs
     are right, and dev gold can test that.
   - CR-noreverify and CR-nodisc against BASE on their subsamples: the expectation that they hurt more items needs
     a comparison with BASE, not only with CR.
   - CR-norecur's held-out attribution by field: the expectation about rules that do not carry over needs it. Its
     eight runs kept no correction, so it has no rule to test.
   - The smallest significant difference per task: a null on 150 to 400 items needs a scale. It reads no gold and
     is not a power figure.
   - TT-repair read as skipped, not stopped by the clock: it has no runner, so it could not have run.
4. **Naming descriptive** (D24, n). The McNemar row is labeled descriptive and is in no family and no claim.
   Restoration leads the planted results, and BASE natural is reported as its ceiling.
5. **The pre-registration in the record.** `notes/preregistration.md` states the analysis for a reader to check.
   The record stores its sha256, `--record` is refused while it is missing, and a later change needs
   `--deviation`.

**Alternatives.** Letting a partial row enter its family with its own p: rejected, since it tests a different
question from the planned one. Comparing only the freeze records: rejected, see item 2. A key for CR-norecur's
attribution: none was named, and its runs kept no correction.

**Status.** In the script and its tests (128 pass when this entry was written), and in the gold-free check.
Fixed by the record, before the held-out opening. D26 adds the last changes.

## D26. The last analysis changes before the record (2026-12-29)

**Decision.** Ten more changes to `scripts/make_figdata.py` and `notes/preregistration.md` before `--record`, each
from a review of D25's script. The analysis spec gives each as 14c.1 to 14c.12.

- **p. REFLECT's budget on the main tier.** The budget counts get a second scope, tier 1 on folds 1 and 2 (16
  runs). Why: those are the runs the confirmatory CR - REFLECT rows read; the all-runs count mixes in tier 2.
- **q. Wilson intervals** for CR's planted found, proposed and kept rates, the over-budget shares and the strict
  refusals. Why: the setup promised k of n with intervals for every share. The two trials of one cause are not
  independent, so these intervals describe and test nothing.
- **r. CR - BASE on the ablation items.** Why: "CR-x hurts more items than CR" needs CR's hurt count on the same
  subsample items, not on the whole split. Descriptive, in no family.
- **s. The shared first pass by stage.** Both methods read v0's outputs and critiques; only CR reads the placebo
  pass and the second read. CR-only calls are charged to CR's runs. Why: the budget leaves the shared pass out,
  and a reader needs to see how much of it only CR uses.
- **t. A dev-seal guard.** A main-tier dev run not listed in the dev seal is left out of every dev-gold analysis.
  Why: the dev gold was opened against that seal, so a run outside it would read gold it was not sealed with.
  All 32 are listed, so it leaves out nothing.
- **u. Smallest significant difference at the Holm bar,** with alpha 0.05 over the family size beside the plain
  bar, in points. Why: the strongest test of a family must clear the Holm bar, not 0.05. It is a threshold at
  whole-item moves, not power.
- **v. Claims rest on the intervals,** fold means and helped and hurt counts, not on the Holm p, which is printed
  beside each claim. Why: plan 5.5 fixed the claim rules that way; the families control the tests reported.
- **w. REFLECT's totals.** Runs whose total calls exceed CR's are counted, with the excess of the totals. Why: a
  run counts as over budget when one part is over, and three of the seven main-tier runs over budget spent no
  more calls in all than CR.
- **x. Zero budgets.** Runs whose CR budget is 0 calls are counted, with their excess. Why: in three main-tier
  runs CR found no candidate and made no call, so the floor alone set REFLECT's limit, and those runs hold most
  of the excess.
- **y. Calls no row file records,** per stage of the shared pass. Why: 24 A0 BASE and 24 A0 PLACEBO calls per
  fold belong to passes no run reads, and the stage counts would otherwise read as calls the methods used.

**Alternatives.** A totals-only budget: rejected, since REFLECT's limit is per model, as `reflect.excess_over`
reads it, and both views are now given. Charging the unrecorded calls to some run: rejected, since no record says
which. Guessing the stage of a label that names none: rejected; the split then reads "not run".

**Also changed.** The pre-registration's timeline no longer gives times that no file shows (the analysis spec's
first time and this file's first time); file times show only last changes. Its claim sentences name the counts.

**Review of w, x and y.** A review found no wrong value and five edge cases, fixed before the record: each
stage's count of unread calls now fails only on its own inputs; a row file counts only for its own job's labels,
and a placebo call id that two files record is charged to no run; a missing placebo file leaves the CR-only count
"not run", as a missing v0 file does the both-stage count; the pre-registration names the second-read rule; and
tests cover each branch. The gold-free values did not change.

**Second review.** Two more checks recounted every new value from the raw files and found them right. They found
that the record did not hash the frozen data files again (items, splits, downloads): it now does, and all seven
match F1. They also found wording that overstated the unattributed counts and a timeline row placed before the
times a reader can check; both are fixed. Two cached A1 placebo critiques of fold 2 also serve planted v0 critique
files, so the CR-only stage counts 2 calls both methods read; the pre-registration says so.

**Status.** Done. In the script and its tests (161 pass in the two figdata test files, 1563 in all), in the
gold-free check, and in the pre-registration. Fixed by the record of 2026-12-29 17:22:25, before the held-out
opening.

## D27. Study v2 (2026-12-30)

**Decision.** A second study, v2, run from the same code on the main branch and selected by `CR_STUDY=v2` (unset
means v1). Its settings are the "v2" row of `_STUDIES` in `checked_reasons/config.py`: folds 1 and 2 only
(`FOLD_SEEDS` 1, 2), `SPLIT_SEED` 2, `K1_FIELD_MIN` 3, `K3_TEST` "binomial" at `K3_ALPHA` 0.05, and the openings
dev and heldout (no room opening). Its files are its own: `data/splits_v2.json`, `tasks/conditions_v2.json` (v1's
conditions plus CR-floorK3), `results/v2/` for every record and `reference/v2/` for its opening markers. Its
analysis is pre-registered in `notes/v2-preregistration.md`, its commands are in `docs/V2-RUNBOOK.md`.

**Why.** v1's dev records, read without gold, showed where the loop stopped: 46 of 49 stagings refused, 38 of them
by K3, whose floor allowance was 0 controls on every cord and e2e run, and most stagings read on very few items.
v2 changes the fold sizes, K3's control test and K1's field minimum, each chosen from those records after v1's
held-out results were open, so the choice was not blind to them (v2's pre-registration, sections 1 and 3). v1's
settings, paths and config hash are unchanged with `CR_STUDY` unset.

**Alternatives.** Changing v1's settings in place: rejected, since v1's freezes and seals fix them and its
held-out answers are open. A copy of the repository for v2: rejected, since the method code must be the same
files, and two copies could drift.

**Review of the v2 build.** A review of the build found fifteen points. Each was fixed or decided as follows.

- **a. K3's rule lives in an F3 file.** The binomial test was first written into `checked_reasons/types.py`, which
  F1 lets be amended after a smoke check. It is now `apply.k3_allowed` (with `binomial_tail` and
  `binomial_allowance`) in `checked_reasons/apply.py`, and `K3_TESTS` is in `checked_reasons/conditions.py`; F3
  hashes both and nothing may amend them. `types.py` is v1's file byte for byte again (its sha256 equals v1's F1
  record), and a test checks that no parser file mentions K3's test. K5's floor rule
  (`Allowance.breaks_allowed`) stays in `types.py`, where v1 had it.
- **b. The queue order.** The held-out runs of B (CR) and C (REFLECT) now run right after C, before D
  (CR-floorK3), whose held-out runs come last. Why: a night that runs out of time cuts from the end, and D is
  descriptive while the B and C rows are confirmatory.
- **c. Every night queue is read.** The analysis first read only the night queue that started last. A later
  `--only` run under a new `--night` records only its own jobs, so every other job would have read as absent. It
  now merges every night queue of v2 in start order (`make_figdata.queue_jobs`): a done record stays with the
  night that ran it, any other job has the last recorded status, and each coverage row names its night.
- **d. `R_NIGHT_HOURS`** is the sum of every night queue's span, defined in the pre-registration (section 11).
  It was the span of the last queue only.
- **e. The R0 pool.** v2's A0 runs the dev passes only (the held-out task passes run in H0), so its R0 repeats
  are drawn from the dev passes of folds 1 and 2, where v1's came from its held-out and dev passes. Kept and
  written down (pre-registration, section 4): R0 measures repeat flips of the task model, and the dev passes are
  the same prompts and model.
- **f. K1's refusal stays final.** A field that keeps one or two checked members is refused by K1, finally on
  that field's block, as any v1 K1 refusal is. Deferring these was considered and rejected: the flag audit and the
  planted accounting (`cr_eval/audit.py`, `cr_eval/planted.py`) read a deferral as a staging whose every member
  went stale, so they would have counted these as stale. Only a field with none left is deferred, as in v1.
- **g. The report's K1 text.** `scripts/report_reasons.py` gave v1's K1 sentence ("one checked member") for v2
  runs. It now reads the run's recorded `K1_FIELD_MIN` and names it when it is above 1; v1's reports read as
  before.
- **h. The budget model refuses under v2.** `scripts/budget.py` models v1's plan (its split sizes, fold 3, the
  ablations and tier 2); under v2 it would have priced v1's plan with v2's measured seconds. It now exits 2 with
  that reason; the run book gives v2's estimates.
- **i. The run book's record time.** It said the analysis needs "the record made before the held-out opening",
  which is v1's rule. v2's record comes before the first v2 night queue started; the line now says so.
- **j. v2's F1 hashes v1's splits file.** v2's splits leave out every v1 item and input, and its e2e sensitivity
  row reads v1's held-out ids, so `data/splits.json` is an input of v2. v2's F1 now hashes it (as an earlier
  study's splits file, `freeze.earlier_splits_files`). F1's build refuses when the sha256 that
  `data/splits_v2.json` records of it (`v1_splits`) is not the file's, and F1's check then reports any change to
  either file. v1's layers still list no v2 file.
- **k. v1 reproduces from tag `v1`.** On main, v1's F1 reports `checked_reasons/task.py` and
  `scripts/gateway_experiment.sh` as changed, and v1's F3 reports `checked_reasons/apply.py`,
  `checked_reasons/conditions.py`, `cr_eval/__init__.py` and `cr_eval/reference.py`. The README now says to check
  v1 out at its tag. A separate v2 copy of the gateway script, so that v1's F1 would see its own file unchanged,
  was rejected: v1's F1 fails on `task.py` on main anyway, and two copies of the gateway settings could drift.
- **l. `SPLIT_SEED` 2 is kept.** The review read seed 2 as reused from v1. v1's split draws used `SEED` (0); 2 is
  one of v1's `FOLD_SEEDS`, which seed the loop's samples within a fold, a different draw. A new draw would also
  replace a split the pre-registration already describes. The pre-registration now says why 2.
- **m. The gateway must have been started for v2.** A gateway on port 8100 started without `CR_STUDY=v2` answers
  the health check and writes v1's call log; only the smoke check caught it, after its calls. Started with
  `CR_STUDY=v2`, `scripts/gateway_experiment.sh` now writes `results/v2/run/gateway8100.json` (its pid, which the
  gateway keeps since the script execs it, the study, the port and the call log), and under v2 the preflight and
  the night refuse unless it names v2, the night's port and v2's call log, and its pid is a running gateway
  (`run_night.gateway_log_problems`). Reading the gateway's environment from the process table (`ps -E`) was
  considered and rejected: on this machine `ps` shows no environment of other processes. gatewise has no endpoint
  that names its log.
- **n. The suite under `CR_STUDY=v2`.** The test isolation fixture took the results folders of the process's
  study and left its other settings, so a v1 test run with `CR_STUDY=v2` ran with v2's folds, seeds and keep
  checks. Every test now starts as v1 with all of v1's study settings, whatever `CR_STUDY` is, and a v2 test sets
  v2's itself. Two v1 test files read the script's import-time study names; they now name v1's.
- **o. The docs.** This entry, a log entry, the notes README, a v2 section in the README, and the run book and
  pre-registration lines above.

**Pre-freeze check.** An independent check before the freezes found twenty points (engineering log, 2026-12-30,
the pre-freeze check). The decisions among them:

- **p. A deviation route after the record.** v2's record comes before any run, so a runner fix between the nights,
  a new `uv.lock` or a freeze taken again (as v1's F3 was, D23) would have refused the analysis even with
  `--deviation`, with no way to report v2 but as stopped. Under v2 only, `--deviation` now lets through a freeze
  taken again after the record and a provenance file that differs from the record's copy, and lists each in every
  output's header with its old and new sha256 (`make_figdata.freeze_changes`). A file or setting a freeze compares
  still refuses even with `--deviation`, also through a freeze taken again: the record keeps a copy of what each
  freeze holds (`freeze_contents`), and a retaken freeze must hold the same method. Only documenting the refusal
  was rejected: a study with a known, likely failure and no route out should not be frozen. v1 is unchanged.
- **q. CR-floorK3 waits for its CR run.** The response cache has no run in its key, so a CR-floorK3 run made
  before its CR run (after a failed CR, say) would have answered CR's shared calls from the cache, leaving CR's
  call log lines, REFLECT's budget, short. Each CR-floorK3 job now depends on A1 and its CR job.
- **r. The runner's refusals.** v2 reads no room gate result (main passes None), `--blocks` with no block name and
  `--call-log` under v2 are refused, and the gateway's start record must name the pid that listens on the port, or
  its parent (`uv run`), and a `ps` that gives nothing is a problem, not a pass.

**Second pre-freeze check.** A second check before the freezes found nine more points (engineering log,
2026-12-30, the pre-freeze check, its second part). The decisions among them:

- **s. No analysis and no night without the record.** A missing or unreadable record was a record problem that
  `--deviation` let through, and without the record's copy of the freezes a method change through a freeze taken
  again passed with it unseen. Under v2 the analysis now refuses such a record even with `--deviation`, and the
  night (before any call) and its preflight refuse to start without a record that names v2 and holds
  `freeze_contents`, since `--record` is refused once any v2 run exists. v1 keeps its rule: a missing record is
  one of the seven problems `--deviation` lets through.
- **t. A retaken F1 lists its environment.** The record's copy of each freeze now holds the parts of its
  environment F1's check compares with the probe (the Ollama version, each model's digest, the gatewise code hash,
  its `pyproject.toml` and `uv.lock`, the Ollama service settings), and a retaken freeze that holds another value
  of one lists it as kind "environment" with its old and new value. It stays outside the method, so `--deviation`
  lets it through and every output's header lists it: the method being tested is what the freezes compare, a
  retaken F1 is still built only with flash attention on and the q8_0 KV cache, and the pinned Ollama version and
  digests are F1's settings, which a retake may not change. The gatewise commit alone is still not compared, as
  F1's check does not compare it.

The rest: `--only` with no job id is refused under v2 (it ran the whole queue, as an empty `--blocks` did), the
refusal names every change outside the method, and five texts were made exact (the config docstring, two
paragraphs of the run book, the runner's and the analysis's docstrings), with two long lines wrapped.

**Status.** Built, not run. After the second pre-freeze check, the full suite passes with `CR_STUDY` unset and
with `CR_STUDY=v2`: 1676 tests with `CR_STUDY` unset in 3 min 22 s and 1676 with `CR_STUDY=v2` in 3 min 21 s
(engineering log, 2026-12-30, the pre-freeze check). After the first pre-freeze check it was 1669 each way.

## D28. Study v3: Witnessed Repair (2026-12-30)

**Decision.** A third study, v3, run from the same code on the main branch and selected by `CR_STUDY=v3`. It tests
a method of its own, Witnessed Repair (WR), not a version of CR: WR changes only the output cells that a code check
proves wrong (plus a declared lexical check on e2e and one arithmetic relation on cord), with a fixed action per
block (clear a cell of a field that may be empty, re-ask one that may not, derive the relation's value), no dev data,
no loop, no critic at inference, and every other cell left exactly as BASE wrote it. Its comparators are BASE,
REFLECT with a budget of three rounds' worst case, and REFLECT-gate (REFLECT's values on WR's witnessed cells only).
Tasks e2e, banking77 and cord (no squad2), fresh held-out splits for e2e and banking77, and for cord the 84 train
receipts no earlier split used. Its settings are the "v3" row of `_STUDIES` in `checked_reasons/config.py`, its
files are `data/splits_v3.json`, `tasks/conditions_v3.json`, `tasks/v3/`, `results/v3/` and `reference/v3/`, its
analysis is pre-registered in `notes/v3-preregistration.md`, its commands are in `docs/V3-RUNBOOK.md`. v1 and v2
stay the record of CR.

**Why: the repairs that worked were proofs.** v2's records of the three tasks, read after v2's openings, gave the
direction:

- Of the cells `critic.code_checks` flags with not_in_input, not_in_vocabulary or bad_format, 1,929 are scored and
  every one is wrong (1,061 with filled gold, 868 with empty gold); on v2's held-out BASE outputs, 1,426 flagged
  scored cells, none right. Clearing or re-asking such a cell cannot lower its item's score against BASE.
- All 5 corrections CR kept in v2's 16 main-tier dev runs were `not_in_vocabulary-label-01` rules (banking77 three
  times, e2e twice), so its held-out gains came from a code verdict. CR kept nothing on cord, and its held-out
  differences were +0.23 points on e2e natural, +3.50 on banking77 natural and 0.00 on cord.
- The code witnesses applied to v2's held-out BASE outputs by a fixed rule, with no loop and no dev data, give +8.71
  points on cord natural (203 items helped, 0 hurt; +7.29 from clears and +1.43 from the relation), +16.97 on e2e
  natural with the lexical witness (304 helped, 6 hurt; +0.84 from the code clears alone) and +2.33 on banking77
  natural (14 helped, 0 hurt, through re-asks).

**Why the loop was dropped.** On v2's held-out records the loop's only power over the fixed plan is to switch a
block from clear to re-ask then clear when a judge refutes the clear. With either judge (the critic or a second
read) and the plan from either dev fold, that switch added 0.00 points on every task and variant. The loop variants
that also applied keep checks per block (at least 3 cells, a hit rate of 0.6) lost 0.4 to 1.7 points against the
fixed plan on cord and e2e and tied it on banking77, because they left proven-wrong cells alone. On v2's dev folds
(plan from the other fold) the switch added 0.00 on 10 of 12 cases with the second read as judge and +0.59 and +1.19
on cord natural, and 0.00 on 11 of 12 with the critic. The loop costs a critic pass and dev runs and buys about
nothing.

**C11: the first draft's premise was wrong the other way.** The first design said the 15 cord item counts that CR's
v2 dev runs emptied were critic-ok cells the gate would not touch. The check found the opposite in v2's decision
records: all 15 had a pre-class FLAG and the round-1 target verdict not_in_input, `critic.code_checks` returns
not_in_input on their BASE values, all 15 were wrong before, and emptying fixed 14 (v2's opened dev gold). So what
CR's cord stagings gained is reachable by the code check alone. It is a reason for the no-loop plan, not a removed
premise.

**What was dropped, and why.**

- **WR-DEV** (a per-block plan chosen on each dev fold with a second read as the judge), its dev and held-out runs,
  the second reads in block A1, the REPAIR_JUDGE setting and family G: the speed decision below.
- **squad2:** its witnessed cells are spans a proof cannot repair. Reported from v1 and v2 only.
- **CR on v3's items, PLACEBO and every placebo pass:** v1 and v2 are CR's record (a rerun of CR on v3's items
  would cost about 1.3 h for little), and there is no placebo allowance under the gate.
- **v2's planted causes on v3's items:** they informed the witnesses, so they would not be blind, and the row needed
  a third variant through frozen files. Six new causes are built mechanically from the natural prompts instead.
- **implausible_value:** it flagged 16 cord cells and 10 were right (receipts print a negative change).
- **Other witnesses:** the cross-vocabulary check (about 0 flags on natural), a strict snap of near-miss labels (0
  on natural, and it reverses a known v2 planted cause), the "same value printed once" check beyond the cord
  relation (its other flags are precise, but a clear fixes few of them: the gold is another number), a tax relation
  (held-out precision 0.926, below 0.95), and four more with low precision or no flags.
- **Repairs that bring a model judgment back:** model-drafted rule text, values from the critic's suggestion, a
  second read at inference, clearing by the second read, and re-ask then clear (R>C, not built: the fixed plan
  never uses it).
- **REFLECT on v2's matched budget:** WR spends almost nothing, so the matched rule would hold REFLECT at its
  one-round floor. REFLECT gets three rounds' worst case instead (C5 below).
- **`scripts/budget.py` changes:** the estimates are in the run book.

**WR-DEV, the speed decision.** The design first had WR-DEV as the method, the fixed plan (then called CODE-GATE) as
its comparator, and a family G for the difference. The v2 replays put that difference at 0.00 on held-out (above),
WR-DEV needed second reads on dev (about 0.3 h of block A1) and dev runs of its own, and the queue then needed two
nights. So the fixed plan became the method (WR), WR-DEV was not built, and the queue fits one night (about 4.5 h
expected). The pre-registration (section 14) lists it as a design decision, not a result.

**The check of the design.** An adversarial check of the build spec, before any v3 code, found 17 problems (2
blockers, 8 major, 7 minor). Each was fixed as follows:

- **C1. A setting name.** The spec reused `REFLECT_ROUNDS` as a row setting, which would have changed v1's and v2's
  config hashes and their REFLECT. `REFLECT_ROUNDS` = 3 stays; the new row setting is `REFLECT_BUDGET_ROUNDS` (v1
  and v2 0, v3 3). A test asserts v1's and v2's literal config sha256 against their F3 files.
- **C2. squad2 in the seal lists.** The night's preregistered jobs, dev and held-out expectations and the scripts'
  default task lists now read `config.STUDY_TASKS`.
- **C3. New run kinds.** repair_fixed and reflectgate are in every seal and analysis list, with source checks: a
  repair run made after the held-out seal, or from one that was, is left out.
- **C4. v2-only gates.** `run_night.after_v1()` replaces `is_v2()` at the non-plan branches, so v3 checks the
  gateway's start record (written by `scripts/gateway_experiment_v3.sh`) and the analysis record.
- **C5. REFLECT's budget.** Three times the exact worst case of one round as `reflect.py` spends it; a stubbed
  three-round REFLECT on each task at v3's dev sizes never stops on "budget"; `night.json` records `budget_from`
  "rounds"; REFLECT runs last in block H.
- **C6. The BASE source.** Repair runs read only the sealed BASE outputs and record their sha256 and seal; the
  analysis refuses a mismatch even with `--deviation`.
- **C7 and C8.** Fixed by the families: WR minus BASE is family P, and the dead banking77 members of the dropped G
  are gone; S on banking77 is declared zero when REFLECT accepts no round.
- **C9. e2e meaning representations.** About 44% of v3's e2e held-out items will share an MR with an opened v1 or
  v2 held-out item; declared, with the NEWMR row.
- **C10. Planted probes.** The pre-registration says every cause was probed with v2 gold, what was found, and marks
  E2E-3A and CORD-3B as known clear-fixable.
- **C11.** Above.
- **C12. cord near-duplicates.** 10 of the 84 receipts have a token Jaccard index of at least 0.9 with a used
  receipt; `scripts/neardup_v3.py` lists them, gold-free, in `tasks/v3/cord_neardup.json`, and a descriptive cord
  row leaves them out.
- **C13. Place settings.** The night refuses a v3 conditions file that overrides a place or path setting;
  `checked_reasons/conditions.py` is not changed.
- **C14. Placebo.** No placebo pass in the smoke or A1 under v3.
- **C15.** Moot: there is no dev judge.
- **C16. The loader.** `studytask.study_task`, routed through every run script and the analysis. Three modules
  that call the old loader are compared by v1's and v2's freezes and are left alone: `cr_eval/audit.py` uses it
  only when no task is passed, `cr_eval/room_gate.py` does not run in v3 (no room opening), and the night calls
  `checked_reasons/critique_only.py` with its own task.
- **C17. Feasibility.** The night is gated on the dry run of `plan_v3` and both seals with stubbed models and on both
  freeze checks; the run book gives the expected and the worst-case hours.

**Deviations from the build spec, decided while building.**

- **The lexical witness is W6c as specified**, not the mention check whose numbers the spec quoted. The spec's e2e
  figures (+16.16 points, 285 helped and 6 hurt; 540 natural flags at 0.963) came from a different check
  (label, definition and allowed values, no name or value words). W6c gives +16.97 (304 helped, 6 hurt) on natural
  and +14.94 (289, 7) on planted, and 556 natural flags with 11 right; the tests and the pre-registration use
  these.
- **The near-duplicate list is in `tasks/v3/`**, not `data/`: a new file under `data/` matches v1's and v2's F1
  pattern and would have shown as added.
- **NEWMR leaves out the MRs of every split an opening released** (v1's room, folds 1 to 3 and held-out; v2's folds
  and held-out). The smoke splits were never opened, so their MRs are not read.
- **cord's held-out split is 84 distinct receipts**: 85 train ids are unused, but train-665 repeats train-310's
  receipt and is left out.
- **The P claim line** is "Witnessed Repair helps" or "no difference detected", then "; it does no harm" or "; it
  does not pass the no-harm rule"; the fixes gave only the R, S and null lines.

**Alternatives.** Keeping CR's loop with the gate (WR-DEV as the method): rejected above. Changing v1's or v2's
settings or files in place: rejected, their freezes and seals fix them. Drawing the e2e held-out split from unseen
MRs only: possible (the test pool has 4,001 free items) but it changes the population; the NEWMR row reads the
overlap instead.

**Status.** Built, not run. v1's freeze check prints the same failures as before the build and v2's passes all
three layers. The engineering log (2026-12-30, study v3) gives the files, the tests and the open items.

## D29. The pilot failed three planted causes, and their spares took their place (2026-12-31)

**Decision.** E2E-3C, B77-3A2 and B77-3B are replaced by E2E-3C-s, B77-3A2-s and B77-3B-s, the spares written for
them before the pilot. CORD-3A, CORD-3B and E2E-3A passed and stay.

**Why.** Section 10 of the pre-registration: a cause passes when its gold-free count is at least 3 and the parse
failures of each BASE pass are at most 5%. E2E-3C changed 2 items. The planted banking77 prompt, which holds both of
that task's causes, made 19 of 110 replies unreadable (17.3%), so both fail although their own counts passed (63 and
15). Cutting 32 of the 77 labels probably left the 1.5B model without the list it copies the reply format from; that
is a guess, not tested.

**Alternatives.** Replacing only B77-3A2, the likely source of the unreadable replies: rejected, because the rule does
not say which cause to blame and picking one would be a choice made after seeing the pilot. Keeping both and relaxing
the parse limit: rejected, the limit was fixed before the pilot, and unreadable replies are proven errors that WR
re-asks, so keeping them would have favored the method under test.

**Cost.** banking77's planted damage ceiling falls from 10.5 to about 2.3 points, so its planted row is now close to
its natural row and it will probably have no restoration number.

**What was not looked at.** No gold and no score. The spares' effect checks and predictions were written before they
ran. The first pilot's planted records of e2e and banking77 are kept in `results/v3/pilot/replaced-2026-12-31/`.

## D30. The spare E2E-3C-s failed too and is dropped (2026-12-31)

**Decision.** e2e's planted prompt holds one cause, E2E-3A. No new cause was written for it.

**Why.** The second pilot changed 2 of 74 items from moderate to £20-25, and the check needs 3. Section 10 says a
spare that fails too is dropped.

**Alternatives.** Writing a third cause now, or lowering the count to 2: rejected, both would be choices made after
seeing the pilot.

**Cost, stated because it favors the method under test.** The dropped cause was one WR cannot fix and REFLECT can.
The natural rows, which carry the main claim, do not change.

**Corrected before the freezes, same day.** This entry first said that what is left on planted e2e is a provable error.
The pilot says otherwise: none of the 74 planted ratings is a digit, the 16 changes are to other allowed labels, and WR
reaches 9 of them through the lexical witness, not through code. So those rows mostly repeat the natural lexical test,
and the paper and README have to say that beside the number.

## D31. Both banking77 spares failed too, so v3 has no planted banking77 (2026-12-31)

**Decision.** B77-3A2-s and B77-3B-s are dropped. banking77 keeps its natural prompt and has no planted variant:
`PLANTED_TASKS` in `checked_reasons/config.py` is e2e and cord. The queue goes from 54 to 46 jobs, the held-out seal
from 36 to 30 runs and the dev seal from 12 to 10.

**Why.** Their counts passed (4 each), but the planted prompt they share made 9 of 110 replies unreadable (8.2%, limit
5%). A cause passes only with both checks, and a spare that fails too is dropped.

**What it does to the analysis.** Nothing in the script changes. The 9 families keep their 24 members; banking77's
planted ones enter with p = 1. The planted "all tasks" rows lack a task, so they carry no claim.

**Alternatives.** Averaging the planted rows over e2e and cord and keeping their claims: rejected, since that would
drop the task with the smallest predicted gain and raise the average. Finding which of the two edits breaks the JSON
and keeping the other: rejected, a choice made after seeing the pilot. Raising the parse limit: rejected for the same
reason, and because WR re-asks unreadable replies.

**Checked.** A test compares `PLANTED_TASKS` with the planted files, the builder refuses a registry whose active causes
name other tasks, F1 records the setting, and the queue, the task passes, the pilot and the freezes read it.

## D32. A constrained-decoding comparison, added after the opening (2026-12-31)

**Decision.** Run one more condition on v3's held-out items, natural prompts only: CONSTRAINED, the BASE request with a
JSON schema that the decoder must follow. Written before its first call. It is not in the pre-registration, it carries
no claim, and it is reported whatever it shows.

**Why.** A search of related work for the paper made the gap plain: a grammar can stop the model from writing a label
outside the list in the first place, so a reader will ask whether the repair fixes errors a better decoder setting
would never produce.

**What it is.** Same model, prompt, temperature, seed and limits as BASE. The schema has the task's fields in order. A
closed field may take only its allowed values (and "" when it may be empty). On receipts every field may take only a
number printed on that receipt, or "". Names and quotes stay free text. Calls go straight to Ollama with the body the
gateway sends, because the gateway's log belongs to the sealed study. A control first repeats 40 requests per task with
no schema and compares them with the sealed BASE outputs.

**What is read.** CONSTRAINED minus BASE, WR minus CONSTRAINED, and CONSTRAINED with the same checks applied after it
(clears and the receipt sum only, no second call) minus CONSTRAINED. Same scorer and bootstrap as the study.

**Expected.** On bank messages it does about as well as the re-ask, or better. On receipts it removes the values that
are not printed, but a forced choice may put another wrong number where a blank was right. On restaurant texts it
removes few errors, since most invented labels are allowed ones, so the word check should still add most of its gain.

**Result.** `results/v3/posthoc/constrained/score.json`. CONSTRAINED minus BASE: +1.1 (0.2 to 2.1), 41 items better, 12
worse. WR minus CONSTRAINED: +8.0 (6.8 to 9.1), 340 better, 16 worse. The checks after it add 6.3 (5.7 to 6.8), which
leaves it 1.7 below WR (0.7 to 2.8). Receipts and restaurant texts came out as expected. Bank messages did not: the
schema did worse than the re-ask there (30.5 against 32.0). All 120 control requests gave the sealed outputs; five of
them ran after the schema runs, because a first version skipped them.

**Known limit.** The list of printed numbers leaves out the minus sign. One right answer (train-767, change) could not be
written because of it, which is 0.06 points on the average.

## D33. Taking REFLECT-gate apart, added after the opening (2026-12-31)

**Decision.** Score one more output on v3's held-out items, natural prompts: BASE with REFLECT's own value on every
flagged cell, passed or not, and no WR value anywhere. No model call. Not in the pre-registration, no claim.

**Why.** REFLECT-gate mixes two sources. It was read as the rewrite's gain on the flagged cells, and it is not: most of its
values are WR's. Without this count the text cannot say what the rewrite is worth there.

**Result.** `results/v3/posthoc/gate_parts.json`: +2.0 points (1.4 to 2.7), 94 better, 0 worse. WR minus it: +7.1 (6.2 to 8.0),
336 better, 11 worse. It was computed after the results were known, so it describes these items and predicts nothing.

## D34. Restaurants and foods that no earlier item had, added after the opening (2027-01-01)

**Decision.** Run BASE and the checks once more on v3's held-out restaurant texts, natural prompt, with every restaurant
renamed and every kind of food changed to another one. Written before its first call. Not in the pre-registration, no claim,
and reported whatever it shows.

**Why.** The held-out texts are new, but the repository's E2E data has 30 restaurants and seven kinds of food, and all of those in the
held-out texts were already in the items used to choose the checks. So the study cannot say what happens with a place nobody
looked at before, and that is the first thing a reader asks.

**What it is.** `scripts/posthoc_new_places_v3.py` holds a fixed list of invented names and of new foods (in the first set Mexican, Greek,
street food, Vietnamese, Korean, Spanish, Turkish). It changes the text, the allowed values and the right answers in the same way
and nothing else: same model, same prompt around the list, same checks, same scorer. None of the new names or foods is in any
of the 8,992 E2E texts in the repository's data (Thai was first on the list and was replaced before any swapped text ran, because two texts have it). The landmarks keep their names, except for the food word in Raja Indian Cuisine (see below). One text (test-1283) is left out: its right
answer is English food, and the text only says "British Pounds". A control repeats 20 original requests.

**What is read.** The share of right answers before and after the checks, on the swapped texts and on the same texts before
the swap.

**Three sets.** While the first set was still running, and before anything was scored, two more sets of names and foods were
added to the script, so that the result does not hang on one choice of names. Every set is run once and all three are
reported, with their average.

**Expected.** About the same as before, because no check looks at which restaurant it is: they read the list of allowed
values and the words of the text.

**Known limit, before the run.** The sentences are the same ones, so this tests new places and foods and not a new way of
writing.

**One answer is left alone.** In each set one landmark name is over the word limit, which calls for a second request. The
script makes no second request and keeps the answer, which counts as wrong. In the study the second request for the same text
(test-0702) gave the right name, so this counts against the new sets, by one answer in each.

**First version, and why it was run again.** In the first version the landmarks kept their names. It gave 91.3, 92.0 and 92.0,
91.8 on average, against 90.8 with the original names. A review of the raw replies found that the extra point came from the
swap. A landmark called Raja Indian Cuisine is in 185 of the 399 texts. With the original names the model makes up "Indian" as
the food in some of them, and the word check lets it pass because the word is in the landmark. Once Indian was off the list
that mistake could not stay, so the swapped task was easier. Without the food field the average was 90.7 both before and after
the swap. In the second version the landmark changes with the food (Raja Korean Cuisine, and so on), which keeps the trap. It
was decided before its first call, and it is the one reported. The replies to texts without that landmark are the same
requests, so they are carried over. The first version's outputs are in `landmark_kept/`.

**Result.** `results/v3/posthoc/new_places/score.json`. Right answers before and after the checks: 74.0 and 90.8 in the first
set, 74.2 and 91.3 in the second, 74.5 and 91.2 in the third, 74.2 and 91.1 on average. With the original names the same 399
texts give 74.1 and 90.8. In each set about 300 texts got better and 2 got worse. All 20 control requests gave the sealed
outputs. A second count with separate code, which reads the raw replies, gives 90.7, 91.1 and 91.2. The result came out as
expected: about the same as with the original names.
