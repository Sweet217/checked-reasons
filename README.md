# Checked Reasons

A small model fills in a form from a text and gets some of the fields wrong. This project finds wrong answers that
code can give a reason for, repairs only those, and leaves everything else exactly as the model wrote it. It needs no
labeled answers.

It took three studies to get there. The first two used the reasons to correct the prompt, and that gained little. The
third uses each reason on the one answer it was found in. That method is called Witnessed Repair.

## What it does

1. The model fills in every field once.
2. Code looks for a reason why each answer is wrong, using the field's specification, the input and, for the receipt
   sum, the other answers. An answer with a reason is flagged.
3. A fixed table says what to do with a flagged answer. Clearing it means leaving the field empty. Every other answer
   has to stay as it was, and the code stops if one differs.

| Reason | Repair |
|---|---|
| the value should be copied from the input and is not there | clear it, or ask again if the field must be filled |
| the label is not on the field's list | clear it, or ask again if the field must be filled |
| the reply or the number cannot be read, or it is too long | clear it or ask again |
| on a receipt, the total is a copy of the cash | write the cash less the change |
| an optional label is filled, but the text has no word about it | clear it |

Asking again is one extra call with one added line, and the new answer is kept only if it passes the checks. All the
repairs of the third study took 174 extra calls to the small model.

## The result

1,084 items that no earlier study had used, three public tasks, answered by qwen2.5:1.5b. Scores are out of 100.

| Task | Before | After | Gain (95% interval) | Items better / worse |
|---|---|---|---|---|
| Restaurant texts (e2e) | 74.1 | 90.7 | +16.7 (15.4 to 18.0) | 299 / 2 |
| Bank messages (banking77) | 28.8 | 32.0 | +3.2 (1.8 to 4.7) | 19 / 0 |
| Receipts (cord) | 70.7 | 78.2 | +7.5 (5.6 to 9.4) | 38 / 0 |
| **Average** | 57.9 | 67.0 | **+9.1 (8.2 to 10.0)** | **356 / 2** |

Restaurant texts with all eight fields right went from 42 of 400 to 195, and none of the 42 was lost (counted afterward).

The rules, the comparisons and the predictions were written down before the run
([notes/v3-preregistration.md](notes/v3-preregistration.md)), and the held-out answers were opened once.

Some of the new items are close to old ones. Without the 157 restaurant texts whose facts had appeared in an earlier
study, the gain there is +14.8 (13.1 to 16.6). Without the 10 receipts that nearly copy an earlier one, it is +7.5
(5.6 to 9.5).

Does it work for a restaurant and a food that nobody had answered for? Every restaurant was given an invented name and
every kind of food was changed to another one, with three different sets of names and foods. On average 91.1% of the
answers were right after the repair (74.2% before it), against 90.8% with the original names. No check looks at which
restaurant it is. A new kind of food does have to be on the list of allowed values. The sentences stayed the same, so this
says nothing about texts written in another way (done afterward, decision D34 in [notes/decisions.md](notes/decisions.md)).

How it compares, as Witnessed Repair minus the other method, on average:

| Compared with | Difference | Items better / worse |
|---|---|---|
| A rewrite of the whole prompt, led by qwen3:8b | +6.8 (5.6 to 8.1) | 374 / 63 |
| A mix: on the flagged answers only, the rewrite's value if it passes the checks, Witnessed Repair's if not | -0.8 (-1.3 to -0.3) | 11 / 23 |

The mix did a little better, and that came from receipts (2.4 points, 0.9 to 4.1), where the rewritten prompt found
some numbers that the repair could only clear. Most values in the mix are still Witnessed Repair's (1,235 of 1,418).
With only its own values in the flagged answers, the rewrite gains 2.0 points (counted afterward). So changing only
the flagged answers is what avoids the harm, and the simple repair gives most of the gain.

Two predicted wins did not come. On bank messages alone no difference from the rewrite was found (+0.8, -0.9 to 2.6).
Restaurant texts and receipts were also run with mistakes planted in the prompt. The repair helped there too (+16.8
and +24.3), though those mistakes were mostly of the kind that clearing is known to fix, and on those receipts it did
not beat the rewrite (-2.6, -6.9 to 1.5).

A later test, not registered: the same model with its replies held to a JSON schema, so that it can only write allowed
labels and, on receipts, printed numbers. That gained 1.1 points (0.2 to 2.1), and Witnessed Repair stayed 8.0 ahead
(6.8 to 9.1). Most made-up answers are allowed values, and on receipts the schema made the model write another printed
number, usually a wrong one. Details in [notes/decisions.md](notes/decisions.md), D32.

## What to know before using it

- Most of the gain on restaurant texts comes from the last check in the table. It is a word match and not a proof: it
  flagged 538 answers, 529 of them wrong. Without it the average gain is +3.8 (3.0 to 4.6), 80 items better and 0
  worse.
- The right answers of the restaurant texts were made by a script that looks for word patterns, and the last check also
  looks for words. That favors the check, so it has to be tried on answers that people wrote.
- The checks flagged about half of the wrong answers (700 of 1,429). They cannot see a plausible label that is simply
  the wrong one, which is most of what goes wrong on bank messages.
- The checks were chosen on the data of the second study. The items of the third are new, the data sets are not.
- One small model, three tasks, short inputs. It is not meant for free text, or for answers that need reasoning or
  outside knowledge.
- Checking single fields and clearing or asking again is a known technique. What this project adds is the measurement,
  above all against a prompt rewrite, used everywhere and on the same flagged answers.

## The three studies

| Study | What a checked reason may change | Items | Gain (95% interval) | Better / worse | Helps | No harm |
|---|---|---|---|---|---|---|
| v1 | the prompt (a rule, if one passes) | 1,250 | +1.3 (0.9 to 1.8) | 56 / 13 | no | yes |
| v2 | the prompt (a rule, if one passes) | 1,785 | +0.9 (0.1 to 1.8) | 105 / 74 | yes | no |
| v3 | the flagged answer only | 1,084 | +9.1 (8.2 to 10.0) | 356 / 2 | yes | yes |

Original prompts, each study on its own items and by its own registered rules, so this is not a head to head test. v1
and v2 had a fourth task (squad2). v1 and v2 also asked for a gain from each of two sets of development items, and v1
kept no rule on one of them, so it does not count as helping.

v3 stopped editing the prompt because v2's records showed that code found wrong answers well and that acting on them
directly was worth more. A count made later shows the other side: in v2, one added rule about 46 bad answers changed
328 of 600 answers. v3 is a different method and does not change what v1 and v2 found.

The records and freezes of each study, and how to check them, are in [docs/STUDIES.md](docs/STUDIES.md). What was
tried, what failed and why is in [notes/engineering-log.md](notes/engineering-log.md) and
[notes/decisions.md](notes/decisions.md).

## Tasks

| Id | Task type | Dataset | Output fields |
|---|---|---|---|
| squad2 | span QA with unanswerable questions | SQuAD 2.0 dev set | answer (a span, may be empty) |
| e2e | slot extraction from a short text | E2E NLG, cleaned | name, near (names); eatType, food, priceRange, customerRating, area (labels); familyFriendly (yes/no) |
| banking77 | closed-label classification with a grounded reason | Banking77 | intent (77 labels); evidence (a quote, checked by code) |
| cord | number extraction | CORD v2 receipts | subtotal, service, tax, total, cash, change (amounts); items (count) |

The specs and starting prompts are in `tasks/`. A new task needs only data: a spec (fields, definitions, allowed
values, empty rules, a starting prompt) and a parse profile (number format and spelling aliases). Data credits and
licenses: [ATTRIBUTION.md](ATTRIBUTION.md).

## Layout

- `checked_reasons/`: the method (standard library only). `witness.py` finds the reasons and `repair.py` applies the
  repairs. It never imports `cr_eval` and never opens `reference/`.
- `cr_eval/`: scoring and statistics. The method never reads the right answers, and the scores read them only through
  this package. `scripts/recount_v3.py` reads them on its own, to check the main result.
- `tasks/`: task specs, prompts, conditions and the planted mistakes.
- `scripts/`: downloads, builds, freezes, runs, analysis.
- `data/`: the ids of every split and the sha256 of every download.
- `reference/`: the opening records only; the right answers stay local.
- `results/`: every run, call log, seal and analysis (`results/` for v1, `results/v2/`, `results/v3/`).
- `notes/`: the engineering log, the decisions and the three pre-registrations.
- `docs/`: the run books of v2 and v3, and the details of each study.
- `tests/`: the test suite (a stub model server, no real model).

## Running it

```
uv sync
uv run pytest
```

The tests never call a model: they use a stub server. Those that need the built data skip until it is there.

The items and the right answers are not in the repository (the run records do quote the inputs, see
[ATTRIBUTION.md](ATTRIBUTION.md)). To rebuild them and check the third study:

```
uv run python -I scripts/fetch_data.py
python3.11 -I scripts/fetch_cord.py                 # needs pyarrow (the runs used 20.0.0)
git checkout data/downloads.json data/RAW.sha256    # the fetch scripts write their own times and hashes
shasum -a 256 -c data/RAW.sha256
uv run python -I scripts/build_squad2.py
uv run python -I scripts/build_e2e.py
uv run python -I scripts/build_banking77.py
uv run python -I scripts/build_cord.py
CR_STUDY=v3 uv run python -I scripts/make_splits.py --check
CR_STUDY=v3 uv run python -I scripts/freeze.py check F1 F2 F3
CR_STUDY=v3 uv run python -I scripts/seal.py status
python3 -I scripts/recount_v3.py                    # the main result, counted by separate code
```

The recount reads amounts in a simpler way, so its receipt scores are about a point higher than in the table. The
gains and the better and worse counts are the same. `CR_STUDY` picks the study; without it every script works on v1.

The counts made after the opening need no model either: `scripts/posthoc_v3.py` (which answers were flagged),
`posthoc_cards_v3.py` (restaurant texts with no mistake at all), `posthoc_new_places_v3.py score` (restaurants and foods
that no earlier item had), `posthoc_gate_v3.py` (the rewrite's own values), `posthoc_constrained_v3.py score` (the schema test) and, with
`CR_STUDY=v2`, `posthoc_v2_spill.py` (what one added rule changed).

To run the study again, follow [docs/V3-RUNBOOK.md](docs/V3-RUNBOOK.md). It needs Ollama with qwen2.5:1.5b, which
fills in the forms, and qwen3:8b, which judges answers and rewrites prompts for the methods compared with. Witnessed
Repair uses only the small one. Model calls go through [gatewise](https://github.com/Sweet217/gatewise), a local
gateway in front of Ollama that logs every call. The schema test and the one with new restaurants are
the exceptions: they were added later and call Ollama directly.

## License

MIT for the code, see [LICENSE](LICENSE). The datasets keep their own licenses, and the run records in `results/` that
quote them are shared under those licenses: see [ATTRIBUTION.md](ATTRIBUTION.md).
