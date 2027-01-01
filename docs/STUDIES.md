# The three studies: records, freezes and checks

The details behind the README: what was sealed, when the answers were opened, and how to check each study. CR is the
method of studies v1 and v2 (a checked reason becomes a rule in the prompt). Witnessed Repair is the method of v3.

## How CR works

1. it finds failures in a model's outputs;
2. it gives each failure a typed reason checked against the input (a verdict from a closed list plus a verbatim
   quote, or a code witness);
3. a reason that recurs becomes a rule;
4. the rule is written into the prompt as an instruction, in the field's rules slot;
5. the affected items are re-run and re-verified;
6. the correction is kept only if it fixes what it targeted and breaks no more than a content-free edit breaks.

## Study v1: status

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
held-out one. The held-out answers were opened once, at 2026-12-30 08:25:08 UTC
(`reference/opened.json`, which holds the hash of each task's ids and answers, not the answers), and
`scripts/make_figdata.py` then ran once and wrote `results/figdata/`. Its header in `values_meta.json` records the
hashes it checked against `results/frozen/analysis.json`.

Records written during the runs keep the absolute paths of the machine they ran on. They are left as written: the
sealed records because their seals hash every file, and the unsealed ones (the run logs in `results/run/` and a few
files in the unsealed folders) so that every record stays as the runs wrote it.

## Study v1: results

Held-out items, folds 1 and 2 pooled, 1,250 items per variant, the four tasks weighted equally. Differences are
in score points with 95% item-bootstrap intervals; "helped" and "hurt" count items that scored higher or lower
than the condition compared with.

| | natural prompts | planted prompts |
|---|---|---|
| CR minus BASE | 1.3 (0.9 to 1.8), 56 helped, 13 hurt | 2.8 (2.3 to 3.3), 108 helped, 14 hurt |
| REFLECT minus BASE | 1.9 (1.1 to 2.8), 243 helped, 130 hurt | 0.2 (-0.5 to 1.0), 198 helped, 163 hurt |
| CR minus REFLECT | -0.6 (-1.4 to 0.2) | 2.6 (1.7 to 3.5) |
| PLACEBO minus BASE | -3.1 (-4.5 to -1.7) | -1.5 (-2.4 to -0.6) |

CR kept 3 corrections in its 16 main-tier dev runs, all on fold 2: banking77 on both prompts and e2e on the
planted one. Every other run kept the starting prompt, so on squad2, cord and e2e's natural prompt its held-out
outputs are BASE's. By the pre-registered rules (`notes/preregistration.md`):

- "CR helps" fails on both variants, since it needs a gain on each fold and fold 1 kept nothing;
- "CR does no harm" holds on the natural prompts and fails on the planted ones, where the e2e rule hurt 13 of
  250 items of its fold (the bar is 5%);
- "CR beats REFLECT" holds on the planted prompts and not on the natural ones, where REFLECT scored higher on
  more items (227 against 154).

So CR was cautious: it changed little, and when it changed a prompt it hurt few items. REFLECT changed more,
gained more on the natural prompts, and hurt about ten times as many items. Every number of v1 is in
`results/figdata/values.json`. Those of v2 are in `results/v2/figdata/` and those of v3 in `results/v3/figdata/`, and the
counts made after the openings are in `results/v2/posthoc/` and `results/v3/posthoc/`.

## Study v1: checking it

v1 as it ran is tag `v1` (commit bbdfa1f): check it out to rebuild or check v1. The main branch also holds study v2 (below), which
changed six files that v1's freezes hash, so on main v1's F1 reports `checked_reasons/task.py` and
`scripts/gateway_experiment.sh` as changed and v1's F3 reports `checked_reasons/apply.py`,
`checked_reasons/conditions.py`, `cr_eval/__init__.py` and `cr_eval/reference.py`. v1's settings and paths are
unchanged on main (with `CR_STUDY` unset), and v1's config hash is the one its F3 recorded.

`scripts/seal.py status` checks every run seal and both stage seals against the records and the call log (it reads
the `.gz`). It prints FAILED lines but always exits 0; `scripts/seal.py verify <run_id>` gives an exit code.

The runs of v1 used gatewise at its public commit 1f94ea0, and those of v2 and v3 at ba62fed. The gateway code,
`pyproject.toml` and `uv.lock` are the same in both: the hashes in each study's `F1.json` (`environment.gatewise`) match.
v1's record marks its checkout as having uncommitted changes, but those files were not among them. The run scripts use
an experiment instance on port 8100, which `scripts/gateway_experiment.sh` starts for v1 and v2 and
`scripts/gateway_experiment_v3.sh` for v3 (decision D8), and refuse port 8000 unless `--allow-live-gateway` is given.

A few extra runs of v1 changed one of the models (`tasks/conditions.json`): J1.5 and J32 change the critic, and SELF8 the
model that answers.

## Checking v2 and v3

Both check on the main branch once the data is rebuilt (see the README). For v3:

```
CR_STUDY=v3 uv run python -I scripts/freeze.py check F1 F2 F3
CR_STUDY=v3 uv run python -I scripts/seal.py status
```

Use `CR_STUDY=v2` for v2.

## Study v2

A second study, pre-registered in `notes/v2-preregistration.md` before any of its runs, repeats the comparison on
fresh items with three changes, chosen after v1's held-out results were open, from v1's dev records (read without
gold) rather than its held-out items (`notes/v2-preregistration.md`, section 3): larger dev folds with a fresh
held-out split, K3's control test as a one-sided exact binomial test, and K1 at field level. Every other prompt,
template, model and threshold is v1's. One switch selects the study: `CR_STUDY=v2` (unset means v1) gives v2's
settings (the "v2" row of `_STUDIES` in `checked_reasons/config.py`), its splits (`data/splits_v2.json`: dev and
held-out splits with no v1 item or input; the smoke split is v1's), its conditions (`tasks/conditions_v2.json`), and
its own folders for every record (`results/v2/`, `reference/v2/`), so it never reads or writes v1's.
`docs/V2-RUNBOOK.md` gives every command, in order, with time estimates. v2 ran on 2026-12-30; its held-out
answers were opened once, at 2026-12-31 00:03:52 UTC (`reference/v2/opened.json`), and its analysis is in
`results/v2/figdata/`.

## Study v3

A third study, pre-registered in `notes/v3-preregistration.md` before any of its runs, tests a different method,
Witnessed Repair (WR), on e2e, banking77 and cord. WR changes only the output cells that a code check proves wrong
(a quoted value not in the input, a label outside the allowed values, a value that does not parse), plus a
declared lexical check on e2e and one arithmetic relation on cord, by a fixed rule: clear the cell, re-ask it once
under a template line, or derive it. It uses no dev data, no loop and no critic, and every other cell stays exactly
the BASE output. v3 asks whether that helps and does no harm against BASE, and how it compares with REFLECT, as a
whole and on the same cells. The design came from v2's records after v2's openings (`notes/v3-preregistration.md`,
section 4, and decision D28).

v3 is not a version of Checked Reasons and does not replace its results: v1 and v2 stay the record of CR. One
switch selects it, `CR_STUDY=v3`, with its own settings (the "v3" row of `_STUDIES`), splits (`data/splits_v3.json`,
fresh against v1 and v2), conditions (`tasks/conditions_v3.json`), planted prompts and causes (`tasks/v3/`) and
folders (`results/v3/`, `reference/v3/`). `docs/V3-RUNBOOK.md` gives every command, in order, with time estimates.
v3 ran on 2026-12-31: 46 of 46 jobs, none failed. Its held-out answers were opened once, at 2027-01-01 01:55:02 UTC
(19:55 on 2026-12-31 where it ran; `reference/v3/opened.json`), and its analysis is in `results/v3/figdata/`.
