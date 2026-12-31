# notes

The working record of Checked Reasons, kept for the write-up. Every result and every decision goes here, with the
date, the raw output and the reason.

- `engineering-log.md`: what was done, in order. What was built, what broke, how it was found, what fixed it, how
  it was checked.
- `decisions.md`: each design decision on its own, numbered: the decision, why, what else was considered, what
  failed, and its status.
- `preregistration.md`: study v1's held-out analysis, fixed by its record before the held-out opening.
- `v2-preregistration.md`: study v2's (fresh splits, K3's binomial control test, K1 at field level), fixed by its
  record before any v2 run. Its run book is `docs/V2-RUNBOOK.md`.
- `v3-preregistration.md`: study v3's (Witnessed Repair), fixed by its record before any v3 run. Its run book is
  `docs/V3-RUNBOOK.md`. The design records it cites are in `results/v3-design/`.
- `results/`: raw outputs the notes quote (probes, smoke runs, repeat runs), exactly as produced and never edited
  afterwards. A summary in the log points to the file it came from.

Rules for this folder:

- Record failures as carefully as successes.
- A number without its raw file is not a result yet.
- Only this project's own runs and public sources. Every number comes from a file in `results/` or a cited paper.
- Gold labels appear here only after the opening that allows them, and every such entry says so.
