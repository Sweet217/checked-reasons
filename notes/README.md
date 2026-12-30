# notes

The working record of Checked Reasons, kept for the write-up. Every result and every decision goes here, with the
date, the raw output and the reason.

- `engineering-log.md`: what was done, in order. What was built, what broke, how it was found, what fixed it, how
  it was checked.
- `decisions.md`: each design decision on its own, numbered: the decision, why, what else was considered, what
  failed, and its status.
- `results/`: raw outputs the notes quote (probes, smoke runs, repeat runs), exactly as produced and never edited
  afterwards. A summary in the log points to the file it came from.

Rules for this folder:

- Record failures as carefully as successes.
- A number without its raw file is not a result yet.
- Only this project's own runs and public sources. Every number comes from a file in `results/` or a cited paper.
- Gold labels appear here only after the opening that allows them, and every such entry says so.
