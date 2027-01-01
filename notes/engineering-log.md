# Engineering log

Dated entries, oldest first. Section numbers (1.9, 5.4) and fix ids (F01 to F34, G1 to G11, M1 to M14, N1 to
N3) refer to the design plan; the fixes are listed with their tests in the paper's appendix. Each part of
the code was built as a separate piece (W0 to W12), then reviewed; each entry below is that piece's
build record with its review.

## 2026-12-28: repository, contract and frozen task data

**Created.** A uv project (`checked-reasons`, packages `checked_reasons` and `cr_eval`, Python 3.11 or later, no
runtime dependencies, pytest as the only development dependency), MIT license, README with the scope statement,
ATTRIBUTION.md for the four datasets, `.gitignore` (downloads, derived data and gold, the response cache and the
uncompressed call log are never committed). The environment was built from the local uv cache with
`uv sync --offline` on CPython 3.11.11 (pinned in `.python-version` so the code is exercised on the oldest
supported version). The build backend is hatchling, which installs both packages in editable mode.

**Task data, copied byte for byte.** The four task specs (`tasks/<id>.json`), their starting and planted prompts
(`tasks/prompts/`) and `tasks/FROZEN.sha256` were written earlier today from each dataset's public documentation,
before any dataset item, gold value or model output was seen. All 12 hashes check: `tests/test_frozen_specs.py`
recomputes them on every run, and also checks that each prompt file equals its spec's system text and user
template, that every field has exactly one `{rules:<field>}` slot on its own line, and that each placebo sentence
has 28 or 29 words.

**Parse profiles, written before any data was read.** `tasks/<id>.parse.json` holds each task's number format and
spelling aliases, so the shared parser needs no task code (decision D10). cord's profile writes down its spec's
number note; e2e's writes down its aliases note; squad2 and banking77 use the default. Their hashes are in
`tasks/PARSE.sha256` and are checked by the same test file:

```
766a8851b837f7d39630d790a5e74176e3d9e45f5fc92ab0596b83ced6afb301  banking77.parse.json
2d9b3f0029fd89febab72206330e8c8187ba3f2cd3e00eb60c3913f126bb138b  cord.parse.json
322105c1fe7774e580cad10e08a062d0745a58f87cf9c19d1ca6e7f9fd21ae44  e2e.parse.json
d3de61eb6f7b9c68955cdf6cb5b666676b20f643ae445293b4d4232b656bca35  squad2.parse.json
```

**The contract.** `checked_reasons/types.py` holds the shared types: Choice, NumberSpec, NumberFormat,
ParseProfile, FieldSpec (with empty_allowed, empty_rule, format, settled_by and the Task's number format), Item,
PromptSpec, Error and BadFormat values, Critique, Rule, Effect, Allowance, PromptVersion, Decision, WorkItem,
CallMeta and the Task protocol, plus JSON helpers that keep Error and BadFormat values distinct from text.
`checked_reasons/config.py` holds every threshold, switch and request setting, with `override()` for conditions.
Every other module of both packages exists as a stub with its signatures and docstrings, so each part can be built
on its own against one interface.

**Test fixtures.** `tests/conftest.py` has a stub Task (a product listing: a quoted span, an assigned label and a
quoted number; 12 items, two kinds of fault) and a stub model server that answers like the gateway and routes by
`X-Prompt-Id`. An autouse fixture points the gateway URL at a closed port and every write location at a temporary
directory, so no test can reach a real model or write into `results/` or `reference/`.

**What failed.** The first `uv sync --offline` stopped in the editable build: hatchling validates the readme named
in `pyproject.toml`, and README.md did not exist yet. Writing the README first fixed it.

**Checked.** `uv run pytest`: 181 passed (contract, settings, task data against the types, the stub Task and
server, the 12 frozen hashes and the 4 profile hashes).

## 2026-12-28: skeleton and contract, build details (W0)

### What was built

- The repository: `git init -b main` (no commit), local excludes in `.git/info/exclude` (`.env*`, `*.local.*`,
  `private/`, `scratch/`, and `notes/build/*.md` so draft notes stay local), `pyproject.toml`
  (checked-reasons 0.1.0, packages `checked_reasons` and `cr_eval`, Python 3.11 or later, no runtime dependencies,
  dev group pytest>=8.0, hatchling backend, pytest testpaths `tests`, pythonpath `.`), `.python-version` 3.11,
  `uv.lock`, MIT LICENSE (2026, Gabriel Velazquez Berrueta), README stub with the scope statement, ATTRIBUTION.md
  for the four datasets (license, pinned source, publication, modifications), `.gitignore`.
- `checked_reasons/types.py` (the contract) and `checked_reasons/config.py` (every setting), both real code.
- Stubs with signatures and docstrings for every other module of both packages (they raise NotImplementedError
  naming the piece that implements it).
- `tasks/`: the four spec JSONs, `tasks/prompts/` (8 prompt files), `FROZEN.sha256` (byte copies; all 12 hashes
  check), the four `<id>.parse.json` profiles and `PARSE.sha256`.
- `tests/conftest.py` (stub Task, stub model server, isolation), `tests/test_contract.py`,
  `tests/test_frozen_specs.py`.
- `notes/README.md`, `notes/engineering-log.md` (first entry), `notes/decisions.md` (D1 to D10),
  `notes/build/.gitkeep`, `notes/results/.gitkeep`.
- The design notes copied to a folder outside the repo (47 files, `diff -r` identical).

Checked: `uv sync --offline` built the environment from the local cache (pytest 9.2.0, CPython 3.11.11);
`uv run pytest`: 181 passed.

### Decisions taken while building (each small, each backward compatible)

1. **A BadFormat value type.** `types.BadFormat(text, witness)` is a `str` subclass like `Error`. The parser returns
   it for a reply that is not JSON (witness "reply is not JSON", every field) and for a value that does not have the
   field's form (number field with words); the code check turns it into the verdict bad_format with that witness.
   So `parse()` keeps its `dict[str, Value]` shape and never returns a silent empty or kept text in a number field.
   `encode_value`/`decode_value` keep both types distinct in JSON.
2. **Numbers are canonical strings.** A parsed number value is written as "50000" or "12.5", so `float(value)`
   works and same()/presence compare by value.
3. **The Task's number format sits on every FieldSpec** (`FieldSpec.number_format`, with `aliases` merged from the
   profile), copied by the loader, so every shared function needs only the FieldSpec.
4. **FieldSpec validates its closed sets** (value_type, grounding, settled_by in {"critic", "code"}, item_type,
   name pattern `[A-Za-z][A-Za-z0-9_]*` because e2e uses camelCase). The spec's `settled_by: "code only"` must be
   mapped to "code" by the loader (documented in task.py).
5. **Allowance in integer arithmetic.** `Allowance.breaks_allowed(n) = breaks_v0 * n // protected_v0` (and the
   same for emptied outputs), so floor(rate x n) has no float rounding. `mode="zero"` is the strict reading.
6. **Pre-state classes** are exclusive (FLAG, ACC, OTHER, WEAK, ERROR) with AGREE recorded beside them
   (`Decision.agree_before`), since AGREE may overlap; protected = ACC or AGREE.
7. **Agreement class names**: agree, contested, only_output, only_second, both_empty; only agree is protected by the
   second read.
8. **Placebo rule id** `config.PLACEBO_RULE_ID = "restate-task-01"`: the placebo is rendered like any rule, and the
   model never reads the word "placebo".
9. **Default number format**: "," is a group mark only before exactly 3 digits (D10), so "1,23" is not a number.
10. **PARSE.sha256** was added next to FROZEN.sha256 so the profiles' hashes are checked from today, before any
    data exists; freeze.py should include it in F1.
11. **Python 3.11 pinned** in `.python-version` (the floor version), hatchling because it was in the uv cache
    (uv's own backend was not), branch `main` (gatewise uses `master`; nothing depends on it).
12. **config.py beyond the threshold table**: the ablation switches (QUOTE_CHECK, DISC_TEST, REVERIFY,
    REVOLT_GUARD), the experiment gateway environment, model timeouts of the experiment instance (X-Deadline-Ms),
    model digests, REFLECT settings, room gate thresholds, bootstrap resamples, and helpers `override()`,
    `as_dict()`, `sha256()`, `task_max_tokens()`, `deadline_ms()`. Rule: read `config.NAME` at call time.
13. **Verdict constants in the verdicts stub**: VERDICT_KEYS, KIND_OF, SETTLED_BY_OF, INSTRUCTION_OF, EMPTY_ONLY are
    filled from the verdict table (W4 adds question lines, applies_to and menus). instruct.py's INSTRUCTION_KINDS
    and CAN_EMPTY are filled too.
14. **Test isolation**: an autouse fixture sets `config.GATEWAY_URL` to `http://127.0.0.1:9` and moves RESULTS_DIR,
    RUNS_DIR, FROZEN_DIR, CALLS_DIR, CACHE_DIR, CALL_LOG and REFERENCE_DIR to a temporary directory for every test.
    TASKS_DIR and DATA_DIR stay real.
15. **Stub critic convention**: the default critic handler reads the field from a line `FIELD: <label> (<name>)` and
    the value from a line `VALUE: <value>` (JSON string or bare). W4's critic prompt should use these two lines, or
    its tests replace the handler (`server.handlers["critic"] = fn`).

### What failed and how it was fixed

- The first `uv sync --offline` failed inside hatchling's editable build: it validates the readme named in
  pyproject.toml and README.md did not exist yet. Writing README.md first fixed it.
- The first text sweep passed its file list wrongly (one argument with embedded newlines) and macOS grep has no
  `-P`; redone with `xargs` over a file list and a Python check for dash characters and non-ASCII text. Result: no
  dash characters, non-ASCII only in the frozen task data (the pound sign in e2e labels).
- The sweep found references to the planning document in four stub docstrings and one test comment, and
  two words in the decisions; all reworded.

### Not done (left to later pieces or open)

- No stubs for `scripts/*`: they are entry points, not imported, and each belongs to a piece. `scripts/budget.py` and
  `scripts/power.py` appear in the layout but no piece covers them.
- ATTRIBUTION.md credits creators by linking to the source pages; the pinned URLs necessarily contain the GitHub
  account names of two dataset hosts. No other person's name appears.
- The README names no gateway project; the cross-reference is left for a later decision.

## 2026-12-28: client, cache, freezes and gateway (W1)

### What was built

- `checked_reasons/llm.py`: the gatewise client. `request_body()` sends exactly model, messages, temperature,
  max_tokens, think false and seed (no options, stream or response_format). `request_headers()` sends
  X-Client-Id, X-Prompt-Id (the role, checked against config.ROLES), X-Prompt-Version (the caller's version sha8
  for task calls, else the sha8 of the system text), X-Experiment (the caller's, else config.RUN_ID, else none)
  and X-Deadline-Ms (config.deadline_ms). `chat()` returns (text, CallMeta) or (Error, CallMeta) and never
  raises for a failed call. It refuses an answer with a different served model, with fallback true, or with no
  gateway object. `finish_reason: length` is an Error. A task call first gets one retry at
  LENGTH_RETRY_FACTOR times max_tokens. Retries cover only 429 and 503 (retry-after-ms, then Retry-After,
  capped at 120 s, else a backoff of 1, 2, 4 and 8 s) and connection errors, at most MAX_TRIES tries. A socket
  timeout, any other status, and an answer sent with `x-should-retry: false` are never retried. Also in the file:
  `ask()`, `chat_json()`, `strip_think()` and `parse_json()` (the salvage parser).
- `checked_reasons/cache.py`: the full-request, append-only JSONL cache. `request_key()` hashes the canonical
  request (null fields dropped, the fields the gateway ignores left out, `developer` read as `system`, text
  parts joined, numbers compared by value). `ResponseCache` keeps an index of byte offsets and reads lines other
  writers appended before it reports a miss. It skips a partial last line and closes it before the next append,
  and it takes an advisory lock for appends. `default_cache()` follows config.CACHE_DIR. `rebuild_from_call_log()`
  rebuilds entries from a gateway call log with bodies (plain or gzip), which is what the .gitignore comment
  promises.
- `scripts/gateway_experiment.sh`: starts the :8100 instance with exactly the settings of plan 1.9. It clears
  every inherited GATEWISE_* variable first and leaves Redis and Ollama at the defaults the live gateway also
  uses. The call log path is absolute, under `results/calls/night1.jsonl`. `--print` lists the settings and
  starts nothing. The script refuses a busy port, a missing gatewise checkout and unknown arguments. It was not
  started.
- `scripts/freeze.py`: F1, F2 and F3 manifests, a `check` command (changed, missing or added files, changed
  settings, a changed earlier freeze, a changed environment when asked to probe), and `amend` for parse fixes
  after F1.
- `scripts/seal.py`: run seals, stage seals (dev, heldout), verify and status.
- Tests: `tests/test_llm.py` (71), `tests/test_cache.py` (39), `tests/test_freeze.py` (53).

### Decisions and why

1. **The cache keeps the first line of a key, not the last.** The stub's docstring said a later line wins. But
   the answer a run already used must stay the answer that every resumed or later run gets. Otherwise a race
   between two processes, or a stray repeat, would quietly change what earlier records refer to. So put()
   appends only for a new key.
2. **The R0 bypass neither reads nor writes.** If a repeat were written, it would become a second line for the
   key. With first-wins it would be ignored anyway, but not writing it keeps the file honest.
3. **What is cached.** Answers that pass the served-model and fallback checks are cached, including answers cut
   at max_tokens: at temperature 0 that is the answer to that request, so a replay reaches the same Error with no
   call. HTTP errors and refused answers are never cached, because a transient 429 must not be replayed. A cached
   line that fails the checks (written by hand) is ignored and the request is made again.
4. **The key leaves out the gateway URL and the headers.** Both gateway instances front the same Ollama, and
   X-Experiment or X-Prompt-Version change the call log, not the answer. Reusing a call across runs is the point
   of the cache.
5. **Connection errors are refused, reset or closed connections, and a cut body.** A socket timeout is not
   retried. The gateway answers with its own 504 at the deadline, so a silent socket means something hung, and a
   retry would only add load.
6. **The client's own settings live in llm.py** (SOCKET_SLACK_S 10, RETRY_BACKOFF_S 1, RETRY_WAIT_MAX_S 120,
   LENGTH_RETRY_ROLES ("task",)), not in config.py, so edits to config.py made for other pieces cannot collide
   with them. F1 records them, and F1 hashes llm.py.
7. **The gateway script clears inherited GATEWISE_* variables.** A GATEWISE_MAX_INFLIGHT left in a shell would
   otherwise change the instance without a trace. Because of that, the script's own folder variable is
   CR_GATEWISE_DIR (see "what failed").
8. **The freeze contents.** F1 hashes the task specs, prompts, profiles and both hash lists (which must check),
   data/** and reference/** (hashes only, so an opening can prove the gold was not edited), the client and parser
   files, and the gateway script. It records the task request settings, the client settings, the gateway settings
   (from `--print`, with the call log shown repo-relative) and the pinned version and digests. Its environment
   holds the Ollama version, full digests, details, parameters and a template hash from /api/version, /api/tags
   and /api/show (metadata only), the service settings from the launchd plist, and the gatewise commit and a
   hash of its gateway/*.py, read with `git --no-optional-locks`. F2 hashes the verdicts, critic, second-read
   and retrieval code, and records the verdict question hash and the window, peer, retrieval and max_tokens
   settings. F3 hashes the loop code, conditions.json, planted_registry.json, the room gate result and
   cr_eval/*.py, and records config.sha256(), the threshold table and the template hash.
9. **Refusals at freeze time.** A spec that fails its frozen hash; a missing required file; a code file still
   holding its W0 stub; an earlier layer that no longer checks; a gateway script that disagrees with
   config.EXPERIMENT_GATEWAY_ENV; X-Deadline-Ms that differs from the gateway's timeout for a model; a model
   without a named bucket; an Ollama version or digest that differs from the pins. F1 cannot be written without
   the probe. A freeze is written once.
10. **Provenance is recorded, not compared.** The fetch, build, split and runner scripts, pyproject.toml and
    uv.lock are recorded under `provenance`. Otherwise a crash fix in a runner after F1 would block F2. The data
    those scripts built is hashed and compared.
11. **Amendments.** Parse fixes after F1 go to `results/frozen/F1.amendments.jsonl`, which is append-only and
    needs a reason. Only checked_reasons/task.py and evidence.py may be amended. F1.json itself never changes,
    so F2's hash of it stays valid.
12. **Seals.** A run seal records the final prompt hash, the config hash and its source (manifest, caller or
    process), the hash of every file in the run folder, and the call-log range: lines matched by X-Experiment
    `run_id` or `run_id/...`, first and last line, time and call id, status counts, and the byte length and hash
    of the whole log up to the seal. The log is append-only, so that prefix hash still checks after later calls
    and after the log is compressed (gzip is read transparently). A line still being written is not counted. A
    stage seal verifies every listed run, plus every run in an `--expect` list, and records each run's seal hash.

### What failed and how it was fixed

- The first freeze dry run said both hash lists "lists no files": their first line is a `#` comment, and the
  reader split on two spaces. It now skips comment lines and splits on whitespace, as the frozen-spec test does.
- The script test that runs the start path with a fake `uv` failed with "GATEWISE_DIR: unbound variable". The loop
  that clears inherited GATEWISE_* variables had also cleared the script's own GATEWISE_DIR. It was renamed to
  CR_GATEWISE_DIR, and the test now proves both points: inherited values are gone, and the folder setting
  survives.
- A CLI test read two printed outputs as one JSON document. The test was fixed to drain the first output.
- One F2 test first used `skip` when the verdicts module was already built. It now forces the unbuilt case with
  a monkeypatched function, so it always runs.

### Checks

- `uv run pytest tests/test_llm.py tests/test_cache.py tests/test_freeze.py`: 163 passed.
- `uv run pytest` (the whole suite, with other pieces still in progress): 838 passed. One earlier full run
  had a single failure in tests/test_induce.py, run while induce.py was in the middle of a rewrite. It passed
  on its own right after, and in the next full run. It does not touch the client.
- `scripts/freeze.py F1 --dry-run --no-probe` on the real tree: the spec lists check, and every file hashes.
  Nothing was written, and no Ollama or gateway call was made.
- `sh scripts/gateway_experiment.sh --print`: exactly the settings of plan 1.9. A GATEWISE_MAX_INFLIGHT set in the
  calling shell did not come through.
- A sweep of W1's files: no em or en dashes, no non-ASCII text, no user paths.

### Review

Checked against plan rows W1, 1.9 and 5.4 (the retry loop and the think and JSON
salvage), the gatewise request checks, call log and status rules, types.py and config.py. The request shape,
headers, typed retries and the gateway script match 1.9; the sweep of W1's files found no dashes, no
non-ASCII text and no user paths. Fixed: (1) F3's config hash included GATEWAY_URL, which comes
from CR_GATEWAY_URL, so the F3 check depended on the shell it ran in, and the night points that variable at the
experiment instance. F3, the seals' process hash and the runs' manifests (conditions.config_sha256, changed to
match) now all leave out RUN_ID and GATEWAY_URL, and a test checks that the three rules agree. (2) Amendments
were applied for any path, so a line added by hand to F1.amendments.jsonl could launder a change to a spec or to
the data. Now only readable records of the layer, for an amendable file, with a reason and a matching from hash
are applied; any other record is reported by check, also at an opening, and an unreadable line no longer crashes
it. (3) types.py is in F1 (the parser returns its value types) but could not be amended, so any later contract
change would have blocked F2 and F3; it is now amendable like task.py and evidence.py, with a reason and a log
line. (4) A cached line that failed the client's checks was skipped, but put() then refused to append the good
answer for that key, so the request was never cached again and a replay without the gateway failed. The check is
now one function, cache.refusal(), which llm.py uses too: put() refuses an answer the client would refuse, and on
load such a line is counted in refused_lines and skipped, so the next accepted answer becomes the entry. (5) A
socket error raised while the answer was read (urllib wraps only the connect step) escaped chat() as an
exception; it is now a retried connection error, and a cut error body no longer raises. (6) F1 recorded the
Ollama service settings but refused nothing; plan 1.9 pins flash attention on and the q8_0 KV cache, so F1 now
refuses without a plist or with other values (the plist on this Mac has both). (7) check with a probe failed on a
new gatewise commit even when the gateway code was the same; it now compares the hash of gateway/*.py,
pyproject.toml and uv.lock, and still records the commit. (8) A stage seal given a run folder recorded the
absolute path (with the user name); it now records the run id and refuses a folder outside the runs folder. A
.DS_Store left by opening a run folder no longer fails its seal, and an unreadable stage seal is a problem, not a
crash. New tests cover each fix, plus an HTTP date Retry-After, a refused answer on the length retry and a
length retry replayed from the cache with no call: 193 tests in W1's files and 1307 in the whole suite pass. The
dry run of F1 on the real tree still passes and wrote nothing; no gateway, Ollama or model call was made.

## 2026-12-28: evidence primitives (W2)

### What was built

`checked_reasons/evidence.py`, the one place every role reads values and inputs: `N()`, `words()`, `word_count()`,
`contains()`, `quote_found()`, `apply_aliases()`, `snap()`, `parse_number()`, `format_number()`, `numbers_in()`,
`split_list()`, `presence()`, `same()`, `as_text()`, plus two module constants, `FUNCTION_WORDS` (the function words
same() leaves out of its token sets) and `STEM_CHARS` (5, the stem step of snap()). Standard library only. Settings
(`PRESENCE_SHARE`, `PRESENCE_MIN_TOKEN_CHARS`, `SAME_JACCARD`) are read as `config.NAME` at call time.

`tests/test_evidence.py`: 88 tests. The cases plan row W2 lists ("usa"/"usage", "ish"/"English", the G1 prefix
case, G10, N1 exact first and ambiguous, N2 with the e2e profile loaded from `tasks/e2e.parse.json`, the default
profile's "1,234", "3.125", "-3.5", the cord profile's "50.000", "50,000", "Rp 50.000,-" loaded from
`tasks/cord.parse.json`, G7), plus the cases the cited fixes name: F09 (an empty quote is never found), F10 (the whole
quote is checked, with a 60-character prefix that would have passed), F20 and N3 (one parser, presence by value), F22,
G11 (a match at offset 0 counts), M14 (the same text reads differently under two profiles; a third, made-up profile
with "," as the decimal mark shows nothing in the parser is locale-specific). Where a fix replaces an earlier rule,
the test shows the earlier rule's answer next to the new one (the 80-character prefix, the 60-character quote
prefix, the first-substring snap).

Checked: `uv run pytest tests/test_evidence.py`: 88 passed. Whole suite at 16:07: 476 passed, 1 failed; the failure
is `tests/test_instruct.py::test_templates_are_frozen_with_a_hash` (W6's frozen template hash constant disagrees
with its own templates, which were not finished at the time; the hash covers template strings only and does not
call evidence.py).

### Decisions (each small; none changes the contract's existing signatures)

1. **One normalizer.** `N()` folds typographic quotes, dashes, the minus sign and the ellipsis before and after NFKC
   (NFKC turns a double prime into two primes and a non-breaking hyphen into U+2010, so folding only once would
   leave them), then case folds (so a sharp s matches "ss") and collapses whitespace. It also drops zero-width
   characters and the soft hyphen, which would otherwise split one word into two. Every other function compares
   `N()` forms. Non-ASCII characters appear in the source only as escapes.
2. **Word bounded, defined once.** A word character is a regex `\w` character, so the underscore is one. A needle
   that starts (ends) with a word character needs a non-word character or the edge before (after) it; a needle with
   punctuation at an edge ("reverted_card_payment?") needs no boundary on that side.
3. **snap() reads punctuation as spaces, not underscores.** After the exact step, a second exact step and the
   contained step compare forms where every run of non-word characters is one space, so "fast-food" is "Fast food"
   and "20 - 25" after a pound sign is the declared value "20-25" after a pound sign. Underscores stay word characters,
   so "card payment fee charged" does not snap to "card_payment_fee_charged" and stays not_in_vocabulary. Why: a
   label that differs only in punctuation is the same label, but a label with its separators changed is a format
   fault the vocabulary instruction exists to fix. Consequence (corrected in review, see below): steps 1 to 3
   never undo the planted cause that shows banking77 labels as plain words, but the stem step does for 24 of the
   77 labels, whose first 5 characters pick out one label ("activate my card"); the other 53 stay
   not_in_vocabulary. The smoke split decides whether the spare is needed. Alternative: fold underscores too;
   refused for that reason.
4. **What "longest contained choice" means.** Among the choices found word bounded in the answer, the longest wins
   only if no other choice is found outside it: "they serve fast food" is "Fast food" ("food" lies inside it), but
   "between low and high" and "3 out of 5 or 5 out of 5" are ambiguous (None). Two distinct choices matching at
   any step are ambiguous, never the first in list order (N1). Choices with one normal form ("pub" and "Pub") are
   ambiguous too.
5. **The stem step.** The answer's first 5 characters equal a choice's first 5 characters, both at least 5 long,
   for exactly one choice. 5 is a property of the step, not a tuned threshold, so it is a module constant
   (`STEM_CHARS`) and not a config setting. The earlier reverse direction (answer inside a choice: "shop" for
   "coffee shop") is not a step: N1 lists exact, contained and stem only.
6. **A boolean field with no declared choices** snaps to "yes" and "no". All four specs declare their choices; this
   only keeps a new spec from making every boolean answer not_in_vocabulary.
7. **apply_aliases() returns the canonical value** (in the spec's spelling) when the whole text is a variant, and
   `N(text)` with every word-bounded variant replaced when a variant sits inside a longer text; a text with no
   variant comes back as it was (the same object). Canonical values map to themselves in one longest-first regex, so
   a variant inside its own canonical value is never replaced. Field aliases come before choice aliases.
8. **parse_number() reads exactly one number.** A reply such as "12 items" or "5 or 6" is None, so the task parser
   records bad_format (G2) instead of keeping text in a number field. The design notes' N3 line said "first number
   in the string"; the plan's G2 and the contract's docstring both say exactly one, and the first-number reading
   would quietly accept "12 items". `numbers_in()` is the function for numbers inside running text. Grammar
   (changed in review, see below): with `group_needs_3_digits` a group mark sits only before exactly 3 digits and
   any declared group mark may sit there; without that rule, one kind of group mark per number; a
   mark that is both a group and the decimal mark (the cord profile's ".") is a group mark before exactly 3 digits
   and the decimal mark otherwise, so "12.5" stays 12.5 on receipts while "3.125" is 3125 there and 3.125 by
   default; "5." reads 5 and ".5" reads 0.5; a trailing token such as ",-" or ",00" is dropped only after a digit;
   the currency tokens may also follow the sign ("-Rp 5.000").
9. **numbers_in()** reads a run of digits and marks that does not read as one number as its longest readable
   leading part, then the rest ("1,23" by default is 1 and 23). A "-" or "+" is a sign only when no word character
   precedes it, so "10-12" is 10 and 12 and "B-19" holds 19.
10. **format_number()** writes integers without ".0" and never uses exponent form ("0.00001"), so values written by
    the parser read back to the same number.
11. **presence()** returns no missing parts when the value is present; when it is not, the witness is the tokens not
    found as words (or the whole normalized value when it has no token of 3 characters), a number's canonical text,
    or a list's missing entries. A span or text value that is one number also counts as present when the input
    states the same number in another form ("1234" and "1,234"), since 1.4 says numbers are compared by value.
12. **same() has two readings.** The default is the contract's docstring: labels after snap, numbers by value, list
    entries as sets (order free), text equal after aliases and `N()`, equal by value when both are one number, else
    token Jaccard of at least 0.6. A keyword-only `lenient=True` adds the earlier agreement reading: one value found
    word bounded inside the other, one token set inside the other, or two lists sharing an entry, all counted as the
    same. Why two: the default is what "unchanged" under a staged prompt needs. With the containment reading, a
    narrow correction (a sentence cut down to the value inside it) and a complete correction (a value completed)
    would both count as "unchanged", so K3's changed-targets rate could never pass for those kinds. For two reads of
    one output, a shorter read of the same value is not a disagreement, and calling it one would remove a
    protection, so the second read's agreement uses `lenient=True` (W5 already does).
13. **same()'s tokens** are all word tokens without `FUNCTION_WORDS`, with no length filter: with the 3-character
    filter, "18 May" and "19 May" would have the same tokens and count as the same value.
14. **quote_found()** ignores one pair of matching quote marks around the whole quote and an ellipsis at either end,
    which judges add around quotes; nothing inside the quote is dropped, so an elision ("costs 18 dollars ... in
    stock") is not found. The 25-word limit stays the critic's check.

### What failed and how it was fixed

- Two test expectations were wrong when first written and were corrected before the first run: a Jaccard example
  claimed to share 0.6 that shares 3 of 6 tokens (0.5), and a settings test for `PRESENCE_MIN_TOKEN_CHARS` used a
  value that fails at both lengths, so it proved nothing; it now uses a value that passes at 3 and fails at 2.
- The first version of `numbers_in()`'s loop had a tangled skip condition for a leading decimal mark; it was
  rewritten as "longest readable part from here, else skip one mark", and the leading-decimal cases (".5" after a
  space, "v.5" after a letter) were added as tests.

### Known limits

- The 0.8 share counts only tokens of 3 or more characters (the plan's rule), so a long, otherwise copied value
  with one short number changed ("plus 6 dollars shipping" where the input says 5) counts as present. Counting
  number tokens whatever their length would close that, at the cost of a change to the 1.4 wording.
- Negation is not read: "not in stock" snaps to "in stock". Deciding that is the critic's job (contradicted), not a
  string check's.

### Review

The review checked the piece against plan row W2, plan 1.4, 1.9, N1 to N3, G1, G2, G7, G10, G11, F09, F10,
F20 and F22. It also checked the contract in types.py and config.py, the callers in
critic, second, verify, apply and task, and the writing rules (no dashes, no non-ASCII).
Every case the row lists has a test. Four faults were found and fixed in evidence.py, each with a test that fails
on the code as first built, plus one wording fix:

- With the cord profile, a number that mixed both group marks ("1,250.000") read as 1250, because the grammar
  allowed only one kind of mark per number. That is a silent factor of 1000, and it went against the spec's number
  note and this module's own docstring. Under the 3-digit rule, any declared group mark now counts before exactly 3
  digits (1250000). The default profile has one group mark, so it does not change ("1,250.000" stays 1250 there).
- A run of digits too long for a float (a degenerate reply) read as infinity, and then format_number() raised, so
  the task parser would have crashed. It is now not a number: None, which the parser records as bad_format, and
  numbers_in() skips it.
- split_list() stripped a word separator of its spaces and matched it anywhere, so " and " cut "candy" into "c"
  and "y". A separator that is a word now matches only as a whole word.
- An alias table written with a bare string ("city centre": "city center") was read one character at a time, so
  "c" became a variant of "city centre". A bare string now counts as one variant, in both field and choice
  aliases.
- same()'s docstring and decision 12 now describe agreement between two reads in plain words ("a shorter or
  fuller form").

Corrected claim: the stem step restores 24 of the 77 banking77 labels written as plain words. It always restores
the right label, never a neighbor. Decision 3 now says so. The planted cause is therefore partly undone, and the
smoke split decides whether its spare is needed.

New tests run on the real lists: every one of the 77 banking77 labels and every e2e choice snaps back to itself,
whether written as declared, in capitals, in quotes, with a trailing period or after "Label:". A further test pins
down that the default same() still counts a one-token change of three tokens as unchanged under the 0.6 Jaccard
("Blue Kettle" and "The Blue Kettle Inn").

Results: `uv run pytest tests/test_evidence.py` gives 99 passed. The whole suite gives 895 passed and 0 failed (the
W6 hash failure seen at build time is gone).

Left open:
- The default Jaccard means a small narrow or complete correction counts as unchanged under staging, so it is
  neither a fix nor a break.
- The stem step can map a paraphrase to a wrong label ("cancel my card" to cancel_transfer, through the unique
  stem "cance").
- A model answer of "Rp. 50.000" is bad_format, because the cord profile lists "Rp" and not "Rp." as a token.
  Adding the token is a W0 profile edit, before F1.
- second.py and test_second.py (W5) can be reworded the same way.

## 2026-12-28: task layer and data (W3)

### What was built

- `checked_reasons/task.py`: `JsonTask`, the one Task implementation, built from `tasks/<id>.json` and
  `tasks/<id>.parse.json`. It loads method keys only, renders prompt versions into the rules slots, and parses task
  replies into typed values (`str`, `list[str]`, `Error`, `BadFormat`). Helpers: `default_system()` (the starting
  prompt for a spec without `prompt_base`), `field_spec()`, `check_item_row(s)()`, `check_evidence_invariant()`,
  `refuse_reference()`, `write_jsonl()`, `load_task()`, `load_profile()`, `column()`, `outputs_of()`.
- `scripts/fetch_data.py` (D1 to D4) and `scripts/fetch_cord.py` (D5): pinned downloads, each into its own new
  empty directory under `raw/`, with exact sizes and sha256 recorded in `data/RAW.sha256` and `data/downloads.json`.
- `scripts/build_squad2.py`, `build_e2e.py`, `build_banking77.py`, `build_cord.py`: raw files to
  `data/<task>/items.jsonl` (inputs only) and `reference/<task>/reference.jsonl` (gold only).
- `scripts/make_splits.py`: the seeded draw of smoke, room, fold1 to fold3 and heldout into `data/splits.json`.
- `scripts/run_task_passes.py`: the runner for the smoke and room passes and for block A0 (held-out BASE natural,
  BASE planted and PLACEBO natural; dev v0 and placebo on folds 1 and 2 in both variants; R0 uncached repeats).
  Tested with the stub model server only. No model call was made while building it.
- Tests: `tests/test_task.py` (63), `tests/test_build.py` (17), `tests/test_splits.py` (8),
  `tests/test_run_task_passes.py` (7).

Checked: `uv run --offline pytest` on the four files: 95 passed. Whole suite: 737 passed, 0 failed.

### Downloads (all fetched 2026-12-28)

| id | file | bytes | sha256 (first 16) |
|----|------|------:|-------------------|
| D1 | raw/squad2/dev-v2.0.json | 4,370,528 | 80a5225e94905956 |
| D2 | raw/e2e/devel/devel-fixed.no-ol.csv | 1,581,285 | bb88df2565826a46 |
| D3 | raw/e2e/test/test-fixed.csv | 1,915,378 | 99b43c2769a09d62 |
| D4 | raw/banking77/train.csv | 839,073 | b06e26ac67551395 |
| D4 | raw/banking77/test.csv | 239,961 | d12d6e3bc4c31039 |
| D4 | raw/banking77/categories.json | 2,036 | 53261da888122daf |
| D5 | raw/cord/ground_truth.jsonl (derived, see below) | | c6feffe6d104fc87 |

Full hashes are in `data/RAW.sha256` (sha256sum format, so `shasum -a 256 -c` reads it) and, with the pinned URLs,
licenses and fetch times, in `data/downloads.json`. Every URL names a commit, never a branch.

CORD (D5) is six parquet files of 2,307,284,272 bytes in all, almost all of it images. `fetch_cord.py` reads only
the `ground_truth` column. It sends a HEAD request without following the redirect to learn each file's size, etag
and commit, fetches the 64 KB tail, reads the parquet footer, and then requests exactly the byte ranges of that one
column chunk through a small file object that only allows planned ranges. A byte budget stops the run if the
received total would pass 20,000,000. Received: 1,911,227 bytes in 12 requests (2 per file; each file has one row
group). Row counts are checked against the pinned revision (train 800, validation 100, test 100). The parquet
reader is pyarrow 20.0.0 under `/opt/homebrew/bin/python3.11 -I`. Every Python process that read a downloaded file
ran with `-I`, from scripts kept outside `raw/`, with paths passed as arguments.

### Built data

| task | items | pools | smoke | room | fold1/2/3 | heldout | heldout over 2400 chars |
|------|------:|-------|------:|-----:|----------:|--------:|------------------------:|
| squad2 | 11,873 | dev (35 articles) | 10 | 40 | 60 each | 400 | 3 |
| e2e | 8,992 | devel 4,299, test 4,693 | 10 | 40 | 24 each | 250 | 0 |
| banking77 | 13,083 | train 10,003, test 3,080 | 10 | 40 | 60 each | 400 | 0 |
| cord | 1,000 | train 800, validation and test 200 | 10 | 40 | 24 each | 200 (all) | 0 |

`make_splits.py --check` rebuilds the same file byte for byte. The squad2 draw splits the 35 articles into a dev
set A of 12 and a held-out set B of 23, and keeps at most one question per paragraph, so no two drawn items share a
passage. CORD receipts are short: median 117 characters, maximum 627.

### Decisions

1. **Items hold inputs only, by construction and by check.** An item row has exactly the keys `id`, `split`,
   `parts` and, optionally, `meta`. `check_item_row()` refuses any other key, any gold-looking key in `meta` at any
   depth (a fixed list: answers, label, intent, mr, gt_parse, expected and so on), an id containing "::", and a part
   that is missing, extra or not a non-empty string. The loader runs the check on every read, so a hand-edited
   items file fails at load time, not in a score.
2. **Gold goes through a separate path.** `task.write_jsonl()` refuses any path under `reference/`. The builders
   write gold with their own local writer, so the package never writes into `reference/`, and `JsonTask` refuses
   an items path under it.
3. **Method keys only.** `JsonTask` reads a deep copy of `SPEC_METHOD_KEYS` and `FIELD_METHOD_KEYS` and never
   touches `planted`, `score`, a field's `gold`, or the note keys. A test hands the loader a spec whose evaluation
   keys raise when read; another walks every string reachable from the loaded object and finds none of the
   evaluation values. `evidence_rule` was added to `SPEC_METHOD_KEYS`; it is read when present, and the default
   rule is used otherwise.
4. **Rules slots.** v0 removes each `{rules:<field>}` line. A field with rules gets `RULES FOR <label>:` and one
   `- (<rule id>) <text>` line per rule, in order of adoption, in place of its slot. The slot sits after DEFINITION
   and EMPTY and before FORMAT. The placebo is rule `restate-task-01` in the first field's slot, so it changes the
   prompt the same way a real rule does. The planted variant swaps in the spec's planted copy of the prompt; the
   rules go into its slots the same way. At load time each prompt must have exactly one slot per field, alone on
   its line, and a user template that names every part. A rule text with a line break is refused.
5. **`default_system()`** rebuilds the frozen `prompt_base.system` of all four specs exactly from the task sentence
   and the fields (a test checks this). A new spec therefore needs no prompt text. A field with more than 12 choices
   lists them one per line.
6. **Reply keys.** A reply key matches a field by name, then by label, then by a folded form (NFKC, case folded,
   with spaces, "_" and "-" removed), so "customer rating", "Customer rating" and "CUSTOMER_RATING" all reach
   `customerRating` (M10). The first matching key wins.
7. **What counts as a format failure.** A reply with no JSON object is `BadFormat(raw, "reply is not JSON")` on
   every field. A missing key is `BadFormat("", "the reply has no key for <name>")`, never a silent empty, so a
   reply that drops a field is visible and is not read as "not stated". A number field holding text that is not
   exactly one number is `BadFormat` ("not a number", or "not a whole number" for the item count) (G2). A span or
   text longer than the field's word limit is `BadFormat`. A model error is `Error` on every field.
8. **Values.** Code fences, backticks and surrounding quotes are stripped. A null word, an empty list or an echo of
   the field's label, name or definition is "" (an echo of a choice is not). JSON `true` and `false` map to the
   yes and no choices. Labels go through `evidence.snap()`; a label that does not snap is kept as written, so the
   code check (not the parser) reports it. Numbers are read with the task's profile (M14) and written with
   `evidence.format_number()`.
9. **JSON number literals stay text until the profile reads them.** `json.loads` would turn `50.000` into the
   float 50.0, losing the thousands separator the cord profile reads as 50000. The parser decodes number literals
   to a string subclass, so `{"total": 50.000}` and `{"total": "50.000"}` parse the same.
10. **Splits live in `data/splits.json`.** An item's `split` field is its source pool (dev, devel, test, train,
    validation). `items(name)` returns a named split from `splits.json`, else "all", else a pool, in file order, and
    raises `KeyError` for anything else. The draw reads only ids, pools and squad2's article and paragraph
    metadata, never `reference/` (a test patches `open` to check this). It uses its own `random.Random(config.SEED)`
    per task. `make_splits.py` refuses to overwrite a different file without `--force`.
11. **e2e and cord gold are lists.** See the failures below. squad2 gold keeps all answers, their starts and the
    impossible flag; banking77 gold is the one intent.
12. **CORD receipt text** comes from the word annotations alone. For each line it reads only `words`, and for each
    word only `text`, `row_id` and `quad`. Rows are sorted by row id, words within a row by left edge (the smaller
    of x1 and x4) and then by their order. Words are joined by spaces and rows by line breaks. A test hands the
    builder annotations that fail when `category`, `is_key`, `group_id` or `gt_parse` is read, and checks that
    changing those values leaves the text unchanged.
13. **CORD subtotal group name.** The group is `sub_total` in this revision (681 receipts; one of them holds a
    list). The builder accepts exactly one of `sub_total` and `subtotal` per receipt and fails if any other key folds
    to "subtotal", or if no receipt has the group at all. A renamed key fails loudly instead of leaving three fields
    silently empty.
14. **Runner.** A pass is (task, split, variant, version). Every call goes through `llm.chat("task", ...)` with the
    task model, the task's `max_tokens`, `seed=config.SEED`, the version's prompt hash, and the experiment tag
    `<run id>/<BASE|PLACEBO|R0>/<split>`. Calls are cached by the full request, so a pass run again costs nothing.
    The R0 repeats use `use_cache=False`, which neither reads nor writes the cache. They are drawn with a seeded
    sample of about 25 per task, shuffled across tasks, and compared with the cached answer both as raw text and as
    parsed values. The runner defaults to the experiment gateway (`config.EXPERIMENT_GATEWAY_URL`), refuses port
    8000 unless `--allow-live-gateway` is given, and checks `/healthz` first. `--dry-run` lists the passes and
    counts: A0 is 44 passes, 5,094 task calls and 100 R0 repeats (5,194, as budgeted). Smoke is 12 passes and 120
    calls; room is 4 passes and 160 calls. For smoke, the runner reports per field how many items changed between
    the natural and planted prompts, compared through `evidence.same()`, without reading the planted keys.

### Failures and fixes

- **The e2e builder stopped on its first full run**: "attribute 'eatType' twice" in a record whose meaning
  representation lists both `eatType[coffee shop]` and `eatType[restaurant]`. Two different values for one
  attribute are real in this data (389 of 8,992 records have one), so e2e gold is now a list of values per field:
  identical repeats are merged and different values are kept. cord gold is a list for the same reason (receipts with
  more than one value: subtotal 9, cash 8, tax 6, total 1, change 1). The scorer must accept list gold for these two tasks.
- **`user_text()` always used the natural template.** A leftover conditional ignored the variant. The variant is now
  a parameter, and `render()` passes it, so the planted prompt pairs with its own user template.
- **`fetch_cord.py` used `urllib.parse` without importing it.** Caught on reading, before the first run.
- **The runner test could not import the script.** Python 3.11's `dataclass` looks up the defining module in
  `sys.modules`, which a module loaded by `importlib.util` from a file path is not in. The test loaders now register
  the module before executing it.
- **The builders' expected counts were not testable** with synthetic inputs. Each `build()` now takes an
  `expected` argument that defaults to the pinned counts; tests pass `None` and also check that the pinned counts
  reject a small input.

### Left for other parts of the code

- The scorer reads list gold for e2e and cord, and the squad2 gold shape `{answers, answer_starts, is_impossible}`.
- The reference opening reads held-out, dev and room ids from `data/splits.json`
  (`tasks.<id>.splits.<name>`).
- squad2 has 3 held-out passages over `config.WHOLE_INPUT_MAX_CHARS` (2,400); the task model still sees them whole
  (all four specs use the joint layout), and only the critic's evidence windows use retrieval for them.
- No model has been called. Smoke, room and A0 are ready to run once the experiment gateway is up.

### Review

Checked against the plan row, sections 1.2, 1.9, 2.1, 3.1 (M10, M14), 3.3, 4.1 to 4.4 and 5.4 to 5.6, the
reply cleanup (fences, label echo, null words, snap, numbers), the contract in `types.py` and
`config.py`, and the writing rules (no dashes in any W3 file). The builders were re-run into
a temporary folder: items and reference files came out byte for byte the same; `fetch_data.py --verify` passes.
What was wrong, and what changed:

- **A held-out input could also be a dev input.** 22 cord train receipts (and 7 banking77 train messages) have the
  same text as a held-out pool item. Three of them had been drawn: two cord room items (so the room opening would
  have shown the gold of two held-out receipts) and one cord fold 3 item (so the final prompt would have run on an
  input the loop saw). `make_splits.py` now drops such dev items after the shuffle, before dealing, records them as
  `same_input_excluded`, and refuses a draw where a dev split and the held-out split share an input. Dropping after
  the shuffle keeps squad2, e2e and banking77 exactly as before; cord's smoke and held-out splits are unchanged and
  its room and three folds shifted (sizes the same). `data/splits.json` was redrawn with `--force` (no model call had
  been made; the earlier file is kept outside the repository). Duplicate texts inside the dev side remain (cord 36,
  e2e 166 in the pools; one e2e text is in both smoke and room); smoke opens no gold, so that was left.
- **splits.json named the squad2 articles by title**, free text from the source data in a tracked file that the
  text check would have to read. The article sets are now the articles' positions in the source file (the items'
  `article_index`); the titles stay only in the git-ignored items.
- **A second runner invocation under one run id erased the first manifest.** `--blocks dev --folds 3` defaults to
  run id A0, so fold 3 would have overwritten A0's manifest. The manifest now merges: every pass of the run directory
  (a pass run again replaces its own summary), R0 and the smoke counts kept unless re-run, and an `invocations`
  history; a changed settings hash is logged.
- **The reply parser gave up on a reply whose JSON object is followed by prose with braces, or by a second object**
  (the outermost-braces candidate does not decode). It now also tries the first object that decodes from any "{",
  as the client's salvage parser does. JSON NaN and Infinity stay text, so the field parser reports them.
- **R0 could measure a repeat against an original made a moment before it** (when the passes had not run, or their
  call had failed), which hides flips. Each R0 row now records whether its original came from the cache, and the
  summary counts the ones that did not.
- **The smoke change count credited errors as changes** (`same()` never equates an Error); a failed call on either
  side is now skipped.
- **Tests that tested less than they said.** The no-reference test of the split draw patched only `open()`, while
  the spec and the hash are read through `Path`, which calls `io.open`; both are watched now. Slot placement was
  tested on the natural prompts only; a new test checks, for every task and both variants, that the rules replace
  exactly the slot line, after DEFINITION and EMPTY and before FORMAT. The smoke change count was only ever tested at
  zero; a direct test now covers typed sameness, a real change and an error. The download scripts had no test; file
  URL tests now cover the size refusal, new directories, ledger and manifest, verify, commit pinning, and the byte
  limit firing before a request.
- **A correction to the notes above:** `fetch_cord.py`'s range reader does not restrict reads to the planned ranges;
  the byte budget, checked before every request, is what stops it (the run used 12 requests, all planned).

Not changed (W0's files, or a design decision left open): the cord profile drops "Rp" and "IDR" but not "Rp." (67
occurrences in 22 receipts), so a reply "Rp. 50.000" parses as bad_format; a missing reply key stays bad_format
and is not in `parse_fail_share`. Tests: the four W3 files have 114 (test_task 73, test_build 21, test_splits 10,
test_run_task_passes 10), all passing.

## 2026-12-28: verdicts and critic (W4)

### What was built

- `checked_reasons/verdicts.py`: the closed list of 15 verdicts as `Verdict` records (key, question line, kind,
  settling side, the field shapes it applies to, instruction kind, empty-only flag), built from the W0 constant
  tables (left unchanged). `menu(spec, empty=, n_fields=)` gives the verdicts offered to the critic for one output:
  by value type and grounding when `MENU_BY_TYPE` is on, never a code-settled verdict, no recovery verdicts under
  `NO_RECOVERY`, and only ok and missing_but_present for an empty output. `applies()`, `settled_by()` (implausible_value
  is code when the field declares a range), `render_menu()`, `table()` and `question_sha256()` (read by freeze.py
  for F2).
- `checked_reasons/critic.py`:
  - code checks with witnesses, in a fixed order: bad_format (a BadFormat value, an empty value where the field may
    not be empty, a number field value that is not a number or not a whole number, an entry over max_words), then
    not_in_vocabulary (closed fields, snapping allowed), then not_in_input (the shared presence test, quoted fields
    only), then implausible_value (declared range);
  - the critic prompt in the order of plan 1.7 step 4: system preamble with the task's evidence rule; then the field
    note, the verdict menu and the peers; then the value, the item's query and the shown input. Everything before
    the `VALUE:` line is the same for every item of one (field, menu state), checked by a test;
  - the shown input: whole up to 2,400 characters; else a window located in the raw text (900 before the value's
    start, 1,800 after, edges moved to a word boundary by at most 40 characters); else, for an empty value or one
    that cannot be located, the ranked passage from retrieve.py with a query from the field and this run's peers;
  - the reply: one typed `Critique` with status ok, fault or unparsed; the quote check against the shown text and
    the whole input; claim checks for should_be and other_field;
  - `critique()` (one output, one cached call or none) and `critique_outputs()` (a pass, calls grouped by field,
    then filled before empty, then item order);
  - helpers the loop needs: `peers_from` and `peers_for` (from this run's v0 outputs), `actionable` (honors
    `QUOTE_CHECK`), `unchecked_reason`, `call_failed`, `format_case` (sub-case of a bad_format witness),
    `prompt_sha256`.
- `scripts/run_judges.py` (block A1): per task, split and variant, reads the v0 and placebo outputs through the
  response cache (stops before any judge call when a task request is missing, unless `--task-calls allow`),
  critiques every v0 output with v0 peers, critiques the placebo outputs that changed with the same peers, runs the
  second read once per (task, split) through `second.second_read_fold`, and optionally runs R0 uncached repeats of
  critic and second-read calls in a seeded shuffled order. Writes critiques, second-read values, R0 rows and a
  manifest under `results/runs/<run id>/`. Same gateway guard as the A0 runner: the experiment instance by
  default, the live port refused without `--allow-live-gateway`, a health check first.
- Tests: `tests/test_verdicts.py` (41), `tests/test_critic.py` (73), `tests/test_run_judges.py` (7).

Checked: the three new test files pass (121 tests); the whole suite passes (789 tests).

### Decisions and why

1. **Code check order.** bad_format first because a value without the field's form cannot be compared with
   anything; vocabulary before presence because an off-list label is the more specific reason; presence before
   range because a number the input does not hold is the stronger fault. One code verdict per output, with its
   witness.
2. **Empty value on a field that may not be empty** is a code fault: not_in_vocabulary on a closed field (the empty
   value is not one of the allowed values), bad_format otherwise, with the witness "empty, but this field may not be
   empty". `verdicts.applies` returns True for exactly that verdict on such an output, so menus and code agree.
3. **Unparsed critiques carry verdict "".** An unknown verdict or one not on the menu is kept in the note
   ("unknown verdict: x", "verdict not on the menu: x"), so any consumer that looks a verdict up never meets a key
   outside the list. A failed call is unparsed with the note "call failed: ...", told apart by `call_failed()`.
4. **found_in_window needs found_in_input too.** A ranked passage can join two parts of the input; a quote that
   spans the join is in the shown text but not in the input. Requiring both closes that gap.
5. **A quote over 25 words is not found** (the critic's own limit, checked here; evidence.quote_found leaves word
   limits to the caller).
6. **Claims are put in canonical form** before they are checked and stored: labels snapped onto a choice, numbers
   written canonically. A contradicted claim must also differ from the value (by the typed comparison): a
   "contradiction" that restates the value would make an empty pair line for the instruction template.
7. **Peers are fixed per field for a pass**: distinct values in item id order, errors, bad formats and empties
   skipped, cut to 40 characters, 12 kept so the first 8 are shown and the first 12 feed the retrieval query. No
   per-item exclusion by default, so the prompt prefix is shared by every item of the field. `peers_from` accepts
   `exclude_item` for callers that want it.
8. **Presence covers text:quoted fields** as well as quoted spans, numbers and lists of spans: a quoted text that is
   not in the input is the same fault.
9. **wrong_field needs a second field** even with `MENU_BY_TYPE` off: its claim must name another field, so on a
   single-field task it can never be checked.
10. **No call when nothing is left to judge**: a field with settled_by "code", and an empty output when the menu is
    only ok (`NO_RECOVERY` on), get ok settled by code.
11. **The confirm re-ask** is `critique(..., role="confirm", with_peers=False, peers=<the same peers>)`: the peers
    line is dropped but the peers still shape the retrieval query, so the shown text is the same as in the first
    call (tested).
12. **A1 outputs live under results/runs/<run id>/** beside A0's, named `<task>.<split>.<variant>.<version>` like
    A0's pass files, with a manifest written after every pass so a stopped run shows how far it got.

### What failed and how it was fixed

- A test that asked the same critic request twice with two different scripted answers got the first answer back
  the second time: the second request was a cache hit, as designed (F24). The test now passes `use_cache=False`
  for the repeat, which is what R0 does.
- The first critique rows written by the A1 test lacked `checked`: `to_jsonable` writes dataclass fields only, and
  `checked` is a property. The critique rows now add `checked` and the unchecked reason explicitly.
- The first draft of run_judges.py used its own CLI (`--task`, `--split`, results/judges/) and the default
  gateway URL. Once the A0 runner was done it was aligned with it: `--tasks`, `--splits`, `--tasks-dir`,
  `--data-dir`, results/runs/<run id>/, the experiment gateway by default and the live-port guard, and the task
  requests are rebuilt with the same seed argument so the cache lookups match A0's requests byte for byte.

### Review

Checked against plan 1.3, 1.4, 1.7 step 4, 1.9 and the W4 row, and
the contract in types.py and config.py: the 15 keys, question lines, kinds, settling sides, shapes and instruction
kinds match 1.3; code verdicts are never offered; the prompt order, window (900 before, 1,800 after, located in the
raw text, offset 0 found), peers, quote and claim checks follow 1.4 and 1.7. No dashes in
the W4 files. Four defects were found and fixed:

1. `format_case` read the task parser's own witness "the reply has no key for <field>" as "form", so a number field
   missing from the reply would have been given the number instruction instead of the reply instruction. It now
   reads any witness that names the reply as "reply", and a witness that names a list as "list". Test:
   `test_format_case_reads_the_task_parsers_witnesses` (built from real `task.parse` output, so it follows the
   parser if its wording changes).
2. A boolean field that declares no choices got no vocabulary check (the check required declared choices) and no
   allowed values in the field note, while `evidence.snap` already reads such a field as yes or no: "maybe" went to
   the critic, whose menu cannot name the fault. New `critic.allowed_values()` gives yes and no for it; the code check
   and the field note use it. Test: `test_boolean_without_declared_choices_is_checked_against_yes_and_no`.
3. `run_judges.missing_task_calls` checked only the first task request. A cached answer cut at max_tokens makes the
   client send a second request at twice the budget, so under `--task-calls cached` a missing retry would have been a
   silent task call. It is now listed with " (length retry)". Test:
   `test_a_cached_answer_cut_at_max_tokens_needs_its_retry_in_the_cache`.
4. `r0_second` repeated second reads whose first answer was never cached (a failed read, or `SECOND_ANSWER` off), so
   each such "repeat" paid for two new calls and compared nothing. Only cached originals are repeated now. Test:
   `test_r0_second_repeats_only_cached_second_reads`.

Tests added for cases the plan names that had none: F10 exactly (a quote whose first 60 characters are in the input
and whose tail is invented is not found), an ok with a found quote is recorded with its evidence (1.4.5), and on all
four tasks no critic prompt holds a line of the planted prompt or the placebo sentence (principle 2). The judge smoke
example in the run_judges docstring now passes `--task-calls allow`, since A0's smoke block has no planted placebo
pass. W4 tests: 131 passed (test_verdicts 41, test_critic 81, test_run_judges 9); whole suite 1221 passed.

Left as they are, noted for later: a verdict written with trailing punctuation ("ok.") is unparsed, the safe side
(the smoke run's parse failure share shows whether it matters); under cord's profile a canonical number with exactly
three decimals ("12.345") reads back as 12345 in `evidence.parse_number`, which code checks, presence and same() all
use, so they agree with each other but not with the canonical form (evidence.py and task.py, not W4).

## 2026-12-28: retrieval and the second read (W5)

### What was built

- `checked_reasons/retrieve.py`: passages for inputs over `config.WHOLE_INPUT_MAX_CHARS` (2,400) characters.
  Chunks of 900 characters every 600 (the last one ends at the end of the text), chunk scores from the field's
  query terms, ranking by (-score, index), the top `RETRIEVE_K` (2) chunks more than `RETRIEVE_MIN_GAP` (2)
  apart, and one passage per picked chunk: a single span of the raw text from the start of the chunk before it
  to the end of the chunk after it, capped at `PASSAGE_WIDTH` (2,400) around the picked chunk. Public functions:
  `tokens`, `chunks`, `query_terms`, `chunk_scores`, `ranked_chunks`, `ranked_spans`, `ranked_passages`,
  `ranked_passage`, `field_passage`, `window_count`, `second_window`, `union_spans`, `union_passage`, and the
  constants `STOP_WORDS`, `MIN_TOKEN_CHARS`, `EDGE_SNAP_CHARS`, `PASSAGE_SEPARATOR`. Inputs of 2,400 characters
  or fewer are always one window, shown whole.
- `checked_reasons/second.py`: the second read and the agreement classes. One call per item for every field in
  the joint layout (one per item and field in per_field), on `config.SECOND_MODEL` with the task's max_tokens,
  role `second`, `X-Prompt-Version` = sha8 of its system message. The prompt is built from the FieldSpecs (label,
  name, definition, allowed values with descriptions when the spec has them, empty rule or "never empty", list
  separator, format line), the Task's evidence rule, and the spec's user template for the input. Values go
  through `task.parse` and then the output checks; `agreement`, `agreement_class`, `protected`, `summary`, plus
  `read_item` (a `SecondRead` record per item), `read_summary`, `check_value`, `asked_fields`, `field_note`,
  `system_text`, `user_text`, `passage_terms`.
- `tests/test_retrieve.py` (24 tests) and `tests/test_second.py` (20 tests). The second-read tests run through
  the real client, cache, evidence functions and both Task implementations (the conftest stub and the
  JSON-loaded stub), against the stub model server.

### Fixes covered, each with a test that shows both behaviors

- **G3** (a window repeated each chunk overlap): a passage is cut once from the raw text. The test builds a text
  with a marker inside the overlap of the picked chunk and the next one: joining the chunk texts holds it twice,
  the passage once, and the passage is a verbatim slice of the input.
- **G4** (ties went to the last chunks): ranking by (-score, index). With no query term in the text, the first
  chunk wins; a reverse sort on (score, index) would pick the last. Two equal-score chunks: the earlier wins.
- **G8** (domain words in the stop list): `STOP_WORDS` holds English function words only (articles, pronouns,
  prepositions, conjunctions, auxiliaries, a few adverbs); content words stay query terms.
- **G9** (Latin-1 tokenizer): tokens are runs of Unicode letters, marks and digits of any script after NFKC and
  case folding. Greek, Cyrillic and Devanagari give tokens where a Latin-1 pattern gives none, and a long
  Cyrillic text retrieves the chunk that holds the field's words instead of a tie at the start.
- **M4** (joint second read, no peers): one call per item with every field; the retrieval terms come from the
  spec (and the item's query), never from peers. The prompt is identical whatever the prompt under correction
  holds (tested by swapping in the planted system prompt with a rule).
- **F23** (second-read cache key ignored the model): calls go through the full-request cache. A second fold
  read makes no call (also under another experiment tag, so every condition shares one read); changing
  `SECOND_MODEL` makes every call again.
- Short inputs shown whole: `ranked_passage`, `ranked_passages`, `union_passage` return the text, and
  `window_count` is 1, for texts of 1 to 2,400 characters; 2,401 characters gives two separate windows.

### Decisions taken while building

1. **Passages never share a character.** With the gap rule (more than 2 chunks apart) two picked windows still
   overlapped by one chunk overlap (300 characters) in the raw text. A passage picked later is now trimmed to the
   longest part no earlier passage covers. Reason: the contradiction check must read text the first window did
   not show; a value sitting in the shared 300 characters would be read twice.
2. **No redundant tail chunk.** Chunking stops at the chunk that reaches the end of the text, so a 1,300-character
   text has chunks [0, 900) and [600, 1300), not a third [1200, 1300) inside the second. Indexes, and so the gap
   rule, are no longer distorted by a sliver at the end.
3. **Passage edges move inward to a space** (at most `EDGE_SNAP_CHARS` = 40 characters; an ideograph boundary
   counts), then past surrounding spaces. A cut inside "12,500" would otherwise show "500" to a judge, and a
   partial word at an edge would look word bounded to the quote check. The test walks every passage edge of a
   text of numbers like "10,000" with three different queries.
4. **The score sums term weights in query order**, not set order, so equal term sets give bit-identical scores
   under any hash seed and ties stay ties. The weight itself, log(1 + T / (1 + c)) with c the term's count in the
   query, is kept and documented: a term the query repeats weighs less.
5. **Tokens**: words of at least 3 characters (`MIN_TOKEN_CHARS`); a hyphen or apostrophe ends a word;
   zero-width characters and soft hyphens are dropped (they join, never split); CJK ideographs and hiragana are
   one-character words, as the default Unicode word-boundary rules treat them, while katakana and other scripts
   form runs. The field name counts as words ("customerRating" gives "customer", "rating"). These two constants
   live in retrieve.py next to the stop list because they define the tokenizer, not a threshold.
6. **Joint read of a long input**: each evidence part is replaced by the union of the asked fields' best spans
   (one per field), merged where they touch, in text order, separate spans joined by `PASSAGE_SEPARATOR`
   ("\n[...]\n"). One passage for all fields would miss fields stated elsewhere, and a miss counts as empty,
   which only removes protection.
7. **The item's query joins each field's retrieval terms** in the second read (each query token once). With
   label, definition and queries alone, a long span-QA passage would be ranked by the words of the answer
   field's definition. The question is input, not a peer, so the read stays
   independent of every run's outputs. The critic does the same for its passages.
8. **Values after parse** (the checks of every output): BadFormat counts as empty ("bad_format"), a closed
   value that snaps to no choice counts as empty ("not_in_vocabulary"), a quoted value not present in the whole
   input (`task.evidence`, not the passage) counts as empty ("not_in_input"); list entries are checked one by
   one and only failing entries are dropped. Errors stay Errors. `SecondRead.dropped` records why.
9. **Agreement uses `evidence.same(..., lenient=True)`**: a difference of completeness (one read inside the
   other, a shared list entry) agrees: agreement can only protect an output, never change it. An output with the
   wrong form never agrees; a second value of the wrong form counts as empty.
10. **Unknown is not empty.** `agreement()` leaves out a key whose output or second value is an Error or that the
    second read lacks. With `SECOND_ANSWER` off, `second_read_fold` makes no call and returns {}, `agreement`
    returns {} and `protected` returns an empty set, so no consumer can apply a veto in that condition.
11. **Venture-false fields** are not asked while `RESPECT_VENTURE` is on; their second value is empty.
12. **No length retry here.** The client gives a cut answer one retry only for the task role; a cut second read
    is an Error (its keys are left out of agreement). The second read's max_tokens equal the task's, which fit
    one JSON object for these four tasks.

### What failed and how it was fixed

- A test that used "each" in a field's queries failed: "each" is a stop word. The test now uses "cost of each"
  and expects "cost" only.
- The Cyrillic retrieval test first checked that the passage does not begin like the text; the filler is
  periodic, so any passage starting at a word boundary did. It now checks the passage's start offset.
- The first stop-list test named content words unrelated to these tasks; replaced by content words of the four
  tasks' kinds (price, total, customer, order, message, receipt, answer).
- While other modules were still unfinished, the full suite showed failures in their files (the instruction
  template hash, the freeze script); none touched retrieve or second, and on the last run the whole suite passed
  (737 tests, 44 of them in W5's test files).

### Open

- Whether the second read should get the task's length retry (the client's `LENGTH_RETRY_ROLES` is
  `("task",)`): a one-line change in llm.py, not decided yet.
- verify.py picks its own second window (the best chunk outside the value's critic window) instead of
  `retrieve.second_window`; both are valid, and `window_count` is what decides whether the check runs.

### Review

Checked against the W5 row of the plan, the second read of 1.7 step 3 (chunking,
ranking and windows; the second read's parse, snap and presence checks; status, protected and summary), the
contract in types.py and config.py, and the writing rules. A fuzz run in a temporary folder (3,000 random long
texts, k from 1 to 3) found no passage that overlaps another, leaves the text, exceeds the width, loses its picked
chunk or drops a pick. Fixed in W5's files:

- The query was appended to a second-read message only when its words were not already in the message, so a
  short question that the input happens to contain was never asked. It is now appended unless the template has
  a slot for the Task's query part. Test: a query made of words of the listing.
- A user-template slot that names no part was left in the message as "{name}"; it now raises KeyError, as the
  task's own render does. Test added.
- A parse result without an asked field was read as an empty value with no reason recorded; it is now a
  BadFormat ("the reply has no key for ..."), so it counts as empty and shows up as dropped "bad_format". Test
  added.
- The field note did not state the word limit, although the parse turns a longer value into BadFormat and so
  into an empty second value. It now has a "LENGTH: At most N words." line for fields with max_words (not closed
  fields), as the critic's note has. A field that may not be empty now always gets "Never empty", even when the
  spec also carries an empty rule (the critic's order). Test added.
- Tests: the score test compared a list with a copy of itself; it now checks every chunk's score against the
  documented weight. The long-input test now proves that presence is checked against the whole input (a value
  written outside the shown passage is kept). New tests: a long input with one window (four chunks, best chunk
  the second, so no second window), and an invented value that both reads give is only_output, never agree.
- Wording: one British spelling in retrieve.py is now American; the window_count docstring says when a long
  input has one window; two phrases of the docstring and these notes were reworded.

Left as they are: the length retry for the second read and the two definitions of the second window (both open
above, outside W5's files). Results: 51 tests in test_retrieve.py and test_second.py pass; the whole suite count
is not recorded in this entry.

## 2026-12-28: instructions and prompt versions (W6)

### What was built

- `checked_reasons/instruct.py`: the frozen template table (`TEMPLATES`, one sentence or fixed sentence group per
  key "kind" or "kind.case"), `EMPTY_SENTENCE` for the restrictive kinds, the joining conventions, and
  `template_sha256()` with the frozen value `TEMPLATES_SHA256` (a test fails when any template string or convention
  changes without the constant). `majority_note`, `pair_lines`, `instruction_kind` and `render_instruction(rule,
  spec, task)`, which reads only the FieldSpec, the other FieldSpecs (for an other field's label) and the rule's
  members in that field. No prompt text is ever read.
- `checked_reasons/prompts.py`: `sha8`, `prompt_text` and `prompt_sha8` (the X-Prompt-Version of task calls),
  `block_text` and `block_sha8`, `v0`, `placebo`, `prompt_record` (a self-contained prompt file for
  prompt_v0.json and prompt_final.json), and `PromptHistory`: head, versions, get, next_rule_id, has_instruction,
  instruction_for, blocked, stage, commit, refuse, was_refused, refused, refusals, rules, system_text, render,
  to_dict, save, from_dict, load.
- `checked_reasons/types.py` (one small contract change): `instruction_key(rule_id, field)` and a
  `PromptVersion.rules_for` that reads a field's own text of a rule first, then the plain rule id.
- Tests: `tests/test_instruct.py` (35 with parameters) and `tests/test_prompts.py` (18), all passing.

### Decisions, and why

1. **Templates as keyed sentences, hashed with their conventions.** The hash covers the strings, the sentence,
   value and pair joins, the format sub-case order and the note cleanup lists, since each of them changes the text a
   model reads.
2. **The instruction kind is fixed by the verdict.** A rule whose `instruction_kind` disagrees with the verdict's
   kind is refused (ValueError), so no rule can choose its own wording. A rule written by a person keeps its own
   text, collapsed to one line.
3. **Sub-cases the table needed.** Allowed values for a list of labels ("Give only entries from these values");
   recovery on a closed field ("answer with the allowed value it means", since "copy that part" would push a
   label field toward free text); range sentences for a minimum only or a maximum only (every declared range here
   has only a minimum, so "between" could not be filled); a choice description for the second label of a pair; and
   `format.required` for the code witness "empty, but this field may not be empty".
4. **A sentence that permits an empty answer is left out for a field that may not be empty.** The design said so
   for allowed values only; the same holds for require_support, redefine and recover, otherwise a field such as a
   required label or its required evidence span would be told to answer empty.
5. **The note.** It is counted over the rule's members in the field being rendered (a note from another field of
   the same archetype says nothing about this one), normalized with the shared normalizer, with wrapping quotes,
   trailing punctuation and a leading "it is" or "this is" removed. A note that starts with a negation is not
   written, since "It is not not ..." would reverse it.
6. **Label pairs.** Both labels are snapped to declared choices with the shared snap, only members whose claim was
   checked count, equal labels are skipped, and pairs are ordered by how many members share them, then by the
   spec's choice order, so the text does not depend on member order. Each pair is one sentence on the rule's one
   line (see "What failed").
7. **Format sub-cases are read with the critic's own witness reader** (`critic.format_case`), so one function reads
   the witness formats back; a case the field cannot have falls back to the field's type case.
8. **Definitions in "{L} must be {D}"** lose a final period and have an ordinary capitalized first word lowered
   ("the final amount of the bill"); acronyms and mixed-case words stay as written. In the separate and level
   templates the definition is kept as written.
9. **prompt_sha8 hashes the system text, a blank line and the variant's user template**, the whole prompt without
   the item, so two variants that differed only in the user template would still get different hashes.
10. **Version ids are never reused.** Every staging takes the next "vN"; a refused staging keeps its id, so the
    committed chain may skip numbers. Decision records that name a staged version then always point at one
    version. Rule ids are reserved on each call of next_rule_id, so one round's proposals never collide.
11. **One rule in two fields.** A rule is clustered over an archetype and staged per field, and its text names the
    field's label, so the second field's text is stored under `instruction_key(rule_id, field)`. The plain key
    keeps the first text, so a reader that indexes the rule id still works for the common case.
12. **stage() enforces the guards.** `blocked()` names the reason a candidate cannot be staged (unknown_field,
    base_not_committed, id_conflict, unrenderable, duplicate_id, same_verdict_detail, same_text, refused_before)
    and stage() raises on any of them. same_text covers two verdicts with one instruction kind (not_in_input and
    uncorroborated) in one field. A refusal for failed calls ("errors") or a deferral is not final, so it never
    blocks a later staging.
13. **Block hashes** come from the Task's own `block()` when it has one, else from the "FIELD: <label> (<name>)"
    paragraph of the system text.
14. **load() checks before it trusts.** The chain must start at an empty v0, each version must add exactly one rule
    to one field of its parent, and every version must render to its saved prompt_sha8 on the Task given, so a
    history whose prompt has changed is refused instead of silently resumed.

### What failed and how it was fixed

- The first label-pair rendering put each pair on an indented continuation line. The task loader refuses an
  instruction with a line break, because the rules slot holds one line per rule, so the pairs are now one sentence
  each on one line (`PAIR_JOIN = " "`).
- My first format sub-case reader classified witnesses by its own keywords and sent the witness "empty, but this
  field may not be empty" on a 20-word evidence span to "Answer in at most 20 words." It now uses the critic's
  witness reader and the new `format.required` sentence.
- The template hash test failed on the placeholder constant, as intended; the constant was frozen after the wording
  settled. The test that a changed join changes the hash set the pair join to the value it already had after the
  change above, so it now uses another value.
- One expectation in the note test was wrong (three of the first five notes were the same after normalization);
  the test was corrected, not the code.

### Checked

- `uv run pytest tests/test_instruct.py tests/test_prompts.py`: 53 passed.
- Every applicable verdict's instruction rendered into every field of the four real tasks, natural and planted,
  through the JSON task loader (an ad hoc check, not a test, since it reads the built data).
- The whole suite (`uv run pytest`): 782 passed. One run earlier in the day showed a failure in a critic
  test while the critic code was being edited; it passed on the rerun and on the final run.

### Review

Checked against plan 1.5, 1.7 (steps 9, 10 and F19), 1.8, 1.9, 4.4 and the W6 row of 6, the repair and
the format suffixes, the contract in types.py and config.py, and the writing rules (no
dashes in W6's files). The templates match the plan's table; the deviations listed
above hold up. Fixed in W6's files: (1) commit() compared the staged version with itself, because stage() keeps
the object it returns, so a caller that changed its parent in place could commit a version that drops the head's
rule; it now compares against a signature taken at staging time. (2) refuse() accepted any check name (a typo
would block a text forever), a version that was already committed or refused, and a version of another rule or
field; each now raises, and a deferral leaves the rule "deferred", not "refused". (3) load() accepted a history
written with other templates (a resumed run would render and compare its next rules through different text) and
raised KeyError on a version that lists a rule without its text; both now raise ValueError, with
check_templates=False to read old prompts. (4) A wrong_field detail that names no declared field silently fell
back to the members' field, which breaks the (verdict, detail) key; it now raises. (5) The "required" format case
could enter a field whose EMPTY line allows an empty answer; it falls back to the type case there. The template
hash is unchanged. Tests: the applicability table in test_instruct is now verdicts.applies (it had its own copy),
the spec-only test also checks one line, the note entering only a wrong-kind rule and the empty sentence of every
restrictive kind, a new test shows every template key is reached (a dead key fails it), and the ad hoc check on
the four tasks is now a test through the JSON loader (specs only, no item read): every applicable rule in both
variants lands once in its own slot between the definition and the format line, no other block changes, and the
history saves and loads; the four placebo sentences are checked (28 or 29 words, first slot only). W6: 65 passed.
Whole suite: 1173 passed (one earlier run showed 3 failures in test_splits.py while that file and
scripts/make_splits.py were being edited; they passed on the rerun). Open, outside W6's files: the
task parser's witness "the reply has no key for <field>" reads as "form" in critic.format_case (it tests
startswith "reply"), so a number field gets the number sentence instead of the reply sentence; and a seed rule
from a person has no members, so apply.stage defers it every time (no task uses seed rules).

## 2026-12-28: induction (W7)

### What was built

- `checked_reasons/induce.py`: round steps 5 to 9, from the round's critiques to the candidate rules W8 stages.
  - Which faults act: `acts` (critic.actionable, plus a verdict on the closed list, not an Error value, and a
    declared other field for wrong_field), `unchecked_reason` ("error", "unparsed", "quote", "claim"),
    `code_settled`, `detail_of`.
  - Step 5: `cluster(critiques, task)`, keyed (verdict, archetype, detail), members in field order then item id.
  - Step 6: `eligible(clusters, task)`: MIN_SUPPORT and RESPECT_VENTURE, with worklist entries for what is left out.
  - Step 7: `build_inducer_prompt`, `propose` / `propose_pattern` (one `llm.chat_json` call, role "inducer",
    INDUCER_MODEL, INDUCER_MAX_TOKENS, at most INDUCER_REJECTED and INDUCER_ACCEPTED values of INDUCER_VALUE_CHARS
    characters), `split_seeds`, `shape_report` / `shape_test`, `literal_alternation`, `nested_quantifier`,
    `pattern_matches` (delegates to verify.pattern_matches).
  - Step 8: `revolt_shares` and `revolt_guard` (MAX_COLUMN_REVOLT, REVOLT_GUARD).
  - Step 9: `confirm(task, rule, items, *, experiment, peers)` (CONFIRM_CLEARS, CONFIRM_MIN_WORDS, role "confirm").
  - The candidate list: `candidates(task, critiques, outputs, history, *, round, items, experiment, seed, peers)`
    returns (rules in staging order, worklist entries). Each rule has its id, `instructions` per field rendered by
    instruct.render_instruction, `cluster_size`, and a JSON-ready `induction` record (pattern step, revolt shares,
    confirmation, fields blocked, fields transferred). `seed_candidates` puts the spec's own rules first in round 1.
    `staging_key` gives the order.
- `tests/test_induce.py`: 44 tests.
- `checked_reasons/types.py` (two small additions, both with defaults): `Rule.induction` and the worklist kind
  "withheld".

### Decisions, and why

1. **Only checked reasons cluster.** A fault acts when critic.actionable says so: a code witness, or a quote found
   in the shown window with every claim passing. Every other fault goes to the worklist as "unchecked" with the
   reason (error, unparsed, quote, claim), so the loop never needs a second pass to list them. With QUOTE_CHECK
   off any parsed fault acts, except a wrong_field fault without a declared other field: its instruction has to
   name that field.
2. **The detail.** wrong_field splits by the other field (M9). bad_format splits by the witness's format case
   (critic.format_case: reply, number, length, required, list, form), because a field can need both "answer with
   one JSON object" and "write the number as digits", and instruct.py already renders by that case. Every other
   verdict has an empty detail, so contradicted on a label field stays one cluster and its checked label pairs go
   into the text.
3. **One instruction per (verdict, detail) per field.** Before support is counted, faults in a field that already
   holds their instruction leave the cluster as "persists_under_rule" (check "one_per_field"). Counting them
   would let a cluster reach MIN_SUPPORT on faults its own rule already failed to fix.
4. **Stale members.** A member whose current output differs from the critiqued value is dropped before
   clustering (only when the key is in `outputs`, so a caller may pass no outputs at all).
5. **Venture before support.** Members in a field the spec marks as not produced are withheld first and do not
   count toward MIN_SUPPORT for the fields that remain.
6. **Where the inducer is asked.** Only for type verdicts the critic settles on filled values: a code verdict
   already has a deterministic witness, and an empty-only verdict has no value to describe. The call is skipped
   (status "skipped") when the test could not pass anyway: no held-out rejected value, or fewer than MIN_SUPPORT
   distinct accepted values (F11).
7. **The shape test counts distinct values.** Copies of one value would let a pattern reach the hit rate on a
   single string. Seeds are at most INDUCER_REJECTED and at most half of the distinct rejected values, drawn with
   a seeded shuffle (SEED and the cluster), and the hit rate is measured on the rest only (F12). The false fire
   rate on accepted values must not exceed MAX_FALSE_FIRE (0.0); the hit rate threshold is config.HIT_RATE (F13).
8. **Patterns refused before any count.** No pattern, a pattern that does not compile, one that matches an empty
   value (it would fire on every output), a pure alternation of literals (it memorizes the seeds; a single literal
   such as "shipping" is allowed, since it may describe a shape), and an unbounded group around an unbounded
   quantifier (catastrophic backtracking on long values).
9. **Inducer failures are recorded, not fatal (F14).** An error, an unreadable reply or an empty pattern is kept in
   `induction["pattern"]` with the call id, and the rule continues without a pattern, so the revolt guard applies.
10. **The revolt denominator.** Per field: the parsed critiques (status ok or fault, on a value that is not an
    Error) where the verdict can apply (verdicts.applies on that output's emptiness), plus any critique carrying
    the verdict. Unparsed critiques are out of the denominator (F08): counted as ok they would hide a revolt.
    The numerator counts every parsed critique with the verdict in the field, checked or not, because the share
    measures how much of the field the rule would turn against. Recovery verdicts are guarded the same way, over the empty outputs they apply to
    (G5).
11. **Who is exempt from the guard.** A rule with a pattern that passed the shape test, and a field where every
    member is code-settled: a witness is a deterministic detector, like a tested pattern. Without that exemption a
    field whose model answers off the allowed list most of the time could never get the vocabulary rule it needs.
12. **Confirmation (step 9).** Only for kinds that can empty an output (instruct.CAN_EMPTY), only on critic-settled
    members of at least CONFIRM_MIN_WORDS words, through critic.critique with role "confirm" and no peers line
    (peers still feed the retrieval query on long inputs). A member is kept when the verdict and its detail repeat.
    A failed call does not confirm the member this round ("unchecked", check "confirm_error"); a member the critic
    no longer faults is "unchecked", check "confirm". A rule left below MIN_SUPPORT is dropped.
13. **Support rules are proposed (M5).** Nothing here filters by kind; the keep rule decides what a rule that can
    empty outputs may do.
14. **Blocked fields.** After rendering, each field is checked with the history's own `blocked()` (unrenderable,
    same_text, same_verdict_detail, refused_before, and the rest), so every rule returned can be staged in every
    field it lists. The reason is kept in `induction["blocked"]`; the members in that field go to the worklist
    (refused text: "refused", check "refused_before"). A rule left below MIN_SUPPORT by blocking is dropped. This
    keeps the stop rule's "no candidate left" true when only refused texts remain (F19), while a refusal for failed
    calls is not final and the rule comes back.
15. **Staging order.** Largest cluster first; ties by verdict key, archetype, first field in spec order, detail.
    Rule ids are "<verdict>-<archetype>-NN" from the history's next_rule_id, unique within the round. Rules a
    person wrote in the spec come before induced ones in round 1 only.
16. **ARCHETYPE_SCOPE** (off by default) adds same-archetype fields with no member; they are listed in
    `induction["transferred"]`, and a rule needs at least one field with members to exist.
17. **The inducer prompt** lists the values under FLAGGED and PASSED headings, one per line, cut to one line each,
    and asks for a shape rather than the values. Its text is fixed, so its X-Prompt-Version hash is stable.

### What failed and how it was fixed

- The first version was written before the critic, instruction and prompt pieces existed and used local stand-ins
  for their checks. Once they were written, the stand-ins were replaced by the real functions (critic.actionable,
  critic.unchecked_reason, critic.call_failed, critic.format_case, critic.critique with role "confirm",
  verdicts.settled_by, PromptHistory.blocked), so one function decides each of these questions.
- Rendering first collapsed the whitespace of each instruction and checked only refused_before. A rule could then
  leave induction and be refused by `stage()` (for example same_text, two verdicts with one instruction in one
  field). Every reason from `blocked()` is now applied before a rule is returned, and the text is kept as
  rendered.
- `pattern_matches` first had its own matcher, which could drift from the one the keep rule uses for FLAG and
  re-verification. It now calls verify.pattern_matches; the shape test searches the same way (case-insensitive
  search on the value as text, lists joined with the field's separator).
- On review before the first run, two tests would have reached the closed default gateway port, and one would
  have read the inducer's cached answer for an identical request; they were given the stub gateway and a
  different request.
- Mutation checks on the finished code: counting unparsed critiques in the denominator, confirming members of
  every length, and switching off the literal alternation check each made at least one test fail.

### Checked

- `uv run pytest tests/test_induce.py`: 44 passed.
- The whole suite (`uv run pytest`): 846 passed.

### Left for other pieces

- K1 for a person's seed rule: it has no members (cluster_size 0), so the keep rule needs its own condition for
  source "person".
- The loop should pass the round's peers to `candidates(..., peers=...)` and use the worklist entries it returns
  as they are (the "unchecked" entries are made here).

### Review

The piece was checked against plan rows 1.7 steps 5 to 9, 1.9, F08, F11 to F14, G5, M9 and M10, and the contract in types.py and config.py. The clustering,
eligibility, venture, revolt denominator, recovery guard, confirmation and staging order match the plan, and the
greps of both files are clean. Five faults were found and fixed in induce.py, each with a
test that fails on the code as first built (checked by mutation):
(1) Recurrence counted one unreadable reply many times. Under M10 a reply that is not JSON is bad_format on every
field of its item, so on a task with six fields of one archetype a single bad reply made a cluster of six members
and could become a rule. `support()` now counts the reply-level format case once per item, and it is the number
MIN_SUPPORT is compared with at every step and the rule's cluster_size, which K1 reads. Every other cluster still
counts its members.
(2) A pattern the inducer wrote with a repeat count too large for the regex engine raised OverflowError, which
`except re.error` did not catch, so one model reply could stop the round. Every compile failure is now "does not
compile", and the rule goes on shapeless with the reason recorded.
(3) The shape test searched values with their spacing collapsed, while verify.pattern_matches (FLAG and
re-verification) searches them as written. A pattern could then pass the test and fire differently in staging.
Values are now kept as written and are only deduplicated by their normalized form.
(4) confirm() skipped a rule whose instruction_kind was not set. It now takes the kind from the verdict.
(5) A fault on an Error value was reported as "claim". It is now "error".
New tests also cover false fire measured on every accepted value (the inducer sees at most 12), items given as a
list on the confirmation path (the old test never reached it) and a missing item there, and an inducer request
that holds values only, with no input text and no field definition. 50 tests pass in test_induce.py. The whole
suite passes (1312 tests). Two runs during the review each had one or more failures in other pieces' tests while
I was still editing those pieces' files, and they passed once the edits stopped.
Still open: the reply-level support count is a new choice that needs a second check, like the revolt exemption
for code-settled fields and the bad_format split by format case. The revolt denominator counts code-settled
outputs the verdict could apply to. Seed rules still fail K1 (cluster_size 0), which is W8's to settle.

## 2026-12-28: staging, re-verification, the keep rule, records (W8)

### What was built

- `checked_reasons/verify.py`: re-verification of one changed output. `reverify()` runs, in order, the code checks
  (a fault fails), the rule's pattern (a match fails), one critic call through `critic.critique()` (status ok
  passes; a failed call is reported in `Reverification.error` and judges nothing), and for an output that was
  empty and is now filled, the contradiction check on a second window of the input. Agreement with the fixed
  second read is recomputed with `second.agreement_class`. Helpers: `pattern_matches`, `second_window` (the best
  ranked passage for the field that does not hold the value, from `retrieve.ranked_spans`), `contradiction_prompt`,
  `differs` (typed comparison; on quoted fields the other value must be written in the window), `contradicted`,
  `agrees_with`, and the frozen `CONTRADICTION_SYSTEM` text with `prompt_sha256()`.
- `checked_reasons/apply.py`: `refresh_stale`, `flag_keys`, `pre_classes` (FLAG, ACC, OTHER, WEAK, ERROR, with
  AGREE beside them), `is_protected`, `run_version` (joint and per-field layouts), `sample_keys` (K3 targets and
  secure controls, seeded), `Outcome`, `classify` (one transition per output), `tally` (the Effect), `checks` and
  `keep` (K1 to K9), `zero_allowance` and `strict_effect` (the strict counterfactual), `measure_allowance` (the
  placebo's breaks and emptied outputs against v0), `stage` (refresh, classes, K1 and K2 with no call, the K3
  sample with early exit, the whole fold, re-verification, K4 to K9, the strict decision, records), `commit`,
  `next_outputs` and `work_items`.
- `checked_reasons/records.py`: append-only JSON lines for decision records and the worklist (`append_jsonl`,
  `read_jsonl` with a torn last line skipped, `write_decisions`, `read_decisions`, `decision_from_dict`, and
  `Worklist` with kind validation, counts, incremental `write()` and `load()`).
- Tests: `tests/test_apply.py` (49) and `tests/test_records.py` (8), all passing against the stub model server.
  The whole suite: 846 passed.

### Decisions, and why

1. **Failed calls decide first.** A staging with any new failed call is refused by "errors" whatever else
   failed, since every other count is incomplete. An output that was already an Error at the base and fails
   again is not a new error (it is not counted in K9 and not as a change).
2. **A task-call error stops the staging before re-verification.** The changed outputs of a broken re-run are
   recorded as "changed" without critic calls, so no protected output is counted as broken by a call that never
   answered.
3. **A refusal for errors is recorded in the history**, where `prompts.NOT_FINAL_CHECKS` keeps it from blocking a
   later staging of the same text. A deferral (no member left in the field after the stale refresh) stages
   nothing and records nothing, because its instruction may not even render without members.
4. **K3 counts control breaks with the allowance for the number of controls** (`breaks_allowed(controls)`), the
   same integer floor K5 uses for the protected outputs. Under the strict reading any changed control breaks K3.
5. **`filled_before` counts non-FLAG filled outputs at the base**, every field: it is the population of
   `other_emptied`, which K6 compares with the placebo's rate.
6. **K7 at the staged version.** With `v0_outputs` the count of outputs of the field filled in v0 and empty under
   b' is exact; without it, the head's count plus this staging's emptied outputs is used, an upper bound (an
   output the staged prompt fills again is not subtracted).
7. **REVERIFY off** means no critic call and no contradiction call on changed outputs; the code checks and the
   pattern still apply, since they cost nothing and are part of the round machinery.
8. **The second window** is the best ranked passage that does not hold the value. Taking the second ranked
   passage blindly would often return the passage the value came from, which cannot contradict it.
9. **Zero mode decides by the strict reading** (the CR-zerobreak condition); in placebo mode the strict decision
   is still computed and recorded beside the real one.
10. **ARCHETYPE_SCOPE transfer fields** (a field the rule names but holds no member of) skip the member part of
   K1, the target part of K3, K4 and K8: with no FLAG output there the fix rate is undefined.
11. **Controls are drawn with `random.Random(fold_seed)` from sorted pools**, ACC and AGREE first, then ACC only,
   so a rerun of a fold draws the same sample.
12. **Records.** One record per FLAG output (a FLAG output the staging never re-ran is recorded as "unfixed" with
   its old value), per changed output and per new error; unchanged outputs get none. Every record carries the
   task call id of its item and the critic and contradiction call ids that judged it.
13. **The critic call is `critic.critique()` itself**, so a re-verification sends exactly the request a round
   critique would send for that value (same offered menu, same code settlement), and both share the cache.

### What failed, and how it was fixed

- The first draft composed the critic call from the critic module's parts. Once the real critic existed, its
  request carried an offered menu and settled ok-only menus by code; the composed call did neither, so the cache
  would not have been shared. Re-verification now calls `critic.critique()` and reads a failed call with
  `critic.call_failed()`.
- Two failing calls (Error at the base and Error under b') were counted as a change. `_changed()` now treats them
  as unchanged.
- The error branch first classified outputs with no re-verification, which counted protected outputs as broken
  and set strict breaks. It now builds the outcomes directly (`stop_for_errors`).
- Early exits stored check maps with unevaluated checks set to False. They now store only the checks evaluated
  up to the one that stopped the staging.
- A deferred field was staged in the history before the deferral was known, which left a pending version and
  could fail to render. The deferral is now decided before `history.stage`.
- Test fixtures: a side effect meant as a side break ("Brass Lamp" for "Harbor Lamp, a brass desk lamp") passed
  the presence check and became a veto; a value absent from the input is used instead. A long input of 2438
  characters gave a single window, since passages are wide; the fixture input is now about 6400 characters with
  the two price statements far apart.

### Review

Checked against plan sections 1.6 to 1.9, the W8 row of section 6, the contract in types.py and config.py, and
the rules for names, dashes and wording (all clean). Fixed: (1) with REVERIFY off, code checks and the pattern still
judged changed outputs, while the CR-noreverify condition is defined as "K4 counts changed targets, K5 counts
vetoes only"; a changed output now passes without any check and only its agreement is recomputed. (2) The rule's
pattern judged side effects in other fields, so an innocent value elsewhere that happened to match counted as a
side break; it now judges only outputs of the staged field. (3) The second window excluded only the first literal
occurrence of the value (a plain substring search, so "45" was found inside "145"); it now skips every passage
that states the value by the shared presence test. (4) The contradiction check's outcome was never stored, though
the plan asks for skips to be recorded and counted; `Reverification.contradiction` and the decision record now
hold "", off, skipped, clear, contradicted or error. (5) Decision records lacked the staging's strict decision;
they now carry strict_kept and strict_decided_by. Items (4) and (5) add three defaulted fields to
types.Decision (backward compatible). (6) A FLAG output a refused staging never re-ran was recorded as
"unfixed" like a re-run that failed; it now has new_status "not_run". (7) Rules a person wrote (seed rules, no
members) were always deferred, so they could never be staged, with no record; they are now staged with
recurrence holding by provenance and the FLAG-dependent checks (target part of K3, K4, K8) left out, as for a
field taken by archetype scope. (8) In the placebo allowance, a failed judgment counted in the protected
denominator but could never be a break; it is now left out of every count, and items with peers are judged by
`verify.reverify` first, so the placebo gets the contradiction check and follows REVERIFY like a staging.
(9) `append_jsonl` after an interrupted write joined the new line to the cut one and made the file unreadable;
the cut line is now dropped (or completed, when it is a whole object) before appending. (10) Re-verification
calls are grouped in field order, filled before empty, as round critiques are. New tests cover each fix (each
fails when its fix is reverted, checked on a copy of the code) plus cases the plan lists that had none: a drifting
control under the strict K3, an empty output the critic says misses something, partly stale members, a failed
contradiction call, the check switched off, and a keep-check refusal leaving prompt and outputs as they were.
72 tests pass in this piece's files; the whole suite passes (1307). Left as is: errors decide before the other
checks (argued above); a staging refused for errors still sets rule.status to "refused" (the loop reads
history.was_refused); stopped_at stays "" when critic calls fail in the whole-fold pass.

## 2026-12-28: loop and night runner (W9)

### What was built

- `checked_reasons/loop.py`: `run()` corrects the prompt of one (task, fold, variant) under one condition, in the
  round order of plan 1.7. Before round 1 it runs v0 on the fold, draws the critic's peers from those outputs
  (fixed for the run), takes the fold's second read (computed through the cache when the caller passes none, none
  at all with SECOND_ANSWER off) and, when no allowance is given, measures the placebo allowance with
  `apply.measure_allowance`, judging every changed placebo output with `verify.reverify` exactly as a staging
  judges one. Each round: outputs of the head (cached), agreement classes, the critique of every output,
  `induce.candidates`, then staging one field at a time, largest cluster first, each on the latest committed
  version. A kept staging is committed at once; its fresh judgments and the new agreement classes replace the old
  ones for the rest of the round. Stop rule: no commit in a round, no candidate, or `config.ROUNDS`. Artifacts:
  manifest.json, prompt_v0.json, prompt_final.json, history.json, candidates.jsonl, critiques_roundN.jsonl,
  decisions_roundN.jsonl, outputs_v0.jsonl, outputs_vN.jsonl (changed rows with their parent), worklist.jsonl.
  Helpers: `outputs_summary`, `critiques_summary`, `floor_counts`, `filter_flags`, `load_outputs`,
  `final_outputs` (v0 plus every committed change, for scoring scripts).
- `checked_reasons/conditions.py`: `Condition` (with optional `version`, `settings`, `after`, `flag_filter`),
  `load_conditions`, `parse_conditions`, `check_overrides`, `applied`, `by_tier`, `ConditionError`.
- `tasks/conditions.json`: the 21 conditions of plan 5.1 as overrides of the config defaults (CR has none).
- `checked_reasons/critique_only.py`: judges a run's stored v0 outputs with any critic model and acts on nothing;
  writes critiques_only.jsonl; a command line.
- `scripts/run_night.py`: the queue over A0 to tier 3 (`plan()`), resuming from results (`is_done()`), seals,
  preflight, REFLECT after CR with the budget from the CR run's call log, the dev seal and opening, the held-out
  seal at the end.
- Tests: `tests/test_loop_dry.py` (19), `tests/test_conditions.py` (29), `tests/test_firewall_import.py` (32),
  `tests/test_run_night.py` (17). All 97 pass; the whole suite passes (1221 at the last run).

### The dry loop on the stub world

Round 1 judges 36 outputs: the four shipping fees (s06 to s09 price) come back wrong_kind_of_thing with checked
quotes, and code flags the three invented product names (s10 to s12, not_in_input). The price rule is staged
first (cluster of 4), fixes all four targets, breaks nothing, and becomes v1. The product rule passes K1 to K5 but
can only empty outputs, so K6 refuses it: needs_emptying for s10, s11 and s12 and a refused entry go to the
worklist. The placebo allowance is 0 of 29 breaks and 3 of 36 emptied. Round 2 finds the product rule refused
before on the same block, so no candidate is left and the run stops: 2 rounds, 1 version. Under CR-nosplit the
product rule is kept as well (2 versions), which shows the conditions reach the keep rule.

### Decisions taken while building

1. **A failed call does not stop the run.** A round whose only obstacle was a staging refused for "errors" goes on
   to the next round instead of stopping on "no commit", because an errors refusal is not final (the history lets
   the same correction be staged again). Rounds still end at `config.ROUNDS`. Tested with one failed task call in
   the first staging: round 2 stages the rule again and keeps it.
2. **A candidate the history would not stage is recorded, not staged.** Before each staging the loop asks
   `history.blocked` (after the stale refresh); a blocked one goes to the worklist with the same mapping induce
   uses (refused_before to refused, same_text and same_verdict_detail to persists_under_rule, anything else
   withheld) and to the round's summary. `stage` still makes its own checks.
3. **An interrupted folder is moved aside, never deleted** (`<run>.interrupted-N`), and a sealed folder is never
   written (`RunError`). The run then starts again from v0, which costs nothing for every request already cached.
4. **The flag filter is a callable passed in, never computed here.** CR-goldflags needs dev gold, which the package
   must not read; `run(..., flag_filter=...)` lets a script outside the package decide which round-1 faults may
   become rules, and a withdrawn fault is shown to induction as an "ok" judgment (only in what induction sees; the
   critiques file keeps the real judgments). run_night builds the filter from `cr_eval` after the dev opening.
5. **Calls per run are counted from the response cache.** There is no client call counter, so the manifest records
   the new cache entries made during the run, by model. The gateway's call log remains the full record (failed
   calls, latency); the night runner reads it for the REFLECT budget and falls back to these counts.
6. **The manifest leaves out the folder settings** (paths say where one machine keeps files and would put a home
   folder name into published results). The config hash still covers every other setting.
7. **Conditions are validated when read.** Every override must name a setting of config.py, have the type of its
   default (True is not an integer, an integer is accepted for a float), and may not be one of the location or
   gateway settings. A fixed-prompt condition names its version and has no overrides; ORACLE and CR-goldflags
   must wait for the dev opening. Lists become tuples where the default is a tuple.
8. **REFLECT settings are booleans.** W10's `run_reflect` takes `selection: bool`, so REFLECT is
   `{"selection": true}` and REFLECT-raw `{"selection": false}`. run_night passes a setting only as a parameter the
   runner takes; a setting the runner does not take refuses the job unless it is what the runner does anyway
   (ORACLE's gold failures and gold selection), so a condition never runs silently as another one.
9. **J1.5 and J32 replace the critic and the confirm model**, not the inducer, second read or contradiction model:
   the question is the size of the judge of each output. SELF8 replaces the task model only, and gets its own BASE
   held-out run on the same task model, since its CR result is compared with that starting point.
10. **Queue order.** Within B and C, fold 1 of every task comes before fold 2, so an overrun cuts a whole fold.
    Each held-out run follows its dev run at once. Tier 2 follows plan 5.6 (ORACLE planted, fold 3 with CR before
    REFLECT, the planted ablations of squad2 and cord, the natural ablations, ORACLE natural, CR-none, REFLECT-raw,
    CR-zerobreak, PLACEBO planted held-out), then CR-noveto and CR-nofloor (held-out subsamples, as ablations) and
    CR-goldflags (whole held-out split, as ORACLE). Tier 3 runs on the planted prompt, fold 1, with held-out
    subsamples. With `--d-tier2`, D opens tier 2 after the dev opening and its runs carry that label.
11. **Held-out subsamples** for ablations use the planning sizes (squad2 250, e2e 150, banking77 250, cord 150),
    chosen by ranking item ids by sha256 of seed, task and id, file order kept, so every condition's subsample is
    the same set and a subset of CR's full held-out run.
12. **Fixed-prompt held-out runs get folders of their own** (BASE natural, BASE planted, PLACEBO natural, answered
    from A0's cache), because the held-out seal lists sealed runs and A0's pass files have no final prompt.
13. **Done means a result exists**, not a line in the queue file: A0 and A1 by a finished manifest that covers the
    tasks, a run by its seal, a stage seal or opening by its file. So a new night name still skips finished work.
14. **The dev seal lists the sealed dev runs that exist** (no expected list): the dev opening only needs the stage
    seal to check, and one failed run should not hold back ORACLE. The held-out seal is strict: it expects every
    tier-1 held-out run of the plan; when one is missing it refuses, and the expected list is written to
    `results/night/<night>/heldout_expect.json` for `scripts/seal.py heldout --all --expect` once the run exists.
15. **Freezes are checked once, before the gateway override.** `config.sha256()` includes GATEWAY_URL, so checking
    F3 inside the override would report a changed setting that is only the gateway address.
16. **Each run folder gets night.json** (night, job, gateway, whether the dev opening had happened) before its seal,
    so "after the dev opening" is part of what the seal covers.
17. **caffeinate** is started by the run itself (`caffeinate -i -w <pid>`, ends with the process); preflight only
    reports whether it is available, and changes nothing.
18. **TT-repair** has no runner in this repository; its jobs are planned and recorded as skipped.

### Failures and fixes

- The first queue run failed with `dict.update() got multiple values for keyword argument 'finished'`: the A1
  runner returned a key the queue also sets. Fixed by merging the runner's info first and renaming the key.
- REFLECT settings were first written as strings ("critic", "none"). When W10's `run_reflect(selection: bool)`
  was written, a string would have reached it as a truthy value and REFLECT-raw would have run with selection. Changed
  the file to booleans, added the validation and a test that the settings reach the reflector's parameters.
- A test of the task model under SELF8 used the stub Task, whose task model is fixed; it now loads the stub task
  through `JsonTask`, which reads `config.TASK_MODEL` at call time.
- The allowance test called `breaks_allowed` as an attribute; it is a method of the protected count.

### Open issues

- `config.sha256()` includes GATEWAY_URL, so a run's config hash depends on the gateway address it used (W0's
  hash; noted, not changed).
- The plan leaves the tier-3 scope open; planted, fold 1, held-out subsamples is my choice.
- ORACLE's runner (`cr_eval/oracle.run_oracle`) is used through its signature; its first real run is after the dev
  opening, which no test here reaches (nothing is frozen in tests, so the opening refuses).

### Review

Checked against plan rows 1.6 to 1.9, 4.6, 5.1 to 5.7 and the W9 row of section 6, the contract in types.py and
config.py, and the files the queue calls (apply, prompts, induce, critic, second, records, cache, seal, freeze,
reflect, oracle, reference, score, room_gate). Round order, stop rule, artifacts, conditions and the queue order
match the plan. Fixed:

1. **The room gate was not read.** Plan 4.6 runs a task's natural arm only when its base error meets the gate,
   and F3 freezes `results/room_gate.json`, but the queue planned every natural arm. `plan()` now takes the
   room gate's verdict (`read_natural_arm`); a closed arm's correction jobs stay in the queue as skipped ("no
   room at this model size"), and no seal expects them. Fixed-prompt held-out runs stay (BASE natural is the
   clean reference of the planted causes).
2. **A narrowed queue could seal a stage early.** The held-out seal expected only the tier-1 runs of the tasks
   given with `--tasks`, and the dev seal sealed whatever dev runs existed, so `--tasks e2e banking77` (the
   docstring's own example) would have sealed both stages, opened dev gold and let the held-out opening accept a
   partial list. Both seals now follow the pre-registered main tier over every task (`preregistered()`): the
   dev seal waits until every main-tier dev run is sealed or has failed tonight (a failed run still does not
   hold it back), and the held-out seal expects every tier-1 held-out run of every task.
3. **The config hash depended on the gateway address** (the first open issue above). F3 and the seals now leave
   out RUN_ID and GATEWAY_URL; `conditions.config_sha256()` does the same, and the loop's and the night's
   manifests use it, so a CR run's hash equals F3's on any gateway instance (`config_sha256_excludes` is
   recorded).
4. **Outputs answered in a later round were not recorded.** A failed request is not cached, so a round's re-run
   could answer an output of the same version, and `final_outputs()` would disagree with the run's outputs. Such
   rows are now appended to that version's outputs file with `refreshed` set to the round, and the round summary
   counts them.
5. **A ValueError from staging was turned into a worklist entry.** Only the history's own refusal is a skip now;
   any other error stops the run, so the night records it as a failed job instead of a "withheld" fault.
6. **REFLECT and ORACLE reused a folder left by an interrupted attempt**; they now start from a fresh folder
   (the old one renamed, never deleted), as loop and held-out runs do.
7. **Tests.** The stub night accepted a failed REFLECT and a missing held-out seal; it now requires both, checks
   the REFLECT budget source, the moved-aside folder and the manifests' hash. New tests: refreshed outputs, a stale
   candidate deferred and a blocked one skipped (the loop's own skip path had no test), an unexpected staging
   error raised, the zero mode deciding by the strict reading, the room gate (plan and a stub night), a narrowed
   night sealing no stage, the hash rule against F3's, and the firewall's string check widened to paths into the
   evaluation package. Counts: test_loop_dry 22, test_conditions 30, test_firewall_import 39, test_run_night 20,
   all passing; the whole suite passed (1307; one test of another piece failed once while I was editing that piece
   and passed on the rerun).

Left as they are: CR-goldflags drops a flag on a field with no gold (banking77 evidence, settled by code), which is
the literal reading of "kept only where dev gold says the output is wrong"; J32 keeps the inducer and the
contradiction check on qwen3:8b, so the gateway's exclusive pair swaps models for those few calls; REFLECT writes
its absolute out_dir into reflect.json (a home folder path in results; reflect.py is part of W10, not W9).

## 2026-12-28: the REFLECT and ORACLE baselines (W10)

### What was built

- `checked_reasons/reflect.py`: REFLECT of plan 5.2.
  - Failures (`failures`): every output whose critique has status "fault" (a critic fault or a code verdict), in
    item then field order. Each one is shown with an input excerpt (`excerpt`, at most
    config.REFLECT_EXCERPT_CHARS characters, cut around the value when critic.locate finds it), the item's query,
    the field and the value. The heading line is "A reviewer marked these outputs wrong:". No verdict, quote, note
    or witness is shown.
  - Minibatches (`minibatches`): a shuffle seeded by the fold seed and the round. Its first
    REFLECT_MINIBATCHES x REFLECT_MINIBATCH_SIZE entries are dealt in turn into the minibatches.
  - Prompts:
    - `feedback_prompt`: the spec view, the whole current prompt in prompt tags, the failures, and the ask for up
      to 3 reasons. Role reflect_feedback, 300 tokens.
    - `edit_prompt`: the spec view, the current prompt with each long allowed-values block shown as a marker line,
      the feedback, and the ask for the whole rewritten prompt in prompt tags. Role reflect_edit, 800 tokens.
    - Both calls use REFLECT_MODEL at EDIT_TEMPERATURE with the fold seed.
    - The spec view (`spec_view`, `field_view`) is written from the FieldSpecs and the evidence rule only.
    - `prompt_sha256` hashes every frozen string.
  - Allowed values:
    - `allowed_blocks` finds inline lists and lists under a heading line. `long_blocks` keeps the blocks of more
      than REFLECT_CARRY_VALUES_OVER values.
    - `elide_allowed_values` replaces each long block with its marker line.
    - `carry_allowed_values` puts each long block back, unchanged, from the current prompt. It goes on the marker
      line, or in place of the edit's own list for that field, or after the field's DEFINITION line (at the end,
      with its FIELD line, when the edit dropped the section). Any other list of that field is removed.
  - `parse_edit` reads the text in prompt tags, else in a code fence, else the whole reply. `prompt_diff` gives
    the lines added and removed.
  - Budget:
    - `Budget` gained `total_calls` (one limit on task and judge calls together, for ORACLE).
    - `floor_budget` is one round. `raise_to_floor`, `floor_applied` and `excess_over` derive the limit and the
      excess from it.
    - `budget_from_call_log` reads CR's calls from the gateway call log: lines with status 200 whose X-Experiment
      is the prefix or starts with prefix + "/", split into task calls and other calls by the requested model.
      It reads .gz logs too.
  - The run: class `Reflector` with hooks (start, find_failures, plan, evaluate, accept, refresh, min_round,
    floor_budget) and the entry point `run_reflect`.
  - Artifacts: prompt_v0.json, prompt_final.json, reflect_rounds.jsonl (one line per round, with every candidate,
    its diff, score, base and changed outputs) and reflect.json (the summary: budget, floor, limit, spent,
    excess, shared, stop, the accepted chain, settings, prompt_sha256 and needs_call_mismatches).
- `cr_eval/oracle.py`: `OracleReflector` and `run_oracle`.
  - Failures are the outputs that are wrong by dev gold. Each is shown with a "RIGHT VALUE:" line (`gold_text`:
    the field's gold, several values joined by "or", an empty list as "(empty)", squad2's answers list for its
    one field). The heading line is "These outputs are wrong; the right value is shown with each:".
  - Selection is the mean score_item over the whole fold, with no critic call.
  - The budget is one total, CR's call count.
  - Gold is read through `cr_eval.reference.load_reference(kind="dev")` before any call. Scorers default to
    `cr_eval.score`.
- `tests/test_reflect.py`: 63 tests, all passing. The whole suite: 1256 passed.

### Decisions, and why

1. **The spend counts every call REFLECT asks for, cached or not.** A run replayed from the cache then takes the
   same decisions and stops at the same place. The one exception is the shared first pass: the starting
   prompt's outputs on the fold and their critiques, which CR's run makes with the same requests. It is
   recorded as `shared` and not charged, as CR's call-log budget does not hold those calls either (they come
   from the A0 and A1 blocks through the cache).
2. **Worst case first, exact need second.** Before a round, the evaluation minibatch is sized so that every
   candidate's task calls, plus every one of its outputs judged again, plus the feedback and edit calls, fit
   in what is left. If they do not fit, it shrinks toward the 10-item minimum and then drops candidates. If not
   even one candidate fits, the run stops with "budget". Before re-judging, the exact number of critic calls is
   counted with `needs_call`, which mirrors critic.critique: code checks, fields settled by code, and menus
   that offer only ok. So the spent counts can never pass the limit. Each run records
   `needs_call_mismatches`, and the tests check it stays 0.
3. **The floor is one whole round.** It covers 2 feedback calls and 2 edit calls, with both candidates run and
   judged on one evaluation minibatch of 10 items (or the fold, when smaller). "One 10-item evaluation
   minibatch" is read as one item set that each candidate runs on. Otherwise a round at the floor could judge
   only one of its two candidates. Without selection the floor is the 2 feedback and 2 edit calls.
4. **ORACLE's floor** is the same round for its selection: the feedback and edit calls of each minibatch and one
   whole-fold run per candidate. The plan states a floor for REFLECT only. Without one, ORACLE could not run on
   a fold where CR spent less than one whole-fold pass.
5. **Code verdicts are failures too.** The round's critique pass includes the code verdicts (not_in_input and
   the like). CR acts on them, so REFLECT sees the same flagged outputs.
6. **Minibatches are disjoint.** The shuffled failures are dealt in turn, so 7 failures give minibatches of 4
   and 3, and two candidates never rest on the same failure.
7. **The feedback call sees the whole prompt, the edit call sees markers.** The reasons may concern the label
   list itself, so the feedback call sees it. The edit call does not spend 800 tokens copying 77 labels it may
   not change. The marker line says how many values it stands for. The edit may still add its own lines to
   the field.
8. **The edit call is told to use prompt tags in the user message only.** The stub's edit handler, and some
   models, take the first prompt-tag pair anywhere in the conversation. So the system messages describe the
   tags without writing them.
9. **Selection is over outputs with a parsed critique under both prompts**, paired. A candidate with any failed
   call (an Error output or a critic call that failed) cannot be selected. The candidate with the highest ok
   rate is taken, ties go to the earlier one, and it is kept only if its ok count is strictly above the current
   prompt's. If a candidate could not be judged within the budget, the round's decision is "budget".
10. **The fold stays current.** After a candidate is kept, the items outside its evaluation minibatch still hold
    the old prompt's outputs. The next round starts by running them under the new prompt and judging the outputs
    that changed (charged, and checked against the budget together with the smallest round). So every round's
    failures are the current prompt's on the whole fold.
11. **Task calls of a candidate** keep the starting prompt's user message (the input) and replace the system
    message. Their X-Prompt-Version is the sha8 of system, blank line, user template, the convention of
    prompts.prompt_sha8, so the starting prompt's calls are the same requests as every other pass of v0. In the
    per_field layout each field's call would get the whole rewritten prompt. No task here uses that layout.
12. **Condition and experiment names.** The default X-Experiment is "<run_id>/<condition>/<fold>", as the
    loop's. With selection off, the condition defaults to REFLECT-raw with one minibatch (one candidate per
    round), as tasks/conditions.json and the conditions table define it. run_night passes only
    `selection: false`, and that is enough.
13. **The query is shown on its own line.** For squad2 the question is not part of the evidence text, and an
    answer cannot be read without it.

### The stub world run

The edit adds one instruction per call. Round 1 shows the four shipping fees (price, s06 to s09) and the three
invented product names (s10 to s12). The rewrite that adds a price instruction scores 33 of 36 outputs ok,
against 29 of 36 for the starting prompt, and is kept. The second minibatch's rewrite is the same text, so it is
dropped as a duplicate. In round 2 the product instruction scores 30 of 30 against 27 of 30 and is kept. Round 3
finds no failure. The run spent 15 critic and 24 task calls beyond the shared first pass (33 and 12). With a
neutral rewrite the run stops after one round with "not_better". With a rewrite that makes the model invent
product names everywhere, the score falls and the rewrite is refused. Under ORACLE with gold that calls the
shipping fee right, the price instruction scores lower and is refused, while REFLECT, gold-free, keeps it.

### What failed, and how it was fixed

- A probe looped several runs inside one test with a handler that counts its calls. Later runs got earlier
  answers from the shared response cache, so the round decisions looked wrong. The budget sweep was rewritten
  as one parametrized test per budget, each with a fresh cache.
- The ORACLE budget test at a total of 27 assumed that the run would spend more than its budget. The second
  candidate is a duplicate and is never run, so the run spent 16 and the excess is 0. The test now compares
  the excess with max(0, spent minus budget).
- The test of handed-over critiques compared server critic calls with the spent count. The stub's feedback is one
  fixed sentence, so the two edit requests were identical: the second came from the cache but was still charged
  (as decided above). That test now uses a distinct feedback per minibatch.
- The first candidate records stored no old value for a changed output. They now take it from the outputs as
  they stood before the round.
- A candidate that could not be judged within the budget first ended the run as "not_better". It now ends it
  with "budget".
- The frozen REFLECT text held the cue word "named" (one of E2E-D4's) in "fill in named fields". It now says
  "fill in fields". The words that remain are listed under open issues.
- The default X-Experiment first held the variant ("REFLECT-natural"). It now follows the loop's form.
- Two whole-suite runs failed while I was still writing the files of other pieces: one test_loop_dry case while
  loop.py was being edited, and 19 test_freeze cases while freeze.py and cr_eval/planted.py were being written.
  Both passed on their own, and a third whole-suite run passed (1256).

### Open issues

- REFLECT's frozen frame holds four words that are cue words of planted causes. "allowed" and "values" come from
  the ALLOWED VALUES lines and from plan 5.2's "keep the output format and allowed values" (cue words of E2E-D1
  and B77-D1). "empty" comes from the EMPTY lines and the "(empty)" value (cue words of SQ-D5 and CORD-D5). The
  naming check for REFLECT and ORACLE should report these, as it reports CR's template texts.
- The spec view shows every field's allowed values from the spec (method keys, as the critic sees them). On e2e
  planted, the deleted priceRange list is therefore visible to the reflector, which may restore it (a short list
  is left to the edit). The results should say so.
- REFLECT's spend includes its own cache hits within a run (for example two identical edit requests). CR's
  call-log count holds only the requests that reached the gateway. This small asymmetry works against REFLECT.
  Inside llm.chat, a task call cut at max_tokens is retried once. That counts as one call here but shows as two
  lines in the gateway log.
- run_night reads CR's budget with its own run_calls. `reflect.budget_from_call_log` applies the same rule and
  can be used to check it. If a CR run was replayed from the cache, its log lines are few and REFLECT falls to
  the floor. The budget must come from CR's first execution.
- The F3 freeze hashes reflect.py and cr_eval/oracle.py as files, which covers the frozen prompt text.
  `reflect.prompt_sha256()` is also written into each reflect.json.

### Review

Checked against plan 5.2, 1.9, the W10 row of section 6, types.py and config.py (neither changed), and the writing
rules (no dashes; the text check passes on all four
files). One real bug: on banking77's natural prompt, an edit that kept the "ALLOWED VALUES (one per line):" heading
above the marker line lost all 77 labels. That heading was read as the first value of the edit's own block, so the
carried list became part of that block and was then deleted as "another list of the field". A dry run on the four
real tasks with the stub server shows the fix (the planted prompt's one-line list was never affected). Fixed in
three steps. First, an "ALLOWED VALUES" line now ends a list. Second, words the edit writes on the marker line
(for example "Pick one label from this list:") stay as their own line instead of being dropped. Third, a new
check, `carried`, makes a rewrite whose carried list does not stand exactly once a recorded `carry_failed`
candidate that is never run, so a lost list can no longer be scored in silence. Test gaps closed: the
rest-of-fold run after a kept rewrite was never exercised, because on the stub every evaluation minibatch was the
whole fold. New tests use one failure per minibatch and 4-item minibatches to check that the stale items are run
under the kept prompt and charged, that round 2's failures are the kept prompt's, that a refresh that does not fit
stops the run before any call, and that a seven-budget sweep with refreshes never passes the limit (charged calls
equal the calls the server saw). Other new tests: every form of handing the marker back on both banking77
prompts; a run where the carry fails; ORACLE's feedback showing each output's own right value; the spec tripwire
run through acceptance and refresh (it had covered only an unchanged rewrite) and also guarding items, keys and
values; and `budget_from_call_log` agreeing with run_night's `run_calls` on one log. The stub's distinct feedback
now also names the inputs, since two minibatches with the same value had sent identical edit requests. W10 tests:
76 passed. Whole suite: 1333 passed. Two runs before it each failed one test in a file I was editing at that
moment (test_figures_style, test_task); both passed when run alone.

## 2026-12-28: evaluation (W11)

### What was built

- `cr_eval/stats.py`: Wilson score interval, exact two-sided sign test, exact McNemar test (the sign test on the
  discordant pairs), linear-interpolation percentiles, seeded bootstraps (item, cluster, stratified, and a general
  `bootstrap_statistic` that counts resamples where the statistic is undefined), Holm step-down adjustment, paired
  per-item differences (`paired`, `paired_summary`), fold pooling (`pool_folds`) and the three claim rules of plan
  5.5 (`claim_helps`, `claim_no_harm`, `claim_beats`). Seeds default to `config.SEED`, resamples to
  `config.BOOTSTRAP_RESAMPLES`, read at call time.
- `cr_eval/score.py`: per-task scorers. SQuAD 2.0 normalization (lowercase, drop punctuation, drop a/an/the, collapse
  spaces) with exact match and token F1, best over gold answers, unanswerable right only when empty. e2e and cord
  cells (one per field, gold lists with zero or more values), banking77 intent with off-list labels wrong and an
  evidence check that needs no gold, a generic rule for any other task spec, item scores, run summaries (per-field
  accuracy, precision and recall, Error and BadFormat counts, SQuAD answerable and unanswerable splits).
- `cr_eval/reference.py`: the only reader of `reference/`. Three openings (room, dev, heldout), each a marker file
  in `reference/` written by `scripts/open_reference.py`. `load_reference(task, ids, kind=...)` refuses before the
  opening, for a task the opening did not release, for any id outside the opening, and when the reference file or
  the released ids changed since the opening.
- `scripts/open_reference.py`: `room`, `dev`, `heldout`, `check KIND`, `status`. Every opening needs F1 intact
  (reference files and splits match the F1 manifest). The room opening needs the room passes of every task (ids
  exactly the room sample) and no F3 yet, and hashes the pass files into its marker. The dev and held-out openings
  need their stage seal verified by `seal.verify_stage`; held-out also needs the seal's expected-run list unless
  `--allow-no-expect` is given (recorded in the marker).
- `cr_eval/room_gate.py`: the pre-registered gate of plan 1.9 (squad2 and banking77 on items at 0.10, e2e on cells
  at 0.03, cord on cells at 0.035). `run_room_gate()` reads the hashed room passes, refuses a pass that changed
  since the opening, scores against room gold, and writes `results/room_gate.json` once (F3 requires it).
- `cr_eval/audit.py`: flag precision against chance per verdict and per kind (all faults and checked faults), with
  Wilson intervals, recall, lift and a seeded item-bootstrap interval for the lift; the funnel that tags every
  round-1 flag with the first check that stopped it (or kept); the dev accounting of kept rules (won, lost,
  neutral).
- `cr_eval/planted.py` and `tasks/planted_registry.json`: the eight active causes with their expected verdicts on
  the closed list, kinds, cue words and split-test marks; the automatic judgment of a CR run (found, proposed,
  kept, named, cue hits, the check that stopped it) and of a rewrite (REFLECT, ORACLE: an added or changed
  sentence holding a cue word, or the planted sentence removed); restoration with its minimum damage and a
  bootstrap interval; the blind sheet and its agreement with the automatic judgment.
- `scripts/score_all.py`: `room-gate`, `score`, `compare` (per fold and pooled), `audit`, `planted`. Gold only
  through `cr_eval.reference`; results under `results/scores/`.
- Tests: `tests/test_stats.py` (19), `tests/test_score.py` (23), `tests/test_reference.py` (22),
  `tests/test_room_gate.py` (18), `tests/test_audit.py` (10), `tests/test_planted.py` (30), and the helper
  `tests/eval_tree.py` (a small repository tree under the isolated test root).

Checked: the six W11 test files, 122 passed. Whole suite: 1202 passed, 0 failed.

No model call, no download, no install. The real gold files were not read while building: their shapes were
learned from the build scripts.

### Decisions and why

- **Error and BadFormat score as wrong in score.py, but the room gate leaves Error units out.** A scorer reports
  what a condition produced, and a failed call is part of that. The gate asks a different question (is there room
  for the method at this model size), and a transport failure says nothing about that, so Error units are left out
  of its denominator and counted apart (`call_errors_left_out`). BadFormat stays an error there: it is a real reply.
- **The gate compares exactly.** `Fraction(errors, n) >= Fraction(str(threshold))`, so 4 of 40 at 0.10 passes and
  float rounding cannot move a task across the line. Tests sit on both sides of each threshold.
- **The room opening hashes the pass files itself.** Task-pass runs write no prompt file, so `seal.py run` cannot
  seal them. The marker records each pass file's sha256, and the room gate refuses a pass that differs. If the
  room run folder does have a seal, the opening verifies it as well.
- **The room opening is refused once F3 exists.** The room gate result is an input of F3; opening the room after F3
  would let a gate be computed after the loop layer was frozen.
- **The held-out opening needs the stage seal's expected list.** Without it, a missing run would go unnoticed;
  `--allow-no-expect` exists for a stage with no expected list, and the marker records that it was used.
- **load_reference checks the released ids and the reference hash on every call,** not only at opening time, so a
  splits or reference edit after the opening cannot widen what is released.
- **Output numbers are read with float() first.** The parser writes canonical decimals ("12.5"); reading them with a
  task's receipt profile would misread "12.500" as twelve thousand five hundred. Gold numbers are read with the
  profile, as printed on the source.
- **Labels are compared after the snap, and an off-list output is wrong.** The snap is what the method itself uses
  to turn text into a choice, so the scorer sees the same value. A gold value off the choice list snaps to
  nothing, so no output can match it (the item scores wrong for every condition alike).
- **The registry keeps the spec's wording in `spec_expected_verdict` and maps it onto the merged verdict list in
  `expected`.** The registry holds the
  closed-list keys the critic can give, and a test keeps cue words, fields, edits and spares in step with the specs.
- **Chance line of the flag audit.** The population of a verdict is the round's outputs it could have been given
  to (`verdicts.applies` on field and state), so missing_but_present is compared with empty outputs and every
  other verdict with filled ones. The lift interval uses one shared draw of items per resample for every verdict,
  so the verdict rows are comparable.
- **The funnel follows a flag through its candidate rule first.** A member of a candidate gets that rule's fate in
  its field (stale, skipped, the keep check that refused it, kept); a flag that never reached a candidate is
  tagged from the worklist (confirmation, revolt guard, venture, cluster too small) or from its own state (unparsed,
  quote not found, claim failed).
- **Audit and planted tests run on a real dry run of the loop** with the stub model server, so the artifact
  formats they read (critique rows with `checked`, candidate rows with `skipped`, history refusals, decision
  records) are the ones the loop writes, not a guess.

### What failed and how it was fixed

- Field precision counted unusable values as filled, which inflated the denominator. Fixed: only usable, non-blank
  values count as filled.
- The planted judgment first matched a worklist entry's free-text `detail` against the expected other field;
  `detail` is prose, not a field name. Fixed: worklist entries match on the expected verdict keys.
- A planted damage of exactly the minimum (0.75 minus 0.70) is 0.04999... in floating point and was reported as "no
  damage". Fixed with a 1e-9 tolerance on that comparison only.
- `open_reference.py` first imported `freeze` and `seal` by putting `scripts/` on `sys.path`, which could shadow
  other modules. Fixed: loaded by path under the same module names the freeze tests use.
- The test of a pass changed after the opening edited a value the stub never answers, so nothing changed and the
  check did not fire. Fixed the test to edit a value that is in the pass.
- The boundary test that only `reference.py` names the reference files tripped on a docstring in `score.py` that
  describes the gold shapes. Fixed the test to look at code strings and attribute reads, not docstrings.
- The loop's candidate rows carry a `skipped` reason per field and its critique rows a `checked` flag; the first
  versions of the funnel and the planted judgment ignored both. Both are read now, and the dry-run tests cover
  them.

### Open issues

- Task-pass runs cannot be sealed by `seal.py run` (no prompt file). The room opening works around it by hashing
  the pass files; the held-out stage seal of the A0 passes needs the same, or the pass runner should write its
  prompt record.
- `score_all.py compare` expects pass-format files (`{"id", "values"}` rows). Loop runs keep their final outputs
  as `outputs_v0.jsonl` plus changed rows per version; scoring a loop run's held-out outputs needs a writer of the
  final outputs in pass format (or `loop.final_outputs` written to a file) before `compare`.
- A spare cause swapped in before F3 needs its own registry entry (expected verdicts, kinds, cue words).

### Review

Checked against plan rows 4.4 to 4.6, 5.3 to 5.5 and the W11 row of section 6, the contract in types.py and
config.py, and the run artifacts the loop and REFLECT really write. Fixed in the W11 files:

- **REFLECT and ORACLE runs were judged as CR runs.** They write reflect.json and prompt files but no
  manifest.json, so `condition_of` returned "" and `judge_run` read a missing critiques file as "not found";
  `score_all.py planted` judged no cause at all for them (no task). Now `planted.run_info` reads the condition and
  task from manifest.json, else reflect.json, else the prompt files, and `judge_runs` refuses a folder that names
  neither. Tested on a real REFLECT run of the stub (named, and unchanged).
- **A missing critiques file read as a run that flagged nothing** (in the flag audit, the funnel and the planted
  judgment). `audit.critique_rows` now refuses it unless the manifest records an empty round (the loop writes no
  file then).
- **`score_all.py compare` keyed folds by file name.** Fold files share a name across run folders, so the second
  fold overwrote the first and the "pooled" result held one fold. Folds are now labeled by the shortest unique path
  tail, and the same file given twice is refused. The old test passed one file twice, which hid this.
- **An all-Error room pass was reported as "no room at this model size"** and would have been frozen. A task with
  no scored unit is now undecided (not below the gate), and `run_room_gate` refuses to write a result with an
  undecided task or with fewer tasks than the opening released (the file is written once and F3 freezes it).
  Items without a scored cell are no longer counted as call errors.
- **Gold no output can match was silent.** A gold label off the choice list or a gold number the profile cannot
  read made the cell wrong for every condition (and could carry a task over its gate). `score.gold_unreadable`
  counts them in `score_run` per field and in the room gate; `score_run` also counts fields missing from a row.
- **Dev accounting counted unchanged outputs as neutral**, against its own docstring (which counts changed outputs only). Unfixed targets and stale records are now counted apart as unchanged.
- **Critic-call failures were mixed into the funnel's "unparsed" bucket;** they now have their own bucket
  (`critic_error`), and Error outputs are counted apart from outputs without gold.
- Plan 4.5 asks that CR's rule texts be checked for cue words and reported: the hits are now also reported for
  every kept rule in the cause's field (`kept_cue_hits`), not only the named ones.
- `claim_no_harm` compares the 5% share exactly (fractions), like the room gate.

New tests cover each fix, plus banking77's evidence found rate through `score_run` and the no-harm boundary at
exactly 5%. W11 tests: test_stats 19, test_score 25, test_reference 22, test_room_gate 23, test_audit 13,
test_planted 35 (137 passed). The grep of the W11 files for dashes and British spellings is clean ("city centre" is
a dataset label). Left open, as before: the cluster bootstrap exists but no script feeds it article or record ids
yet; Holm is a primitive, and the families of 5.5 are applied when the results tables are written.

## 2026-12-28: reasons report, paper scaffold, figures style, text check (W12)

2026-12-28

### What was built

- `scripts/report_reasons.py`: the reasons report of one run, or of every run (`--all`), read from the records a
  run leaves behind (manifest, history.json, prompt_v0 and prompt_final, candidates, critiques_roundN,
  decisions_roundN, worklist). It writes three files per run into `results/reports/<run_id>/`:
  - `reasons.md`: the summary; the final prompt's rules; every kept correction with its verdict, instruction,
    prompt and block hashes, effect line, the checks it passed, the strict reading, its members (quote found in the
    shown input, or the code witness) and its decision records; every refusal with the check that refused it and
    what that check found; faults per round and verdict, checked and unchecked; the worklist by kind.
  - `decisions.csv`: one row per decision record. Column order: where it happened, what changed, the recorded
    reason, then the four person columns (left blank for a reader to fill in), then the machine's judgment, so a
    person judges the reason before seeing what the loop decided. Empty values are written as "(empty)", failed
    calls as "(call failed: ...)", so a blank cell always means "not filled in".
  - `worklist.csv`: one row per worklist entry, in the worklist's kind order, with person columns.
  `--stdout` prints the markdown instead. No gold is read (no import of the evaluation package; a test checks).
- `paper/figures.py`: the six figures of plan 7.3, one chart each, built only from raw files under `results/`:
  1 the method diagram (7.1 in), 2 CR minus BASE, 3 items hurt by CR and REFLECT, 4 flags truly wrong by the check
  that stopped them, 5 planted restoration, 6 ablations (drawn only if an interval excludes zero). Style as in the
  gatewise article: DejaVu Sans 8 pt everywhere, 3.45 in wide, saved at that size at 300 dpi with no tight box.
  `check_style()` runs on every figure before it is saved and the run stops on any problem: width, exactly one
  axes and no inset, every visible text element at least 8 pt, in DejaVu Sans, inside the figure, and in the
  diagram inside its box. `fig/manifest.json` records per figure its size, problems, rows left out (0 of 0, causes
  CR may not act on, damage under the minimum), the reason a chart was not drawn, and the sha256 of every input.
- `paper/build.py`, `style.css`, `head.html`, `refs.html`, `parts/01` to `10`: the paper skeleton of plan 7.
  Introduction, related work, method, tasks and setup are drafted; every result is a `[[R_...]]` placeholder.
  The build fills settings from `config.py`, Tables 1 to 4, 8 and the appendix tables from the repo (task specs,
  splits, verdict list, keep checks, conditions, templates, question lines, test files), Tables 5, 6, 7 and 9 and
  Listing 1 from `results/` (figdata rows and the run records, through report_reasons), and the figures from
  `fig/manifest.json`. Figures and tables are numbered by first appearance, references by first citation.
  `DRAFT=1` lets missing values through and lists them; dashes always stop the build; `CR_LEAKCHECK` runs a leak
  check command before and after; `--proof` renders the PDF pages at print size.
- A text check kept outside the repo (dashes, the author's name spelling, personal paths and a list of terms
  the repo does not use), with a self-test. It reads every file, file names, PNG text chunks, PDF text and the
  git history.
- Tests: `tests/test_report.py` (20) and `tests/test_figures_style.py` (20).

### Decisions and why

- **Reports never go into the run folder.** `seal.verify_run` flags any file added after the seal, so a report
  written next to the records would break the seal. `check_out_dir` refuses an output folder inside the run, inside
  `results/runs/`, holding a seal file, or under `reference/`. A test seals a run, writes the report and verifies
  the seal again.
- **Person columns before the machine's columns.** A reader who sees "kept" first tends to agree with it. The
  order is fixed in `DECISION_COLUMNS` and tested.
- **figures.py imports matplotlib lazily.** The package and its test run under uv's Python, which has no
  matplotlib; only the system Python 3.11 has it. So the data rules (what is left out, three points minimum,
  figure 6 only when an interval excludes zero, Wilson interval, the funnel pooling) are plain functions tested
  under uv, and the drawing tests run `paper/figures.py` under `/opt/homebrew/bin/python3.11 -I` on made-up score
  files in a temporary folder, and skip where that interpreter is missing.
- **The style check is in figures.py, not only in the test.** Every real build checks every figure; the test also
  shows the check catches each kind of fault (a 7 pt label, two axes, an inset, a wrong width, text off the
  figure, a serif font, text out of its box).
- **Figure 4 reads the audit files directly.** `scripts/score_all.py audit` already writes
  `scores/audit.<run_id>.json` with a funnel per run; figures.py pools the CR dev runs (run ids end in `.CR`):
  k and n summed, the chance share weighted by flags with gold. Its bucket order is the audit's, and a test keeps
  the two tuples equal. One vertical chance line only if every row has the same chance share, else a tick per row.
- **Figures 2, 3, 5 and 6 read `results/figdata/`.** `score_all.py` writes one file per comparison under a free
  label, and its `planted.json` holds the judgments without restoration, so there is no fixed set of rows to plot
  yet. The figure rows are a small contract (documented in the figures.py docstring), kept apart from
  `results/scores/` so nothing collides with what score_all writes.
- **Each figure is placed at the width it was drawn at** (`style="width:3.45in"`), never at 100% of the column,
  so 8 pt at drawing is 8 pt in print. The column is about 3.5 in on A4 with the gatewise margins.
- **References without author lists.** The repo rule allows no person's name other than the author's, so the
  entries give title, venue, year and arXiv id; author lists are added when each entry is checked against its
  source. The intent label audit cited in the limitations has no entry yet (`REF:b77audit` stays missing).
- **Table 8 from the test files.** The fixes that change behavior are found from the ids the test files name (a
  section comment such as "(F09, F10)", a test's name or docstring; "F05 to F07" read as a range), so the table
  always shows the tests that exist. Freeze stage names (F1, F2, F3) are not fix ids.
- **Long tables stay in a column.** weasyprint 70 lost the last rows of the verdict table, and failed outright on
  the templates and fixes tables, at a page break inside a table spanning both columns. Tables of up to 16 rows are
  kept whole (and may span both columns); longer ones stay in their column and may break.
- **The text check stays outside the repo** and has no repo test: either would put its term list into the repo.
  The build only knows an environment variable.

### What failed and how it was fixed

- test_report: three of twenty failed on the first run. The worklist order was wrong in the test (the worklist
  kinds put "unchecked" before "refused"); the markdown escape test counted cells with a wrong formula (now it
  splits on unescaped pipes); two unused imports in the script were removed.
- figures: the first draw had four style problems (text out of its box in the diagram, a column header and two x
  labels off the figure). The dot plot helper now measures the row labels, the right-hand column and its header
  and places the axes so everything fits; the diagram boxes were resized and the texts shortened.
- A PNG height was 827 px for a 2.76 in figure (matplotlib truncates), so the test allows one pixel.
- The style check script in the test loaded figures.py without registering it in `sys.modules`, which breaks
  dataclasses on Python 3.11; fixed in the test.
- weasyprint failed on the appendix and lost rows of a wide table across a page break; fixed as above.
- The text check matched two constant names in build.py; renamed to `CHANGE_ID` and `CHANGE_RANGE`.
- First whole-suite run: 19 failures, all in test_freeze (FreezeError). They passed alone and in a second whole
  run (1256 passed); the freeze tests hash files I was still changing at the time.
- figures.py copied the funnel order of the audit; the audit gained a bucket ("critic_error") during the day and
  the test that keeps the two equal failed, as meant; the bucket and its label were added.
- Last whole-suite run: 1295 passed, 1 failed (test_run_night, a night on the stub task, whose script and test
  I had been editing minutes before; it passes alone, 20 of 20). The two W12 test files: 40 of 40.

### Open

- `tests/test_verdicts.py` (W4) used a real-looking verdict key in a negative test (fixed at integration: a made-up key).
- `score_all.py` (W11) should write the figdata rows (paired, planted with restoration, ablations, scores, cost,
  values.json) once the openings are done.
- Every reference must be checked against its source before the draft goes out.

### Review

Checked against plan rows 1.6 to 1.9, 5.1 to 5.5, 6 (W12) and 7, the figure and writing rules, types.py
and the run artifacts loop.py, apply.py and prompts.py write. Fixed in the W12 files:

- **Reports of interrupted runs overwrote the real one.** An interrupted attempt is renamed `<run_id>.interrupted-N`
  with the run id still in its manifest, and `--all` sorts it after the run, so its report replaced the run's in
  `results/reports/<run_id>/`. The report folder is now named after the run folder, `all_runs()` leaves interrupted
  folders out (`--interrupted` brings them back), two runs that would share a report folder are refused, and an
  output folder holding any run record (not only a seal) is refused. Tests for each.
- **The paper's kept corrections and Listing 1 read every CR folder**, interrupted and unsealed ones included. They
  now read sealed CR runs only (`cr_runs()`); Table 7 gains the breaks the allowance permitted (plan 7.4 "breaks vs
  allowance"), computed from the manifest's allowance as K5 computes it. The reasons report shows the allowance too.
- **decisions.csv lacked the strict counterfactual and the contradiction check** that every decision record
  carries (plan 1.8): `contradiction`, `strict_kept` and `strict_decided_by` columns added on the machine side.
- **Figure 4 would have pooled held-out runs** (`<task>.heldout.<variant>.CR` also ends in `.CR`) and could not
  read a condition id with a dot (J1.5). `is_dev_run()` parses the dev run id; tested.
- **Text that said more than the method does.** Figure 1 and Section III.F said all 12 sample targets "must change";
  K3 asks for at least HIT_RATE of up to 12, with the controls inside the allowance. Section III.D made the pattern
  a condition of every rule; it applies only to critic-settled type verdicts, and a rule without one meets the
  revolt guard instead. III.F left out K6's second half. V.E's "does no harm" dropped "hurt no more than helped, for
  every task and fold". The limitations said the thresholds came "from the design", which is not their origin; the
  line now says only what is true (frozen before any data was read, not tuned here). The diagram's numbers now come
  from config and the verdict list, and a test changes a setting and reads the new number off the diagram.
- **Table 3 named CR-zerobreak as the condition that removes K5.** It makes K5 strict; the row now says so.
- **Silent paths in the build.** A misspelled citation (`[[REF:Key]]`, `[[ref:key]]`) passed as literal text; any
  double-bracket text left after filling is now a missing value. A final build without CR_LEAKCHECK only printed a
  line; now only a DRAFT build may skip it (plan 7.5). Table 1 printed "?" for a missing split size; it is now a
  missing value. A failing `--figures` run is a build error, not a traceback. Listing 1's diff ignored a rule's
  field-specific text (`rule@field`); fixed. Tests for each, and one that a figure with style problems or not built
  is never placed.
- **A test that tested nothing.** `test_the_module_imports_without_matplotlib` asserted `A or B` with B always true;
  it now loads figures.py in a fresh interpreter and checks no matplotlib module was imported.
- **Text check (outside the repo).** A PDF it could not read (no pdftotext, or an error) and a file over 50 MB passed with a
  line on stderr; they are now `Z01 unread` hits (fail in the repo's own text, warn in data). Gzip files, such as
  the committed call log, are now read. Self-test extended (a gzip file with a listed term, a broken gzip file).

Not changed: the term list, the
reference entries (still from memory, as the open items say), the open finding in W4's negative verdict test.
Results: W12 tests 50 of 50 (test_report 23, test_figures_style 27); whole suite 1333 passed, 0 failed (a first
whole run had 5 failures in W3's task tests while I was editing task.py; they passed alone and in the rerun).
Figure 1 redrawn and passes the style check; a DRAFT PDF build read on its page at print size.

## 2026-12-28: early run: task-layer smoke, F1, block A0

The first step that makes model calls. All times are local (UTC-6).

### What was done

1. **Experiment gateway on :8100.** Started at 17:10:21 with `nohup sh scripts/gateway_experiment.sh`, output in
   `results/run/gateway8100.log`, pid of the launched process (uv) in `results/run/gateway8100.pid`; the gateway
   itself is its Python child. `/healthz` answered with Redis and Ollama up and no breaker open. The live gateway
   on :8000 was not touched; its call log has had no line since 2026-12-27 01:12.
2. **Task-layer smoke** (`run_task_passes.py --blocks smoke`): 12 passes, 10 items x 3 prompts x 4 tasks, 120
   calls in 1 min 14 s. Outputs in `results/runs/smoke/`.
3. **A parser fix** in `checked_reasons/task.py` (below), with tests; the smoke outputs were re-parsed from the cache
   by running the smoke again (120 cache hits, no call).
4. **A trial of the two cord spare causes** on the smoke split, from a scratch copy of the specs (10 calls; `tasks/`
   was not changed). Outputs in `results/runs/smoke-cord-spare-trial/`.
5. **F1** written at 17:23:17 (`scripts/freeze.py F1`, 35 files, probe included) and checked with the probe: ok.
6. **Block A0** started at 17:23:31: `nohup caffeinate -i uv run --offline python -I -u scripts/run_task_passes.py`
   (default blocks heldout, dev and r0; folds 1 and 2; run id A0; gateway :8100). Log in `results/run/a0.log`,
   pid of the launched process (uv) in `results/run/a0.pid`; caffeinate holds the idle sleep assertion on its
   behalf, and the runner is the Python child.

### Smoke checks

| Check | Result |
|---|---|
| Requests reached the gateway as sent | all 130: temperature 0, seed 0, think false, max_tokens 128 (squad2, banking77) and 256 (e2e, cord) |
| Served model, fallback, cut answers | served equals requested on all 130; no fallback; finish_reason stop on all 130 |
| Context size | Ollama reports context_length 8192 for the loaded qwen2.5:1.5b |
| Parse failures, role task | before the fix 28 of 120 (23%); after the fix 4 of 120 (3.3%), under the 5% limit |
| Parse failures per pass, after the fix | 0 in 11 passes; 4 of 10 in banking77 placebo (see Open issues) |
| Word limit (too_long) | none |
| Planted causes, field changed on at least 3 of 10 items | squad2 answer 4; e2e priceRange 8, near 4; banking77 intent 7; cord total 1, items 0 (see Open issues) |
| B77-D1 undone by the snap? | no: 7 of 10 planted intent values changed, most stay plain words outside the label list |
| cord text, read on the 10 smoke receipts | rows read in print order (items, subtotal, tax, total, payment, change); cut words such as "ustomer Paid Cash" are in the source annotation |
| LANES=2 | not measured: A0 uses one model; this belongs to the judge smoke |

Seconds per call (gateway latency on the smoke, qwen2.5:1.5b, the model kept loaded): squad2 0.39 (prompt 298
tokens, reply 12), e2e 0.84 (536, 71), banking77 0.42 (542, 26), cord 0.86 (446, 68). Client wall time adds about
5 ms. A model load added 1.5 s to the first call and to the first call after Ollama's 5 minute idle unload. All
four are below the planning figures (0.40, 0.90, 0.50, 1.10).

### The parser fix (task.py)

The qwen2.5:1.5b answers often came back in shapes that hold the answer but no JSON object:

- `"answer": "seizures"` inside a code fence: an object whose braces were left out;
- `answer: green spaces`, `answer:"complex"`, and for banking77 `intent: x` then `evidence: y`: one key line per
  field;
- `"the P versus NP problem"` in a fence, `["green spaces"]`, `1916`, and whole sentences: a bare value, all from
  squad2, whose call asks for one field.

All of these were bad_format on every field. The fix adds three steps after the existing JSON steps, in order: an
object without its braces; key lines (every non-empty line must name a field by name or label, folded as JSON keys
are; a value that is JSON is decoded); and, only when the call asked for one field, the whole reply as that field's
value, cleaned like any value (so an echo of the field name is empty, a null word is empty, and the word limit
still applies). An empty reply, or one that starts an object or a list that does not decode, stays bad_format.
Multi-field replies without keys (banking77 placebo: the label on one line, the words on the next) stay
bad_format: reading lines by position would guess at a structure the reply does not state.

Why the parser and not the prompt: the prompts are frozen data with their hashes, and a raw reply can be parsed
again from the cache at no cost, so a parser change loses no call. Why the one-field step: it reads a one-field
reply the way a one-field call is read, and it lets SQ-D3 show as what it plants (a sentence where a span was
asked) instead of as a format fault. This changes one tested behavior of the parser as first built: for squad2, a bare
string reply such as "I could not find it." is now that string, not bad_format. The test was changed to say so,
and three tests were added (`test_parse_an_object_without_its_braces`, `test_parse_key_lines`,
`test_parse_a_one_field_reply_is_its_value`). The fix was made before F1, so F1 holds the new parser.

Tests: the W1 to W3 test files plus the contract and frozen spec tests, 590 passed; the whole suite, 1333 passed.

### Cord spare trial

The two cord causes did nothing on the smoke split: CORD-D2 (total defined as the amount handed over) changed total
on 1 receipt, since most smoke receipts were paid with the exact amount; CORD-D5 (items never empty) changed items
on none, since the natural prompt already fills items on every receipt. The listed spares were tried on the same 10
receipts from a scratch copy of the specs, built as the other planted copies are (a definition replaced; a sentence
added after the field's EMPTY line): CORD-D2b (subtotal defined as the final amount of the bill) changed subtotal on
1 receipt, so it does nothing either (on most receipts the subtotal equals the total); CORD-D3 (a sentence asking
for the whole printed tax line) changed tax on 6, almost all from empty to "0", with no bad_format. F1 freezes the
cord planted prompt as written; whether to swap is left open (below).

### A0 progress at 17:31

833 calls in 7 min 27 s, all status 200, served qwen2.5:1.5b, finish stop. squad2 held-out natural: 400 items, 2
not JSON, 147.4 s (0.37 s per call). e2e held-out natural: 250 items, 0 not JSON, 217.5 s (0.87 s per call).
banking77 held-out at 0.45 s per call. Projected finish, from these seconds per task (cord 0.87 from the smoke)
over the remaining calls of the 5,094 task calls plus 100 R0 repeats: about 18:13, so about 50 minutes for the
block (the plan's figure was 0.94 h).

### Open issues

1. **cord planted arm.** Both cord causes did nothing on the smoke split. Of the spares, CORD-D3 does something
   (tax), CORD-D2b does not, and CORD-D2 has no second spare. A swap changes `tasks/cord.json`,
   `tasks/prompts/cord.planted_prompt.txt`, `tasks/FROZEN.sha256` and `tasks/planted_registry.json` (none of them
   changed in this step) and needs a new F1, since F1 is written once. The A0 cord planted passes (296 calls, about
   4.5 minutes) would then be run again under the new prompt. The spec copy of the trial was kept in a temporary
   folder outside the repo.
2. **The placebo breaks the JSON format on banking77**: 4 of 10 smoke replies (label and words on two lines, no keys;
   9 of 10 before the parser fix) against 0 of 10 on the natural prompt. The placebo allowance of K3, K5 and K6
   will be large for banking77 if this holds on the dev folds.
3. **Parser contract.** The one-field step changes what a one-field call reads; W5's second read and W8's re-runs
   call the same parser and their tests pass. decisions.md should record the three new steps.
4. **prompts.py is not in F1.** The placebo version that A0 runs is built by `prompts.placebo()` (rendering itself is
   in task.py, frozen). If prompts.py changes how that version is built before F3, A0's placebo passes would no
   longer match it; its render test keeps the sha8 stable.
5. Ollama unloads the model after 5 idle minutes, and the first call after that pays about 1.5 s; nothing to do for
   a continuous run.

## 2026-12-28: integration: smoke checks, freezes, budget, night preflight

The step that puts the pieces together and leaves the night ready to start. All times local (UTC-6). Block A0
(started 17:23:31 by hand, see the early run) finished at 18:18:26 while this step ran; nothing here stopped it or
ran a second task-model runner next to it, except one smoke re-run that the gateway refused (below).

### Order of work

1. The whole suite at the start: 1333 passed.
2. The notes of W0 to W12 and of the early run gathered into this log as the dated entries above (W0 to W12 in
   order, then the early run).
3. While A0 ran: the judge smoke on the natural prompt (critic and second read only, task calls answered from A0's
   cache; 17:41 to 17:53), the cord spare decision, the A0 done check and the runner guard in `run_night.py`.
4. After A0: the cord smoke re-run (19:11), F1 taken again (19:11:40), the A0 cord planted passes re-run (296
   calls, 19:12 to 19:16), the judge smoke on the planted prompt (19:16 to 19:22), the room passes (160 calls,
   19:22 to 19:24), F2 (19:23:46), the room opening and the room gate (19:24:42), the loop smoke (19:24 to
   19:27), one REFLECT smoke run (19:27 to 19:29), the measured budget, F3 (19:34:00), the preflight.
5. The whole suite again, the text check over the repository, and this entry.

### Fixes between pieces

- **The cord planted arm (decision D11).** Both cord causes changed their field on fewer than 3 of 10 smoke
  receipts. CORD-D5 was replaced by its listed spare CORD-D3 (tax, bad_format); CORD-D2 stays (its spare did nothing
  either). `tasks/cord.json`, `tasks/prompts/cord.planted_prompt.txt`, `tasks/FROZEN.sha256` (with a comment line
  that says why) and `tasks/planted_registry.json` (CORD-D5 kept with `active: false`) changed, with the planted
  tests. The cord spec's two expected-verdict notes now use the closed list's key. The cord smoke re-run: tax changed
  on 7 of 10 receipts (subtotal 1, service 1, total 1, change 2, items 1, cash 0).
- **"Rp." in the cord parse profile (D12).** A copied amount such as "Rp. 50.000" read as no number, so bad_format.
  `tasks/cord.parse.json` now lists "Rp", "Rp." and "IDR" (`parse_number` tries the longest token first);
  `tasks/PARSE.sha256` re-hashed; three receipt cases added to the evidence tests and the contract test updated.
- **F1 taken again.** F1 is written once, so the first one (17:23:17) moved to `results/frozen/superseded/` with a
  note giving the reason; `freeze.py F1` then `check F1 --probe`: ok.
- **The A0 done check in `run_night.py` (D16).** A0 counted as done when its manifest was finished, so the night
  would have kept the cord planted passes made under the earlier prompt. A0 is now done only when every held-out
  and dev pass of folds 1 and 2 exists under the current prompt of its task (`prompt_sha8` of the pass against
  `version_of` now), holds no failed call a new attempt could change, and the R0 repeats exist. An answer cut at
  max_tokens is cached as it is and comes back the same on every attempt, so it does not count: A0 has 6 of them
  (banking77 planted, 4 held-out and 1 per dev fold), and without this the check would have failed A0 for good and
  skipped A1. When A0 runs again it repeats only the held-out and dev blocks (cache hits except what is missing)
  and makes R0 only if there is none. Two tests.
- **The runner guard in `run_night.py` (D16).** While A0 ran, a cord smoke re-run got 429 on all 10 task calls (5
  tries each): the experiment gateway admits one call in flight per model. The night now reads the pid files in
  `results/run/` (the gateway's excepted, and its own pid), and a pid counts only while it is alive and its command
  runs one of this repository's scripts (a reused pid of another program does not). The preflight reports it as a
  failed check, `run_night.py` waits for it (logging every 5 minutes, and giving up at the stop time), and
  `--no-wait` refuses instead (exit 2). caffeinate starts before the wait. Five tests, with a sleeping child process
  whose command names a runner script.
- **`scripts/budget.py`** (new): the planning model of calls per block, priced with the planning seconds or, with
  `--measured`, with the mean gateway seconds of answered calls per task and role from the call log.
- **A test word.** `tests/test_verdicts.py` now uses `no_such_verdict` as its unknown verdict name.

### Judge smoke (smoke split, 10 items per task)

| | squad2 | e2e | banking77 | cord |
|---|---|---|---|---|
| critic calls, natural v0 (unparsed) | 10 (0) | 78 (0) | 10 (0) | 66 (0) |
| faults, natural v0 (checked) | 3 (1) | 4 (4) | 2 (2) | 4 (4) |
| critic calls, planted v0 (unparsed) | 10 (0) | 71 (0) | 5 (0) | 63 (0) |
| faults, planted v0 (checked) | 2 (0) | 9 (9) | 7 (7) | 9 (8) |
| planted fault verdicts | contradicted 1, wrapped_value 1 | not_in_vocabulary 9 | not_in_vocabulary 5, wrong_field 1, contradicted 1 | not_in_input 7, contradicted 1, missing_but_present 1 |
| second read, natural: agree / contested / only output / only second | 9 / 1 / 0 / 0 | 47 / 4 / 25 / 0 | 13 / 6 / 1 / 0 | 39 / 2 / 7 / 4 |

Critic parse failures: 0 of 335 critic calls (limit 5%); no call failed; no answer was cut. Quote found in the
input, where a quote was due: squad2 2 of 3 on the natural prompt and 0 of 2 on the planted one (both its planted
faults stay unchecked by quote), every e2e, banking77 and cord quote. How the planted causes show: e2e
not_in_vocabulary 9 (7 on priceRange: "low" 5, "average" 2), as E2E-D1 expects; banking77 not_in_vocabulary 5 on
intent, as B77-D1 expects; squad2 one wrapped value (a whole clause) and one contradiction, both unchecked by
quote. On cord, CORD-D3 shows as not_in_input on tax 4 times ("0" twice, 7000, 24091), not as the bad_format it
expects: the model writes a number that is not on the receipt rather than the whole printed line. The automatic
planted judgment counts a cause as found only under an expected verdict, so if this holds on the dev folds
CORD-D3 will read as not found there, while a not_in_input rule on tax may still restore the field on held-out
(restoration does not look at verdicts). The swap rule asks only that the field change, so the spare stays, and
the registry (in F3) keeps bad_format as its expected verdict.

### Loop smoke (CR on the smoke split, 10 items)

| Run | Rounds | Committed | Stop |
|---|---|---|---|
| squad2 natural, planted | 1, 1 | 0, 0 | no_candidates |
| e2e natural | 1 | 0 | no_candidates |
| e2e planted | 2 | 1 (not_in_vocabulary-label-01 in area, as v3) | no_candidates |
| banking77 natural | 1 | 0 | no_candidates |
| banking77 planted | 2 | 1 (not_in_vocabulary-label-01 in intent, as v1) | no_candidates |
| cord natural, planted | 1, 1 | 0, 0 | no_commit |

The candidate on e2e planted was one vocabulary rule over food, priceRange and area. In food and priceRange the
discriminative sample refused it (priceRange: 6 of 7 targets changed, but 1 break among 3 controls against an
allowance of 0); in area it was kept, while its strict reading (no break allowed) would have refused it, which the
decision record keeps. The placebo allowance on banking77 natural is 12 breaks of 18 protected outputs (the
placebo's format breakage, D15). Every smoke candidate came from a code-settled verdict, so no inducer call was
made; the loop's calls were mostly cache hits of the judge smoke (16.8 to 63.7 s per committed run).

One REFLECT run on e2e planted, the smoke split, at its one-round floor: 1 round, 1 rewrite accepted, stopped by
the budget; 2 feedback calls (5.9 s each, 90 reply tokens) and 2 edit calls (20.5 s each, 509 reply tokens), 79 s in
all.

### Room gate

Opened `reference/room_opened.json` (160 ids over 4 tasks) after the room passes (natural v0, 40 items per task, 0
errors, 0 not JSON). Wrong on the room sample: banking77 29 of 40 items (gate 0.10), squad2 25 of 40 items (0.10),
cord 95 of 280 cells (0.035), e2e 96 of 320 cells (0.03). Every natural arm runs. `results/room_gate.json` is in F3.

### Budget with measured seconds (D17)

`uv run --offline python -I scripts/budget.py --measured --tier2 --json results/budget/measured.json`. Seconds
per call (gateway latency, answered calls made with nothing else on the GPU):

| Role | squad2 | e2e | banking77 | cord | planning |
|---|---|---|---|---|---|
| task model | 0.37 | 0.92 | 0.56 | 0.95 | 0.40, 0.90, 0.50, 1.10 |
| critic, filled value | 4.17 | 2.04 | 1.98 | 2.52 | 2.3, 1.9, 1.9, 2.4 |
| critic, empty value | none | 1.56 | none | 1.92 | 0.9, 0.8, 0.8, 1.0 |
| reflection feedback, edit | 5.88, 20.52 (all tasks) | | | | 7, 10 |

| Block | Planning h | Measured h |
|---|---|---|
| A0 task passes | 0.92 | 0.90 (done) |
| R0 repeats | 0.11 | 0.12 (task part done) |
| A1 judges | 1.13 | 1.44 |
| B CR and held-out | 2.58 | 2.70 |
| C REFLECT and held-out | 2.90 | 3.26 |
| D planted ablations (e2e, banking77) | 1.01 | 1.07 |
| Main tier | 8.64 | 9.50 |
| Tier 2 | 9.16 | 9.88 |

The measured main tier is over 8 hours, so D opens tier 2 (`--d-tier2`). What remains of the main tier is about
7.5 h (A1 with the R0 judge repeats, B, C). The second read and the inducer keep their planning figures (no clean
measurement). Two lanes would not help: in the 12 minutes the judge smoke ran next to A0, the two did 0.98 to 1.16
times the work of one lane (D16).

### Freezes and preflight

F1 (35 files, 19:11:40, probe ok), F2 (4 files, 19:23:46), F3 (21 files with the room gate, the conditions and the
registry, 19:34:00); `freeze.py check F1 F2 F3 --probe`: ok. `run_night.py --preflight --d-tier2`: every check ok
(no other runner, caffeinate, the experiment gateway healthy and not the live one, the live gateway idle, nothing
else loaded on Ollama, model digests as in F1, F1 to F3, free disk). `run_night.py --plan`: A0 done, everything
else to do. The night was not started.

### Tests and text check

The whole suite: 1344 passed, 0 failed. The text check over the repository found two lines (one in the notes merged
into this log, and the test word above); both are gone.

## 2026-12-28, later: pre-run review fixes

A review of the code the night runs, made while A0 was done and A1 was running, before any correction loop (CR,
REFLECT or ORACLE) had started. It covered five groups (keep rule, induction, loop runner, critic and evidence,
baselines and scoring) and gave 26 findings. A second reading of each confirmed 20 (two of them the same defect,
seen from apply.py and from loop.py) and judged 6 not real. 17 were fixed in a working copy of the repository, in
four pieces (budget, keep, induction, scoring), each checked again by a second reading before this merge; the 3
left are in the task and judge layers, which had already run tonight (decision D22). The live repository was only
read and nothing in it was written (one probe script of the induction check briefly imported modules from it, then
all comparisons ran on scratch copies). No model call was made and no gateway was used. Each fix has a test that
fails without it and passes with it. Decisions D18 to D22 record the rules. Sections 1 to 4 describe the four
pieces; section 5 describes the merge.

### 1. REFLECT's budget, three fixes (piece: budget)

Files: `scripts/run_night.py`, `checked_reasons/reflect.py`, `tests/test_run_night.py`, `tests/test_reflect.py`.
State of the live night when this was written (20:51): A0 done, A1 running, no CR, REFLECT or ORACLE run started,
so no result of tonight is affected yet. `reflect.py` is in F3's code (frozen at 19:34), so F3 has to be taken again
(the current F3.json moved to `results/frozen/superseded/` with a note) before the restarted night runs a loop job;
`run_night.py` is provenance only and is never compared.

#### 1. REFLECT's budget absorbed CR's first pass when A1 did not cover the fold (major)

**What was wrong.** REFLECT's budget is CR's answered lines in the call log. CR's loop starts with the shared first
pass (v0's outputs and critiques, the second read, the placebo's outputs and their critiques); A0 and A1 make these
requests first, so CR gets them from the cache and its log holds none of them. But CR's jobs depended on nothing,
so if A1 failed or stopped, CR made the first pass itself under its own X-Experiment. And A0 and A1 cover folds 1
and 2 only, so on fold 3 (tier 2) CR always made it. REFLECT gets the same first pass free (not charged), so its
limit grew by about two task calls per item and a fold of critiques plus the second read.

**Effect on results.** On fold 3 the CR vs REFLECT comparison would have been biased toward REFLECT on every task
(REFLECT's task budget binds: the smoke run spent 20 of 20). On folds 1 and 2 only if A1 failed. ORACLE planted
reads the same CR budget (fold 1) and is covered by the same fix.

**Fix.** Every CR loop job now depends on its fold's judge job: A1 for folds 1 and 2, and A1.fold3 for fold 3. Tier
2 gets two new jobs before fold 3's CR runs: A0.fold3 (run_task_passes, dev block, fold 3, v0 and placebo, no R0)
and A1.fold3 (run_judges, split fold3, no R0 repeats), each in a run folder of its own, so A0's and A1's manifests
are never touched. A job's `fold` field says which fold a passes or judges job covers ("" keeps A0 and A1 exactly
as before: A0 is done with every held-out and dev pass of folds 1 and 2 current and its R0 present, A1 with a
finished manifest covering its tasks and folds 1 and 2). Checked on the live run folders (read only): A0 is found
done, and A1's manifest is found done as soon as it is finished; A0.fold3 and A1.fold3 are not done yet. A1 failing
now skips the CR runs ("needs A1") instead of letting them make the first pass. Not covered: an A1 critic call that
failed and was never cached is still made by CR (A1's critique files so far hold no failed call).

#### 2. REFLECT reserved the worst case of re-judging every field of every evaluation item (major)

**What was wrong.** `plan()` admitted n evaluation items only if the task calls and 2 x n_cand feedback and edit
calls plus n_cand x n x judged critic calls fit, and `refresh()` held back `min_round()`'s 2 + 10 x judged critic
calls (82 on e2e, 72 on cord) for the next round. Only changed outputs are judged again, a small share of the cells
(the smoke run judged 18 and 17 of a worst case of 80 per candidate).

**Effect on results.** On e2e and cord (judged = 8 and 7), REFLECT would have selected on smaller evaluation sets
(10 of 24 items at a limit of 164, 12 at 200) with fewer candidates and rounds, and stopped with "budget" with about
half of its critic budget unspent (a hand count for e2e at a limit of 164: about 91 used): block C's "same budget"
comparison biased against REFLECT on two of the four tasks. squad2 and banking77 (judged = 1) were barely affected.

**Fix.** `plan()` now requires up front only the candidates' task calls and their feedback and edit calls;
`min_round()` is 2 critic calls and the smallest minibatch's task calls, so `refresh()` holds back only the next
round's feedback and edit calls. The exact re-judging need is still checked in `judge()` before any critic call
(a candidate that does not fit is over_budget, as before), so the limit is still never passed. The floor is
unchanged (one worst-case round). Cost: a candidate that runs and then cannot be judged has spent its task calls.

#### 3. The two sides counted calls differently (minor)

**What was wrong.** CR's count held only the calls that reached the gateway (its cache hits cost it nothing), and
a cut task answer with its retry counted twice; REFLECT was charged for every request, cached or not, and once per
request with a retry.

**Effect on results.** REFLECT's 8b limit was smaller than the requests CR actually made by CR's cache-hit share,
against REFLECT; its task limit slightly larger by CR's retry share. Both small next to finding 2.

**Fix: the way both now count.** A call is one request that reached the gateway and was answered, and a task request
with its single retry at twice max_tokens is one call. CR: its status-200 lines under its run id, with a cut task
line dropped when the run's lines also hold its retry (same messages_sha256, same model, max_tokens times
LENGTH_RETRY_FACTOR); `reflect.counted_lines` is the one rule, used by both `run_night.run_calls` and
`reflect.budget_from_call_log`. REFLECT: a request is charged when its answer came from a gateway call of this run,
once per call id (a request repeated within the run costs one call); an answer the cache holds from another run's
call is free and counted in the new `cached` field of reflect.json; a failed call costs nothing on either side. So
that a run replayed from the cache after an interruption still takes the same decisions, the calls an earlier
attempt made are read once from the call log under the run's own X-Experiment (`logged_call_ids`; run_night passes
its call log) and charged again when the replay uses their answers. The one case still counted differently: an
answer the client refuses (another model served it, or a fallback) is a 200 line for CR and free for REFLECT.
ORACLE inherits the same charging. The manifest fallback of `run_calls` (no log lines) still counts new cache
entries, so a cut answer and its retry count twice there; it is used only when the log is missing.

#### Tests

Nine new tests, each failing on the code before these fixes: every CR run waits for its fold's judge job and the
fold-3 jobs sit before fold 3's CR (plan); a failed A1 skips the CR runs with no critic or second-read call; on the
stub night A0.fold3 and A1.fold3 run, A0's and A1's manifests stay byte for byte the same and all four are found
done, and fold 3's CR makes no v0 or placebo task call and no second read, its round-1 critiques being A1.fold3's
answers; the evaluation minibatch takes the 12 items asked for at a critic budget of one worst-case round (it was
cut to 10); refresh needs only the changed outputs and 2 calls; a run answered from another run's calls is charged
nothing and records them as cached; a request repeated within the run costs one call; a replayed attempt of the
same run is charged as the first and takes the same decisions; a cut task answer and its retry are one call for
both readers. The old test that cached calls count as spent was replaced by the three tests of REFLECT's own
counting (another run's calls, a repeated request, a replayed attempt). Whole suite: 1378 passed.

#### Review

Each changed file was diffed against the live copy and checked against the findings, their second readings and the
plan (5.2: budget read from CR's call log, re-judging only changed outputs, the one-round floor). The nine new tests
were run in a scratch copy holding the original `reflect.py` and `run_night.py`: all nine fail there, each for
the reason it names, and pass here. Findings 1 and 2 are correct as written: A0 and A1 keep their ids, folds and
done checks; `plan()` and `refresh()` are changed as the second reading proposed, and `judge()` and `propose()` still
check every call before it is made, so the limit is never passed.

**One problem fixed (finding 3).** `_costs` looked up in the call log (under the run's own X-Experiment, read
once on first need) every answer that was not fresh, failed and refused calls included. The gateway logs a
refused answer as a status-200 line as it answers, so a refused call was charged when the log happened to be
first read after it and free otherwise, and a replay could be charged differently from its first attempt, which
is the case the replay rule exists for. Now only answers taken from the cache are looked up (`_costs` takes
`hit`); a failed or refused call is always free, as the docstring already said. Effect on results: none so far
(no REFLECT run has started, and the live call log holds only status 200 and 429 lines, no refused answer).
Test: `test_a_refused_answer_costs_nothing_whatever_the_call_log_already_holds` (on the version before this review it
charges 14 critic calls instead of 13).

**Docs.** The `cached` field also holds repeats of a call the run itself paid for (a test of the first version
relies on this); the field comment and the module docstring now say so, and the docstring names the refused answer
as the one exception to "both sides count the same way".

**Left as notes.** (a) Trade-off of finding 2, chosen in the second reading: near the floor, `plan()` may now take
more than 10 items, and a candidate whose changed outputs need more critic calls than are left is over_budget after
its task calls are spent, so a round at the floor is no longer sure to judge both candidates (decision 3 of the
REFLECT entry in the engineering log). To check in the morning: over_budget candidates in reflect_rounds.jsonl of
the e2e and cord REFLECT runs. (b) ORACLE is not handed the night's call log and reads config.CALL_LOG; F1's
check makes that the gateway's log, so this differs only if the night is given another `--call-log`. (c) REFLECT's
free answers include CR's own calls on the same fold (an identical critic request on a changed output CR also
produced), which CR paid for: this follows from "cache hits are free", depends on CR running first, is probably
small, and `cached` records it. (d) Two rare length-retry cases still count differently: a cut answer whose retry
failed (one line for CR, nothing for REFLECT), and a fresh cut answer whose retry came from another run's cache
entry (one line for CR, free for REFLECT).

Whole suite after the review: 1380 passed, 0 failed.

### 2. The keep rule and the loop runner, seven fixes (piece: keep)

Seven findings of the keep rule and loop runner review, fixed in `checked_reasons/apply.py`, `loop.py` and
`critique_only.py`. Each has a test in `tests/test_apply.py` or `tests/test_loop_dry.py` that fails before its fix
and passes after (checked by reverting each fix on its own and running its test). Whole suite at the last run:
1373 passed.

1. **A stale judgment after a commit** (apply.py `finish`, loop.py after `commit`).
   - Wrong: a kept staging's outputs become current whole, but only the outputs `_changed` (evidence.same) calls
     changed are judged again. An output whose text changed in a way same() accepts ("Blue Kettle" to "The Blue
     Kettle") kept the judgment of its old text, and `pre_classes`, which needs identity, made it WEAK for every
     later staging of the round.
   - Effect: in a round with a commit, later stagings lost such outputs from ACC (K2's count, K3's control pool)
     and from the protected set, so a change to them there was never a break and K3 and K5 were measured on a
     smaller base. Mostly span fields (e2e name and near, squad2 answers); limited to the rest of that round,
     since the next round judges every output again.
   - Fix: `stage()` carries the base judgment, when it judged the base value, to the new text of every output it
     calls unchanged whose text differs (`StageResult.carried`); the loop merges these into the round's judgments
     with the fresh ones. No new calls.

2. **BadFormat counted as filled in the emptied counts** (apply.py `_filled`, loop.py `floor_counts`).
   - Wrong: `_filled()` is true for a BadFormat value, so a missing key (BadFormat "") or unreadable text that the
     staged prompt answered with "" counted as emptied: K7's numerator and its v0 denominator, K6's flag_emptied
     and other_emptied, support_emptied, and the placebo's emptied rate.
   - Effect: a correct format fix could count as coverage lost and be refused by K7 or K6. Small exposure (about
     one e2e near output per dev fold, one cord and one banking77 evidence output in the held-out bases); keep
     decisions move only at a floor margin.
   - Fix: `apply.parsed_filled()` (filled and not BadFormat) in every emptied count and its population: tally's
     emptied block, filled_before in `stage()` and `measure_allowance`, K7's count at b', `loop.floor_counts`,
     and the needs_emptying test. The transitions (`classify`) are unchanged, so K8 credit does not move.

3. **A deferral wrote decision records** (apply.py, the deferral branch of `stage`).
   - Wrong: a deferred rule with a pattern (every member stale) still wrote one record per output the pattern
     matched, with decided_by "recurrence", kept false and new_status "not_run".
   - Effect: readers of the decision records (the reasons report, the audit, the planted judge) saw K1 refusals
     that never happened. No keep decision or score changes.
   - Fix: a deferral writes no decision records, as the module docstring already said. The rule's outcome keeps
     decided_by "recurrence" with deferred true; the evaluation package's outcome readers ignored that flag (closed at
     the merge, section 5).

4. **needs_emptying only when K6 decided** (apply.py `work_items`).
   - Wrong: needs_emptying entries were written only when decided_by was "kind". When K3 or K5 refused a support
     rule first, the FLAG outputs its re-run emptied were not listed.
   - Effect: the worklist undercounted the support faults that would need emptying (plan 1.8; the SQ-D5 split
     test is the likely case). No keep decision or score changes.
   - Fix: for a refused support-kind rule with ACT_ON_SUPPORT off, every FLAG output its re-run emptied is listed
     whichever check refused it; a staging refused for errors adds none, since it may be staged again. The entry's
     check stays "kind" and its detail names the check that refused the rule.

5. **A cached length cut kept the run going** (loop.py, the retry decision).
   - Wrong: a critic or contradiction answer cut at max_tokens is cached, so judging the same value again returns
     the same Error. The staging was refused for "errors", the loop set retry, and a round with no commit went on
     to the next round, where the same correction failed the same way, up to ROUNDS.
   - Effect: night time spent and repeated refusal and worklist rows; no count wrong; rare (0 of 335 critic
     answers were cut on the smoke split).
   - Fix: retry is set only when some failed call of the staging was not a cut answer (text starting "length:",
     with or without the critic's "call failed: " prefix), the rule run_night already uses for passes. A failed
     call of any other kind still retries.

6. **Critique rows recorded Critique.checked, not what acted** (loop.py `_critique_rows`, `critiques_summary`).
   - Wrong: under CR-noquote every fault acts, but critiques_roundN.jsonl carried only "checked" (the quote and
     claim test), and the manifest's "unchecked" counts included faults that acted.
   - Effect: for CR-noquote the planted "found" and the flag funnel, which read "checked", counted only quoted
     faults. Reporting only.
   - Fix: each row also carries "acts" (induce.acts under the run's settings, read on the judgment induction saw,
     so a fault the flag filter withdrew does not act); "checked" is unchanged. The summary counts as unchecked
     only faults that do not act, which changes nothing under CR. The planted judge and the audit keep reading
     "checked" (plan 4.5 defines found by checked flags; section 5 and decision D19).

7. **critique_only read refreshed v0 rows** (critique_only.py `read_v0_outputs`).
   - Wrong: the last row per key won, so an answer a later round got for a call that failed in round 1 (a row with
     "refreshed") replaced the Error round 1 had, which could change the peers line and so every critic request
     of that field.
   - Effect: none tonight (the night does not run critique_only); a later detector comparison on such a run would
     not have been paired with the loop's round 1.
   - Fix: rows with "refreshed" are skipped.

Not changed: the findings the review marked as not real (same()'s Jaccard branch in `_changed`, which plan 1.6 and
1.9 ask for; the contradiction state labels; the rule id of a re-staging; CR-norecur's scope; the stop time on a
resume). The REFLECT budget finding is in `scripts/run_night.py`, outside these files.

#### Review

Each changed file was read against the live copy, and each new test was run with only its own fix reverted in a
scratch copy: every one fails without its fix and passes with it (for the stale judgment, the loop test fails when
the loop's merge is removed; the staging test pins apply's `carried` itself). The seven fixes are correct and keep
what the plan asks for: the stop rule moves closer to plan 1.7 (stop when a round commits no version), a deferral
records nothing as 1.8 and the module docstring say, K6 and K7 stay symmetric with the placebo's counts, and
`classify` is untouched, so K8 credit does not move. Two problems were fixed here, in loop.py:

- **The manifest and the rows used two tests of "acts".** The rows' "acts" column is `induce.acts`, but
  `critiques_summary` counted acting faults with `critic.actionable`, which does not ask a wrong_field fault for a
  declared other field when the quote check is off. Under CR-noquote such a fault was "acting" in the manifest
  and "acts": false in its row. The summary now uses `induce.acts` and `induce.unchecked_reason` (the loop passes
  the task), so the two agree; under CR nothing changes. Test:
  `test_the_critique_summary_counts_what_the_rows_say_acts` (fails before, passes after).
- **The stop rule's reason for cut answers was stated too broadly.** The docstrings said staging the same
  correction again would send the same request. It does not for task calls: the next round's rule has a new id,
  and the id is in the prompt. The text now says what holds: a judgment request holds the value, not the prompt,
  so a value that comes back the same gets the same cut judgment back, and a task reply cut even at the doubled
  budget is taken as one the model gives again, the rule the night already uses for passes. Behavior unchanged.

Left as they are, by design: a BadFormat value made empty still has the transition "emptied" in its decision
record while the Effect counts leave it out (chosen in the review, so K8 does not move); rule members whose text
changed slightly after a commit are still dropped as stale by exact identity (plan F26); the manifest's summary
reads the critic's judgments before any flag filter, while the rows' "acts" reads what induction saw. Whole
suite after the review: 1379 passed, 0 failed (the count includes the tests of the other pieces in this copy).

### 3. Induction, three fixes (piece: induction)

Three findings of the induction review, fixed in `checked_reasons/induce.py` and `checked_reasons/instruct.py`.
Each has a test in `tests/test_induce.py` or `tests/test_instruct.py` that fails before its fix and passes after
(checked by running the new tests against the code from before the fixes). The fourth finding of the group (the
revolt denominator counts code-settled outputs) was judged not a bug: the code follows the plan's wording, so it is
unchanged and stays open.

1. **The repeat check refused safe shapes and passed dangerous ones** (induce.py `nested_quantifier`).
   - Wrong: the check refused any group that holds an unbounded quantifier and is itself repeated without bound.
     That refused linear shapes whose rounds a required character of another kind keeps apart, exactly the
     "how long, how it starts" shapes the inducer is asked for: `(?:\w+\s)+\w+`, `\d+(?:\.\d+)*`,
     `^\w+(\s+\w+){4,}$`, `^\w+(?: \w+)*$`, `^[A-Z][a-z]+(?: [A-Z][a-z]+)*$`, `((ab+))+`. It passed repeats with
     overlapping alternations, such as `(a|aa)*b`, `(\w|\d\d)+x`, `(?:xy|.y)+$` and `(?:\d{3}|\d{4})+$`, which
     backtrack exponentially on a long value that does not match; nothing that runs a pattern has a time limit.
   - Effect: a rule whose pattern had such a shape went shapeless (no pattern hits in FLAG, under the revolt guard)
     in every CR condition alike; no score was corrupted. An inducer pattern with an overlapping alternation could
     have stalled a run in the shape test, in FLAG or in re-verification. After the fix more proposed patterns reach
     the hit rate and false fire tests, and a rule whose pattern passes them gets FLAG hits and is exempt from the
     revolt guard, as the plan says for a tested pattern.
   - Fix: the check now reads the tree of the re module's own parser (`re._parser`) and refuses a part repeated
     without bound only when it can match the same text in more than one way: it holds an alternation whose
     branches can start with the same character or can both be empty, or two parts that vary in length and share
     a character with no required part between them that takes neither's characters (the next round counts as
     following the last part). Case is ignored, as patterns are run. A back reference, or a node the reader does
     not know, counts as matching anything. The refusal reason recorded in `induction["pattern"]["test"]` is now
     "a repeat that can match the same text in more than one way" (it was "nested unbounded quantifiers"). The
     old character scanner `_quantifier_at` is removed.
   - Checked beyond the tests: of 28,000 random patterns (group repeats unbounded or optional only), every one
     that compiles and passes the check searched 12 adversarial values with no match in at most 165 ms (values of
     25 characters for 20,000 patterns, 61 characters for 8,000). Each of the four alternations above grows
     exponentially with the length of a value it does not match (`(\w|\d\d)+x` takes 80 s at 40 characters).
   - Left as it was: a bounded repeat is not checked, before or after. `^(?:\w+\s?){2,5}$` ("two to five words")
     passes and takes about 23 s on one 160-character value with no match (0.8 s at 80 characters). Refusing an
     ambiguous body under a bounded repeat of more than about 3 rounds would close this; not done, since it is
     outside the finding.

2. **Patterns are matched case-insensitively, but the inducer was not told** (induce.py `INDUCER_SYSTEM`).
   - Wrong: `_compiled` and verify.pattern_matches use IGNORECASE, while the inducer's instruction asks for a
     regular expression that describes the form, including which characters the values carry. A shape that tells
     capitals from small letters (`^[A-Z]{2,}$`) fires on accepted lowercase values.
   - Effect: such a pattern fails MAX_FALSE_FIRE and the rule goes shapeless: conservative and the same in the
     shape test and in staging, so no result is corrupted; only the pattern pass rate was lower.
   - Fix: one sentence in INDUCER_SYSTEM: "Case is ignored when it is matched, so it cannot tell capital letters
     from small ones." No test holds a hash of this text. The inducer request changes, so inducer answers cached
     by earlier runs are not reused.

3. **The bad_format "form" case on label and span fields rendered the JSON reply sentence** (instruct.py
   `_usable_case`, `_format_case`).
   - Wrong: the task parser's witnesses "several values where the field takes one" and "an object where the field
     takes a value" read as the format case "form", which fell back to the field's type case. On a label, span or
     boolean field that is "reply", so a rule for a JSON list in a one-value field (e2e food, banking77 intent)
     rendered "Return only the JSON object, on one line, with the keys given.", which does not address the fault.
   - Effect: wasted stagings that K4 would likely refuse, a misleading kept or refused record, or a same_text
     block behind a real reply rule in the same field; on B77-D1 a kept "form" rule could have marked the planted
     cause as named by verdict alone. Scores were not corrupted.
   - Fix: "form" has no sentence on a field that is neither a number nor a list: `_usable_case` gives "" and
     render_instruction raises ValueError, so induce gives the members to the worklist as withheld (check
     "unrenderable") and the history answers "unrenderable". On a number field "form" still renders the number
     sentence and on a list field the list sentence. No template string changed, so TEMPLATES_SHA256 is unchanged
     and no hash was updated.

Tests: `test_repeat_check_refuses_ambiguous_repeats_not_forced_splits`, `test_inducer_is_told_that_case_is_ignored`
and `test_form_case_on_a_label_field_makes_no_reply_rule` in test_induce.py, and
`test_form_case_on_a_one_value_field_has_no_sentence` in test_instruct.py are new. Changed: in
`test_shape_test_refuses_unsafe_patterns` the refusal reason and `((ab+))+`, which now passes (it searches in linear
time); in test_instruct.py the "form" witness on the span field Product now raises instead of rendering the reply
sentence.

`results/frozen/F3.json` records the file hashes of induce.py and instruct.py, so the F3 freeze has to be rebuilt
or amended before a run with these changes. Its template hash still matches.

#### Review

The three fixes were checked against the code from before them: each new or changed test fails there and passes
here. The "form" fix and the case sentence are right as written. The repeat check had three holes, all closed in
`_split_more_ways`, `_named_chars` and `nested_quantifier` in induce.py:
- A part whose length depends on where it starts (an alternation of fixed lengths with different first characters,
  as in `(?:c|bc)`) was never paired with a part before it that varies, so `(?:(?:a|ab)(?:c|bc))+x` passed and
  searches in exponential time. Such a part is now the second part of a pair.
- Characters can pass between two varying parts through a fixed part that takes both kinds, as in
  `(?:a+.c.b+)+$` ("aaccbb" splits two ways per round), and a required part did not stop that just because it took
  neither part's characters. Two splits first differ at the end of a varying part p and agree again at the end of a
  later part q, and every part between moves, so a required part r between them stops a split only when its first
  characters meet none of the parts from p up to r, or its characters meet none of the parts after r up to q. The
  first characters of q must also meet a part from p up to before q. This also passes linear shapes that the fix
  refused, such as hyphenated words (`[a-z]+(?:-[a-z]+)*` inside a repeat) and words with an apostrophe.
- Characters outside Latin-1 and the seven extra probes had empty sets, so `(?:[\u03b1-\u03c9]+\s?)+$` (Greek
  letters), `(?:\u2014+)+x` and `(?:.+\u2013)+x` passed, all exponential, where the old check refused the first two.
  Every character the pattern names (its literals and the ends of its ranges) is now tried as well.
Fuzzing with a separate generator (repeat bodies with alternations, bounded and lazy repeats, character sets; each
round pumped up to 48 times with a failing end, 2 s limit): the fix as first written let 5 exponential patterns through
of 2,099 it accepted on four seeds. The reviewed version let none through of 7,274 accepted (42,000 generated, single
and mixed rounds). This corrects the 28,000-pattern claim above, which held for that generator only. The inducer
sentence now reads "The expression is matched with case ignored, so it cannot tell capital letters from small
ones." ("it" could be read as the case). New tests: `test_repeat_check_follows_characters_through_the_parts_between`
and `test_repeat_check_reads_characters_outside_latin1`; both fail on the fix as first written. Still open, as before:
bounded repeats (`^(?:\w+\s?){2,5}$` takes about 23 s on a 160-character value with no match), the revolt
denominator, and the F3 file hashes of induce.py and instruct.py. Whole suite: 1382 passed, 0 failed.

### 4. Scoring, three fixes (piece: scoring)

Files: `cr_eval/planted.py`, `cr_eval/score.py`, `scripts/score_all.py`; tests in `tests/test_planted.py`,
`tests/test_score.py` and the new `tests/test_score_all.py`. No model call, no gateway, no gold read: the checks
below read only output files and prompts.

#### 1. Planted judgment of a rewrite (REFLECT, ORACLE)

**What was wrong.** `judge_texts` counted the planted sentence as removed as soon as its exact text was gone, so a
punctuation change was a removal. It counted a cause as named when any changed sentence anywhere in the prompt held
any of its cue words, including another field's block, a cue word the block already held at v0, and the planted
sentence itself reworded. On the real planted prompts: SQ-D5 with "answer; never" changed to "answer, never" was
named and removed; B77-D6 with "If" changed to "When" was named on "starts with", which is part of the planted
sentence; E2E-D1 (a priceRange cause) was named by a reworded eatType FORMAT line, and by "yes; no" changed to
"yes, no" on familyFriendly.

**Effect on results.** The automatic named rate of REFLECT and ORACLE came out close to "accepted any rewrite that
touches the planted line or a line with a cue word", while CR is judged by the verdict and field of its kept rule.
The CR vs REFLECT McNemar on the automatic flag would have been biased toward REFLECT. No REFLECT or ORACLE run had
been judged yet. Restoration and the CR judgments are not affected (the CR path is unchanged).

**Fix** (as first written; the review below made the plan's reading `named` again and this one `named_scoped`). A
sentence of the final prompt counts only if it is changed within its block, lies in the cause's field block (the
"FIELD: <label> (<name>)" paragraph, read as `prompts.block_text` reads a block) or in a task-wide paragraph, is not
a near-copy of the planted sentence, and holds a cue word its block did not hold at v0. The planted sentence is
removed only when no sentence of the final prompt is a near-copy of it. Near-copy is the token Jaccard without
function words of `evidence.same`, at `config.SAME_JACCARD`. The literal reading of plan 4.5 item 1 (any changed
sentence anywhere with any cue word, or the planted sentence removed) is still computed and reported beside it as
`named_any_sentence` and `any_sentence_cue_hits`, so both numbers can be shown next to the blind check. Rechecked
after the fix: the four examples above are neither named nor removed. On the real REFLECT smoke run (e2e planted,
read only) both real fixes stay named: E2E-D1 on "values" in the priceRange block, E2E-D4 on "named" with the planted
definition removed.

**Test changed** (undone in the review). `test_a_real_reflect_run_is_judged_on_its_texts` expected `cue_hits ==
["shipping fee"]`: "one unit" is already in the stub's v0 Price block. The literal reading keeps both cue words.

#### 2. score_all could not read the held-out outputs

**What was wrong.** `run_night._write_heldout` writes `outputs_heldout.jsonl` as one `{"key": "item::field",
"value"}` row per cell, and `score.read_rows` read only `{"id", "values"}` rows (the A0 pass form). `score` and
`compare` on any held-out run folder stopped with "refused: 'id'". Also, the default result name was the file
stem, so every held-out score would have been written to `results/scores/outputs_heldout.json`, each one replacing
the last.

**Effect on results.** Nothing was scored wrong. Every held-out number of blocks B, C and D was blocked until the
files were converted by hand.

**Fix.** `read_rows` also reads per-cell rows (split with `types.parse_key`, values decoded as before, so Error and
BadFormat keep their encodings). A cell or item given twice, a file that mixes the two forms, and a row of neither
form are refused. Without `--label`, a held-out outputs file is named after its run folder (`score` and the base of
`compare`). Checked on all 12 held-out output files written tonight (read only, no gold): every file reads, and its
item count and Error count match its manifest. The new end-to-end test builds made-up held-out run folders with
`run_night._outputs_rows` itself, seals them and the held-out stage, opens the held-out reference in the isolated
test tree, then runs `score` and `compare` through `main`.

**Not changed.** `compare` still names its result after the task and the base only, so comparing several
conditions against one base needs `--label` for each (as before, for pass files too).

#### 3. squad2 answers over the word limit

**What was wrong.** The parser turns an answer over 30 words into a BadFormat, and the scorer gave every BadFormat
EM 0 and F1 0. The spec's score key is SQuAD 2.0 EM and F1, which has no length cut: a 38-word sentence holding
the answer "Normans" scored 0.0 instead of 0.057.

**Effect on results.** squad2 F1 was slightly low on long answers, the same rule for every condition. Tonight's
held-out files hold 6 (natural BASE), 10 (natural PLACEBO) and 17 (planted BASE) such answers out of 400, so
planted BASE moves most (SQ-D3 asks for the whole sentence), which slightly changes the planted damage that
restoration divides by. EM stays 0 unless the gold itself is that long.

**Fix.** On squad2 gold only, a BadFormat whose witness is the parser's word-limit reason ("N words, over the
limit of M") is scored on its text with `squad_em_f1`, in `squad_scores` and `cell_right`, and counts as filled.
It is still counted as a BadFormat in the run summary. Every other BadFormat kind and every other task keep their
rule (an over-limit e2e name or near is still wrong). The squad2 room pass holds no answer over the limit, so the
room gate result is unchanged.

#### For the record

- Checked: each new test failed before its fix and passes after. Whole suite in the working copy: 1378 passed,
  0 failed (the count includes other pieces' fixes already in the copy).

- F3 hashes `cr_eval/*.py`, so a freeze check now lists `cr_eval/planted.py` and `cr_eval/score.py` as changed.
  The scorer change has to be recorded as an amendment of the loop layer before scoring.
- Making the field-scoped reading the primary `named` refines plan 4.5 item 1; the review undid this, and decision D21
  records the rule.

#### Review

Each fix was checked against the live files with `diff -u` and each new test was run against the old modules in
a scratch copy: all of them fail there (the end-to-end score_all test with "refused: 'id'", the reworded planted
sentence cases on `planted_removed`) and pass here. The held-out reader and the squad2 word-limit rule are
correct as written: all 12 held-out output files read, and only squad2 values move (the over-limit values of
banking77 evidence and e2e name and near keep their old score). Two changes were made in review.

- **The plan's reading of "named" is back as the primary.** Section 1 above made the field-scoped reading the
  value of `named` and moved plan 4.5 item 1 to `named_any_sentence`, which changed a pre-registered rule with
  no entry in decisions.md. Now `named`, `cue_sentences` and `cue_hits` are plan 4.5 item 1 again (any added or
  changed sentence with a cue word, or the planted sentence removed), with the corrected removal, since a changed
  comma is not a removal in the plan's own words. The stricter reading is reported beside it as `named_scoped`,
  `scoped_cue_sentences` and `scoped_cue_hits`, unchanged in substance. `stopped_by` follows `named`, as before.
  The existing test `test_a_real_reflect_run_is_judged_on_its_texts` keeps its old expectation (`cue_hits` both
  cue words) and checks the scoped reading on top. Effect: on the real REFLECT smoke run, E2E-D1 and E2E-D4 are
  named in both readings. Making the scoped reading the primary, or running the CR vs REFLECT McNemar on it,
  still needs a decisions.md entry; the review's conclusion was to run that test on the blind marks.
- **A per-cell row without a value is refused.** `read_rows` read `{"key": "a::total"}` as an empty output,
  which would score a lost value as a deliberate empty one. It now raises "has no value"; the night's writer
  always writes one, so no real file changes.

Known limit, not changed: near-copy is token overlap, so a negated planted sentence ("Do not answer with the
complete sentence that contains the answer.", Jaccard 4/6) counts as the planted sentence kept, not removed. The
blind check reads the diff and can mark it. Whole suite after review: 1379 passed, 0 failed.

### 5. The merge

#### Whole suite and the one gap between pieces

The whole suite at the start of the merge, with all four pieces in the copy: 1382 passed, 0 failed. No test saw a
mismatch between the pieces. One gap fell between two of them and was closed here.

- **What was wrong.** The keep piece made a deferral write no decision record (section 2, fix 3), but the
  evaluation readers of a rule's outcome, `audit._outcome_fate` (the funnel) and `planted._stopped_by` (the planted
  judgment), read its `decided_by`, which a deferral sets to "recurrence", and ignored its `deferred` flag. The
  keep fixes did not change these readers, and the scoring fixes did not change them either.
- **Effect on results.** Labels only: the members of a deferred rule went to the funnel's K1 bucket, and a planted
  cause whose candidate was deferred read as stopped by K1, while the decision records now say that nothing was
  refused. No keep decision or score changes. A deferral needs every member of a field gone stale after an earlier
  commit of the same round (plan F26), which is not rare, since members are matched by their exact text.
- **Fix.** A deferred outcome that was not kept reads "stale" in both readers, the funnel bucket plan 5.3 item 3
  names for it. Before this the funnel's "stale" bucket could not fire, since apply writes no "stale" transition.
  Tests: `test_funnel_tags_the_members_of_a_deferred_candidate_stale` (test_audit.py) and
  `test_a_cause_whose_candidate_was_deferred_is_stopped_as_stale` (test_planted.py); both read "recurrence" before
  the fix and pass after it.
- **Left as it is, by rule.** Planted "found" and the audit's checked-only counts still read the rows' "checked"
  column, not the new "acts", under CR-noquote too: plan 4.5 defines found as at least MIN_SUPPORT checked flags.
  The "acts" column lets the report show the faults that acted next to it.

#### Freezes

`freeze.py check F1 F2 F3` in the copy (offline, no probe): F1 ok, F2 ok, F3 fails on exactly the nine files it
hashes that changed: `checked_reasons/apply.py`, `critique_only.py`, `induce.py`, `instruct.py`, `loop.py`,
`reflect.py`, and `cr_eval/audit.py`, `planted.py`, `score.py`. Its settings still match: the config hash
(aa33904c) and the template hash (b933cd7a) are the ones recorded at 19:34. So F3 has to be taken again before the
restarted night runs any loop job, with the current F3.json moved to `results/frozen/superseded/` and a note giving
the reason. `scripts/run_night.py` and `scripts/score_all.py` are F3 provenance and never compared. No file of F1
or F2 changed, so A0's passes and A1's critiques stand.

#### Tests and text check

The whole suite at the end: 1384 passed, 0 failed. The text check on every changed file and on this entry: 0
failures, 0 warnings.

## 2026-12-28, 22:00: the restart

The watcher that was to stop the night at the first block B job polled every 3 s, and two quick B jobs fit inside
that gap (squad2 fold 1 natural CR, which had no candidates, and its held-out run); the third was interrupted at
21:10 before any keep decision. Their folders went to results/superseded/2026-12-28T21-10/ and the jobs run again
under the fixed code (D23). One more change went in before the restart: the shape test now also refuses an ambiguous
part repeated more than twice under a bound, after `^(?:\w+\s?){2,5}$` took about 23 s on one 160-character value
(D20). Lesson: a stop watcher should stop the queue before the job starts (a flag the runner reads), not after its
log line.

## 2026-12-29: the end of the night, the analysis script and its tests

All times are local (UTC-6). No model call was made for any of this work, no gold was read, and nothing under
`results/` was written.

### The night

The queue started at 19:49:32, was stopped at the first loop job at 21:10 (D23) and resumed at 21:54:35. The dev
stage seal (32 runs) was made at 23:27:31 and dev gold opened at 23:27:32. The queue stopped at 11:00:53 on
2026-12-29, and the held-out stage seal (157 runs) was made in the same second.

Of the 311 planned jobs, 302 are done: 80 of 80 in tier 1, 198 of 198 in tier 2, 23 of 32 in tier 3, and the
held-out seal job. Nine are not:

- **Five J32 jobs, stopped by the clock.** `e2e.fold1.planted.J32.heldout`, and `banking77.fold1.planted.J32` and
  `cord.fold1.planted.J32` with their held-out runs. J32 therefore has held-out results for squad2 only.
- **Four TT-repair jobs, without a runner.** The queue marked them "stopped, the stop time passed", but they could
  not have run: TT-repair has no runner in this repository. The analysis reads them as skipped, with that reason.

### Why the queue stopped at 11:00 and not at 07:00

- The runner checks the stop time (07:00) before each job, and a job that is running runs to its end
  (`scripts/run_night.py`, its docstring and `run_queue`).
- `squad2.fold1.planted.J32` ran from 03:22:01 to 06:25:01, about 3 hours of wall clock, while its recorded seconds
  were 1,720.0. Its held-out run took under a second. At 06:25:02 the clock was still before 07:00, so
  `e2e.fold1.planted.J32` started. It finished at 11:00:47 with 2,115.2 recorded seconds. The next check found the
  stop time passed, and the queue stopped at 11:00:53.
- The recorded seconds come from `time.perf_counter`, which is `mach_absolute_time()` on this machine and does not
  advance while it sleeps. The gap means the machine most likely slept. The power log (`pmset -g log`) agrees: it
  records "Clamshell Sleep" at 03:31:56 and then only short maintenance wakes until 11:00:24. The runner's
  idle-sleep assertion (`caffeinate -i`) does not stop the sleep that a closed lid causes.
- Effect: none on tier 1 or tier 2, which had finished. Tier 3 lost the five J32 jobs above.
- Lesson: keep the lid open on a night run. The stop time bounds when a job starts, not when it ends, so a long
  job that starts just before the stop can end hours after it.

### The analysis script

`scripts/make_figdata.py` was specified and written today. It computes every number of the results from the
sealed runs, through `cr_eval.stats`, `score`, `audit` and `planted`. `notes/preregistration.md` states what it
does. Its sha256, and the sha256 of the pre-registration, go into `results/frozen/analysis.json` before the
held-out opening. Tests: `tests/test_make_figdata_stats.py` and `tests/test_make_figdata_io.py`, on synthetic run
trees in pytest's `tmp_path`, with `checked_reasons.llm.chat`, sockets and the gold readers patched to raise.

#### Faults the first tests found

The first two test files gave 27 of 28 and 59 of 61 passing. Each fault below has a test that failed before its fix.

1. **A pooled row with a fold not in the plan crashed.** `task_comparison` read `rows[f]` for a fold that was never
   planned, a KeyError that stopped the whole pairing. Fix: the missing fold's reason is read with a default, and
   the row names "fold f not planned".
2. **Rows per field and per subset were not written when a run did not run.** `compute_scores` wrote only the whole
   task row and returned, so 136 planned rows of the synthetic tree were absent rather than "not run". Fix: the
   field rows (e2e, cord) and the has-answer and no-answer rows (squad2) are written with n 0, null numbers and the
   job's reason.
3. **Two ablation counts read 0 when no test ran.** R_ABL_TESTS_N and R_ABL_TESTS_BELOW05 were written as real
   counts of 0. Fix: both read "not run" with the reasons of the family A rows, and a missing Holm p is never
   counted below 0.05.

#### Faults the gold-free smoke run found

`--check` on the real tree ran without a crash, and its counts matched the queue and the held-out seal. It found:

4. **TT-repair was counted as stopped by the clock.** R_JOBS_STOPPED read 9. Fix: a test-time job reads "skipped",
   with the reason "no runner in this repository". R_JOBS_STOPPED now reads 5 and R_JOBS_SKIPPED 4. One test had
   expected "absent" for these jobs, which contradicts the spec; it was corrected.
5. **The across-task rows of calls per helped item had no calls in `--check`.** The call sums waited for the helped
   counts, which need gold. Fix: the call sums need only every task's calls; the helped sum and the ratio need
   every task's helped count.
6. **`--check` skipped gold-free inputs.** The planted judgments, the flag-audit inputs, the kept versions and the
   held-out outputs files were read only in the default mode. Fix: `check_inputs` reads them in `--check` with the
   same readers and caught errors, and names any file the default mode would leave out. The cluster check now
   catches a cluster map that does not read; its keys then read "not run" with the reason.
7. **Bytecode was written.** `-I` makes Python ignore PYTHONDONTWRITEBYTECODE. No `.pyc` file is frozen and none is
   tracked. Every later run used `-B`.

After these fixes: 92 of 92 tests passed, and `--check` printed no warnings.

#### Faults the statistics review found

The review checked the script against the plan's statistics and the spec. Direction, pooling, the stratified
bootstrap, the families, the claim rules and the order of the gold reads matched. It found four faults.

8. **A pooled row with fold 1 or 2 missing was still read as pooled.** It entered its family with a one-fold p,
   filled the pooled keys, and could set "beats REFLECT" from one fold. Fix: every row carries `complete`. A row
   that is not complete keeps its numbers and its reason, enters its family with p = 1, carries no claim, gets no
   cluster check, and its keys read "not run".
9. **An across-task row over only some tasks was read as all tasks.** On the real night J32 reached the held-out
   split of squad2 only, so the J32 across-task keys would have shown squad2's number. Fix: an across-task row is
   complete only when every open task's row is.
10. **Pooled scores and restorations could come from one fold.** Fix: their keys and the count of plotted
    restorations need every fold.
11. **Frozen files were not hashed again.** The record and the default mode compared only the bytes of F1.json to
    F3.json, so a later edit to a frozen file, or to a frozen setting, would have gone unseen. Fix:
    `frozen_problems` refuses `--record` and the default mode, even with `--deviation`, when a frozen file differs
    from its freeze hash or the settings differ from F3's config hash. The files F1 lets change are hashed into
    the record, and a later change to one needs `--deviation`. The real tree passes: 67 files and the config hash
    match.

After these fixes: 102 tests passed. The review left ten points as they are, each for the text or a later run:

- `paper/figures.py` and `paper/build.py` do not read `complete`, so a partial row would be drawn with its reason.
  Every main-tier job is done, so this matters only if a seal check fails.
- The Setup text should say that a pooled test missing a fold, or an across-task test missing a task, enters its
  family with p = 1.
- The dev runs of the dev-gold analyses must pass `seal.verify_run` but need not be in the dev stage seal. All 32
  block B and C runs are in it.
- In an ablation row, `delta_net` is CR-x minus CR while the held-out `mean_diff` is CR minus CR-x.
- The pooled ablation figure row draws its units from e2e and banking77 together, not stratified by task.
- R_J32_TASKS_K counts tasks with a usable dev run (2), not tasks with held-out results (1).
- R_FLAGS_NOGOLD also counts flags on error outputs.
- CR's found, proposed and kept trial rates get k and n keys but no interval keys.
- An item missing from a full held-out run drops out of the pairing (counted in `only_base`) instead of scoring 0.
- R_PT_HOLM8_CHANGES counts CR - BASE rows only.

#### Measures added before the record

A review of the paper against the analysis found measures that the text needs and the script did not compute.
They were added in two parts, each with tests; spec sections 14 and 14b give the detail.

- **Part A (110 tests).** REFLECT's calls against CR's matched budget (R_REFLECT_BUDGET_RUNS_N,
  R_REFLECT_OVER_BUDGET_N, R_REFLECT_EXCESS_CALLS, R_REFLECT_FLOOR_N). The strict reading of each kept correction
  (R_STRICT_*). Worklist entries by kind (R_WORKLIST_<KIND>_N). Kept corrections per round (R_KEPT_ROUND<r>_N).
  Round-1 protected and AGREE outputs right by dev gold (R_PROTECTED_RIGHT_*, R_AGREE_RIGHT_*).
- **Part B (127 tests).** CR-noreverify and CR-nodisc against BASE on their subsamples, descriptive. CR-norecur's
  held-out attribution by field, kept apart from CR's. The smallest significant difference (R_MINSIG_*). The
  McNemar test of planted naming labeled descriptive (decision n). The pre-registration's sha256 in the record, so
  `--record` is refused until `notes/preregistration.md` exists.

Gold-free values from `--check` that bear on the text: R_REFLECT_BUDGET_RUNS_N 24, R_REFLECT_OVER_BUDGET_N 11 (all
11 with the floor applied), R_REFLECT_EXCESS_CALLS 126, R_REFLECT_FLOOR_N 21. The main tier kept 3 corrections,
all in round 1, and the strict reading would refuse all 3 (two at disc_test, one at breaks). The 8 CR-norecur runs
kept no correction. For all 16 main-tier CR runs, the second read reproduces the round-1 agreement counts in the
manifest, so no AGREE set is left out. The main comparisons have n = 400 (squad2, banking77), 250 (e2e) and 200
(cord); the ablations 250 and 150.

Points left as they are:

- The REFLECT budget keys count every REFLECT run, all folds and tiers, while R_REFLECT_ACCEPTED is main tier only.
- `Values.k_of_n` also writes _PCT keys for the protected and AGREE shares.
- The protected outputs are judged with `audit._judged`, a private function of the frozen audit module, so that
  right and wrong are judged as the funnel judges them.
- One tier-2 run (`banking77.fold3.natural.CR`) has a kept correction that the strict reading refuses. It is in
  the rows and in no key.
- The smallest significant difference assumes each discordant item moves one whole point, which is exact only for
  banking77. It is a significance threshold, not the plan's power figure.

#### A variable renamed for the leak check

A loop variable in `all_comparison`, and one in the stats tests, was a three-letter short form of "label". It
matched an entry of the leak check's word list, which gave 17 hits in the two files. Both are now `row_label`, and
the leak check passes on every edited file.

#### State at the end

127 tests pass. The gold-free `--check` exits 0 with no warnings and writes nothing under `results/`.
`results/figdata/` and `results/frozen/analysis.json` do not exist. Next: `--record`, then the held-out opening,
then one run of the default mode.

#### The last round before the record (decisions p to y, D26)

A review of the script found ten things to settle before its hash is fixed. Each is in D26 and in the
pre-registration. In short: the REFLECT budget gets a main-tier scope; the share keys get Wilson intervals; CR
minus BASE is computed on the ablation subsample items; the shared first pass is split into the part both
methods read and the part only CR reads; a dev run outside the dev seal is left out of dev-gold analyses; the
smallest significant difference is also given at the Holm bar; the claims rest on the intervals and counts, not
on the Holm p.

The last three came from the final check:

- Seven main-tier REFLECT runs went over CR's budget in at least one model part, but three of them spent no more
  calls in all than CR. The script now counts both: 7 of 16 over in a part, 4 of 16 over CR's total, by 90 calls.
- Three main-tier CR runs (squad2 fold 1 and fold 2 natural, e2e fold 1 natural) found no candidate in round 1
  and made no call of their own. The REFLECT runs matched to them got a limit from the floor alone, and they hold
  84 of the 97 excess calls. The Setup text had said these CR runs were answered from the cache; the manifests
  show `no_candidates` and an empty call count, so the text now says so.
- 24 A0 BASE and 24 A0 PLACEBO calls per fold are recorded in no row file the runs read; their prompt versions
  differ from the recorded passes. They are counted per stage, not charged to any run.

The pre-registration's timeline also changed: two rows gave times that no file shows any more (file times show
only a file's last change), so they now say "after the dev opening" and "after the queue's stop" instead.

Two rounds of checks followed, one on the new code and one on whether the pre-registration says what the script
does. In both, I recounted every new number from the raw files and found them right. The two rounds found these
problems, all fixed:

- The record re-hashed the frozen code and task files but not the frozen data files (the item files, the splits
  and the download list). It now hashes them too; all seven still match F1. Only `reference/` is left out, since
  the openings check those files.
- Each stage's count of unread calls could be blanked by a problem in the other stage; now each fails only on its
  own inputs. Row files now count only for their own job, and a placebo call two files record is charged to no
  run. Ten tests cover these branches, three of them found by mutating a copy of the code.
- Two cached A1 placebo critiques of fold 2 also sit in planted v0 critique files, so the CR-only stage counts 2
  calls both methods read. The stage follows the label, and the pre-registration now says so.
- Wording: the definitions of the unread-call counts, the scope of the frozen-file check, and the timeline row
  for the analysis, which now sits after the queue's stop, where the file times can support it.

No gold-free value changed in either round.

#### State before the record

1563 tests pass. `--check` exits 0, and every earlier value is unchanged; only the 14 new keys are added. The leak
check is clean on the whole tree. `results/figdata/` and `results/frozen/analysis.json` do not exist, and the
held-out answers are still closed.

#### The record

`scripts/make_figdata.py --record` wrote `results/frozen/analysis.json` at 2026-12-29 17:22:25 (23:22:25Z). It
holds the script's sha256 (8180449b3a14fef6...) and the pre-registration's (42166478204b1d32...), with the
freeze hashes, both stage-seal hashes, the three amendable files' hashes and the queue's stop time. No audit
file and no figure data existed. From here on, a change to either file needs `--deviation`, which the paper must
state. The held-out answers are still closed.

## 2026-12-30: the public repository

What is committed, and why:

- The code, the task specs and prompts, the frozen hashes, the tests, the notes, the paper's source, and every
  run record in `results/runs/`, with the freezes, seals and analysis record in `results/frozen/`, the run logs
  (`results/run/`), the night's queue (`results/night/`), the measured budget, the room gate result and the runs
  and freezes set aside at the restart (`results/superseded/`, `results/frozen/superseded/`).
- The gateway call log as `results/calls/night1.jsonl.gz` (`gzip -9 -n`): 103,386,330 bytes (98.6 MiB, close to
  GitHub's 100 MiB limit) down to 8,451,972, and byte-identical once unpacked (`cmp`). The seals hash the
  uncompressed prefix and `scripts/seal.py` reads the `.gz` when the plain log is absent, so they still check.
- The opening markers `reference/room_opened.json` and `reference/dev_opened.json` (times and hashes, no gold), so
  the order of the openings can be checked against the seals. The rest of `reference/` stays local, as the data
  rule says (D2).

What is not, and why:

- `raw/`, `data/<task>/` and `reference/<task>/`: the data rule (D2); the build scripts and the hashes rebuild and
  check them.
- `results/cache/` (rebuilt from the call log), the plain call log, the run logs' process id files, and the
  paper's build outputs (the HTML, the draft PDF and the page renders).

Checked before the push, on a fresh clone of the commit:

- The suite: 10 tests read `data/<task>/items.jsonl` and failed while the data was not built, since their guards
  looked for the committed `data/splits.json`. They now skip until the data is built: 91 passed and 10 skipped in
  their three files on a copy without the data, 101 passed with it.
- With the raw files copied in and the build scripts run as their docstrings say, `scripts/make_splits.py --check`
  reproduced the splits exactly and `scripts/freeze.py check F1 F2 F3` passed, so the committed hashes rebuild
  byte-identical items and gold. The whole suite then passed (1563). A re-fetch would rewrite the fetch times in
  `data/downloads.json`, which F1 hashes, so the README says to restore the committed file before the check.
- `scripts/seal.py status` with only the `.gz` log: 295 run seals ok and both stages sealed. 18 run folders have no
  run seal (the shared first passes, the room run and the smoke checks); the README now says so instead of calling
  every folder sealed. `status` always exits 0; the README says so and points to `verify`.
- The gateway: the hash of `gateway/*.py`, `pyproject.toml` and `uv.lock` at the public gatewise commit 1f94ea0
  equals what F1 recorded, although F1 marks that checkout as having uncommitted changes. The README names it.
- Commit metadata: the commit uses the GitHub noreply address of the account, set in this repository's own
  config, so the leak check passes on the history too.

The records keep the absolute paths of the machine they ran on. The sealed ones cannot change without breaking
their seals, and the unsealed ones are kept as the runs wrote them. ATTRIBUTION.md now says which license covers
a record that quotes a dataset (CC BY-SA 4.0 for SQuAD 2.0 and E2E text and for the call log as a whole, CC BY 4.0
for Banking77 and CORD text), that ORACLE's feedback requests in the call log show dev gold values, that the
SQuAD paragraphs come from Wikipedia, and that the Banking77 label strings are in `tasks/`. The README gains the
status, the layout of every committed folder, how to run, rebuild and check it, the model roles of every
condition, and two corrections to older text: the cord spec and planted prompt were changed at the smoke check
(D11), and only the 32 main-tier dev runs are in the dev stage seal. The paper's data statement in the appendix
says the same about the quoted data. D2 has a dated note.

## 2026-12-30: study v2, the review of its build

Study v2 (decision D27) was built on main after tag `v1`: the study switch (`CR_STUDY`), the fresh splits
(`data/splits_v2.json`), v2's conditions (`tasks/conditions_v2.json`), K3's binomial control test, K1 at field
level, CR-floorK3, v2's queue in `scripts/run_night.py`, v2's analysis in `scripts/make_figdata.py`, the
pre-registration (`notes/v2-preregistration.md`) and the run book (`docs/V2-RUNBOOK.md`). A review of the build
found fifteen points; D27 gives each and what was done. In order of how much they could have cost:

- K3's new test sat in `checked_reasons/types.py`, a parser file that F1 lets be amended after a smoke check, so
  an amendment could have changed the keep rule after the freezes. Moved into `checked_reasons/apply.py` and
  `checked_reasons/conditions.py` (F3). `types.py` was restored from tag `v1` (`git checkout v1 --
  checked_reasons/types.py`); its sha256 equals v1's F1 record again.
- The analysis read only the night queue that started last, so a one-job rerun under a new `--night` would have
  left every other job absent. It now merges every night queue; a test runs a third night holding one job and
  finds every job where the earlier nights recorded it, with `R_JOBS_ABSENT` 1 (the seal no queue recorded) and
  `R_NIGHT_HOURS` the sum of the three spans.
- A gateway started without `CR_STUDY=v2` would have taken v2's smoke calls into v1's log before the smoke check
  caught it. The v2 start of the gateway script now writes a start record that the preflight and the night check
  first. `ps -E` and `ps eww` were tried first, to read the gateway's environment: on this machine they show no
  environment of another process, even of a child started here with `env -i`.
- v2's held-out runs of B and C were queued after D; they now come before it.

The rest (the report's K1 sentence, the budget model under v2, v1's splits file in v2's F1, the run book's record
line, the suite under `CR_STUDY=v2`, the docs) are in D27, with the three points kept as they were (the R0 pool,
K1's final refusal, `SPLIT_SEED` 2) and why.

Checked:

- The full suite: 1655 passed with `CR_STUDY` unset and 1655 passed with `CR_STUDY=v2`, each in about 3 min 20 s.
  After the pre-freeze check (the next entry), 1669 passed with `CR_STUDY` unset and 1669 with `CR_STUDY=v2`, each
  in 3 min 21 s.
  The v2 test files alone (`tests/test_study_v2.py`, `tests/test_run_night_v2.py`, `tests/test_make_figdata_v2.py`)
  pass under both.
- `scripts/freeze.py`'s new check on the repository's files: `data/splits_v2.json` records the present sha256 of
  `data/splits.json`.
- No test reads gold, calls a model, or reaches the gateway, Ollama or Redis: the gateway tests use the isolated
  port and a stand-in `uv`.

## 2026-12-30: study v2, the pre-freeze check

An independent check of the v2 build before the freezes found twenty points (one blocker, six minor, thirteen
nits). Each was read against the code first; all twenty were fixed. In order of how much they could have cost:

- **No deviation route after the record (the blocker).** v2's record comes before any run, and the default mode
  refused a freeze whose sha256 differed from the record and any frozen file without its freeze hash, the
  provenance scripts included, even with `--deviation`. A runner fix between the nights, a new `uv.lock` or a
  freeze taken again (v1 took F3 again on its own night, D23) would have left v2 with no analysis. Documenting the
  refusal was not enough, so under v2 only the record now keeps a copy of what each freeze holds
  (`make_figdata.freeze_contents`: the compared files, the amendable list, a hash of the settings and the
  provenance files), and `--deviation` lets through a freeze taken again and a provenance file that differs from
  that copy. Each is listed with its old and new sha256 under "deviations" in every output's header, beside the
  record problems (`make_figdata.freeze_changes`). Without `--deviation` both still refuse. A file or setting a
  freeze compares (the loop, `apply.py`, the conditions, the scorers, the task files, the data, the templates' and
  the config hash) still refuses even with `--deviation`, also when a freeze was taken again over it, and the
  refusal says why: it would change the method being tested. v1's default mode is unchanged. Tests: refused
  without `--deviation`, run and listed with it in every output, a parse fix listed with its hashes, five ways a
  method change refuses even with it (changed under its freeze, F3 taken again over it, other settings, made
  amendable, a record without the copy), and v1 still refusing both changes. The pre-registration (row 4 of
  section 12, section 13), the run book ("A fix after the record") and D27 (p) state the rule with the list of
  provenance files.
- **CR-floorK3 waited only for A1.** The response cache has no run in its key, so a CR-floorK3 run made before its
  CR run (after a failed CR, say) would have answered CR's shared calls from the cache, and CR's call log lines,
  REFLECT's budget, would have been short, in CR's favor on family S. Each CR-floorK3 job now also depends on its
  CR job; the plan test checks all 16, and the failed-smoke test names both dependencies.
- **The gateway pid check.** A stale start record whose pid was reused by another process with "gateway" in its
  command line (a gatewise instance on port 8000) would have passed, and so would a `ps` that gave nothing. Now the
  process listening on the night's port (`lsof -nP -t -iTCP:<port> -sTCP:LISTEN`) must be the record's pid or a
  child of it (`ps -o ppid=`), and an empty `ps` answer or an `lsof` that does not run is a problem. A test starts
  the process tree of the run book (sh execs a stand-in for `uv run`, whose python child listens on a free local
  port) and the check passes on it; a record naming another live "gateway" process for that port is refused as
  stale. The stubbed tests cover the child, the pid itself, another listener, no listener, no `lsof` and an empty
  `ps`.
- **The runner's options under v2.** `main()` read `results/v2/room_gate.json` when one existed, which would have
  closed natural arms and shrunk the held-out seal's list without a word; v2 now plans with no room gate result,
  in the runner and in the analysis's rebuilt plan. `--blocks` with no block name ran the whole queue, held-out
  seal included; it is refused. `--call-log` let the runner read another log than the one the gateway's start
  record names; it is refused under v2.
- **The text.** The pre-registration now says that v2's smaller scope (no room gate, fold 3, ablations, ORACLE,
  PLACEBO planted, tiers 2 and 3) was chosen after v1's held-out opening; that v1's dev gold and its dev-gold
  analyses had also been seen; that v1's held-out results stand as reported and are not pooled, a prior or a bar;
  and how v2's `values.json` rounds (a half away from zero). Eleven wordings were made exact: the seed, the
  exclusion record, H0, the cut order (also in the run book and the runner's docstring), the A family,
  `R_NIGHT_HOURS` with a missing time, the queue that must have stopped, K3's control part, K1's checked members,
  the held-out opening, and the CR-floorK3 wait. The README, the config docstring and D27 now say the three
  changes were chosen after v1's held-out results were open, and the README that v2's smoke split is v1's. The
  freeze script's docstring says the analysis compares the provenance files.

Checked:

- The full suite: 1669 passed with `CR_STUDY` unset in 3 min 21 s, and 1669 passed with `CR_STUDY=v2` in 3 min
  21 s. The v2 entry above counted 1655 each way; the check found 1656 (one test was added after that entry), and
  this round adds 13. That entry now gives these counts.
- No test reads gold, calls a model, or reaches the gateway, Ollama or Redis. The new gateway test binds a free
  local port in a child process of its own, sends nothing to it, and stops its processes when it ends.

### The second pre-freeze check

A second independent check before the freezes found nine more points (one minor, eight nits). Each was read
against the code first; all nine were fixed as given, the optional one included. In order of how much they could
have cost:

- **No record let a method change through (the minor one).** With `results/v2/frozen/analysis.json` missing or
  unreadable, `freeze_changes` had no copy of the freezes, so it could not see that a freeze had been taken again,
  and a missing record was only a record problem, which `--deviation` lets through. A scratch test outside the
  repository showed it: no record, `apply.py` changed, F3 taken again over it, and the analysis ran with
  `--deviation`, listing neither change. And since `--record` refuses once any v2 run exists, a skipped step 3 of
  the run book could never be repaired. Now, under v2 only: the default mode refuses a record that does not exist
  or does not read, even with `--deviation` and with `--dry-run` (`refuse_default`), and `freeze_changes(None)`
  gives a method problem for every freeze, so that path refuses too; the night refuses before any call, next to
  the gateway check and not skipped by any flag, and the preflight has a new check, "the analysis record exists",
  both passing only a record that reads as a JSON object naming the study and holding `freeze_contents`
  (`run_night.analysis_record_problem`). v1 is unchanged: its missing record is still a record problem that
  `--deviation` lets through. Section 13 of the pre-registration now names five record problems, and six things
  with figure data that exists, that `--deviation` lets through, and the missing record among what it does not;
  run book steps 3 and 5 name the check. Tests: no record, an unreadable one and one that is not an object, each
  with F3 taken again over a method change, refused the same way with and without `--deviation` and with
  `--dry-run`; `freeze_changes(None)`; the night and the preflight refusing a missing, an unreadable, another
  study's and a copy-less record and passing a good one; v1's night and preflight reading none. The stub v2 night
  writes the record first, as the run book does.
- **The environment of a retaken F1 (the optional one).** A retaken F1 whose gatewise code, its `pyproject.toml`
  or `uv.lock`, the Ollama version, a model digest or the Ollama service settings differ was listed only as "F1
  taken again after the record". The record's copy of each freeze now also holds the parts of its environment
  that `scripts/freeze.py check --probe` compares, under the names its problems give them
  (`make_figdata.freeze_environment`; empty for F2 and F3), and each one a retaken freeze holds otherwise is
  listed as kind "environment" with its "key" and its "old" and "new" value. Values, not sha256s: the Ollama
  version and the service settings are not hashes, and the gatewise and model hashes are shown as recorded. The
  gatewise commit alone is still not compared, as F1's check does not compare it. The run printout reads "old" and
  "new" for these entries. A test retakes F1 over another gateway code hash, another service setting and a new
  commit, and finds the first two listed in every output and the commit not. Section 13 and the run book say so.
- **`--only` with no job id under v2** ran the whole queue, held-out seal included, as an empty `--blocks` did. It
  is refused under v2, in `--plan` too; v1 still runs the whole queue then. A test covers both.
- **The refusal named only three changes.** Without `--deviation` the refusal now names every change outside the
  method, as the run book says.
- **The text.** The config docstring no longer says every value was fixed before any data was read: v1's were,
  and v2's row was chosen from v1's records before any v2 item was read. The run book now says that taking F1 or
  F2 again means taking every later layer again too (a later layer records the earlier one's sha256), and that a
  method change cannot be analyzed as v2: log it and report v2 as stopped. That sentence replaces the item's last
  one ("Log any such change ... before the next night"), which it covers. The runner's docstring says the D runs
  are cut first, and `make_figdata`'s that a freeze records a provenance script and never compares it. Two lines
  over 120 characters were wrapped.

Adapted against the code, each a small step past the fix as written: the refusal names the study from
`config.STUDY` (it reads "v2's record", as given); the night's check wants `freeze_contents` to be an object, not
only present; and `freeze_changes(None)` refuses as well as `refuse_default`, so the two fixes the check offered as
alternatives are both in.

Checked:

- The full suite: 1676 passed with `CR_STUDY` unset in 3 min 22 s, and 1676 passed with `CR_STUDY=v2` in 3 min
  21 s. This round adds 7 tests to the 1669 of the first check.
- No test reads gold, calls a model, or reaches the gateway, Ollama or Redis. The new runner tests stub the health
  check and the queue and point the gateway at the isolated closed port.

## 2026-12-30: study v3, the design and its build

Study v3 (decision D28) tests Witnessed Repair (WR): repair only the cells a code check proves wrong, by a fixed
plan, and leave every other cell as BASE wrote it. It was designed and built on main after v2's held-out opening,
before any v3 run, freeze or gold read. No model, network or gateway call was made for it, and nothing was
committed.

### The design

1. **Offline replays of v2's records.** v2's dev and held-out BASE outputs, its CR and REFLECT records, its call log
   and its opened gold, read with `python3 -I -B` and filtered to v1 and v2 ids. They gave the witness census (every
   one of 1,929 scored code-flagged cells wrong; implausible_value 10 right of 16), the lexical witness W6c (1,007
   held-out flags over both variants, 20 right), the cord relation (5, 3, 11, 14, 40 and 57 cells on the six cord
   record sets), the fixed plan's held-out gains (cord natural +8.71, e2e natural +16.97, banking77 natural +2.33
   through re-asks), the comparison with dev-chosen plans (0.00 points added on v2's held-out split), the planted
   causes' reach and damage probes, and per-call times for the compute estimate.
2. **The build spec**, with a dev-chosen plan (then "WR") against the fixed plan (then "CODE-GATE").
3. **An adversarial check of the spec**: 17 problems, 2 of them blockers (a setting name that would have changed
   v1's and v2's config hashes, and squad2 left in the seal lists). Its scripts replayed the config change, the
   fresh pools, the e2e MR overlap, the cord near-duplicates and the code census. D28 gives each problem and its fix.
4. **The fixes and the speed decision.** The fixed plan became the method (WR) and the dev-chosen plan was dropped,
   with its second reads and family G, so the queue fits one night.

### The build

Ten units on disjoint files, built at the same time and merged:

- Settings: the "v3" row of `_STUDIES` and the new settings in every row (off for v1 and v2), in
  `checked_reasons/config.py`; `tasks/conditions_v3.json`; `.gitignore` lines for v3's cache, call log and markers;
  `tests/test_study_v3.py`, `tests/test_conditions_v3.py`; the unknown study in `tests/test_study_v2.py` moved from
  v3 to v4.
- Planted prompts: `checked_reasons/studytask.py` (`study_task`), `scripts/build_planted_v3.py`,
  `tasks/v3/planted/*.json`, `tasks/v3/PLANTED.sha256`, `tasks/v3/planted_registry.json`,
  `tests/test_studytask.py`.
- Witnesses and repair: `checked_reasons/witness.py`, `tasks/v3/relations.json`, `checked_reasons/repair.py`,
  `tests/test_witness.py`, `tests/test_repair.py`.
- Splits: the v3 section of `scripts/make_splits.py`, `data/splits_v3.json` (sha256 6390f411...),
  `scripts/neardup_v3.py`, `tasks/v3/cord_neardup.json`, `tests/test_splits_v3.py`.
- Freezes: the v3 layers in `scripts/freeze.py`, `scripts/gateway_experiment_v3.sh`, `tests/test_freeze_v3.py`.
- Runner: `plan_v3` and the two repair runners in `scripts/run_night.py`, the loader and task lists in
  `scripts/run_task_passes.py`, `scripts/run_judges.py` and `scripts/score_all.py`, `scripts/pilot_v3.py`,
  `tests/test_run_night_v3.py`.
- Analysis: `analyse_v3` in `scripts/make_figdata.py`, `tests/test_make_figdata_v3.py`.
- Docs: `notes/v3-preregistration.md`, `docs/V3-RUNBOOK.md`, D28, this entry and the README's "Study v3" section.

Checked:

- `CR_STUDY=v1 python3 -I -B scripts/freeze.py check` printed the same lines before and after every unit: F1 FAILED
  (`checked_reasons/task.py`, `scripts/gateway_experiment.sh`), F2 ok, F3 FAILED (`checked_reasons/apply.py`,
  `checked_reasons/conditions.py`, `cr_eval/__init__.py`, `cr_eval/reference.py`), the known failures on main.
  `CR_STUDY=v2 ... check` printed F1 ok, F2 ok, F3 ok. No file that v1's or v2's freezes compare was edited.
- v1's and v2's config hashes are unchanged (aa33904cdbcd15288f41caf05da8342bb988ac96928840110e203cc7789fe6b8 and
  977ceed42cac63c38276390a85587acc8c5a66c4b7c68775e4a625e87f8e4f5e, the values in their F3 files).
- `make_splits.py --check` reproduces v2's and v3's splits files exactly, `neardup_v3.py --check` its list, and
  `build_planted_v3.py --check` the three planted prompts (banking77 fbd9405a..., e2e 4831a11d..., cord
  6795d0c7...).
- `CR_STUDY=v3 ... run_night.py --plan` prints 54 jobs; the held-out seal expects 36 held-out runs and the dev seal
  12 dev runs. `results/v3/` does not exist yet.
- The replays in `tests/test_repair.py` reproduce, from the committed v2 records: cord natural +8.71 (203 helped, 0
  hurt) and planted +12.82 (251, 0); e2e natural +16.97 (304, 6) and planted +14.94 (289, 7); banking77 0 with
  every re-ask stubbed as no change. `tests/test_witness.py` reproduces the census per (task, field, verdict, case)
  and the relation's counts.
- Each unit's own test modules pass. Two existing modules outside the units fail and need one-line changes:
  `tests/test_contract.py` (`test_no_extra_method_modules` does not list the three new method modules) and
  `tests/test_planted.py` (`test_the_method_package_never_reads_the_registry` finds the registry's file name in
  `config.PLANTED_REGISTRY`, which only names it).

The pre-registration's predictions for R and S were computed the same way, read only: WR on v2's sealed held-out
BASE outputs (banking77's intent re-asks answered by v2's fold-1 CR held-out run, whose final prompt is v0 plus the
same template line), v2's REFLECT held-out runs, REFLECT-gate by `repair.apply_source`, scored against v2's opened
held-out gold of exactly those ids. WR minus REFLECT, pooled: e2e natural +14.64, banking77 natural +6.58, cord
natural +6.84. WR minus REFLECT-gate, pooled: e2e natural -0.08, banking77 natural +0.75 (7 helped, 0 hurt), cord
natural -0.63. The computation reproduces v2's own REFLECT minus BASE rows (for example e2e natural fold 2 +4.69,
cord natural fold 1 +5.75).

Found while building, each in D28 or left open:

- The spec's e2e numbers came from another lexical check than W6c; the build follows W6c, and the
  pre-registration uses W6c's numbers.
- A new file under `data/` would show as added to v1's and v2's F1, so the near-duplicate list is in `tasks/v3/`.
  It is in no v3 freeze layer yet; the pre-registration gives its sha256 so the record fixes it.
- The planted registry's draft note names the blind draft and two probe outputs that are not yet in the
  repository; the run book's step 3 commits them under `notes/results/` before F3.
- `scripts/make_figdata.py`, `scripts/make_splits.py` and `scripts/freeze.py` changed, so a new run of v2's
  analysis needs `--deviation` for these provenance files.

## 2026-12-31: v3 build, cross-unit fixes and an independent review

The open items above, closed:

- `tests/test_contract.py` lists `studytask`, `witness` and `repair` as method modules, and
  `tests/test_planted.py` skips the `PLANTED_REGISTRY` lines of `config.py`, which only name the file.
- The near-duplicate list `tasks/v3/cord_neardup.json` is in v3's F1 (`freeze.study_extra_files`, when the study runs
  cord), and the v3 freeze tests expect it.
- The design records the registry's draft note names are committed in `notes/results/v3-design/`: the blind draft
  `planted_registry_v3_draft.json`, the probes `code_reach.json` and `reach_followup.json` with the scripts that
  wrote them (and `used_ids.py`, which they import), and `predict_v2.py` with its output `predict_v2.json` (the
  numbers of the pre-registration's section 9). Their absolute paths were made relative to the repository; nothing
  else changed. The registry's draft note now names that folder.
- `tests/test_task.py`'s module fixture `real` loaded the tasks before conftest's per-test v1 settings, so under
  `CR_STUDY=v3` it read v3's splits file, which has no squad2 entry, and two squad2 tests failed. It now loads the
  tasks under v1's settings itself.

An independent review of the build in four areas (gold firewall and freezes, witnesses and repair, the runner and
pilot, the analysis and the documents), each finding checked by a second reader who tried to refute it, found no
gold read and no change to v1's or v2's behaviour. It confirmed twelve minor defects, all fixed before any run:

- F3 did not record `PLANTED_REGISTRY` (a place setting, so outside the config hash): it now records it for studies
  after v2, and `make_figdata.frozen_problems` refuses a registry other than the one F3 froze.
- `scripts/score_all.py planted` read v2's registry under v3: it now sets `planted.REGISTRY_FILE` from config, as
  `make_figdata` does.
- `set_claims_v3` could give "helps" to an across-tasks WR minus BASE row with a task missing: an incomplete row now
  carries no claim, as section 12 of the pre-registration says.
- A REFLECT held-out run whose dev run is not in the dev stage seal is now refused by the v3 analysis (section 7 of
  the pre-registration), and so is the REFLECT-gate run made from it.
- A pilot rerun with `--tasks` (run book step 5) overwrote the other tasks' effect checks: `run_pilot` now keeps the
  earlier records of the same split.
- The R0 critic keys, which v3 never fills (block A1 runs critiques only), are now listed as absent instead of
  missing.
- `tests/test_repair.py` has a banking77 replay with v2's fold-1 CR held-out values as the re-ask replies, which
  reproduces section 9's +2.33 (14 helped, 0 hurt) natural and +18.50 (111, 0) on v2's planted prompts.
- In the pre-registration: section 1 now splits the replay gains by witness kind (e2e natural +16.97, of which +0.84
  from the code clears alone; cord natural +8.71, of which +1.43 from the relation); the cord pool count reads 134
  receipts in no earlier split, 85 free, 84 distinct; section 4.2's NEWMR exclusion matches section 11 and the code
  (every opened split of v1 and v2, not only the held-out ones); the all-tasks S prediction is +0.02, not +0.01;
  banking77's two causes share one restoration number on intent; section 13 names every comparison key.

## 2026-12-31: the v3 pilot, and three spares swapped in

The pilot ran on the effect split from 00:56 to 05:40 (`results/v3/pilot/`). It should have taken under an hour: the
laptop's lid was closed at 01:41 and the machine slept most of the time after that (`caffeinate -i`, which the runner
starts, does not stop a lid-close sleep). Every step finished; no step was lost.

Effect check (`effect_check.json`, first run kept in `results/v3/pilot/replaced-2026-12-31/`): E2E-3A 16, B77-3A2 63,
B77-3B 15, CORD-3A 56 and CORD-3B 59 items passed the count of 3; E2E-3C had 2 and failed. Parse failures passed
everywhere except banking77's planted pass: 19 of 110 replies were not JSON. By the pre-registered rule E2E-3C and both
banking77 causes were replaced by their spares (decision D29): the registry, `EFFECT_RULES` in `scripts/pilot_v3.py`,
the planted prompts (banking77 c5735af6..., e2e f5214d49..., cord unchanged), their tests, and sections 4.3, 9, 10 and
11 of the pre-registration.

Second run of the day, 15:17 to 15:30, on the swapped tasks: E2E-3A 23 items, E2E-3C-s 2 (fails), B77-3A2-s 4 and
B77-3B-s 4, but 9 of 110 planted banking77 replies were not JSON (fails). By the rule all three spares are dropped
(D30, D31); the records are in `results/v3/pilot/dropped-2026-12-31/`. Third run, 15:31 to 15:35, e2e with E2E-3A only:
16 items, no unreadable reply, passes. banking77 lost its planted variant, which needed `PLANTED_TASKS` and
`variants_of` in `checked_reasons/config.py` and their use in `run_night.py` (`plan_v3`), `run_task_passes.py`,
`pilot_v3.py`, `freeze.py` and `build_planted_v3.py`. The analysis script did not change.

Fourth run, 15:36, banking77 natural only: every step was found done and no call was made; 1 of 110 replies unreadable,
so every task passes. (`pilot3.log` ends with FAILED because banking77's failed entry was still in the file.)

A review before the freezes ran the 46-job night end to end on synthetic items with stubbed calls: every job finished,
restarts after 17 interruptions gave the same outputs, both seals and the analysis worked. It changed no code. It
corrected statements: what E2E-3A and CORD-3A did in the pilot (pre-registration, section 10), R0 being 99 calls and
not 100, the keys that read "not run" (section 12), and leftovers of the 54-job plan.

## 2026-12-31, evening: the v3 night, the opening and the results

The night ran from 15:54 to 19:54 (`results/v3/run/night.log`): 46 of 46 jobs done, none failed or skipped. Every
check of the run book passed (plan, seals, gold-free analysis check, opening check). The seals were committed
(62149ba) before the held-out answers were opened, once, at 19:55. The analysis ran in its default mode, with no
deviation.

Held-out results on the natural prompts, 1,084 items, average of the three tasks (`results/v3/figdata/paired.json`):

| comparison | e2e | banking77 | cord | all tasks | 95% interval | helped / hurt |
|---|---|---|---|---|---|---|
| WR - BASE | +16.66 | +3.17 | +7.48 | +9.10 | 8.21 to 10.00 | 356 / 2 |
| WR - REFLECT | +15.70 | +0.83 | +4.00 | +6.84 | 5.62 to 8.06 | 374 / 63 |
| WR - REFLECT-gate | -0.08 | +0.17 | -2.38 | -0.76 | -1.34 to -0.26 | 11 / 23 |

What holds: WR helps and does no harm on every task and on the average, and it beats the critic-led prompt rewrite on
the average, on e2e and on cord. On banking77 no difference from REFLECT is detected.

What does not, or needs saying next to the numbers:

* WR does not beat REFLECT-gate (predicted +0.02, got -0.76; no difference by the pre-registered test, and on cord the
  interval is below zero). The gain comes from knowing which cells to touch, not from better replacement values. (This reading was
  wrong, see the correction of the same night at the end of this log.)
* Most of the e2e gain is the lexical witness. Without it e2e is +0.81 and the average is +3.82 (80 helped, 0 hurt).
* banking77 stays low in absolute terms: 28.83 to 32.00.
* The planted average carries no claim (banking77 has no planted variant). Planted cord: WR +24.32 over BASE, but no
  difference from REFLECT, which restores the planted damage better there. E2E-3A did no damage on the held-out items
  (-0.5 points), so its restoration is not defined and planted e2e repeats the natural lexical test.

Against the predictions made from v2: WR - BASE +9.34 predicted, +9.10 found; WR - REFLECT +9.35 predicted, +6.84 found.

Recount: a separate script that imports nothing from this repository and reads only the raw outputs and the reference
gives the same e2e and banking77 numbers and the same +9.10 (356 helped, 2 hurt). On cord its number parsing is
simpler, so its levels are higher (about 0.8 points for most conditions, about 1.1 for REFLECT); every sign and
conclusion is the same. The script is `scripts/recount_v3.py`.

## 2026-12-31, night: constrained decoding, added after the opening

`scripts/posthoc_constrained_v3.py` (decision D32) answered all 1,084 held-out items again with a JSON schema. Control: 120
requests repeated without a schema, 120 equal to the sealed BASE. Scores: e2e 74.1 to 74.6, banking77 28.8 to 30.5, cord
70.7 to 71.9, average +1.1 (0.2 to 2.1). WR minus the constrained model: +16.1, +1.5 and +6.3, average +8.0 (6.8 to 9.1).

What was expected and what came: on banking77 the constrained model was expected to do as well as the re-ask or better,
and it did worse (30.5 against 32.0). On cord and e2e it went as expected. On cord, of the 63 cells that code had
flagged, the constrained model wrote another printed number in 60, and 15 of those were right. The checks then flag 16
cells instead of 71, so the constraint hides most of these errors.

A first version skipped five banking77 control items, because their ids are also e2e ids and the resume check looked at
the id alone. Fixed, and the five were run.

## 2026-12-31, night: correction, what REFLECT-gate shows

A review of the paper's draft found a wrong reading in this log, in the README and in the draft. They said that REFLECT
gained 9.9 points when it could change only the flagged cells, so the gain came from knowing which cells to touch. But
REFLECT-gate takes WR's value wherever REFLECT's value fails the checks, and that was 1,235 of the 1,418 scored flagged
cells over the two folds. `scripts/posthoc_gate_v3.py` (decision D33) takes the two apart. With REFLECT's own value on every
flagged cell the gain is +2.0 (1.4 to 2.7), 94 better and 0 worse, where WR gains +9.1 on the same cells. On 1,102 of them
REFLECT gave BASE's value again. What holds: limiting the change to the flagged cells removes the harm (72 items worse
before, 0 after), and WR's fixed repairs give most of the gain. On cord the two together do best. The registered results
and verdicts do not change, only what was said about them.

The same review found that the e2e answer key is made by a script that looks for word patterns (the cleaned E2E data).
The lexical check also looks for words, so the two agree more than a key written by people might. The paper and the README
now say so. It also found that the sentence "the gain of the kept banking77 rule was mostly a side effect" was wrong: of
the net 21 messages gained, 14 were the rule's own targets. Most of its changes were a side effect, not most of its gain.

## 2026-12-31, night: last check before the paper is read

The scoring of the constrained decoding run now also counts the answers that had no flag and changed under the schema
(`unflagged_made_wrong`, `unflagged_made_right`): on cord 10 right answers became wrong and 2 wrong ones became right. The
rest of `score.json` is the same as before. The list of printed numbers leaves out the minus sign, which made one right
answer impossible to write (D32 has the details). Without the built data in the checkout, the tests that need it now
skip; before, 21 of them failed in a fresh clone.

## 2027-01-01: restaurant texts with no mistake at all

For a plain description of the result, `scripts/posthoc_cards_v3.py` counts the restaurant texts where all eight fields
are right: 42 of 400 in the starting output and 195 after Witnessed Repair. 153 became fully right and none of the 42 was
lost. The count uses the same scorer as the registered score, was made after the opening, and supports no new claim.

## 2027-01-01: restaurants and foods the checks had never met

All 17 restaurants and seven foods of the held-out restaurant texts were already in the items used to choose the checks.
`scripts/posthoc_new_places_v3.py` (decision D34) replaces every restaurant name and every kind of food, in the text, the
allowed values and the right answers, and asks the same model again. Three sets of names and foods, 399 texts each, about 5
minutes a set. Right answers after the checks: 90.8, 91.3 and 91.2, and 90.8 with the original names.

Three things went wrong on the way. The first list had Thai food, which two E2E texts also have. The run was stopped during
the control, before any swapped text, and Thai became Vietnamese. The first scoring script was going to stop on an answer
that calls for a second request, which every set has once (a landmark name over the word limit). It is now left as it was
and counts as wrong. And the first full version was too easy: it left the landmark Raja Indian Cuisine alone while Indian was
taken off the list of foods, so one kind of mistake could not survive. That version gave 91.8. The landmark now changes with the
food, the 185 texts of each set that name it were run again, and both versions are kept.
