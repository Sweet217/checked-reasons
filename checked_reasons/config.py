"""Every threshold, switch and setting of the method, one line each.

Read values as `config.NAME` at call time (never `from checked_reasons.config import NAME`): conditions and tests
override these module attributes, and `override()` restores them. No value here was tuned on the data of this
repository: v1's values were fixed before any of it was read, and v2's row (below) was chosen from v1's records
before any v2 item was read, and v3's row was chosen from v1's and v2's records before any v3 item was read.

The study. `STUDY` (the environment variable CR_STUDY, default "v1") names the study a process runs. v1 is the
finished study (tag v1), and its settings are exactly the ones it ran with. v2 changes three things, each chosen
from v1's dev records (after v1's held-out opening): larger, fresh dev folds and a fresh held-out split (its own
splits file and seed, two folds, no room split), K3's control test (a one-sided exact binomial test against the
placebo break rate instead of the floor rule) and K1 at field level (MIN_SUPPORT checked members in the staged field
instead of one). Every setting that differs between the studies is one row of `_STUDIES`; the module holds the row
of STUDY, and `study_settings()` gives any study's row with its paths under any repository folder. Each study writes
its records under its own results folder and its opening markers under its own folder of `reference/`; the gold
files are shared, and an opening releases only the ids of its own study's splits.

v3 tests a different method, Witnessed Repair (WR): it changes only the cells a code witness proves wrong and
keeps every other cell of the starting prompt's output. Its row adds the witness and repair settings, REFLECT's
rounds budget, the v3 planted prompts and the study's tasks (no squad2). v1 and v2 hold the "off" value of each of
these, so their config hashes are the ones their freezes and seals recorded.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, Mapping

# --------------------------------------------------------------------------- the study
STUDY = os.environ.get("CR_STUDY", "v1")            # "v1" (the finished study, tag v1), "v2" or "v3"

# Every setting that differs between the studies. Names starting with "_" are not settings (names() skips them).
_STUDIES: dict[str, dict[str, Any]] = {
    "v1": {
        "RESULTS_PLACE": "results",                 # the study's results folder, relative to the repository
        "CALL_LOG_NAME": "night1.jsonl",            # in CALLS_DIR
        "SPLITS_FILE": "splits.json",               # in DATA_DIR
        "CONDITIONS_FILE": "conditions.json",       # in TASKS_DIR
        "MARKER_SUBDIR": "",                        # the opening markers' folder in REFERENCE_DIR ("": itself)
        "OPENINGS": {"room": ("room",), "dev": ("fold1", "fold2", "fold3"), "heldout": ("heldout",)},
        "FOLD_SEEDS": (1, 2, 3),
        "SPLIT_SEED": None,                         # None: SEED (v1's draws used it)
        "K1_FIELD_MIN": 1,
        "K3_TEST": "floor",
        "K3_ALPHA": 0.05,
        "REPAIR_VERDICTS": (),                      # off: no code witness (v3's repair settings)
        "REPAIR_LEXICAL": False,
        "REPAIR_RELATIONS": "",
        "REPAIR_SOURCE": "template",
        "REFLECT_BUDGET": "matched",                # REFLECT's budget: CR's measured calls
        "REFLECT_BUDGET_ROUNDS": 0,                 # off
        "PLANTED_PROMPTS": "",                      # "": the planted prompt of tasks/<task>.json
        "STUDY_TASKS": ("squad2", "e2e", "banking77", "cord"),
        "PLANTED_TASKS": ("squad2", "e2e", "banking77", "cord"),
        "PLANTED_REGISTRY": "planted_registry.json",
    },
    "v2": {
        "RESULTS_PLACE": "results/v2",
        "CALL_LOG_NAME": "v2.jsonl",
        "SPLITS_FILE": "splits_v2.json",
        "CONDITIONS_FILE": "conditions_v2.json",
        "MARKER_SUBDIR": "v2",
        "OPENINGS": {"dev": ("fold1", "fold2"), "heldout": ("heldout",)},
        "FOLD_SEEDS": (1, 2),
        "SPLIT_SEED": 2,
        "K1_FIELD_MIN": 3,                          # MIN_SUPPORT (a test checks that the two agree)
        "K3_TEST": "binomial",
        "K3_ALPHA": 0.05,
        "REPAIR_VERDICTS": (),
        "REPAIR_LEXICAL": False,
        "REPAIR_RELATIONS": "",
        "REPAIR_SOURCE": "template",
        "REFLECT_BUDGET": "matched",
        "REFLECT_BUDGET_ROUNDS": 0,
        "PLANTED_PROMPTS": "",
        "STUDY_TASKS": ("squad2", "e2e", "banking77", "cord"),
        "PLANTED_TASKS": ("squad2", "e2e", "banking77", "cord"),
        "PLANTED_REGISTRY": "planted_registry.json",
    },
    "v3": {
        "RESULTS_PLACE": "results/v3",
        "CALL_LOG_NAME": "v3.jsonl",
        "SPLITS_FILE": "splits_v3.json",
        "CONDITIONS_FILE": "conditions_v3.json",
        "MARKER_SUBDIR": "v3",
        "OPENINGS": {"dev": ("fold1", "fold2"), "heldout": ("heldout",)},
        "FOLD_SEEDS": (1, 2),
        "SPLIT_SEED": 3,
        "K1_FIELD_MIN": 3,
        "K3_TEST": "binomial",
        "K3_ALPHA": 0.05,
        "REPAIR_VERDICTS": ("not_in_input", "not_in_vocabulary", "bad_format"),
        "REPAIR_LEXICAL": True,
        "REPAIR_RELATIONS": "v3/relations.json",
        "REPAIR_SOURCE": "template",
        "REFLECT_BUDGET": "rounds",
        "REFLECT_BUDGET_ROUNDS": 3,
        "PLANTED_PROMPTS": "v3/planted",
        "STUDY_TASKS": ("e2e", "banking77", "cord"),
        "PLANTED_TASKS": ("e2e", "cord"),           # banking77's planted causes failed the pilot (D31)
        "PLANTED_REGISTRY": "v3/planted_registry.json",
    },
}
# Settings that say where a study's files are, like the paths: never in the config hash, never overridden.
_PLACES: tuple[str, ...] = ("RESULTS_PLACE", "CALL_LOG_NAME", "SPLITS_FILE", "CONDITIONS_FILE", "MARKER_SUBDIR",
                             "STUDY_TASKS", "PLANTED_TASKS", "PLANTED_REGISTRY")
# Settings added after v1 ran: hashed only when they differ from v1's value, so v1's config hash is still the one
# its freezes and seals recorded.
_SINCE_V1: tuple[str, ...] = ("STUDY", "OPENINGS", "SPLIT_SEED", "K1_FIELD_MIN", "K3_TEST", "K3_ALPHA",
                               "REPAIR_VERDICTS", "REPAIR_LEXICAL", "REPAIR_RELATIONS", "REPAIR_SOURCE",
                               "REFLECT_BUDGET", "REFLECT_BUDGET_ROUNDS", "PLANTED_PROMPTS")
if STUDY not in _STUDIES:
    raise ValueError(f"CR_STUDY must be one of {', '.join(_STUDIES)}, not {STUDY!r}")
_ROW = _STUDIES[STUDY]

# --------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "tasks"                     # specs, parse profiles, prompts, conditions, frozen hashes
DATA_DIR = REPO_ROOT / "data"                       # inputs only: data/<task>/items.jsonl and the splits files
REFERENCE_DIR = REPO_ROOT / "reference"             # gold (both studies): read only by cr_eval, never by this package
RESULTS_PLACE: str = _ROW["RESULTS_PLACE"]          # results (v1) or results/v2 (v2)
RESULTS_DIR = REPO_ROOT / RESULTS_PLACE
RUNS_DIR = RESULTS_DIR / "runs"                     # <results>/runs/<run_id>/ artifacts
FROZEN_DIR = RESULTS_DIR / "frozen"                 # F1.json, F2.json, F3.json
CALLS_DIR = RESULTS_DIR / "calls"                   # gateway call logs
CACHE_DIR = RESULTS_DIR / "cache"                   # the full-request response cache
CALL_LOG_NAME: str = _ROW["CALL_LOG_NAME"]          # night1.jsonl (v1) or v2.jsonl (v2)
CALL_LOG = CALLS_DIR / CALL_LOG_NAME                # GATEWISE_CALL_LOG of the experiment instance (absolute)
SPLITS_FILE: str = _ROW["SPLITS_FILE"]              # data/splits.json (v1) or data/splits_v2.json (v2): splits_path()
CONDITIONS_FILE: str = _ROW["CONDITIONS_FILE"]      # tasks/conditions.json or tasks/conditions_v2.json
MARKER_SUBDIR: str = _ROW["MARKER_SUBDIR"]          # markers in reference/ (v1) or reference/v2/ (v2)
STUDY_TASKS: tuple[str, ...] = tuple(_ROW["STUDY_TASKS"])   # the tasks the study runs (v3: no squad2)
PLANTED_TASKS: tuple[str, ...] = tuple(_ROW["PLANTED_TASKS"])   # those with a planted variant: variants_of()
PLANTED_REGISTRY: str = _ROW["PLANTED_REGISTRY"]    # the planted causes' registry in TASKS_DIR
PLANTED_PROMPTS: str = _ROW["PLANTED_PROMPTS"]      # "": tasks/<task>.json's planted prompt; else the folder in
                                                    # TASKS_DIR whose <task>.json replaces it (v3: v3/planted)

# --------------------------------------------------------------------------- run identity and seeds
SEED = 0                                            # every seeded choice and every request's seed
FOLD_SEEDS: tuple[int, ...] = tuple(_ROW["FOLD_SEEDS"])   # dev folds 1, 2, 3 (v1) or 1, 2 (v2)
SPLIT_SEED: int | None = _ROW["SPLIT_SEED"]         # scripts/make_splits.py's draws: None is SEED (v1), 2 (v2)
RUN_ID = os.environ.get("CR_RUN_ID", "")            # set by the run scripts

# --------------------------------------------------------------------------- thresholds (keep rule and induction)
MIN_SUPPORT = 3                 # K1 recurrence, K2 non-vacuous, pattern shape test, revolt remainder
HIT_RATE = 0.6                  # K3 changed targets, K4 fixes, pattern hit rate
MAX_FALSE_FIRE = 0.0            # pattern on accepted values; the allowance of CR-zerobreak
BREAK_ALLOWANCE = "placebo"     # K3, K5: "placebo" (rate measured on the placebo version) or "zero" (strict)
K1_FIELD_MIN: int = _ROW["K1_FIELD_MIN"]    # K1: checked members the staged field must still hold (v1 1, v2 3)
K3_TEST: str = _ROW["K3_TEST"]              # K3's controls: "floor" (floor(p0 * n), v1) or "binomial" (v2)
K3_ALPHA: float = _ROW["K3_ALPHA"]          # K3 "binomial": the one-sided level of the exact test against p0
MAX_COLUMN_REVOLT = 0.34        # revolt guard: share of a field's parsed critiques one verdict may cover
COVERAGE_FLOOR = 0.34           # K7: outputs emptied since v0 / outputs filled in v0, per field, cumulative
ACT_ON_SUPPORT = False          # K6: support-kind rules may rewrite but never empty
CONFIRM_CLEARS = True           # step 9: re-critique members of rules that can empty, without peers
CONFIRM_MIN_WORDS = 8           # step 9: only members of at least this many words are confirmed
SECOND_ANSWER = True            # agreement classes and vetoes from the second read
SELF_CONSISTENCY = True         # contradiction check on newly filled outputs (skipped on one-window inputs)
RESPECT_VENTURE = True          # fields not produced (venture false) never get rules
NO_RECOVERY = False             # ablation: remove the recovery verdicts from every menu
MENU_BY_TYPE = True             # 1: menus filtered by value type, grounding and state
ARCHETYPE_SCOPE = False         # 0: a rule goes only into fields with a checked member

# Ablation switches (each condition of tasks/conditions.json is a set of overrides of these defaults)
QUOTE_CHECK = True              # off: a critic fault acts with any quote or none (CR-noquote)
DISC_TEST = True                # off: skip the 12 + 12 sample, go straight to the whole fold (CR-nodisc)
REVERIFY = True                 # off: no critic call on changed outputs (CR-noreverify)
REVOLT_GUARD = True             # off: no revolt guard (CR-norevolt)

# --------------------------------------------------------------------------- windows, presence, quotes, peers
WINDOW = 1800                   # the located-value window: WINDOW_BEFORE characters before, WINDOW_AFTER after
WINDOW_BEFORE = 900
WINDOW_AFTER = 1800
WHOLE_INPUT_MAX_CHARS = 2400    # inputs up to this length are shown whole and have one window
PRESENCE_SHARE = 0.8            # share of a value's word tokens that must be present as words
PRESENCE_MIN_TOKEN_CHARS = 3    # tokens shorter than this are not counted in the share
QUOTE_MAX_WORDS = 25            # a critic quote: at most this many words, checked whole
SAME_JACCARD = 0.6              # same(): token Jaccard at or above this counts as the same text value
PEERS = 8                       # peer values shown to the critic (from this run's v0 outputs)
PEER_CHARS = 40                 # characters per peer value
INDUCER_REJECTED = 12           # rejected values shown to the inducer
INDUCER_ACCEPTED = 12           # accepted values shown to the inducer
INDUCER_VALUE_CHARS = 160       # characters per value shown to the inducer

# retrieval (inputs over WHOLE_INPUT_MAX_CHARS only)
CHUNK_CHARS = 900
CHUNK_OVERLAP = 300
PASSAGE_WIDTH = 2400
RETRIEVE_K = 2
RETRIEVE_MIN_GAP = 2            # two picked chunks count as separate passages when more than this many apart
QUERY_PEERS = 12                # critic passages only: peer values in the retrieval query
QUERY_PEER_TOKENS = 6           # tokens per peer value in the query (the second read uses no peers)

# --------------------------------------------------------------------------- loop
DISC_TARGETS = 12               # K3: FLAG targets in the discriminative sample
DISC_CONTROLS = 12              # K3: secure controls (ACC and AGREE in the field, else ACC)
ROUNDS = 3                      # stop rule: at most this many rounds
LANES = 1                       # calls in flight; 2 (one per model) only if the smoke run shows a 20% gain

# --------------------------------------------------------------------------- roles, models, max_tokens
ROLES = ("task", "critic", "confirm", "inducer", "second", "contradiction", "reflect_feedback", "reflect_edit")

TASK_MODEL = "qwen2.5:1.5b"     # the model whose prompt is corrected
CRITIC_MODEL = "qwen3:8b"
CONFIRM_MODEL = "qwen3:8b"
INDUCER_MODEL = "qwen3:8b"
SECOND_MODEL = "qwen3:8b"
CONTRADICTION_MODEL = "qwen3:8b"
REFLECT_MODEL = "qwen3:8b"      # REFLECT and ORACLE feedback and edits
STRONG_CRITIC_MODEL = "qwen3:32b"   # tier 3 (J32)

TASK_MAX_TOKENS = {"squad2": 128, "banking77": 128, "e2e": 256, "cord": 256}
TASK_MAX_TOKENS_DEFAULT = 256   # any other task
SECOND_MAX_TOKENS = None        # None: the same as the task's
CRITIC_MAX_TOKENS = 300
CONFIRM_MAX_TOKENS = 300
INDUCER_MAX_TOKENS = 250
CONTRADICTION_MAX_TOKENS = 120
REFLECT_FEEDBACK_MAX_TOKENS = 300
REFLECT_EDIT_MAX_TOKENS = 800
LENGTH_RETRY_FACTOR = 2         # finish_reason length on a task call: one retry at this multiple, then Error

# --------------------------------------------------------------------------- requests
GATEWAY_URL = os.environ.get("CR_GATEWAY_URL", "http://localhost:8000")   # the live gatewise by default
EXPERIMENT_GATEWAY_URL = "http://localhost:8100"   # the experiment instance used for the long runs
CHAT_PATH = "/v1/chat/completions"
CLIENT_ID = "checked-reasons"   # X-Client-Id
TEMPERATURE = 0.0
EDIT_TEMPERATURE = 0.7          # REFLECT and ORACLE edit calls only, seeded with the fold seed
THINK = False
MAX_TRIES = 5                   # 429 and 503 (honoring Retry-After) and connection errors
RETRY_STATUSES = (429, 503)
NO_RETRY_STATUSES = (400, 404)  # and a 504 with x-should-retry: false
MODEL_TIMEOUT_S = {"qwen3:8b": 300, "qwen2.5:1.5b": 300, "qwen3:32b": 600}   # X-Deadline-Ms = this x 1000
MODEL_TIMEOUT_DEFAULT_S = 300

# The experiment instance (scripts/gateway_experiment.sh): environment of a second gatewise next to the live one.
EXPERIMENT_GATEWAY_ENV = {
    "GATEWISE_PORT": "8100",
    "GATEWISE_KEY_PREFIX": "cr2",
    "GATEWISE_SHARED_PREFIX": "gatewise",
    "GATEWISE_CHAIN": "qwen3:8b",
    "GATEWISE_DEFAULT_THINK": "false",
    "GATEWISE_LOG_BODIES": "1",
    "GATEWISE_DEFAULT_NUM_CTX": "8192",
    "GATEWISE_NUM_CTX": '{"qwen3:32b": 4096}',
    "GATEWISE_DEFAULT_TIMEOUT_S": "300",
    "GATEWISE_TIMEOUTS": '{"qwen3:32b": 600}',
    "GATEWISE_MODEL_BUCKETS": '{"qwen3:8b": [200000, 4000], "qwen2.5:1.5b": [200000, 4000], '
                              '"qwen3:32b": [200000, 4000]}',
    "GATEWISE_CLIENT_BUCKET": "600,10",
    "GATEWISE_DEFAULT_MAX_INFLIGHT": "1",
    "GATEWISE_EXCLUSIVE": '[["qwen3:32b", "qwen3:8b"]]',
}   # plus GATEWISE_CALL_LOG = str(CALL_LOG), absolute because the gateway runs from its own directory

# Models and server pinned at F1 (digest prefixes from /api/show; full digests go into F1.json)
MODEL_DIGESTS = {"qwen3:8b": "500a1f067a9f", "qwen2.5:1.5b": "65ec06548149", "qwen3:32b": "030ee887880f"}
OLLAMA_VERSION = "0.32.1"

# --------------------------------------------------------------------------- placebo
PLACEBO_RULE_ID = "restate-task-01"   # the id shown for the placebo sentence; looks like any rule id

# --------------------------------------------------------------------------- REFLECT baseline
REFLECT_ROUNDS = 3
REFLECT_MINIBATCHES = 2          # per round
REFLECT_MINIBATCH_SIZE = 6       # failures per minibatch
REFLECT_EXCERPT_CHARS = 600      # input excerpt cap per failure
REFLECT_EVAL_MIN_ITEMS = 10      # evaluation minibatch: failures plus as many unflagged items, at least this many
REFLECT_CARRY_VALUES_OVER = 20   # an allowed-values block longer than this is carried over by code
REFLECT_BUDGET: str = _ROW["REFLECT_BUDGET"]    # "matched" (CR's measured calls, v1 and v2) or "rounds" (v3)
REFLECT_BUDGET_ROUNDS: int = _ROW["REFLECT_BUDGET_ROUNDS"]   # "rounds": the limit is this many rounds' worst case

# --------------------------------------------------------------------------- Witnessed Repair (v3)
# A witness is a reason, computed by code from the item and the outputs only, why one cell is wrong. The v1 and v2
# rows hold the off values (no witness, no relation), so nothing below acts in those studies.
REPAIR_VERDICTS: tuple[str, ...] = tuple(_ROW["REPAIR_VERDICTS"])   # the code verdicts that are witnesses
REPAIR_LEXICAL: bool = _ROW["REPAIR_LEXICAL"]       # the lexical witness (unanchored_label, e2e) on or off
REPAIR_RELATIONS: str = _ROW["REPAIR_RELATIONS"]    # the relations file in TASKS_DIR ("": none)
REPAIR_SOURCE: str = _ROW["REPAIR_SOURCE"]          # a witnessed cell's repair: "template" (the default actions)
                                                    # or "reflect" (REFLECT's held-out value, REFLECT-gate)

# --------------------------------------------------------------------------- evaluation (read by cr_eval only)
ROOM_GATE = {                    # pre-registered: (unit, minimum base error share) on the 40-item room sample
    "squad2": ("items", 0.10),
    "banking77": ("items", 0.10),
    "e2e": ("cells", 0.03),
    "cord": ("cells", 0.035),
}
ROOM_SAMPLE = 40
SMOKE_ITEMS = 10
PLANTED_EFFECT_MIN_CHANGED = 3   # a planted cause "does something": its field changes on at least 3 of 10 items
RESTORATION_MIN_DAMAGE = 0.05    # restoration is reported only when the planted damage is at least 5 points
BOOTSTRAP_RESAMPLES = 10000
HARM_MAX_SHARE = 0.05            # "does no harm": hurt items at most 5% of held-out items
PARSE_FAIL_MAX = 0.05            # smoke run: parse failures at most 5% per role
# The study's openings and the splits each releases (v1: room, dev with folds 1 to 3, heldout; v2: dev, heldout)
OPENINGS: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in _ROW["OPENINGS"].items()}


# --------------------------------------------------------------------------- helpers

def names() -> list[str]:
    """Every setting's name (upper case, not a helper, not starting with "_")."""
    return sorted(n for n, v in globals().items() if n.isupper() and not n.startswith("_") and not callable(v))


def as_dict() -> dict[str, Any]:
    """Every setting as JSON data (paths as strings), for manifests and freezes."""
    out: dict[str, Any] = {}
    for n in names():
        v = globals()[n]
        if isinstance(v, Path):
            v = str(v)
        elif isinstance(v, tuple):
            v = list(v)
        out[n] = v
    return out


def sha256(exclude: tuple[str, ...] = ("RUN_ID",)) -> str:
    """Hash of every setting except paths, the study's places and `exclude`, stable across machines. A setting
    added after v1 ran enters only when it differs from v1's value, so under v1's settings the hash is the one
    v1's freezes and seals recorded."""
    g = globals()
    data = {k: v for k, v in as_dict().items()
            if k not in exclude and k not in _PLACES and not isinstance(g[k], Path)
            and not (k in _SINCE_V1 and g[k] == _v1_value(k))}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _v1_value(name: str) -> Any:
    if name == "STUDY":
        return "v1"
    v = _STUDIES["v1"][name]
    return {k: tuple(x) for k, x in v.items()} if isinstance(v, dict) else v


def variants_of(task: str) -> tuple[str, ...]:
    """The variants the study runs of a task: natural and planted, or natural alone for a task of the study with
    no planted variant (in STUDY_TASKS, not in PLANTED_TASKS)."""
    return ("natural",) if task in STUDY_TASKS and task not in PLANTED_TASKS else ("natural", "planted")


def studies() -> tuple[str, ...]:
    """The studies, in order."""
    return tuple(_STUDIES)


def study_settings(study: str, root: Path | str | None = None) -> dict[str, Any]:
    """Every setting that depends on the study, as a process started with CR_STUDY=`study` holds it, with the
    paths under `root` (default REPO_ROOT). Tests pass their own folder, so a study's layout never points at this
    repository."""
    if study not in _STUDIES:
        raise ValueError(f"unknown study {study!r} (one of {', '.join(_STUDIES)})")
    row = _STUDIES[study]
    r = Path(root) if root is not None else REPO_ROOT
    results = r.joinpath(*PurePosixPath(row["RESULTS_PLACE"]).parts)
    out: dict[str, Any] = {"STUDY": study}
    for k, v in row.items():
        out[k] = ({n: tuple(x) for n, x in v.items()} if isinstance(v, dict)
                  else tuple(v) if isinstance(v, (list, tuple)) else v)
    out.update(RESULTS_DIR=results, RUNS_DIR=results / "runs", FROZEN_DIR=results / "frozen",
               CALLS_DIR=results / "calls", CACHE_DIR=results / "cache",
               CALL_LOG=results / "calls" / row["CALL_LOG_NAME"])
    return out


def repo_of(results_dir: Path | str) -> Path:
    """The repository folder that holds `results_dir` as the study's results folder (RESULTS_PLACE)."""
    p = Path(results_dir)
    for _ in PurePosixPath(RESULTS_PLACE).parts:
        p = p.parent
    return p


def splits_path() -> Path:
    """The study's splits file (DATA_DIR / SPLITS_FILE, read at call time)."""
    return Path(DATA_DIR) / SPLITS_FILE


def conditions_path() -> Path:
    """The study's conditions file (TASKS_DIR / CONDITIONS_FILE, read at call time)."""
    return Path(TASKS_DIR) / CONDITIONS_FILE


@contextlib.contextmanager
def override(values: Mapping[str, Any]) -> Iterator[None]:
    """Set settings for the duration of a block (a condition's overrides); restores them afterwards."""
    g = globals()
    unknown = [k for k in values if k not in g or not k.isupper() or k.startswith("_")]
    if unknown:
        raise KeyError(f"unknown settings: {unknown}")
    old = {k: g[k] for k in values}
    g.update(values)
    try:
        yield
    finally:
        g.update(old)


def task_max_tokens(task_id: str) -> int:
    """max_tokens of a task's task-model calls."""
    return TASK_MAX_TOKENS.get(task_id, TASK_MAX_TOKENS_DEFAULT)


def deadline_ms(model: str) -> int:
    """X-Deadline-Ms for a model: its gateway timeout."""
    return int(MODEL_TIMEOUT_S.get(model, MODEL_TIMEOUT_DEFAULT_S) * 1000)
