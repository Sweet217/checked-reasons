"""Every threshold, switch and setting of the method, one line each.

Read values as `config.NAME` at call time (never `from checked_reasons.config import NAME`): conditions and tests
override these module attributes, and `override()` restores them. No value here was tuned on the data of this
repository; they were fixed before any of it was read.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterator, Mapping

# --------------------------------------------------------------------------- paths
REPO_ROOT = Path(__file__).resolve().parent.parent
TASKS_DIR = REPO_ROOT / "tasks"                     # specs, parse profiles, prompts, frozen hashes
DATA_DIR = REPO_ROOT / "data"                       # inputs only: data/<task>/items.jsonl, data/splits.json
REFERENCE_DIR = REPO_ROOT / "reference"             # gold: read only by cr_eval, never by this package
RESULTS_DIR = REPO_ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"                     # results/runs/<run_id>/ artifacts
FROZEN_DIR = RESULTS_DIR / "frozen"                 # F1.json, F2.json, F3.json
CALLS_DIR = RESULTS_DIR / "calls"                   # gateway call logs
CACHE_DIR = RESULTS_DIR / "cache"                   # the full-request response cache
CALL_LOG = CALLS_DIR / "night1.jsonl"               # GATEWISE_CALL_LOG of the experiment instance (absolute)

# --------------------------------------------------------------------------- run identity and seeds
SEED = 0                                            # every seeded choice and every request's seed
FOLD_SEEDS = (1, 2, 3)                              # dev folds 1, 2, 3
RUN_ID = os.environ.get("CR_RUN_ID", "")            # set by the run scripts

# --------------------------------------------------------------------------- thresholds (keep rule and induction)
MIN_SUPPORT = 3                 # K1 recurrence, K2 non-vacuous, pattern shape test, revolt remainder
HIT_RATE = 0.6                  # K3 changed targets, K4 fixes, pattern hit rate
MAX_FALSE_FIRE = 0.0            # pattern on accepted values; the allowance of CR-zerobreak
BREAK_ALLOWANCE = "placebo"     # K3, K5: "placebo" (rate measured on the placebo version) or "zero" (strict)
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


# --------------------------------------------------------------------------- helpers

def names() -> list[str]:
    """Every setting's name (upper case, not a helper)."""
    return sorted(n for n, v in globals().items() if n.isupper() and not callable(v))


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
    """Hash of every setting except paths and `exclude`, stable across machines."""
    data = {k: v for k, v in as_dict().items() if k not in exclude and not isinstance(globals()[k], Path)}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@contextlib.contextmanager
def override(values: Mapping[str, Any]) -> Iterator[None]:
    """Set settings for the duration of a block (a condition's overrides); restores them afterwards."""
    g = globals()
    unknown = [k for k in values if k not in g or not k.isupper()]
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
