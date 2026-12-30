"""Conditions as data.

The study's conditions file (config.CONDITIONS_FILE: `tasks/conditions.json` for v1, `tasks/conditions_v2.json`
for v2, each frozen at its study's F3) holds every condition as overrides of the config defaults, with its tier,
its kind of loop and the question it answers. The CR condition is the defaults themselves (no override). Applying a
condition is `config.override(condition.overrides)`, so a condition can only change settings config.py declares,
and each value must have the type of the default it replaces (a misspelled name or a string where a switch is
expected is refused when the file is read, not discovered after a night).

Loops: "none" (a fixed prompt, no correction: BASE runs v0, PLACEBO runs the placebo version), "cr" (the
correction loop under the overrides), "reflect" (the reflection baseline), "oracle" (reflection with gold, only
after the dev opening) and "test_time" (a per-item repair at test time, which this repository has no runner for).
`after` names an opening a condition must wait for ("dev_opening"); `flag_filter` names an outside judge of
round-1 flags ("dev_gold", the perfect-detector condition), which only a script outside this package can supply.
"""
from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

from . import config

FORMAT = "checked-reasons/conditions/1"
LOOPS: tuple[str, ...] = ("none", "cr", "reflect", "oracle", "test_time")
TIERS: tuple[int, ...] = (1, 2, 3)
VERSIONS: tuple[str, ...] = ("v0", "placebo")
AFTER: tuple[str, ...] = ("", "dev_opening")
FLAG_FILTERS: tuple[str, ...] = ("", "dev_gold")
# How K3 reads its secure controls (config.K3_TEST; the rules are apply.k3_allowed): "floor" allows floor(p0 * n)
# breaks among n controls (v1); "binomial" allows the largest b with P(X >= b) >= config.K3_ALPHA for
# X ~ Binomial(n, p0) (v2). p0 is the placebo's break rate.
K3_TESTS: tuple[str, ...] = ("floor", "binomial")
# Settings that describe where things are, who runs or which study and its data, never what the method does: no
# condition may change them.
NOT_OVERRIDABLE: frozenset[str] = frozenset({
    "REPO_ROOT", "TASKS_DIR", "DATA_DIR", "REFERENCE_DIR", "RESULTS_DIR", "RUNS_DIR", "FROZEN_DIR", "CALLS_DIR",
    "CACHE_DIR", "CALL_LOG", "RUN_ID", "GATEWAY_URL", "EXPERIMENT_GATEWAY_URL", "EXPERIMENT_GATEWAY_ENV",
    "STUDY", "RESULTS_PLACE", "CALL_LOG_NAME", "SPLITS_FILE", "CONDITIONS_FILE", "MARKER_SUBDIR", "OPENINGS",
    "SPLIT_SEED",
})
# Left out of a run's config hash, as F3 and the seals leave them out: the run id, and the gateway address
# (which instance answered says nothing about what the method did).
CONFIG_HASH_EXCLUDE: tuple[str, ...] = ("RUN_ID", "GATEWAY_URL")


def config_sha256() -> str:
    """The hash of the settings in force now, comparable with F3's (CONFIG_HASH_EXCLUDE left out)."""
    return config.sha256(exclude=CONFIG_HASH_EXCLUDE)


class ConditionError(ValueError):
    """A conditions file that does not describe valid conditions."""


@dataclass(frozen=True)
class Condition:
    id: str
    tier: int
    loop: str                                       # one of LOOPS
    overrides: dict[str, Any] = field(default_factory=dict, hash=False)
    question: str = ""
    version: str = ""                               # loop "none": "v0" (BASE) or "placebo" (PLACEBO)
    settings: dict[str, Any] = field(default_factory=dict, hash=False)   # reflect and oracle settings
    after: str = ""                                 # an opening the condition waits for ("dev_opening")
    flag_filter: str = ""                           # "dev_gold": round-1 flags judged by dev gold (outside judge)

    def config_sha256(self) -> str:
        """The config hash the condition runs with (as config_sha256() computes it)."""
        with applied(self):
            return config_sha256()


def _type_ok(default: Any, value: Any) -> bool:
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, int):
        return isinstance(value, int) and not isinstance(value, bool)
    if isinstance(default, float):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, (tuple, list)):
        return isinstance(value, (list, tuple))
    if isinstance(default, dict):
        return isinstance(value, dict)
    if default is None:
        return True
    return type(value) is type(default)


def _value(default: Any, value: Any) -> Any:
    """A JSON value in the form config holds it (lists become tuples where the default is a tuple)."""
    if isinstance(default, tuple) and isinstance(value, list):
        return tuple(value)
    if isinstance(default, float) and isinstance(value, int):
        return float(value)
    return value


def check_overrides(cid: str, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """The overrides with values in config's form; ConditionError for an unknown or fixed setting or a value of
    the wrong type."""
    known = set(config.names())
    out: dict[str, Any] = {}
    for name, value in overrides.items():
        if name not in known:
            raise ConditionError(f"{cid}: {name} is not a setting of config.py")
        if name in NOT_OVERRIDABLE:
            raise ConditionError(f"{cid}: {name} says where things are, not what the method does")
        default = getattr(config, name)
        if not _type_ok(default, value):
            raise ConditionError(f"{cid}: {name} must be like {default!r}, not {value!r}")
        if name == "BREAK_ALLOWANCE" and value not in ("placebo", "zero"):
            raise ConditionError(f"{cid}: BREAK_ALLOWANCE is 'placebo' or 'zero', not {value!r}")
        if name == "K3_TEST" and value not in K3_TESTS:
            raise ConditionError(f"{cid}: K3_TEST is one of {', '.join(K3_TESTS)}, not {value!r}")
        if name == "K3_ALPHA" and not 0 < value < 1:
            raise ConditionError(f"{cid}: K3_ALPHA is a level between 0 and 1, not {value!r}")
        if name == "K1_FIELD_MIN" and value < 1:
            raise ConditionError(f"{cid}: K1_FIELD_MIN is at least 1, not {value!r}")
        out[name] = _value(default, value)
    return out


def condition_from_dict(data: Mapping[str, Any]) -> Condition:
    cid = data.get("id")
    if not isinstance(cid, str) or not cid.strip() or "/" in cid or any(ch.isspace() for ch in cid):
        raise ConditionError(f"a condition id must be a non-empty word without '/' or spaces: {cid!r}")
    unknown = set(data) - {"id", "tier", "loop", "overrides", "question", "version", "settings", "after",
                           "flag_filter"}
    if unknown:
        raise ConditionError(f"{cid}: unknown keys {sorted(unknown)}")
    tier, loop = data.get("tier"), data.get("loop")
    if tier not in TIERS:
        raise ConditionError(f"{cid}: tier must be one of {TIERS}, not {tier!r}")
    if loop not in LOOPS:
        raise ConditionError(f"{cid}: loop must be one of {LOOPS}, not {loop!r}")
    overrides = check_overrides(cid, data.get("overrides") or {})
    version = str(data.get("version") or "")
    after = str(data.get("after") or "")
    flag_filter = str(data.get("flag_filter") or "")
    settings = dict(data.get("settings") or {})
    if loop == "none":
        if version not in VERSIONS:
            raise ConditionError(f"{cid}: a fixed-prompt condition names its version, one of {VERSIONS}")
        if overrides:
            raise ConditionError(f"{cid}: a fixed-prompt condition corrects nothing, so it has no overrides")
    elif version:
        raise ConditionError(f"{cid}: only a fixed-prompt condition names a version")
    if after not in AFTER:
        raise ConditionError(f"{cid}: after must be one of {AFTER}, not {after!r}")
    if flag_filter not in FLAG_FILTERS:
        raise ConditionError(f"{cid}: flag_filter must be one of {FLAG_FILTERS}, not {flag_filter!r}")
    if flag_filter and (loop != "cr" or after != "dev_opening"):
        raise ConditionError(f"{cid}: a gold flag filter needs a correction loop that waits for the dev opening")
    if loop == "oracle" and after != "dev_opening":
        raise ConditionError(f"{cid}: ORACLE reads dev gold, so it waits for the dev opening")
    if settings and loop not in ("reflect", "oracle"):
        raise ConditionError(f"{cid}: settings belong to reflect and oracle conditions")
    if loop == "reflect" and not isinstance(settings.get("selection", True), bool):
        raise ConditionError(f"{cid}: a reflect condition's selection is true (the critic selects) or false")
    return Condition(id=cid, tier=int(tier), loop=str(loop), overrides=overrides,
                     question=str(data.get("question") or ""), version=version, settings=settings, after=after,
                     flag_filter=flag_filter)


def parse_conditions(data: Mapping[str, Any]) -> dict[str, Condition]:
    """Conditions by id, in file order, from the JSON form of a conditions file."""
    if data.get("format") != FORMAT:
        raise ConditionError(f"not a conditions file: format {data.get('format')!r}, expected {FORMAT!r}")
    out: dict[str, Condition] = {}
    for row in data.get("conditions") or []:
        c = condition_from_dict(row)
        if c.id in out:
            raise ConditionError(f"condition {c.id} appears twice")
        out[c.id] = c
    if "CR" not in out:
        raise ConditionError("there is no CR condition")
    if out["CR"].loop != "cr" or out["CR"].overrides:
        raise ConditionError("CR is the correction loop with the defaults: loop 'cr', no overrides")
    return out


def load_conditions(path: Path | None = None) -> dict[str, Condition]:
    """Read the study's conditions file (default config.conditions_path(): config.TASKS_DIR / config.CONDITIONS_FILE,
    read at call time)."""
    path = Path(path) if path is not None else config.conditions_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConditionError(f"{path.name} is not JSON: {e}") from None
    return parse_conditions(data)


@contextlib.contextmanager
def applied(condition: Condition) -> Iterator[None]:
    """Run a block under a condition's overrides."""
    with config.override(dict(condition.overrides)):
        yield


def by_tier(conditions: Mapping[str, Condition], tier: int) -> list[Condition]:
    return [c for c in conditions.values() if c.tier == tier]


__all__ = [
    "AFTER", "CONFIG_HASH_EXCLUDE", "FLAG_FILTERS", "FORMAT", "K3_TESTS", "LOOPS", "NOT_OVERRIDABLE", "TIERS",
    "VERSIONS",
    "Condition", "ConditionError", "applied", "by_tier", "check_overrides", "condition_from_dict", "config_sha256",
    "load_conditions", "parse_conditions",
]
