"""Staged freezes: F1 (task layer), F2 (judge layer), F3 (loop layer).

Each freeze writes `<results>/frozen/F<n>.json` once, before the calls it guards. `<results>` is the current
study's results folder (config.STUDY: results/ for v1, results/v2/ for v2, results/v3/ for v3), and each study
freezes its own files: its splits file (data/splits.json, data/splits_v2.json or data/splits_v3.json) at F1, its
conditions file (tasks/conditions.json, tasks/conditions_v2.json or tasks/conditions_v3.json) at F3, and v1's room
gate result at v1's F3 (v2 and v3 have no room split, so their F3 hashes no room gate). A layer never lists another
study's conditions file or a later study's splits file. A later study's F1 also hashes every earlier study's splits
file, which never changes (v2's F1 hashes data/splits.json: its splits leave out v1's items and its e2e sensitivity
row reads v1's held-out ids), and checks the sha256 its own splits file records of it.

A study after v2 adds its own files to each layer (study_extra_files; v3: the task loader, the planted specs and
their hash list at F1, the witnesses and the relations file at F2, the repair code and its planted registry at F3),
and its gateway settings come from its own start script (gateway_script: scripts/gateway_experiment_v3.sh for v3).
v1's and v2's layers are exactly as they were frozen: they add no file, and their F1 keeps
scripts/gateway_experiment.sh, which it hashes.

    F1  before any task-model call on dev or held-out: the task specs, base, planted and placebo prompts and parse
        profiles (and their hash lists, which must check), splits and items, the reference files (hashes only, so
        an opening can prove the gold was not changed), the task-model request settings, the client, the parser,
        the experiment gateway's settings (from the study's gateway script with --print) and the gatewise commit,
        the Ollama version and service settings (refused unless flash attention is on and the KV cache is q8_0),
        and the full model digests;
    F2  before any critic or second-read call: the verdict list and question lines, the critic, second-read and
        retrieval code, windows, the peers rule and max_tokens per role;
    F3  before any staged re-run: every threshold (the hash of the whole config but the run id and the gateway
        address, CONFIG_HASH_EXCLUDE), the templates, the keep rule,
        the loop, REFLECT, the conditions file, planted_registry.json, the scorers and the room gate result (v1).

A layer is written only after every earlier layer still checks, and it records the hash of each earlier freeze
file, so a later layer can never change an earlier one. A layer is refused while one of its code files still
holds a builder's stub. An existing freeze is never overwritten. Scripts that only orchestrate calls or built the
data (fetch, build, split and runner scripts, pyproject.toml, uv.lock) are recorded under `provenance` and never
compared, so a runner fix does not block the next layer; the data they built is hashed and compared. The analysis
(scripts/make_figdata.py) does compare them: v1's refuses a provenance file that changed, and v2's lets one through
only with --deviation, listing it with its old and new sha256.

Parse fixes after F1 are allowed only because outputs are re-parsed from cached replies with no new calls. Each is
recorded with `amend` in `<results>/frozen/F1.amendments.jsonl` (append-only) with its reason, and only the parser
files may be amended (task.py, evidence.py and types.py, whose value types the parser returns). A record that is
not a valid amendment is never applied and makes `check` fail. Nothing else may change after its freeze.

    uv run python scripts/freeze.py F1                 # build, check, write <results>/frozen/F1.json
    uv run python scripts/freeze.py F1 --dry-run       # print what would be written (add --no-probe offline)
    uv run python scripts/freeze.py check [F1 F2 F3] [--probe]
    uv run python scripts/freeze.py amend F1 checked_reasons/task.py --reason "why"
    CR_STUDY=v2 uv run python scripts/freeze.py F1     # v2's freezes, in results/v2/frozen/
    CR_STUDY=v3 uv run python scripts/freeze.py F1     # v3's freezes, in results/v3/frozen/

The probe reads Ollama's /api/version, /api/tags and /api/show (metadata only; no model is loaded or called), the
Ollama service's launchd plist, and the gatewise checkout with read-only git commands.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import hashlib
import json
import os
import plistlib
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from checked_reasons import config, llm  # noqa: E402

LAYER_IDS = ("F1", "F2", "F3")
STUB_MARK = 'raise NotImplementedError("W'      # what an unbuilt module still holds
OLLAMA_URL = "http://127.0.0.1:11434"
PLIST_GLOBS = ("~/Library/LaunchAgents/*ollama*.plist", "/opt/homebrew/opt/ollama/*.plist",
               "/usr/local/opt/ollama/*.plist")
OLLAMA_SERVICE_KEYS = ("OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_CONTEXT_LENGTH",
                       "OLLAMA_NUM_PARALLEL", "OLLAMA_MAX_LOADED_MODELS", "OLLAMA_KEEP_ALIVE")
SPEC_LISTS = ("tasks/FROZEN.sha256", "tasks/PARSE.sha256")
# Files of tasks/ that are F3's, not task specs: every study's conditions file and the planted registry.
NOT_SPECS = {config.study_settings(s)["CONDITIONS_FILE"] for s in config.studies()} | {"planted_registry.json"}
# Plan 1.9 pins these Ollama service settings next to the version and the digests (value as the plist holds it).
PINNED_SERVICE = {"OLLAMA_FLASH_ATTENTION": ("1", "true"), "OLLAMA_KV_CACHE_TYPE": ("q8_0",)}
# Settings left out of F3's config hash: the run id, and the gateway address (CR_GATEWAY_URL), which says where a
# call goes, not what it asks (the night points it at the experiment instance; the F1 gateway settings and the
# preflight pin the instance itself). Without this, the F3 check would depend on the shell it runs in.
CONFIG_HASH_EXCLUDE = ("RUN_ID", "GATEWAY_URL")
# The code a study after v2 adds to each layer (v3: Witnessed Repair's task loader, its witnesses, its repair).
STUDY_CODE_SINCE_V2 = {"F1": ("checked_reasons/studytask.py",), "F2": ("checked_reasons/witness.py",),
                       "F3": ("checked_reasons/repair.py",)}
PLANTED_LIST = "PLANTED.sha256"    # the hash list of a later study's planted specs, next to its planted folder


class FreezeError(Exception):
    """A freeze cannot be written (a check failed, a file is missing, an earlier layer changed)."""


def default_frozen_dir(root: Path) -> Path:
    """The current study's freeze folder in a repository at `root` (<root>/<results>/frozen)."""
    return config.study_settings(config.STUDY, root)["FROZEN_DIR"]


def default_room_gate() -> str:
    """F3's room gate result file, repository-relative: the study's <results>/room_gate.json when the study has a
    room opening (v1), else "" (v2: its F3 hashes no room gate)."""
    return f"{config.RESULTS_PLACE}/room_gate.json" if "room" in config.OPENINGS else ""


def earlier_splits_files() -> list[str]:
    """The splits files of the studies before the current one (repository-relative), in study order. A later study
    reads them: its own splits leave out their items and inputs (v2's splits file records v1's with its sha256,
    `v1_splits`), and v2's e2e sensitivity row reads v1's held-out ids. So its F1 hashes them too, as files it
    compares (they never change)."""
    out: list[str] = []
    for s in config.studies():
        if s == config.STUDY:
            break
        out.append(f"data/{config.study_settings(s)['SPLITS_FILE']}")
    return out


def other_study_files() -> set[str]:
    """The splits and conditions files of the other studies (repository-relative) that no layer of this study
    lists: every other study's conditions file and the splits file of every later study (an earlier study's
    splits file is an input of this one, earlier_splits_files)."""
    out: set[str] = set()
    for s in config.studies():
        if s == config.STUDY:
            continue
        row = config.study_settings(s)
        out |= {f"data/{row['SPLITS_FILE']}", f"tasks/{row['CONDITIONS_FILE']}"}
    return out - set(earlier_splits_files())


def earlier_splits_problems(root: Path) -> list[str]:
    """F1: the current splits file was drawn against the earlier studies' splits files as they are now. A splits
    file that records an earlier one (`<study>_splits`, its file and sha256, as v2's records v1's) must name its
    path and its present sha256."""
    path = root / "data" / config.SPLITS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return [f"data/{config.SPLITS_FILE} does not read: {e}"]
    problems = []
    for rel in earlier_splits_files():
        study = next(s for s in config.studies() if f"data/{config.study_settings(s)['SPLITS_FILE']}" == rel)
        rec = data.get(f"{study}_splits") if isinstance(data, dict) else None
        if rec is None:
            continue
        p = root / rel
        now = sha256_file(p) if p.is_file() else None
        recorded = rec.get("sha256") if isinstance(rec, dict) else None
        if not isinstance(rec, dict) or rec.get("file") != rel or recorded != now:
            problems.append(f"data/{config.SPLITS_FILE} was drawn against another {rel} (it records sha256 "
                            f"{recorded}, the file has {now}): draw it again with scripts/make_splits.py")
    return problems


def _later_than(study: str, earlier: str) -> bool:
    """Whether `study` comes after `earlier` in config.studies()."""
    order = config.studies()
    if study not in order:
        raise FreezeError(f"unknown study {study!r} (one of {', '.join(order)})")
    return order.index(study) > order.index(earlier)


def gateway_script(study: str | None = None) -> str:
    """The experiment gateway's start script of a study (default: the current one), repository-relative. v1 and v2
    share scripts/gateway_experiment.sh, which their F1 hashes, so it never changes; a later study has its own,
    scripts/gateway_experiment_<study>.sh (v3: scripts/gateway_experiment_v3.sh), which accepts only that study."""
    study = config.STUDY if study is None else study
    return f"scripts/gateway_experiment_{study}.sh" if _later_than(study, "v2") else "scripts/gateway_experiment.sh"


def study_code(layer_id: str, study: str | None = None) -> list[str]:
    """The code files a study after v2 adds to a layer ([] for v1 and v2)."""
    study = config.STUDY if study is None else study
    if layer_id not in LAYER_IDS:
        raise FreezeError(f"unknown layer {layer_id!r} (one of {', '.join(LAYER_IDS)})")
    return list(STUDY_CODE_SINCE_V2[layer_id]) if _later_than(study, "v2") else []


def study_extra_files(layer_id: str, study: str | None = None) -> list[str]:
    """The files a study after v2 adds to a layer (repository-relative, every one required), from the study's own
    settings; [] for v1 and v2, whose layers stay as they were frozen. F1: the task loader, the planted spec of
    every task with a planted variant (PLANTED_TASKS: tasks/<PLANTED_PROMPTS>/<task>.json) and their hash list next to the planted
    folder (tasks/v3/PLANTED.sha256 for v3) and, when the study runs cord, its near-duplicate list beside it
    (tasks/v3/cord_neardup.json, fix C12); F2: the witnesses and the relations file (tasks/<REPAIR_RELATIONS>);
    F3: the repair code and the study's planted registry (tasks/<PLANTED_REGISTRY>). F3 already takes the study's
    conditions file (tasks/<CONDITIONS_FILE>)."""
    study = config.STUDY if study is None else study
    out = study_code(layer_id, study)
    if not out:
        return []
    row = config.study_settings(study)
    if layer_id == "F1" and row["PLANTED_PROMPTS"]:
        planted = PurePosixPath("tasks", row["PLANTED_PROMPTS"])
        out += [f"{planted}/{t}.json" for t in row["PLANTED_TASKS"]] + [f"{planted.parent}/{PLANTED_LIST}"]
        if "cord" in row["STUDY_TASKS"]:
            out.append(f"{planted.parent}/cord_neardup.json")   # fix C12: the near-duplicate cord list, gold-free
    if layer_id == "F2" and row["REPAIR_RELATIONS"]:
        out.append(f"tasks/{row['REPAIR_RELATIONS']}")
    if layer_id == "F3":
        out.append(f"tasks/{row['PLANTED_REGISTRY']}")
    return out


def study_patterns(layer_id: str, study: str | None = None) -> list[str]:
    """The globs a study after v2 adds to a layer, so a file added to its planted folder after F1 is found (the
    one-level globs of tasks/ never reach it); [] for v1 and v2."""
    study = config.STUDY if study is None else study
    if layer_id != "F1" or not study_code(layer_id, study):
        return []
    planted = config.study_settings(study)["PLANTED_PROMPTS"]
    return [f"tasks/{planted}/*"] if planted else []


def study_hash_lists(study: str | None = None) -> list[tuple[str, tuple[str, ...]]]:
    """The hash lists a study after v2 adds to F1, each with the folders beside it its names may sit in: the
    planted specs' list and the planted folder (v3: tasks/v3/PLANTED.sha256 and tasks/v3/planted/)."""
    study = config.STUDY if study is None else study
    lists = [rel for rel in study_extra_files("F1", study) if rel.endswith(f"/{PLANTED_LIST}")]
    if not lists:
        return []
    return [(rel, (PurePosixPath(config.study_settings(study)["PLANTED_PROMPTS"]).name,)) for rel in lists]


# --------------------------------------------------------------------------- small helpers

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def now_utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def display_path(path: str | Path, root: Path) -> str:
    """A path as it may be written into a freeze: relative to the repo, or under ~, never with a user name."""
    p = Path(path).expanduser()
    try:
        return p.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        pass
    home = Path.home().resolve()
    try:
        return "~/" + p.resolve().relative_to(home).as_posix()
    except ValueError:
        return p.as_posix()


def git_state(path: Path) -> dict[str, Any]:
    """Commit and tracked changes of a checkout, by read-only git commands (no index refresh is written)."""
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(["git", "--no-optional-locks", "-C", str(path), *args], capture_output=True,
                                 text=True, timeout=20, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    commit = run("rev-parse", "--verify", "-q", "HEAD")
    status = run("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit or None, "dirty": None if status is None else bool(status)}


def task_ids(root: Path) -> list[str]:
    """Task ids, from the parse profiles (one per task spec)."""
    return sorted(p.name[: -len(".parse.json")] for p in (root / "tasks").glob("*.parse.json"))


def check_hash_list(root: Path, list_path: str, folders: Sequence[str] = ("prompts",)) -> list[str]:
    """Problems with a `<sha256>  <file>` list whose files sit next to it or in one of `folders` beside it
    (tasks/prompts/ for the spec lists)."""
    lp = root / list_path
    if not lp.is_file():
        return [f"missing: {list_path}"]
    problems = []
    entries = 0
    for line in lp.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            problems.append(f"{list_path}: unreadable line {line!r}")
            continue
        entries += 1
        digest, name = parts[0], parts[1].strip()
        candidates = [lp.parent / name] + [lp.parent / f / name for f in folders]
        target = next((c for c in candidates if c.is_file()), None)
        if target is None:
            problems.append(f"{list_path}: {name} is missing")
        elif sha256_file(target) != digest:
            problems.append(f"{list_path}: {name} does not match its hash")
    if not entries:
        problems.append(f"{list_path} lists no files")
    return problems


def _float_env(env: Mapping[str, str], name: str) -> float | None:
    try:
        return float(env[name])
    except (KeyError, ValueError):
        return None


# --------------------------------------------------------------------------- the experiment gateway's settings

def gateway_env(root: Path, script: Path | None = None) -> dict[str, str]:
    """The GATEWISE_* settings the study's gateway script (gateway_script) starts the instance with (its --print
    mode)."""
    script = script or root / gateway_script()
    if not script.is_file():
        raise FreezeError(f"missing: {display_path(script, root)}")
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", ""),
           "CR_REPO": str(root), "CR_STUDY": config.STUDY}
    out = subprocess.run(["/bin/sh", str(script), "--print"], capture_output=True, text=True, env=env,
                         timeout=30, check=False)
    if out.returncode != 0:
        raise FreezeError(f"{script.name} --print failed: {out.stderr.strip()}")
    settings = {}
    for line in out.stdout.splitlines():
        name, sep, value = line.partition("=")
        if sep and name.startswith("GATEWISE_"):
            settings[name] = value
    return settings


def gateway_problems(env: Mapping[str, str]) -> list[str]:
    """Where the script disagrees with the client's config (the settings both sides must share)."""
    problems = []
    expected = dict(config.EXPERIMENT_GATEWAY_ENV)
    for name in sorted(set(expected) | set(env)):
        if name == "GATEWISE_CALL_LOG":
            continue
        if env.get(name) != expected.get(name):
            problems.append(f"gateway setting {name}: script {env.get(name)!r}, config {expected.get(name)!r}")
    log = env.get("GATEWISE_CALL_LOG")
    if not log or not os.path.isabs(log):
        problems.append(f"gateway setting GATEWISE_CALL_LOG must be an absolute path, got {log!r}")
    elif Path(log).resolve() != Path(config.CALL_LOG).resolve():
        problems.append(f"gateway setting GATEWISE_CALL_LOG {log!r} is not config.CALL_LOG {str(config.CALL_LOG)!r}")
    if env.get("GATEWISE_PORT") != str(config.EXPERIMENT_GATEWAY_URL.rsplit(":", 1)[-1]).strip("/"):
        problems.append("gateway setting GATEWISE_PORT does not match config.EXPERIMENT_GATEWAY_URL")
    try:
        timeouts = json.loads(env.get("GATEWISE_TIMEOUTS", "{}"))
    except json.JSONDecodeError:
        timeouts = {}
        problems.append("gateway setting GATEWISE_TIMEOUTS is not JSON")
    default = _float_env(env, "GATEWISE_DEFAULT_TIMEOUT_S")
    for model, seconds in sorted(config.MODEL_TIMEOUT_S.items()):
        gateway_s = timeouts.get(model, default)
        if gateway_s is None or float(gateway_s) != float(seconds):
            problems.append(f"X-Deadline-Ms of {model} ({seconds} s) is not the gateway timeout ({gateway_s} s)")
    if default is not None and float(config.MODEL_TIMEOUT_DEFAULT_S) != default:
        problems.append("config.MODEL_TIMEOUT_DEFAULT_S is not GATEWISE_DEFAULT_TIMEOUT_S")
    try:
        buckets = json.loads(env.get("GATEWISE_MODEL_BUCKETS", "{}"))
    except json.JSONDecodeError:
        buckets = {}
        problems.append("gateway setting GATEWISE_MODEL_BUCKETS is not JSON")
    for model in sorted(models_used()):
        if model not in buckets:
            problems.append(f"gateway bucket for {model} is not named (it would get the small default bucket)")
    return problems


# --------------------------------------------------------------------------- the probe

def models_used() -> set[str]:
    names = {config.TASK_MODEL, config.CRITIC_MODEL, config.CONFIRM_MODEL, config.INDUCER_MODEL,
             config.SECOND_MODEL, config.CONTRADICTION_MODEL, config.REFLECT_MODEL, config.STRONG_CRITIC_MODEL}
    return names | set(config.MODEL_DIGESTS)


def _get_json(url: str, *, body: Mapping[str, Any] | None = None, timeout_s: float = 10.0) -> Any:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="GET" if body is None else "POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_service_env(plists: Sequence[str | Path] | None = None) -> dict[str, Any]:
    """The Ollama service's environment from its launchd plist (the first one found)."""
    paths: list[Path] = []
    for pattern in (plists if plists is not None else PLIST_GLOBS):
        paths += [Path(p) for p in sorted(glob.glob(os.path.expanduser(str(pattern))))]
    for p in paths:
        try:
            with open(p, "rb") as f:
                data = plistlib.load(f)
        except (OSError, plistlib.InvalidFileException):
            continue
        env = data.get("EnvironmentVariables") or {}
        return {"plist": display_path(p, ROOT), "env": {k: env[k] for k in sorted(env) if k in OLLAMA_SERVICE_KEYS}}
    return {"plist": None, "env": {}}


def probe_ollama(url: str = OLLAMA_URL, models: Sequence[str] | None = None) -> dict[str, Any]:
    """Ollama's version and each model's full digest and settings (metadata endpoints only)."""
    base = url.rstrip("/")
    version = _get_json(base + "/api/version").get("version")
    tags = {m.get("name"): m for m in _get_json(base + "/api/tags").get("models", []) if isinstance(m, dict)}
    out: dict[str, Any] = {}
    for name in sorted(models if models is not None else models_used()):
        tag = tags.get(name)
        if tag is None:
            out[name] = {"present": False}
            continue
        entry: dict[str, Any] = {"present": True, "digest": tag.get("digest"), "size": tag.get("size")}
        try:
            show = _get_json(base + "/api/show", body={"model": name})
        except (urllib.error.URLError, OSError, ValueError):
            show = {}
        entry["details"] = show.get("details") or tag.get("details") or {}
        entry["parameters"] = show.get("parameters", "")
        entry["template_sha256"] = hashlib.sha256(str(show.get("template", "")).encode("utf-8")).hexdigest()
        entry["capabilities"] = show.get("capabilities") or []
        out[name] = entry
    return {"url": base, "version": version, "models": out}


def gatewise_code(gatewise_dir: Path) -> dict[str, Any]:
    """Commit, tracked changes and a hash of the gateway's own code (read only)."""
    files = sorted((gatewise_dir / "gateway").glob("*.py"))
    code = hashlib.sha256()
    for p in files:
        code.update(p.name.encode("utf-8") + b"\0" + p.read_bytes() + b"\0")
    state = git_state(gatewise_dir)
    state["code_sha256"] = code.hexdigest() if files else None
    for name in ("pyproject.toml", "uv.lock"):
        p = gatewise_dir / name
        state[name] = sha256_file(p) if p.is_file() else None
    return state


@dataclass
class Probe:
    """Where the environment of F1 is read from. Tests point it at stub servers and temporary folders."""

    ollama_url: str = OLLAMA_URL
    gatewise_dir: Path | None = None
    plists: Sequence[str | Path] | None = None

    def __call__(self, root: Path) -> dict[str, Any]:
        gw = self.gatewise_dir or root.parent / "gatewise"
        return {"gatewise": gatewise_code(gw), "ollama": probe_ollama(self.ollama_url),
                "ollama_service": ollama_service_env(self.plists)}


def environment_problems(envr: Mapping[str, Any]) -> list[str]:
    """Where the probed environment differs from the pinned version and digests."""
    problems = []
    ollama = envr.get("ollama") or {}
    if ollama.get("version") != config.OLLAMA_VERSION:
        problems.append(f"Ollama version {ollama.get('version')!r} is not the pinned {config.OLLAMA_VERSION!r}")
    models = ollama.get("models") or {}
    for name in sorted(models_used()):
        m = models.get(name) or {}
        if not m.get("present"):
            problems.append(f"model {name} is not installed")
            continue
        pinned = config.MODEL_DIGESTS.get(name)
        if pinned and not str(m.get("digest", "")).startswith(pinned):
            problems.append(f"model {name} digest {m.get('digest')!r} does not start with the pinned {pinned!r}")
    if not (envr.get("gatewise") or {}).get("code_sha256"):
        problems.append("no gatewise checkout found (gateway/*.py)")
    return problems


def service_problems(envr: Mapping[str, Any]) -> list[str]:
    """Where the Ollama service settings differ from PINNED_SERVICE (checked when F1 is written; later checks
    compare them with what F1 recorded)."""
    svc = envr.get("ollama_service") or {}
    if not svc.get("plist"):
        return ["no Ollama launchd plist found, so flash attention and the KV cache type cannot be checked "
                "(Probe(plists=...) names another one)"]
    env = svc.get("env") or {}
    problems = []
    for name, allowed in sorted(PINNED_SERVICE.items()):
        if str(env.get(name, "")).strip().lower() not in allowed:
            problems.append(f"Ollama service {name} is {env.get(name)!r}, pinned {allowed[0]!r}")
    return problems


def config_sha256() -> str:
    """The config hash F3 freezes: every setting except CONFIG_HASH_EXCLUDE (and paths)."""
    return config.sha256(exclude=CONFIG_HASH_EXCLUDE)


# --------------------------------------------------------------------------- layers

@dataclass
class Layer:
    id: str
    title: str
    before: str
    required: Callable[[Path], list[str]]            # files that must exist (repo-relative)
    patterns: Sequence[str]                          # every existing match is hashed too (repo-relative globs)
    settings: Callable[[Path, Mapping[str, Any]], dict[str, Any]]
    code: Sequence[str] = ()                         # files that must not hold a builder's stub
    amendable: frozenset[str] = frozenset()
    groups: Mapping[str, Sequence[str]] = field(default_factory=dict)
    provenance: Sequence[str] = ()                   # recorded, never compared (scripts that only orchestrate)


def _f1_required(root: Path) -> list[str]:
    ids = task_ids(root)
    if not ids:
        raise FreezeError("no task parse profiles in tasks/")
    req = [f"tasks/{i}.json" for i in ids] + [f"tasks/{i}.parse.json" for i in ids]
    req += [f"tasks/prompts/{i}.base_prompt.txt" for i in ids] + [f"tasks/prompts/{i}.planted_prompt.txt" for i in ids]
    req += list(SPEC_LISTS) + [f"data/{config.SPLITS_FILE}"] + earlier_splits_files()
    req += [f"data/{i}/items.jsonl" for i in ids] + [f"reference/{i}/reference.jsonl" for i in ids]
    req += F1_CODE + [gateway_script()] + study_extra_files("F1")
    return req


F1_CLIENT = ["checked_reasons/llm.py", "checked_reasons/cache.py"]
F1_PARSER = ["checked_reasons/task.py", "checked_reasons/evidence.py", "checked_reasons/types.py"]
F1_CODE = F1_CLIENT + F1_PARSER


def _f1_settings(root: Path, extra: Mapping[str, Any]) -> dict[str, Any]:
    env = gateway_env(root)
    shown = dict(env)
    if "GATEWISE_CALL_LOG" in shown:
        shown["GATEWISE_CALL_LOG"] = display_path(shown["GATEWISE_CALL_LOG"], root)
    out = {
        "tasks": task_ids(root),
        "task_requests": {
            t: {"model": config.TASK_MODEL, "temperature": config.TEMPERATURE, "think": config.THINK,
                "seed": config.SEED, "max_tokens": config.task_max_tokens(t),
                "length_retry_factor": config.LENGTH_RETRY_FACTOR,
                "length_retry_roles": list(llm.LENGTH_RETRY_ROLES)}
            for t in task_ids(root)
        },
        "client": {
            "client_id": config.CLIENT_ID, "chat_path": config.CHAT_PATH, "max_tries": config.MAX_TRIES,
            "retry_statuses": list(config.RETRY_STATUSES), "no_retry_statuses": list(config.NO_RETRY_STATUSES),
            "model_timeout_s": dict(config.MODEL_TIMEOUT_S), "model_timeout_default_s": config.MODEL_TIMEOUT_DEFAULT_S,
            "experiment_gateway_url": config.EXPERIMENT_GATEWAY_URL, "socket_slack_s": llm.SOCKET_SLACK_S,
            "retry_backoff_s": llm.RETRY_BACKOFF_S, "retry_wait_max_s": llm.RETRY_WAIT_MAX_S,
        },
        "gateway_env": shown,
        "pinned": {"ollama_version": config.OLLAMA_VERSION, "model_digests": dict(config.MODEL_DIGESTS)},
    }
    if _later_than(config.STUDY, "v2"):
        # the tasks the study runs, those with a planted variant and the folder its planted prompts come from, which the task passes read
        # before F3 records the config hash
        out["study_tasks"] = {"STUDY_TASKS": list(config.STUDY_TASKS), "PLANTED_TASKS": list(config.PLANTED_TASKS),
                              "PLANTED_PROMPTS": config.PLANTED_PROMPTS}
    return out


def _f2_settings(root: Path, extra: Mapping[str, Any]) -> dict[str, Any]:
    from checked_reasons import verdicts
    try:
        question = verdicts.question_sha256()
    except NotImplementedError as e:
        raise FreezeError(f"verdicts.question_sha256 is not built yet ({e})") from None
    names = ("WINDOW", "WINDOW_BEFORE", "WINDOW_AFTER", "WHOLE_INPUT_MAX_CHARS", "PRESENCE_SHARE",
             "PRESENCE_MIN_TOKEN_CHARS", "QUOTE_MAX_WORDS", "SAME_JACCARD", "PEERS", "PEER_CHARS", "CHUNK_CHARS",
             "CHUNK_OVERLAP", "PASSAGE_WIDTH", "RETRIEVE_K", "RETRIEVE_MIN_GAP", "QUERY_PEERS", "QUERY_PEER_TOKENS",
             "MENU_BY_TYPE", "NO_RECOVERY", "QUOTE_CHECK", "SECOND_ANSWER", "SELF_CONSISTENCY", "CRITIC_MODEL",
             "CONFIRM_MODEL", "SECOND_MODEL", "CONTRADICTION_MODEL", "INDUCER_MODEL", "REFLECT_MODEL",
             "STRONG_CRITIC_MODEL", "CRITIC_MAX_TOKENS", "CONFIRM_MAX_TOKENS", "INDUCER_MAX_TOKENS",
             "SECOND_MAX_TOKENS", "CONTRADICTION_MAX_TOKENS", "REFLECT_FEEDBACK_MAX_TOKENS",
             "REFLECT_EDIT_MAX_TOKENS", "TASK_MAX_TOKENS", "TASK_MAX_TOKENS_DEFAULT")
    return {"verdict_question_sha256": question,
            "judge_settings": {n: _jsonable(getattr(config, n, None)) for n in names}}


THRESHOLDS = ("MIN_SUPPORT", "HIT_RATE", "MAX_FALSE_FIRE", "BREAK_ALLOWANCE", "MAX_COLUMN_REVOLT", "COVERAGE_FLOOR",
              "ACT_ON_SUPPORT", "CONFIRM_CLEARS", "CONFIRM_MIN_WORDS", "SECOND_ANSWER", "SELF_CONSISTENCY",
              "RESPECT_VENTURE", "NO_RECOVERY", "MENU_BY_TYPE", "ARCHETYPE_SCOPE", "WINDOW", "PRESENCE_SHARE",
              "QUOTE_MAX_WORDS", "SAME_JACCARD", "PEERS", "PEER_CHARS", "INDUCER_REJECTED", "INDUCER_ACCEPTED",
              "INDUCER_VALUE_CHARS", "DISC_TARGETS", "DISC_CONTROLS", "ROUNDS", "SEED", "FOLD_SEEDS", "QUOTE_CHECK",
              "DISC_TEST", "REVERIFY", "REVOLT_GUARD", "LANES")
# Thresholds added after v1 ran, recorded by the freezes of a later study only (so v1's F3 settings still check).
THRESHOLDS_SINCE_V1 = ("K1_FIELD_MIN", "K3_TEST", "K3_ALPHA")
# Settings added for v3 that decide what a run does (the witnesses, the repair source, REFLECT's budget, the planted
# prompts), recorded by the freezes of a study after v2 only (so v1's and v2's F3 settings still check).
THRESHOLDS_SINCE_V2 = ("REPAIR_VERDICTS", "REPAIR_LEXICAL", "REPAIR_RELATIONS", "REPAIR_SOURCE", "REFLECT_BUDGET",
                       "REFLECT_BUDGET_ROUNDS", "PLANTED_PROMPTS")


def thresholds() -> tuple[str, ...]:
    """The thresholds F3 records for the current study."""
    out = THRESHOLDS if config.STUDY == "v1" else THRESHOLDS + THRESHOLDS_SINCE_V1
    return out + THRESHOLDS_SINCE_V2 if _later_than(config.STUDY, "v2") else out


def _f3_settings(root: Path, extra: Mapping[str, Any]) -> dict[str, Any]:
    from checked_reasons import instruct
    try:
        templates = instruct.template_sha256()
    except NotImplementedError as e:
        raise FreezeError(f"instruct.template_sha256 is not built yet ({e})") from None
    room = extra.get("room_gate")
    room = default_room_gate() if room is None else room
    out = {"config_sha256": config_sha256(), "config_sha256_excludes": list(CONFIG_HASH_EXCLUDE),
           "thresholds": {n: _jsonable(getattr(config, n, None)) for n in thresholds()},
           "template_sha256": templates, "room_gate_file": room}
    if _later_than(config.STUDY, "v2"):
        # a place setting, so outside config_sha256: F3 records which registry the study names (v3 and later)
        out["planted_registry"] = config.PLANTED_REGISTRY
    return out


def _f2_required(root: Path) -> list[str]:
    return list(F2_CODE) + study_extra_files("F2")


F2_CODE = ["checked_reasons/verdicts.py", "checked_reasons/critic.py", "checked_reasons/second.py",
           "checked_reasons/retrieve.py"]
F3_CODE = ["checked_reasons/instruct.py", "checked_reasons/prompts.py", "checked_reasons/induce.py",
           "checked_reasons/verify.py", "checked_reasons/apply.py", "checked_reasons/records.py",
           "checked_reasons/loop.py", "checked_reasons/conditions.py", "checked_reasons/reflect.py",
           "checked_reasons/critique_only.py"]


def _f3_required_for(room_gate: str) -> Callable[[Path], list[str]]:
    def required(root: Path) -> list[str]:
        scorers = sorted(p.relative_to(root).as_posix() for p in (root / "cr_eval").glob("*.py"))
        if not scorers:
            raise FreezeError("no scorers in cr_eval/")
        room = [room_gate] if room_gate else []
        return (F3_CODE + [f"tasks/{config.CONDITIONS_FILE}", "tasks/planted_registry.json"] + study_extra_files("F3")
                + room + scorers)
    return required


def _jsonable(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, Path):
        return v.as_posix()
    return v


def layer(layer_id: str, *, room_gate: str | None = None) -> Layer:
    room_gate = default_room_gate() if room_gate is None else room_gate
    if layer_id == "F1":
        return Layer("F1", "task layer", "any task-model call on dev or held-out", _f1_required,
                     ["tasks/*.json", "tasks/*.parse.json", "tasks/prompts/*", "tasks/*.sha256", "data/**/*",
                      "reference/**/*"] + study_patterns("F1"),
                     _f1_settings, code=F1_CODE + study_code("F1"),
                     amendable=frozenset(F1_PARSER),
                     groups={"client": F1_CLIENT, "parser": F1_PARSER},
                     provenance=["scripts/fetch_*.py", "scripts/build_*.py", "scripts/make_splits.py",
                                 "scripts/run_task_passes.py", "scripts/freeze.py", "pyproject.toml", "uv.lock"])
    if layer_id == "F2":
        return Layer("F2", "judge layer", "any critic or second-read call", _f2_required, [], _f2_settings,
                     code=F2_CODE + study_code("F2"), provenance=["scripts/run_judges.py"])
    if layer_id == "F3":
        return Layer("F3", "loop layer", "any staged re-run", _f3_required_for(room_gate), ["cr_eval/*.py"],
                     _f3_settings, code=F3_CODE + study_code("F3"),
                     provenance=["scripts/run_night.py", "scripts/score_all.py", "scripts/open_reference.py",
                                 "scripts/seal.py", "scripts/report_reasons.py", "scripts/budget.py",
                                 "scripts/power.py"])
    raise FreezeError(f"unknown layer {layer_id!r} (one of {', '.join(LAYER_IDS)})")


def _excluded(rel: str, layer_id: str) -> bool:
    name = rel.rsplit("/", 1)[-1]
    if layer_id == "F1" and rel.startswith("tasks/") and "/" not in rel[len("tasks/"):] and name in NOT_SPECS:
        return True    # the conditions files and planted_registry.json are F3's
    if rel in other_study_files():
        return True    # another study's conditions file, or a later study's splits file
    if name.endswith("opened.json"):
        return True    # an opening's marker is written after the freezes by design
    return name.startswith(".") or name.endswith((".pyc", ".tmp", ".partial")) or "/__pycache__/" in f"/{rel}"


def layer_files(lay: Layer, root: Path) -> dict[str, str]:
    """Every file of a layer with its sha256 (required files must exist)."""
    files: dict[str, str] = {}
    missing = []
    for rel in lay.required(root):
        p = root / rel
        if not p.is_file():
            missing.append(rel)
        else:
            files[rel] = sha256_file(p)
    if missing:
        raise FreezeError("missing: " + ", ".join(missing))
    for rel in _matches(lay, root):
        files.setdefault(rel, sha256_file(root / rel))
    return dict(sorted(files.items()))


def _matches(lay: Layer, root: Path, patterns: Sequence[str] | None = None) -> list[str]:
    out = []
    for pattern in (lay.patterns if patterns is None else patterns):
        for p in root.glob(pattern):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                if not _excluded(rel, lay.id):
                    out.append(rel)
    return sorted(set(out))


def stub_problems(lay: Layer, root: Path) -> list[str]:
    return [f"{rel} is still a stub" for rel in lay.code
            if (root / rel).is_file() and STUB_MARK in (root / rel).read_text(encoding="utf-8")]


# --------------------------------------------------------------------------- build, write, check

def frozen_path(layer_id: str, frozen_dir: Path) -> Path:
    return frozen_dir / f"{layer_id}.json"


def amendments_path(layer_id: str, frozen_dir: Path) -> Path:
    return frozen_dir / f"{layer_id}.amendments.jsonl"


def _earlier(layer_id: str) -> list[str]:
    return list(LAYER_IDS[: LAYER_IDS.index(layer_id)])


def build(layer_id: str, *, root: Path = ROOT, frozen_dir: Path | None = None,
          probe: Callable[[Path], dict[str, Any]] | None = None, room_gate: str | None = None,
          require_earlier: bool = True) -> dict[str, Any]:
    """The manifest of a layer, after every check that guards it; raises FreezeError when one fails."""
    root = Path(root)
    frozen_dir = Path(frozen_dir) if frozen_dir is not None else default_frozen_dir(root)
    room_gate = default_room_gate() if room_gate is None else room_gate
    lay = layer(layer_id, room_gate=room_gate)
    problems = stub_problems(lay, root)
    requires = {}
    if require_earlier:
        for e in _earlier(layer_id):
            problems += [f"{e}: {p}" for p in check(e, root=root, frozen_dir=frozen_dir)]
            fp = frozen_path(e, frozen_dir)
            if fp.is_file():
                requires[e] = sha256_file(fp)
    if layer_id == "F1":
        for lp in SPEC_LISTS:
            problems += check_hash_list(root, lp)
        for lp, folders in study_hash_lists():
            problems += check_hash_list(root, lp, folders)
        problems += earlier_splits_problems(root)
    files = layer_files(lay, root)
    settings = lay.settings(root, {"room_gate": room_gate})
    if layer_id == "F1":
        problems += gateway_problems(gateway_env(root))
    environment: dict[str, Any] | None = None
    if layer_id == "F1" and probe is not None:
        environment = probe(root)
        problems += environment_problems(environment) + service_problems(environment)
    if problems:
        raise FreezeError("refused:\n  " + "\n  ".join(problems))
    return {
        "layer": layer_id,
        "title": lay.title,
        "before": lay.before,
        "created_at": now_utc(),
        "code": {**git_state(root), "note": "the file hashes below are what the freeze guarantees"},
        "requires": requires,
        "groups": {g: list(v) for g, v in lay.groups.items()},
        "amendable": sorted(lay.amendable),
        "files": files,
        "files_sha256": sha256_json(files),
        "provenance": {rel: sha256_file(root / rel) for rel in _matches(lay, root, lay.provenance)},
        "settings": settings,
        "settings_sha256": sha256_json(settings),
        "environment": environment,
    }


def write(layer_id: str, *, root: Path = ROOT, frozen_dir: Path | None = None,
          probe: Callable[[Path], dict[str, Any]] | None = None, room_gate: str | None = None) -> Path:
    """Build and write F<n>.json; an existing freeze is never overwritten. F1 needs the probe."""
    root = Path(root)
    frozen_dir = Path(frozen_dir) if frozen_dir is not None else default_frozen_dir(root)
    target = frozen_path(layer_id, frozen_dir)
    if target.exists():
        raise FreezeError(f"{display_path(target, root)} exists: a freeze is written once")
    if layer_id == "F1" and probe is None:
        raise FreezeError("F1 records the Ollama version, model digests and gatewise commit: it needs the probe")
    manifest = build(layer_id, root=root, frozen_dir=frozen_dir, probe=probe, room_gate=room_gate)
    frozen_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def read_amendments(layer_id: str, frozen_dir: Path) -> list[dict[str, Any]]:
    """The amendment records in file order; a line that is not a JSON object becomes {"unreadable_line": n}."""
    p = amendments_path(layer_id, frozen_dir)
    if not p.is_file():
        return []
    out: list[dict[str, Any]] = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            rec = None
        out.append(rec if isinstance(rec, dict) else {"unreadable_line": n})
    return out


def _apply_amendments(manifest: Mapping[str, Any], amendments: Sequence[Mapping[str, Any]]
                      ) -> tuple[dict[str, str], list[str]]:
    """(the frozen hashes with every valid amendment applied in order, the amendments that are not valid).

    Valid: a readable record of this layer, for a file the manifest lists as amendable, with a reason, whose
    from_sha256 is the file's hash at that point. Anything else is never applied (a line added by hand cannot
    launder a change to a file that may not change) and is reported."""
    layer_id = manifest.get("layer")
    allowed = set(manifest.get("amendable") or ())
    files = dict(manifest.get("files") or {})
    problems = []
    for a in amendments:
        rel = a.get("path")
        if "unreadable_line" in a:
            problems.append(f"amendments line {a['unreadable_line']} is not a JSON record")
        elif a.get("layer") != layer_id:
            problems.append(f"an amendment of {rel} names layer {a.get('layer')!r}, not {layer_id}")
        elif rel not in allowed:
            problems.append(f"an amendment of {rel}, which may not change after {layer_id}")
        elif not str(a.get("reason") or "").strip():
            problems.append(f"an amendment of {rel} without a reason")
        elif files.get(rel) != a.get("from_sha256") or not a.get("to_sha256"):
            problems.append(f"an amendment of {rel} that does not follow from its frozen hash")
        else:
            files[rel] = a["to_sha256"]
    return files, problems


def effective_hashes(manifest: Mapping[str, Any], amendments: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """The frozen hashes with every valid recorded amendment applied, in order."""
    return _apply_amendments(manifest, amendments)[0]


def check(layer_id: str, *, root: Path = ROOT, frozen_dir: Path | None = None,
          probe: Callable[[Path], dict[str, Any]] | None = None, prefixes: Sequence[str] | None = None,
          settings: bool = True) -> list[str]:
    """Problems with a freeze against the current tree: changed, missing or added files, changed settings, a
    changed earlier freeze, and (with a probe) a changed environment. `prefixes` limits the file check to paths
    under those prefixes (for example ("reference/",) at an opening) and skips the rest."""
    root = Path(root)
    frozen_dir = Path(frozen_dir) if frozen_dir is not None else default_frozen_dir(root)
    fp = frozen_path(layer_id, frozen_dir)
    if not fp.is_file():
        return [f"{layer_id} is not frozen ({display_path(fp, root)} is missing)"]
    manifest = json.loads(fp.read_text(encoding="utf-8"))

    def wanted(rel: str) -> bool:
        return prefixes is None or any(rel.startswith(p) for p in prefixes)

    # An amendment that is not valid is never applied and always reported, even at an opening: it means the
    # freeze record was written by hand.
    frozen, problems = _apply_amendments(manifest, read_amendments(layer_id, frozen_dir))
    for rel, digest in sorted(frozen.items()):
        if not wanted(rel):
            continue
        p = root / rel
        if not p.is_file():
            problems.append(f"missing: {rel}")
        elif sha256_file(p) != digest:
            problems.append(f"changed: {rel}")
    lay = layer(layer_id, room_gate=(manifest.get("settings") or {}).get("room_gate_file", default_room_gate()))
    for rel in _matches(lay, root):
        if rel not in frozen and wanted(rel):
            problems.append(f"added: {rel}")
    if prefixes is not None:
        return problems
    for e, digest in sorted((manifest.get("requires") or {}).items()):
        ep = frozen_path(e, frozen_dir)
        if not ep.is_file() or sha256_file(ep) != digest:
            problems.append(f"{e}.json changed after {layer_id} was written")
    if settings:
        try:
            now = lay.settings(root, {"room_gate": (manifest.get("settings") or {}).get("room_gate_file")})
        except FreezeError as e:
            problems.append(f"settings cannot be recomputed: {e}")
        else:
            old = manifest.get("settings") or {}
            for k in sorted(set(old) | set(now)):
                if old.get(k) != now.get(k):
                    problems.append(f"setting changed: {k}")
    if probe is not None and manifest.get("environment") is not None:
        envr = probe(root)
        old_env = manifest["environment"]
        for k in ("version",):
            if (old_env.get("ollama") or {}).get(k) != (envr.get("ollama") or {}).get(k):
                problems.append(f"environment changed: Ollama {k}")
        old_models = (old_env.get("ollama") or {}).get("models") or {}
        new_models = (envr.get("ollama") or {}).get("models") or {}
        for name in sorted(old_models):
            if (old_models[name] or {}).get("digest") != (new_models.get(name) or {}).get("digest"):
                problems.append(f"environment changed: digest of {name}")
        # The gateway's code and its locked dependencies decide what it does; a new gatewise commit that leaves
        # them as they were (notes, an article) is recorded at F1 but is no change.
        for k in ("code_sha256", "pyproject.toml", "uv.lock"):
            if (old_env.get("gatewise") or {}).get(k) != (envr.get("gatewise") or {}).get(k):
                problems.append(f"environment changed: gatewise {k}")
        if (old_env.get("ollama_service") or {}).get("env") != (envr.get("ollama_service") or {}).get("env"):
            problems.append("environment changed: Ollama service settings")
    return problems


def amend(layer_id: str, rel: str, reason: str, *, root: Path = ROOT, frozen_dir: Path | None = None) -> dict:
    """Record a parse fix after a freeze: only amendable files, with a reason, append-only."""
    root = Path(root)
    frozen_dir = Path(frozen_dir) if frozen_dir is not None else default_frozen_dir(root)
    fp = frozen_path(layer_id, frozen_dir)
    if not fp.is_file():
        raise FreezeError(f"{layer_id} is not frozen")
    if not reason or not reason.strip():
        raise FreezeError("an amendment needs a reason")
    manifest = json.loads(fp.read_text(encoding="utf-8"))
    if rel not in set(manifest.get("amendable") or ()):
        raise FreezeError(f"{rel} may not change after {layer_id} (amendable: {manifest.get('amendable')})")
    current = effective_hashes(manifest, read_amendments(layer_id, frozen_dir)).get(rel)
    if not (root / rel).is_file():
        raise FreezeError(f"missing: {rel}")
    new = sha256_file(root / rel)
    if new == current:
        raise FreezeError(f"{rel} has not changed since {layer_id}")
    record = {"layer": layer_id, "path": rel, "from_sha256": current, "to_sha256": new, "reason": reason.strip(),
              "at": now_utc()}
    with open(amendments_path(layer_id, frozen_dir), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record


# --------------------------------------------------------------------------- command line

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write or check the staged freezes F1, F2 and F3.")
    ap.add_argument("command", help="F1, F2, F3, check or amend")
    ap.add_argument("args", nargs="*", help="check: layers (default all that exist); amend: LAYER PATH")
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--frozen-dir", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the manifest, write nothing")
    ap.add_argument("--no-probe", action="store_true", help="with --dry-run: skip Ollama and gatewise")
    ap.add_argument("--probe", action="store_true", help="check: also compare Ollama and gatewise")
    ap.add_argument("--ollama-url", default=OLLAMA_URL)
    ap.add_argument("--gatewise-dir", type=Path, default=None)
    ap.add_argument("--room-gate", default=None,
                    help="F3: the room gate result file (default: the study's, results/room_gate.json for v1, none "
                         "for v2 and v3)")
    ap.add_argument("--reason", default="", help="amend: why the file changed")
    a = ap.parse_args(argv)
    root = a.root.resolve()
    frozen_dir = a.frozen_dir or (Path(config.FROZEN_DIR) if root == ROOT else default_frozen_dir(root))
    probe = Probe(a.ollama_url, a.gatewise_dir)
    try:
        if a.command in LAYER_IDS:
            if a.dry_run:
                m = build(a.command, root=root, frozen_dir=frozen_dir, room_gate=a.room_gate,
                          probe=None if a.no_probe else probe)
                print(json.dumps(m, indent=1))
                return 0
            path = write(a.command, root=root, frozen_dir=frozen_dir, probe=probe, room_gate=a.room_gate)
            print(f"wrote {display_path(path, root)}")
            return 0
        if a.command == "check":
            layers = a.args or [x for x in LAYER_IDS if frozen_path(x, frozen_dir).is_file()]
            if not layers:
                print("nothing is frozen yet")
                return 1
            bad = 0
            for x in layers:
                problems = check(x, root=root, frozen_dir=frozen_dir, probe=probe if a.probe else None)
                print(f"{x}: {'ok' if not problems else 'FAILED'}")
                for p in problems:
                    print(f"  {p}")
                bad += bool(problems)
            return 1 if bad else 0
        if a.command == "amend":
            if len(a.args) != 2:
                ap.error("amend takes LAYER PATH")
            rec = amend(a.args[0], a.args[1], a.reason, root=root, frozen_dir=frozen_dir)
            print(f"amended {rec['path']} in {rec['layer']}; log the fix in notes/decisions.md")
            return 0
        ap.error(f"unknown command {a.command!r}")
    except FreezeError as e:
        print(str(e), file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
