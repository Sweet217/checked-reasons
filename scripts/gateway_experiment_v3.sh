#!/bin/sh
# Start the experiment gatewise instance on :8100 for study v3, next to the live one on :8000, which it never touches.
#
#   CR_STUDY=v3 scripts/gateway_experiment_v3.sh            start it in the foreground (stop it with Ctrl-C)
#   CR_STUDY=v3 scripts/gateway_experiment_v3.sh --print    print the GATEWISE_* settings it would start with, exit
#
# v3's copy of the v2 branch of scripts/gateway_experiment.sh, which v1's and v2's F1 hash, so that script never
# changes; v3's F1 hashes this one instead (scripts/freeze.py, gateway_script). The settings are the same, line for
# line; only the call log and the start record are v3's. It accepts only CR_STUDY=v3: any other value, or none,
# exits 2 before anything is read or written, so a process of another study is never served by it (v1 and v2 use
# scripts/gateway_experiment.sh).
#
# CR_REPO (default: the folder above this script) and CR_GATEWISE_DIR (default: a gatewise checkout next to
# CR_REPO) may be set. The call log is results/v3/calls/v3.jsonl (config.CALL_LOG of a process with CR_STUDY=v3).
# Started (not --print), it first writes results/v3/run/gateway8100.json (its pid, which the gateway keeps, since
# the script execs it; the study; the port; the call log), which the night runner reads before any v3 call.
# Every other GATEWISE_* variable of the calling shell is cleared first, so the instance runs with exactly the
# settings below and the gatewise defaults for the rest. Read the gatewise README ("Run it", the paragraph on a
# second gateway, and "Settings") before changing a line. The client settings that must agree with these lines are
# in checked_reasons/config.py (EXPERIMENT_GATEWAY_ENV, MODEL_TIMEOUT_S, CALL_LOG), and tests check that they do.
#
# Why each line:
# - Own port and key prefix: own buckets and breakers, so the live gateway's quotas are not spent.
# - Same Redis and same shared prefix as the live gateway (GATEWISE_REDIS_URL and GATEWISE_OLLAMA_URL are left at
#   their defaults, which the live gateway also uses): both front the same Ollama, so in-flight leases, timing
#   averages and warm-up flags must be shared, or together they would overfill a queue each thinks is short.
# - One-model chain: qwen3:8b has nothing below it, and qwen2.5:1.5b and qwen3:32b are outside the chain, where
#   the gateway serves a model exactly as asked, with no fallback. The client still refuses any answer whose
#   served model differs from the request or that is marked as a fallback.
# - think false by default: belt and braces, the client sends think false on every call.
# - Bodies logged: the inputs are public data, and the call log is the raw record of every call.
# - Call log path absolute: the gateway runs from its own folder, so a relative path would land inside gatewise.
# - num_ctx 8192 for qwen3:8b and qwen2.5:1.5b (critic prompts with two windows, reflection prompts with failure
#   examples); 4096 keeps qwen3:32b fully on the GPU. Nothing else may call Ollama while this runs: a call at
#   another num_ctx makes Ollama reload the runner.
# - Timeouts 300 s (600 s for qwen3:32b): the client sends the same values as X-Deadline-Ms.
# - Large buckets, named for each of the three models (a model the setting does not name gets the default
#   20,000 tokens at 400 per second, chain or not): a serial runner never waits on them.
# - Client bucket 600 requests refilling at 10 per second: never binds for one runner.
# - One call in flight per model: the runner is serial (two lanes means one call per model).
# - Exclusive group: qwen3:32b and qwen3:8b cannot be loaded together in this Mac's GPU memory.
set -eu

CR_STUDY="${CR_STUDY:-}"
if [ "$CR_STUDY" != "v3" ]; then
  echo "this script serves study v3 only (CR_STUDY=v3), not CR_STUDY '$CR_STUDY': v1 and v2 use" \
    "scripts/gateway_experiment.sh" >&2
  exit 2
fi

here=$(cd "$(dirname "$0")" && pwd -P)
CR_REPO="${CR_REPO:-$(dirname "$here")}"
CR_REPO=$(cd "$CR_REPO" && pwd -P)
CR_GATEWISE_DIR="${CR_GATEWISE_DIR:-$(dirname "$CR_REPO")/gatewise}"
call_log="$CR_REPO/results/v3/calls/v3.jsonl"
run_dir="$CR_REPO/results/v3/run"

for name in $(env | sed -n 's/^\(GATEWISE_[A-Za-z0-9_]*\)=.*/\1/p'); do
  unset "$name"
done

export GATEWISE_PORT=8100
export GATEWISE_KEY_PREFIX=cr2
export GATEWISE_SHARED_PREFIX=gatewise
export GATEWISE_CHAIN=qwen3:8b
export GATEWISE_DEFAULT_THINK=false
export GATEWISE_LOG_BODIES=1
export GATEWISE_CALL_LOG="$call_log"
export GATEWISE_DEFAULT_NUM_CTX=8192
export GATEWISE_NUM_CTX='{"qwen3:32b": 4096}'
export GATEWISE_DEFAULT_TIMEOUT_S=300
export GATEWISE_TIMEOUTS='{"qwen3:32b": 600}'
export GATEWISE_MODEL_BUCKETS='{"qwen3:8b": [200000, 4000], "qwen2.5:1.5b": [200000, 4000], "qwen3:32b": [200000, 4000]}'
export GATEWISE_CLIENT_BUCKET=600,10
export GATEWISE_DEFAULT_MAX_INFLIGHT=1
export GATEWISE_EXCLUSIVE='[["qwen3:32b", "qwen3:8b"]]'

if [ "${1:-}" = "--print" ]; then
  env | grep '^GATEWISE_' | LC_ALL=C sort
  exit 0
fi
if [ "$#" -gt 0 ]; then
  echo "usage: CR_STUDY=v3 $0 [--print]" >&2
  exit 2
fi

if [ ! -f "$CR_GATEWISE_DIR/gateway/__main__.py" ]; then
  echo "no gatewise checkout at $CR_GATEWISE_DIR (set CR_GATEWISE_DIR)" >&2
  exit 1
fi
if command -v lsof >/dev/null 2>&1 && lsof -nP -iTCP:"$GATEWISE_PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "something already listens on port $GATEWISE_PORT; not starting a second instance" >&2
  exit 1
fi

mkdir -p "$(dirname "$GATEWISE_CALL_LOG")"
mkdir -p "$run_dir"
printf '{"pid": %s, "study": "%s", "port": %s, "call_log": "%s", "started": "%s"}\n' "$$" "$CR_STUDY" \
  "$GATEWISE_PORT" "$GATEWISE_CALL_LOG" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$run_dir/gateway8100.json"
cd "$CR_GATEWISE_DIR"
exec uv run python -m gateway
