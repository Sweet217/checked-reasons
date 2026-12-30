"""Full-request response cache.

One append-only JSONL file (default `config.CACHE_DIR / "responses.jsonl"`), one line per answered request:
`{"key", "ts", "body", "response"}`, where `response` is the gateway's JSON answer. The key is a sha256 over the
canonical JSON of the model, the messages and every output-changing parameter of the request body (max_tokens,
temperature, seed, think, and any other field the gateway passes on), so a changed prompt, peer list or setting is
a new request and nothing is paid twice. Fields the gateway ignores because they cannot change the answer (user,
metadata, store, service_tier, stream_options, parallel_tool_calls) are left out of the key, and the body is
normalized the way the gateway normalizes it before Ollama sees it (a `null` field is absent, `developer` is
`system`, text parts are joined with a newline, numbers compare by value), so two bodies the gateway would send
identically share one key. The gateway URL is not part of the key: both instances front the same Ollama.

Lines are never rewritten. put() appends only for a key that is not stored yet, and on load the first line of a
key wins, so the answer a run used stays the answer every later run gets (two processes racing on one request
can each append a line; the first one is kept). A partial last line (a crash during a write) is skipped on load,
and the next append starts on a new line. Appends from several processes are serialized with an advisory lock
where the platform has one; a cache reads lines other processes appended before it reports a miss.

Only answers the client accepts are entries: refusal() is the one check (the served model is the requested one,
no fallback, a message content). put() refuses any other answer, and on load a line that fails the check (written
by hand or by another tool) is counted in `refused_lines` and skipped, so the next accepted answer to that request
is appended and becomes its entry.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Mapping

from . import config

try:  # advisory locks for appends from several processes (not on every platform)
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

CACHE_FILE = "responses.jsonl"

# Request fields the gateway accepts and ignores because they do not change the output.
IGNORED_FIELDS = frozenset({"user", "metadata", "store", "service_tier", "stream_options", "parallel_tool_calls"})
_FLOAT_FIELDS = frozenset({"temperature", "top_p"})
_INT_FIELDS = frozenset({"max_tokens", "seed", "top_k"})


def _norm_content(content: Any) -> Any:
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        if len(parts) == len(content):
            return "\n".join(str(p) for p in parts)
    return content


def _norm_number(name: str, value: Any) -> Any:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return value
    if name in _FLOAT_FIELDS:
        return float(value)
    if name in _INT_FIELDS and float(value).is_integer():
        return int(value)
    return value


def canonical_request(body: Mapping[str, Any]) -> dict[str, Any]:
    """The output-changing part of a request body, normalized (see the module docstring)."""
    out: dict[str, Any] = {}
    for name, value in body.items():
        if value is None or name in IGNORED_FIELDS:
            continue
        if name == "max_completion_tokens":
            name = "max_tokens"
            if body.get("max_tokens") is not None:
                continue
        if name == "messages" and isinstance(value, list):
            msgs = []
            for m in value:
                if not isinstance(m, Mapping):
                    msgs.append(m)
                    continue
                role = m.get("role")
                msgs.append({"role": "system" if role == "developer" else role,
                             "content": _norm_content(m.get("content"))})
            value = msgs
        elif name == "stop" and isinstance(value, str):
            value = [value]
        out[name] = _norm_number(name, value)
    return out


def request_key(body: Mapping[str, Any]) -> str:
    """Hex sha256 of the canonical JSON of the output-changing part of a request body."""
    text = json.dumps(canonical_request(body), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _is_key(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def refusal(model: Any, answer: Any) -> str:
    """Why a gateway answer cannot be used as `model`'s answer, or "" when it can (the client's one check)."""
    if not isinstance(answer, Mapping):
        return "bad_reply: the gateway answer is not a JSON object"
    g = answer.get("gateway")
    if not isinstance(g, Mapping):
        return "refused: the answer has no gateway object, so the served model cannot be checked"
    served = g.get("served_model")
    if served != model:
        return f"refused: served_model {served!r} differs from the requested {model!r}"
    if g.get("fallback") is not False:
        return f"refused: gateway.fallback is {g.get('fallback')!r}"
    choices = answer.get("choices")
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(
        choices[0], Mapping) else None
    if not isinstance(message, Mapping) or not isinstance(message.get("content"), str):
        return "bad_reply: the answer has no message content"
    return ""


class ResponseCache:
    """Append-only cache of gateway answers keyed by request_key()."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else Path(config.CACHE_DIR) / CACHE_FILE
        self._index: dict[str, tuple[int, int]] = {}   # key -> (byte offset, byte length) of its first line
        self._offset = 0                               # bytes of the file already read
        self._lock = threading.Lock()
        self.bad_lines = 0                             # lines skipped on load (partial or not an entry)
        self.refused_lines = 0                         # whole entries whose answer fails refusal() (skipped)
        self.duplicates = 0                            # later lines of a key already stored (ignored)

    # ----------------------------------------------------------------------- reading

    def _refresh(self) -> None:
        """Index the lines appended since the last read (by this or another process)."""
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            self._index.clear()
            self._offset = 0
            return
        if size < self._offset:          # replaced or truncated by hand: start over
            self._index.clear()
            self._offset = 0
        if size == self._offset:
            return
        with open(self.path, "rb") as f:
            f.seek(self._offset)
            pos = self._offset
            for line in f:
                if not line.endswith(b"\n"):
                    break                # a line still being written, or a partial last line: not yet complete
                start, pos = pos, pos + len(line)
                try:
                    entry = json.loads(line.decode("utf-8"))
                    key = entry["key"]
                    if not _is_key(key) or not isinstance(entry.get("response"), dict):
                        raise ValueError("not an entry")
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    self.bad_lines += 1
                    continue
                body = entry.get("body")
                if not isinstance(body, dict) or refusal(body.get("model"), entry["response"]):
                    self.refused_lines += 1
                    continue
                if key in self._index:
                    self.duplicates += 1
                else:
                    self._index[key] = (start, len(line))
            self._offset = pos

    def _read(self, key: str) -> dict[str, Any] | None:
        start, length = self._index[key]
        with open(self.path, "rb") as f:
            f.seek(start)
            entry = json.loads(f.read(length).decode("utf-8"))
        return entry

    def entry(self, body_or_key: Mapping[str, Any] | str) -> dict[str, Any] | None:
        """The whole stored line (key, ts, body, response) for a request body or key, or None."""
        key = body_or_key if isinstance(body_or_key, str) else request_key(body_or_key)
        with self._lock:
            if key not in self._index:
                self._refresh()
            if key not in self._index:
                return None
            return self._read(key)

    def get(self, body: Mapping[str, Any]) -> dict[str, Any] | None:
        """The stored response (the gateway's JSON answer) for this request body, or None."""
        e = self.entry(body)
        return None if e is None else e["response"]

    def keys(self) -> Iterator[str]:
        with self._lock:
            self._refresh()
            return iter(list(self._index))

    # ----------------------------------------------------------------------- writing

    def put(self, body: Mapping[str, Any], response: Mapping[str, Any]) -> str:
        """Append one entry; returns its key. A key already stored is not written again (the first line wins).
        An answer that refusal() rejects is never stored: ValueError."""
        why = refusal(body.get("model"), response)
        if why:
            raise ValueError(f"not cached: {why}")
        key = request_key(body)
        line = json.dumps({"key": key, "ts": round(time.time(), 3), "body": dict(body), "response": dict(response)},
                          ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        data = (line + "\n").encode("utf-8", "backslashreplace")
        with self._lock:
            self._refresh()
            if key in self._index:
                return key
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "ab") as f:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    # Another process may have appended since _refresh: index its lines before deciding.
                    self._refresh()
                    if key in self._index:
                        return key
                    end = f.seek(0, os.SEEK_END)
                    if end > 0 and not self._ends_with_newline(end):
                        f.write(b"\n")   # close a partial line left by a crash, so this entry is whole
                        end += 1
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                    self._index[key] = (end, len(data))
                    self._offset = end + len(data)
                finally:
                    if fcntl is not None:
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        return key

    def _ends_with_newline(self, size: int) -> bool:
        with open(self.path, "rb") as r:
            r.seek(size - 1)
            return r.read(1) == b"\n"

    # ----------------------------------------------------------------------- protocol

    def __contains__(self, body: object) -> bool:
        if isinstance(body, str):
            key = body
        elif isinstance(body, Mapping):
            key = request_key(body)
        else:
            return False
        with self._lock:
            if key not in self._index:
                self._refresh()
            return key in self._index

    def __len__(self) -> int:
        with self._lock:
            self._refresh()
            return len(self._index)


_CACHES: dict[Path, ResponseCache] = {}
_CACHES_LOCK = threading.Lock()


def default_cache() -> ResponseCache:
    """The process-wide cache at config.CACHE_DIR (read at call time)."""
    path = (Path(config.CACHE_DIR) / CACHE_FILE).resolve()
    with _CACHES_LOCK:
        c = _CACHES.get(path)
        if c is None:
            c = _CACHES[path] = ResponseCache(path)
        return c


# --------------------------------------------------------------------------- rebuilding from the call log

def body_from_call_log(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """The request body a gateway call log line answered, or None when the line cannot be used.

    Usable lines: status 200, outcome ok (no fallback), and bodies logged (GATEWISE_LOG_BODIES=1).
    """
    if record.get("status") != 200 or record.get("outcome") != "ok":
        return None
    messages, params, model = record.get("messages"), record.get("params"), record.get("requested")
    if not isinstance(messages, list) or not isinstance(params, dict) or not isinstance(model, str):
        return None
    if not isinstance(record.get("response"), str) or record.get("served") != model:
        return None
    body: dict[str, Any] = {"model": model, "messages": messages}
    for name in ("temperature", "max_tokens", "think", "seed", "top_p", "top_k", "stop"):
        if params.get(name) is not None:
            body[name] = params[name]
    if params.get("format") is not None or params.get("reasoning_effort") is not None:
        return None   # the log keeps only the kind of format, not the schema; this client never sends one
    return body


def response_from_call_log(record: Mapping[str, Any]) -> dict[str, Any]:
    """The gateway answer of a usable call log line, in the shape the gateway returned it."""
    usage = record.get("usage") if isinstance(record.get("usage"), dict) else {}
    pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    return {
        "id": f"chatcmpl-{record.get('call_id', '')}", "object": "chat.completion",
        "created": int(record.get("ts") or 0), "model": record.get("served"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": record["response"]},
                     "finish_reason": record.get("finish_reason") or "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        "gateway": {"call_id": record.get("call_id", ""), "requested": record.get("requested"),
                    "served_model": record.get("served"), "fallback": False,
                    "attempts": record.get("attempts") or []},
        "rebuilt_from_call_log": True,
    }


def rebuild_from_call_log(log_path: Path, cache: ResponseCache | None = None) -> int:
    """Add every usable answer of a gateway call log (plain or .gz) that the cache lacks; returns how many."""
    cache = cache if cache is not None else default_cache()
    opener = gzip.open if str(log_path).endswith(".gz") else open
    added = 0
    with opener(log_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            body = body_from_call_log(record)
            if body is None or body in cache:
                continue
            cache.put(body, response_from_call_log(record))
            added += 1
    return added
