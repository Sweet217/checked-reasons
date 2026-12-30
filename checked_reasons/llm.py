"""Gateway client: every model call of the method goes through gatewise.

POST `config.GATEWAY_URL + config.CHAT_PATH` in the OpenAI chat format with the exact model name, the messages
(`[system, user]` from ask() and from Task.render), `temperature` (config.TEMPERATURE unless given), `think: false`,
`seed` (config.SEED unless given) and a top-level `max_tokens`. Never `options` (the gateway ignores unknown
fields, so Ollama-style options would silently fall back to defaults), `stream` or `response_format`.

Headers: `X-Client-Id: config.CLIENT_ID`, `X-Prompt-Id` = the role (one of config.ROLES), `X-Prompt-Version` = the
version's prompt sha8 for task calls (passed by the caller) and the system prompt's sha8 otherwise,
`X-Experiment` = run/condition/fold (config.RUN_ID when the caller gives none), `X-Deadline-Ms` =
config.deadline_ms(model), the model's timeout on the gateway. A shorter deadline would make the gateway skip a
cold model whose load time it has not measured yet. The socket timeout sits SOCKET_SLACK_S above the deadline.

Refusals become `Error` values, never exceptions to the caller:

* an answer whose `gateway.served_model` differs from the requested model, whose `gateway.fallback` is true, or
  that has no `gateway` object (the served model cannot be checked);
* `finish_reason: length`. Calls of a role in LENGTH_RETRY_ROLES first get one retry at
  config.LENGTH_RETRY_FACTOR times max_tokens; a second cut answer is an Error too;
* HTTP errors and transport failures, after the typed retries: only 429 and 503 (config.RETRY_STATUSES, honoring
  `retry-after-ms` or `Retry-After`) and connection errors (refused, reset, closed without an answer) are
  retried, at most config.MAX_TRIES tries in all. Never 400, 404, any other status, a socket timeout, or any
  answer sent with `x-should-retry: false` (the gateway's 504 for a deadline).

Arguments that no gateway could accept (an unknown role, an empty message list, max_tokens below 1) raise
ValueError: they are bugs in the caller, not failed calls.

Every accepted answer is cached by the full request (cache.py), so a request made again is answered from the
cache with no call. `use_cache=False` (the R0 repeats) neither reads nor writes the cache, so a repeat never
replaces the answer the method used. HTTP errors and refused answers are never cached; an answer cut at
max_tokens is cached, since it is the answer to that request. The acceptance check is cache.refusal(), shared by
both modules.
"""
from __future__ import annotations

import email.utils
import hashlib
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.request
from dataclasses import replace
from typing import Any, Mapping, Sequence

from . import cache as cache_mod
from . import config
from .types import CallMeta, Error

SOCKET_SLACK_S = 10.0           # the socket timeout is the gateway deadline plus this
RETRY_BACKOFF_S = 1.0           # first wait of a retry with no Retry-After header (then doubled each try)
RETRY_WAIT_MAX_S = 120.0        # no single wait is longer than this, whatever a header says
LENGTH_RETRY_ROLES = ("task",)  # roles whose answer cut at max_tokens gets one retry at the larger budget
MESSAGE_ROLES = ("system", "user", "assistant")

# Waits go through this name so tests can replace it.
_sleep = time.sleep


class GatewayError(Exception):
    """An HTTP or transport failure inside the client. Callers of chat() never see it: it becomes an Error."""

    def __init__(self, message: str, *, status: int = 0, code: str = "", retry_after_s: float | None = None,
                 should_retry: bool | None = None, payload: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after_s = retry_after_s
        self.should_retry = should_retry
        self.payload = payload          # the error answer's JSON, when there was one


# --------------------------------------------------------------------------- requests

def sha8(text: str) -> str:
    """First 8 hex characters of the sha256 of `text` (UTF-8)."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:8]


def _messages(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    if isinstance(messages, (str, bytes)) or not messages:
        raise ValueError("messages must be a non-empty list of {role, content} pairs")
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if role not in MESSAGE_ROLES:
            raise ValueError(f"message role must be one of {MESSAGE_ROLES}, got {role!r}")
        if not isinstance(content, str):
            raise ValueError(f"message content must be a string, got {type(content).__name__}")
        out.append({"role": role, "content": content})
    if not any(m["role"] == "user" for m in out):
        raise ValueError("messages need at least one user message")
    return out


def request_body(model: str, messages: Sequence[Mapping[str, str]], *, max_tokens: int,
                 temperature: float | None = None, seed: int | None = None) -> dict[str, Any]:
    """The JSON body sent to the gateway (and the cache key's source).

    Exactly the keys model, messages, temperature, max_tokens, think and seed.
    """
    if not isinstance(model, str) or not model or model == "auto":
        raise ValueError(f"an exact model name is required, got {model!r}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be an integer of at least 1, got {max_tokens!r}")
    temp = config.TEMPERATURE if temperature is None else temperature
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not 0 <= temp <= 2:
        raise ValueError(f"temperature must be a number from 0 to 2, got {temp!r}")
    s = config.SEED if seed is None else seed
    if isinstance(s, bool) or not isinstance(s, int) or not 0 <= s <= 2 ** 31 - 1:
        raise ValueError(f"seed must be an integer from 0 to 2^31 - 1, got {s!r}")
    return {
        "model": model,
        "messages": _messages(messages),
        "temperature": float(temp),
        "max_tokens": int(max_tokens),
        "think": bool(config.THINK),
        "seed": int(s),
    }


def _system_text(messages: Sequence[Mapping[str, str]]) -> str:
    return "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")


def request_headers(role: str, model: str, messages: Sequence[Mapping[str, str]], *, prompt_version: str = "",
                    experiment: str = "") -> dict[str, str]:
    """The headers of one call (see the module docstring)."""
    if role not in config.ROLES:
        raise ValueError(f"role must be one of {config.ROLES}, got {role!r}")
    headers = {
        "Content-Type": "application/json",
        "X-Client-Id": config.CLIENT_ID,
        "X-Prompt-Id": role,
        "X-Prompt-Version": prompt_version or sha8(_system_text(messages)),
        "X-Deadline-Ms": str(config.deadline_ms(model)),
    }
    exp = experiment or config.RUN_ID
    if exp:
        headers["X-Experiment"] = exp
    return headers


# --------------------------------------------------------------------------- one HTTP exchange

def _header(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    value = headers.get(name)
    if value is None:
        lower = name.lower()
        for k, v in headers.items():
            if k.lower() == lower:
                return v
    return value


def _retry_after(headers: Any) -> float | None:
    """Seconds to wait from `retry-after-ms` (preferred, more precise) or `Retry-After` (seconds or a date)."""
    ms = _header(headers, "retry-after-ms")
    if ms is not None:
        try:
            return max(0.0, float(ms) / 1000.0)
        except ValueError:
            pass
    ra = _header(headers, "Retry-After")
    if ra is None:
        return None
    try:
        return max(0.0, float(ra))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(ra)
    except (TypeError, ValueError):
        return None
    return max(0.0, when.timestamp() - time.time())


def _json_or_none(raw: bytes) -> Any:
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None


def _post(url: str, body: Mapping[str, Any], headers: Mapping[str, str], timeout_s: float) -> dict[str, Any]:
    """One POST. Returns the answer's JSON; raises GatewayError with what a retry decision needs."""
    data = json.dumps(body, ensure_ascii=False).encode("utf-8", "surrogatepass")
    req = urllib.request.Request(url, data=data, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as e:
        try:
            raw = e.read() or b""
        except (OSError, http.client.HTTPException):
            raw = b""                    # the error body was cut: the status and headers still decide
        payload = _json_or_none(raw)
        err = payload.get("error") if isinstance(payload, dict) else None
        message = (err.get("message") if isinstance(err, dict) else None) or raw[:200].decode("utf-8", "replace")
        code = str(err.get("code") or "") if isinstance(err, dict) else ""
        should = _header(e.headers, "x-should-retry")
        label = f"http {e.code} {code}" if code else f"http {e.code}"
        raise GatewayError(f"{label}: {message}", status=e.code, code=code, retry_after_s=_retry_after(e.headers),
                           should_retry=None if should is None else should.strip().lower() == "true",
                           payload=payload) from None
    except urllib.error.URLError as e:
        reason = e.reason
        if isinstance(reason, (TimeoutError, socket.timeout)):
            raise GatewayError(f"timeout: no answer within {timeout_s:.0f} s", should_retry=False) from None
        # Refused, reset, unreachable: the request never reached the gateway, or was cut before an answer.
        raise GatewayError(f"connection: {reason}", should_retry=True) from None
    except (TimeoutError, socket.timeout):
        raise GatewayError(f"timeout: no answer within {timeout_s:.0f} s", should_retry=False) from None
    except (OSError, http.client.HTTPException) as e:
        # Closed without an answer (RemoteDisconnected), reset during the read, a cut body, or any other socket
        # error raised while reading (urllib wraps only the errors of the connect step in URLError).
        raise GatewayError(f"connection: {e.__class__.__name__}: {e}", should_retry=True) from None
    payload = _json_or_none(raw)
    if not isinstance(payload, dict):
        raise GatewayError("bad_reply: the gateway answer is not a JSON object", status=200, should_retry=False)
    return payload


def _retryable(e: GatewayError) -> bool:
    if e.should_retry is False:
        return False
    if e.status == 0:
        return bool(e.should_retry)
    return e.status in config.RETRY_STATUSES


def _wait(e: GatewayError, tries: int) -> float:
    if e.retry_after_s is not None:
        return min(RETRY_WAIT_MAX_S, e.retry_after_s)
    return min(RETRY_WAIT_MAX_S, RETRY_BACKOFF_S * (2 ** (tries - 1)))


# --------------------------------------------------------------------------- answers

def _content(answer: Mapping[str, Any]) -> tuple[str | None, str]:
    choices = answer.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None, ""
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    finish = str(choices[0].get("finish_reason") or "")
    return (content if isinstance(content, str) else None), finish


def _gateway(answer: Mapping[str, Any]) -> dict[str, Any]:
    g = answer.get("gateway")
    return g if isinstance(g, dict) else {}


def _refusal(model: str, answer: Mapping[str, Any]) -> str:
    """Why an answer cannot be used as the requested model's answer, or "" when it can (cache.refusal, the one
    check shared with the cache, so a line the cache keeps is always an answer the client accepts)."""
    return cache_mod.refusal(model, answer)


def _meta(role: str, model: str, *, request_sha: str, prompt_version: str, answer: Mapping[str, Any] | None,
          status: int, cached: bool, latency_ms: float, tries: int, error: str = "",
          payload: Any = None) -> CallMeta:
    src = answer if answer is not None else (payload if isinstance(payload, dict) else {})
    g = _gateway(src)
    usage = src.get("usage") if isinstance(src.get("usage"), dict) else {}
    _, finish = _content(src) if answer is not None else (None, "")

    def _int(v: Any) -> int:
        return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0

    return CallMeta(
        role=role, model=model, call_id=str(g.get("call_id") or ""), served_model=str(g.get("served_model") or ""),
        fallback=bool(g.get("fallback", False)), finish_reason=finish, status=status, cached=cached,
        latency_ms=round(latency_ms, 3), prompt_tokens=_int(usage.get("prompt_tokens")),
        completion_tokens=_int(usage.get("completion_tokens")), request_sha=request_sha,
        prompt_version=prompt_version, tries=tries, error=error,
    )


def _exchange(role: str, body: dict[str, Any], headers: dict[str, str], use_cache: bool
              ) -> tuple[dict[str, Any] | Error, CallMeta]:
    """One request with its cache lookup and typed retries. The answer passed the served-model checks."""
    model = body["model"]
    key = cache_mod.request_key(body)
    version = headers.get("X-Prompt-Version", "")
    t0 = time.perf_counter()
    store = cache_mod.default_cache() if use_cache else None
    if store is not None:
        hit = store.get(body)
        if hit is not None:
            why = _refusal(model, hit)
            ms = (time.perf_counter() - t0) * 1000
            if not why:
                return hit, _meta(role, model, request_sha=key, prompt_version=version, answer=hit, status=200,
                                  cached=True, latency_ms=ms, tries=0)
            # A cached line that fails the checks (written by hand or by another tool) is ignored, not trusted.
    url = config.GATEWAY_URL.rstrip("/") + config.CHAT_PATH
    timeout_s = config.deadline_ms(model) / 1000.0 + SOCKET_SLACK_S
    tries = 0
    while True:
        tries += 1
        try:
            answer = _post(url, body, headers, timeout_s)
        except GatewayError as e:
            if _retryable(e) and tries < config.MAX_TRIES:
                _sleep(_wait(e, tries))
                continue
            err = Error(str(e))
            return err, _meta(role, model, request_sha=key, prompt_version=version, answer=None, status=e.status,
                              cached=False, latency_ms=(time.perf_counter() - t0) * 1000, tries=tries,
                              error=str(err), payload=e.payload)
        ms = (time.perf_counter() - t0) * 1000
        why = _refusal(model, answer)
        if why:
            meta = _meta(role, model, request_sha=key, prompt_version=version, answer=answer, status=200,
                         cached=False, latency_ms=ms, tries=tries, error=why)
            return Error(why), meta
        if store is not None:
            store.put(body, answer)
        return answer, _meta(role, model, request_sha=key, prompt_version=version, answer=answer, status=200,
                             cached=False, latency_ms=ms, tries=tries)


def chat(role: str, messages: Sequence[Mapping[str, str]], *, model: str, max_tokens: int,
         temperature: float | None = None, seed: int | None = None, prompt_version: str = "",
         experiment: str = "", use_cache: bool = True) -> tuple[str | Error, CallMeta]:
    """One call. Returns (reply text with any think block stripped, meta) or (Error, meta)."""
    body = request_body(model, messages, max_tokens=max_tokens, temperature=temperature, seed=seed)
    headers = request_headers(role, model, body["messages"], prompt_version=prompt_version, experiment=experiment)
    answer, meta = _exchange(role, body, headers, use_cache)
    if isinstance(answer, Error):
        return answer, meta
    content, finish = _content(answer)
    tries, budget = meta.tries, body["max_tokens"]
    if finish == "length" and role in LENGTH_RETRY_ROLES:
        budget = int(body["max_tokens"] * config.LENGTH_RETRY_FACTOR)
        answer, meta = _exchange(role, dict(body, max_tokens=budget), headers, use_cache)
        tries += meta.tries
        if isinstance(answer, Error):
            return answer, replace(meta, tries=tries)
        content, finish = _content(answer)
    if finish == "length":
        why = f"length: the answer was cut at max_tokens {budget}"
        return Error(why), replace(meta, tries=tries, error=why)
    return strip_think(content or ""), replace(meta, tries=tries)


def ask(role: str, system: str, user: str, **kw: Any) -> tuple[str | Error, CallMeta]:
    """chat() with a [system, user] pair."""
    return chat(role, [{"role": "system", "content": system}, {"role": "user", "content": user}], **kw)


def chat_json(role: str, messages: Sequence[Mapping[str, str]], **kw: Any) -> tuple[Any, CallMeta]:
    """chat() then parse_json(): (parsed JSON, meta), (None, meta) when the reply holds no JSON, or (Error, meta)."""
    text, meta = chat(role, messages, **kw)
    if isinstance(text, Error):
        return text, meta
    return parse_json(text), meta


# --------------------------------------------------------------------------- reply text

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_CLOSE = re.compile(r"</think>", re.I)


def strip_think(text: str) -> str:
    """Remove `<think>...</think>` blocks (and an unclosed leading one).

    A closing tag with no opening one (the opening was in the chat template) keeps what follows the last closing
    tag. An opening tag that is never closed means the model was cut while thinking: what follows it is dropped.
    """
    if not text:
        return ""
    out = _THINK_BLOCK.sub("", text)
    if _CLOSE.search(out):
        out = _CLOSE.split(out)[-1]
    low = out.lower()
    if "<think>" in low:
        out = out[: low.index("<think>")]
    return out.strip()


_FENCE = re.compile(r"```[A-Za-z0-9_+-]*[ \t]*\r?\n?(.*?)\r?\n?[ \t]*```", re.S)
_OPEN_FENCE = re.compile(r"^```[A-Za-z0-9_+-]*[ \t]*\r?\n?")
_CLOSE_FENCE = re.compile(r"\r?\n?[ \t]*```\s*$")
_MISSING = object()
_MAX_OPENERS = 200


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not JSON")


_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def _loads(text: str) -> Any:
    try:
        value, end = _DECODER.raw_decode(text)
    except ValueError:
        return _MISSING
    return value if not text[end:].strip() else _MISSING


def parse_json(text: str) -> Any | None:
    """Salvage parser: strip code fences, try the whole text, then the outermost {...} or [...]; None if none.

    Order: the whole text; the inside of each fenced block; the text with an unclosed fence removed; the outermost
    {...}, then [...]; then the first object or array that decodes from any opening bracket. NaN and Infinity are
    not JSON. Only the whole-text step may return a bare string, number or boolean.
    """
    if not isinstance(text, str):
        return None
    s = text.strip()
    if not s:
        return None
    candidates = [s] + [m.group(1).strip() for m in _FENCE.finditer(s)]
    unfenced = _CLOSE_FENCE.sub("", _OPEN_FENCE.sub("", s)).strip()
    if unfenced not in candidates:
        candidates.append(unfenced)
    for i, c in enumerate(candidates):
        value = _loads(c)
        if value is not _MISSING and (i == 0 or isinstance(value, (dict, list))):
            return value
    for c in candidates:
        for a, b in (("{", "}"), ("[", "]")):
            i, j = c.find(a), c.rfind(b)
            if 0 <= i < j:
                value = _loads(c[i:j + 1])
                if isinstance(value, (dict, list)):
                    return value
    for c in candidates:
        seen = 0
        for i, ch in enumerate(c):
            if ch not in "{[":
                continue
            seen += 1
            if seen > _MAX_OPENERS:
                break
            try:
                value, _ = _DECODER.raw_decode(c, i)
            except ValueError:
                continue
            if isinstance(value, (dict, list)):
                return value
    return None
