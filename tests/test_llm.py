"""The gateway client: request shape, headers, refusals, typed retries, (data, meta) returns."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from checked_reasons import config, llm
from checked_reasons.types import CallMeta, Error

SYSTEM = "You fill in one field.\nFIELD: Price (price)"
USER = "Listing: a red mug for 12 dollars."
MESSAGES = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Retries wait through llm._sleep: record the waits instead of sleeping."""
    waits: list[float] = []
    monkeypatch.setattr(llm, "_sleep", waits.append)
    return waits


def _critic(**kw):
    return llm.chat("critic", MESSAGES, model="qwen3:8b", max_tokens=300, **kw)


def _task(**kw):
    return llm.chat("task", MESSAGES, model="qwen2.5:1.5b", max_tokens=128, prompt_version="abcd1234", **kw)


# --------------------------------------------------------------------------- request and headers

def test_sha8_is_the_sha256_prefix():
    import hashlib
    assert llm.sha8("x") == hashlib.sha256(b"x").hexdigest()[:8]
    assert len(llm.sha8("")) == 8


def test_request_body_has_exactly_the_planned_keys():
    body = llm.request_body("qwen3:8b", MESSAGES, max_tokens=300)
    assert set(body) == {"model", "messages", "temperature", "max_tokens", "think", "seed"}
    assert body["model"] == "qwen3:8b" and body["max_tokens"] == 300
    assert body["temperature"] == 0.0 and body["think"] is False and body["seed"] == 0
    assert body["messages"] == MESSAGES
    for absent in ("options", "stream", "response_format"):
        assert absent not in body


def test_request_body_takes_temperature_and_seed():
    body = llm.request_body("qwen3:8b", MESSAGES, max_tokens=800, temperature=0.7, seed=2)
    assert body["temperature"] == 0.7 and body["seed"] == 2


@pytest.mark.parametrize("kw", [
    {"model": "", "messages": MESSAGES, "max_tokens": 10},
    {"model": "auto", "messages": MESSAGES, "max_tokens": 10},
    {"model": "m", "messages": [], "max_tokens": 10},
    {"model": "m", "messages": [{"role": "system", "content": "only a system message"}], "max_tokens": 10},
    {"model": "m", "messages": [{"role": "tool", "content": "x"}], "max_tokens": 10},
    {"model": "m", "messages": [{"role": "user", "content": 3}], "max_tokens": 10},
    {"model": "m", "messages": MESSAGES, "max_tokens": 0},
    {"model": "m", "messages": MESSAGES, "max_tokens": True},
    {"model": "m", "messages": MESSAGES, "max_tokens": 10, "temperature": 3},
    {"model": "m", "messages": MESSAGES, "max_tokens": 10, "seed": -1},
])
def test_request_body_refuses_what_no_gateway_accepts(kw):
    with pytest.raises(ValueError):
        llm.request_body(kw.pop("model"), kw.pop("messages"), **kw)


def test_headers_for_a_judge_call(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "RUN_ID", "")
    h = llm.request_headers("critic", "qwen3:8b", MESSAGES, experiment="run1/CR/1")
    assert h["X-Client-Id"] == "checked-reasons"
    assert h["X-Prompt-Id"] == "critic"
    assert h["X-Prompt-Version"] == llm.sha8(SYSTEM)
    assert h["X-Experiment"] == "run1/CR/1"
    assert h["X-Deadline-Ms"] == "300000"
    assert h["Content-Type"] == "application/json"


def test_headers_for_a_task_call_and_the_large_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "RUN_ID", "night-run")
    h = llm.request_headers("task", "qwen3:32b", MESSAGES, prompt_version="0badf00d")
    assert h["X-Prompt-Version"] == "0badf00d"
    assert h["X-Deadline-Ms"] == "600000"
    assert h["X-Experiment"] == "night-run"      # config.RUN_ID when the caller gives none


def test_no_experiment_header_when_there_is_none(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "RUN_ID", "")
    assert "X-Experiment" not in llm.request_headers("second", "qwen3:8b", MESSAGES)


def test_unknown_role_is_refused():
    with pytest.raises(ValueError):
        llm.request_headers("writer", "qwen3:8b", MESSAGES)


def test_headers_and_body_reach_the_gateway(stub_gateway, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(config, "RUN_ID", "")
    stub_gateway.enqueue("critic", content='{"verdict": "ok"}')
    text, meta = _critic(experiment="r/CR/1")
    assert text == '{"verdict": "ok"}'
    (call,) = stub_gateway.calls("critic")
    assert call["path"] == config.CHAT_PATH
    h = call["headers"]
    assert h["x-client-id"] == "checked-reasons" and h["x-prompt-id"] == "critic"
    assert h["x-prompt-version"] == llm.sha8(SYSTEM) and h["x-experiment"] == "r/CR/1"
    assert h["x-deadline-ms"] == "300000"
    assert call["body"] == llm.request_body("qwen3:8b", MESSAGES, max_tokens=300)


# --------------------------------------------------------------------------- answers and meta

def test_answer_and_meta(stub_gateway):
    stub_gateway.enqueue("critic", content="  a plain answer  ")
    text, meta = _critic()
    assert text == "a plain answer"
    assert isinstance(meta, CallMeta)
    assert meta.role == "critic" and meta.model == "qwen3:8b" and meta.served_model == "qwen3:8b"
    assert meta.status == 200 and meta.fallback is False and meta.finish_reason == "stop"
    assert meta.cached is False and meta.tries == 1 and meta.error == ""
    assert len(meta.call_id) == 32 and meta.prompt_version == llm.sha8(SYSTEM)
    assert meta.request_sha and meta.prompt_tokens > 0 and meta.completion_tokens == 3


def test_think_block_is_stripped(stub_gateway):
    stub_gateway.enqueue("critic", content='<think>hmm, the price</think>\n{"verdict": "ok"}')
    text, _ = _critic()
    assert text == '{"verdict": "ok"}'


def test_fallback_is_refused(stub_gateway):
    stub_gateway.enqueue("critic", content="x", fallback=True)
    text, meta = _critic()
    assert isinstance(text, Error) and "fallback" in text
    assert meta.error == text and meta.fallback is True
    assert len(stub_gateway.calls("critic")) == 1


def test_served_model_mismatch_is_refused(stub_gateway):
    stub_gateway.enqueue("critic", content="x", served_model="qwen2.5:1.5b")
    text, meta = _critic()
    assert isinstance(text, Error) and "served_model" in text
    assert meta.served_model == "qwen2.5:1.5b"
    assert len(stub_gateway.calls("critic")) == 1


def test_answer_without_gateway_object_is_refused(stub_gateway):
    stub_gateway.enqueue("critic", status=200, body={
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}]})
    text, _ = _critic()
    assert isinstance(text, Error) and "gateway object" in text


def test_answer_without_content_is_an_error(stub_gateway):
    stub_gateway.enqueue("critic", status=200, body={
        "choices": [], "gateway": {"call_id": "c", "served_model": "qwen3:8b", "fallback": False}})
    text, _ = _critic()
    assert isinstance(text, Error) and text.startswith("bad_reply")


def test_length_is_an_error_for_a_judge_call(stub_gateway):
    stub_gateway.enqueue("critic", content='{"verdict": "o', finish_reason="length")
    text, meta = _critic()
    assert isinstance(text, Error) and text.startswith("length")
    assert meta.finish_reason == "length" and meta.error == text
    assert len(stub_gateway.calls("critic")) == 1


def test_length_on_a_task_call_retries_once_at_double(stub_gateway):
    stub_gateway.enqueue("task", content='{"price": "1', finish_reason="length")
    stub_gateway.enqueue("task", content='{"price": "12"}')
    text, meta = _task()
    assert text == '{"price": "12"}'
    first, second = stub_gateway.calls("task")
    assert first["body"]["max_tokens"] == 128 and second["body"]["max_tokens"] == 256
    assert meta.tries == 2 and meta.finish_reason == "stop"


def test_a_refused_answer_on_the_length_retry_is_an_error(stub_gateway):
    stub_gateway.enqueue("task", content='{"price": "1', finish_reason="length")
    stub_gateway.enqueue("task", content='{"price": "12"}', served_model="qwen3:8b")
    text, meta = _task()
    assert isinstance(text, Error) and "served_model" in text
    assert meta.tries == 2 and meta.error == text


def test_a_task_call_with_its_length_retry_replays_from_the_cache(stub_gateway):
    stub_gateway.enqueue("task", content='{"price": "1', finish_reason="length")
    stub_gateway.enqueue("task", content='{"price": "12"}')
    first, _ = _task()
    again, meta = _task()
    assert first == again == '{"price": "12"}'
    assert meta.cached and meta.tries == 0 and len(stub_gateway.calls("task")) == 2


def test_length_twice_on_a_task_call_is_an_error(stub_gateway):
    stub_gateway.enqueue("task", content='{"price": "1', finish_reason="length")
    stub_gateway.enqueue("task", content='{"price": "1', finish_reason="length")
    text, meta = _task()
    assert isinstance(text, Error) and "256" in text
    assert len(stub_gateway.calls("task")) == 2 and meta.tries == 2


# --------------------------------------------------------------------------- typed retries

def test_429_honors_retry_after(stub_gateway, sleeps):
    stub_gateway.enqueue("critic", status=429, headers={"Retry-After": "3"}, error_code="rate_limit_exceeded")
    stub_gateway.enqueue("critic", content="fine")
    text, meta = _critic()
    assert text == "fine" and meta.tries == 2
    assert sleeps == [3.0]


def test_retry_after_ms_is_preferred(stub_gateway, sleeps):
    stub_gateway.enqueue("critic", status=429, headers={"Retry-After": "2", "retry-after-ms": "1500"})
    stub_gateway.enqueue("critic", content="fine")
    _critic()
    assert sleeps == [1.5]


def test_retry_after_as_an_http_date(stub_gateway, sleeps):
    import email.utils
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    stub_gateway.enqueue("critic", status=503, headers={"Retry-After": when})
    stub_gateway.enqueue("critic", content="fine")
    assert _critic()[0] == "fine"
    (wait,) = sleeps
    assert 25.0 <= wait <= 30.0


def test_retry_after_is_capped(stub_gateway, sleeps):
    stub_gateway.enqueue("critic", status=503, headers={"Retry-After": "100000"})
    stub_gateway.enqueue("critic", content="fine")
    _critic()
    assert sleeps == [llm.RETRY_WAIT_MAX_S]


def test_503_retries_at_most_max_tries(stub_gateway, sleeps):
    for _ in range(config.MAX_TRIES + 2):
        stub_gateway.enqueue("critic", status=503, error_code="models_unavailable")
    text, meta = _critic()
    assert isinstance(text, Error) and "503" in text and "models_unavailable" in text
    assert meta.tries == config.MAX_TRIES and meta.status == 503
    assert len(stub_gateway.calls("critic")) == config.MAX_TRIES
    assert sleeps == [1.0, 2.0, 4.0, 8.0]          # no Retry-After: backoff doubling from RETRY_BACKOFF_S


@pytest.mark.parametrize("status,headers", [
    (400, {}),
    (404, {}),
    (504, {"x-should-retry": "false"}),
    (504, {}),                       # only 429 and 503 are retried
    (502, {}),
    (413, {}),
    (429, {"x-should-retry": "false"}),
])
def test_statuses_not_retried(stub_gateway, sleeps, status, headers):
    stub_gateway.enqueue("critic", status=status, headers=headers, error_code="some_code")
    stub_gateway.enqueue("critic", content="never reached")
    text, meta = _critic()
    assert isinstance(text, Error) and text.startswith(f"http {status}")
    assert meta.status == status and meta.tries == 1 and sleeps == []
    assert len(stub_gateway.calls("critic")) == 1


def test_error_meta_keeps_the_gateway_call_id(stub_gateway):
    stub_gateway.enqueue("critic", status=400, error_code="invalid_value")
    _, meta = _critic()
    assert len(meta.call_id) == 32 and meta.cached is False


def test_connection_refused_is_retried_then_an_error(sleeps):
    # The autouse fixture points GATEWAY_URL at a closed port.
    text, meta = _critic()
    assert isinstance(text, Error) and text.startswith("connection")
    assert meta.tries == config.MAX_TRIES and meta.status == 0
    assert len(sleeps) == config.MAX_TRIES - 1


class _DropFirst(BaseHTTPRequestHandler):
    """Closes the first connection without an answer, then answers like the gateway."""

    protocol_version = "HTTP/1.1"
    seen = 0
    lock = threading.Lock()

    def log_message(self, *args):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n))
        with self.lock:
            type(self).seen += 1
            first = type(self).seen == 1
        if first:
            self.close_connection = True
            return
        answer = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "after a drop"},
                               "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 1, "completion_tokens": 3},
                  "gateway": {"call_id": "d" * 32, "requested": body["model"], "served_model": body["model"],
                              "fallback": False, "attempts": []}}
        data = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_connection_closed_without_answer_is_retried(monkeypatch: pytest.MonkeyPatch, sleeps):
    _DropFirst.seen = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _DropFirst)
    server.daemon_threads = True
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        monkeypatch.setattr(config, "GATEWAY_URL", f"http://127.0.0.1:{server.server_address[1]}")
        text, meta = _critic()
    finally:
        server.shutdown()
        server.server_close()
    assert text == "after a drop" and meta.tries == 2 and _DropFirst.seen == 2
    assert sleeps == [1.0]


def test_a_socket_error_during_the_read_is_a_connection_error(monkeypatch: pytest.MonkeyPatch, sleeps):
    """urllib wraps only connect errors in URLError; one raised while the answer is read must not escape chat()."""
    import errno

    class _Cut:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            raise OSError(errno.EHOSTUNREACH, "No route to host")

    opened = []

    def urlopen(req, timeout):
        opened.append(timeout)
        return _Cut()

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    text, meta = _critic()
    assert isinstance(text, Error) and text.startswith("connection: OSError")
    assert meta.tries == config.MAX_TRIES and len(opened) == config.MAX_TRIES
    assert len(sleeps) == config.MAX_TRIES - 1


def test_socket_timeout_is_not_retried(stub_gateway, monkeypatch: pytest.MonkeyPatch, sleeps):
    def slow(body, headers, world):
        time.sleep(1.5)
        return "late"

    stub_gateway.handlers["critic"] = slow
    monkeypatch.setattr(config, "MODEL_TIMEOUT_S", {"qwen3:8b": 0.2})
    monkeypatch.setattr(llm, "SOCKET_SLACK_S", 0.2)
    text, meta = _critic()
    assert isinstance(text, Error) and text.startswith("timeout")
    assert meta.tries == 1 and sleeps == []


# --------------------------------------------------------------------------- cache use

def test_second_identical_call_is_answered_from_the_cache(stub_gateway):
    stub_gateway.enqueue("critic", content="first answer")
    text1, meta1 = _critic()
    text2, meta2 = _critic(experiment="another/run/2")
    assert text1 == text2 == "first answer"
    assert meta2.cached is True and meta2.tries == 0 and meta2.call_id == meta1.call_id
    assert len(stub_gateway.calls("critic")) == 1


def test_errors_and_refusals_are_not_cached(stub_gateway):
    stub_gateway.enqueue("critic", status=400)
    stub_gateway.enqueue("critic", content="x", fallback=True)
    stub_gateway.enqueue("critic", content="good")
    assert isinstance(_critic()[0], Error)
    assert isinstance(_critic()[0], Error)
    assert _critic()[0] == "good"
    assert _critic()[1].cached is True
    assert len(stub_gateway.calls("critic")) == 3


def test_r0_bypass_neither_reads_nor_writes(stub_gateway):
    from checked_reasons import cache
    stub_gateway.enqueue("critic", content="canonical")
    stub_gateway.enqueue("critic", content="a repeat that flipped")
    assert _critic()[0] == "canonical"
    before = len(cache.default_cache())
    text, meta = _critic(use_cache=False)
    assert text == "a repeat that flipped" and meta.cached is False
    assert len(cache.default_cache()) == before
    assert _critic()[0] == "canonical"           # the answer the method used stays the answer
    assert len(stub_gateway.calls("critic")) == 2


def test_length_answer_is_cached_so_a_replay_needs_no_call(stub_gateway):
    stub_gateway.enqueue("critic", content="cut", finish_reason="length")
    first, _ = _critic()
    second, meta = _critic()
    assert isinstance(first, Error) and isinstance(second, Error) and meta.cached is True
    assert len(stub_gateway.calls("critic")) == 1


def test_different_seed_is_a_new_request(stub_gateway):
    stub_gateway.enqueue("reflect_edit", content="edit 1")
    stub_gateway.enqueue("reflect_edit", content="edit 2")
    a, _ = llm.chat("reflect_edit", MESSAGES, model="qwen3:8b", max_tokens=800, temperature=0.7, seed=1)
    b, _ = llm.chat("reflect_edit", MESSAGES, model="qwen3:8b", max_tokens=800, temperature=0.7, seed=2)
    assert (a, b) == ("edit 1", "edit 2")


# --------------------------------------------------------------------------- ask and chat_json

def test_ask_sends_a_system_user_pair(stub_gateway):
    stub_gateway.enqueue("inducer", content='{"pattern": "", "why": "no shape"}')
    data, meta = llm.chat_json("inducer", [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                               model="qwen3:8b", max_tokens=250)
    assert data == {"pattern": "", "why": "no shape"}
    stub_gateway.enqueue("inducer", content="plain")
    text, _ = llm.ask("inducer", "s2", "u2", model="qwen3:8b", max_tokens=250)
    assert text == "plain"
    assert stub_gateway.calls("inducer")[-1]["body"]["messages"] == [
        {"role": "system", "content": "s2"}, {"role": "user", "content": "u2"}]


def test_chat_json_none_and_error(stub_gateway):
    stub_gateway.enqueue("critic", content="no json here")
    data, _ = llm.chat_json("critic", MESSAGES, model="qwen3:8b", max_tokens=300)
    assert data is None
    stub_gateway.enqueue("critic", status=400)
    data, meta = llm.chat_json("critic", MESSAGES + [{"role": "user", "content": "again"}], model="qwen3:8b",
                               max_tokens=300)
    assert isinstance(data, Error) and meta.status == 400


# --------------------------------------------------------------------------- reply text

@pytest.mark.parametrize("raw,clean", [
    ("<think>reasoning</think>answer", "answer"),
    ("<THINK>a</THINK> b <think>c</think> d", "b  d"),
    ("<think>cut while thinking", ""),
    ("answer <think>then more thinking", "answer"),
    ("thinking whose tag was in the template</think>{\"a\": 1}", '{"a": 1}'),
    ("", ""),
    ("  plain  ", "plain"),
])
def test_strip_think(raw, clean):
    assert llm.strip_think(raw) == clean


@pytest.mark.parametrize("raw,value", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": 1}\n```', {"a": 1}),
    ('Here it is:\n```json\n{"a": [1, 2]}\n```\nDone.', {"a": [1, 2]}),
    ('```\n{"a": 1}', {"a": 1}),                        # an unclosed fence (reply cut after the object)
    ('The answer is {"a": "x"} as asked.', {"a": "x"}),
    ('first {"a": 1} then {"b": 2}', {"a": 1}),
    ('labels: ["x", "y"]', ["x", "y"]),
    ('[{"a": 1}, {"b": 2}]', [{"a": 1}, {"b": 2}]),
    ('"just a string"', "just a string"),
    ("42", 42),
    ("no json at all", None),
    ("", None),
    ('{"a": NaN}', None),
    ('{"a": 1', None),
])
def test_parse_json(raw, value):
    assert llm.parse_json(raw) == value


def test_parse_json_of_none_is_none():
    assert llm.parse_json(None) is None  # type: ignore[arg-type]
