"""The full-request response cache: what the key covers, replay, append-only lines, rebuilding from the log."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from checked_reasons import cache, config, llm

MESSAGES = [{"role": "system", "content": "Judge one field."}, {"role": "user", "content": "VALUE: 12"}]


def _body(**kw):
    base = llm.request_body("qwen3:8b", MESSAGES, max_tokens=300)
    base.update(kw)
    return base


def _answer(content: str = "ok", call_id: str = "c" * 32) -> dict:
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            "gateway": {"call_id": call_id, "requested": "qwen3:8b", "served_model": "qwen3:8b",
                        "fallback": False, "attempts": []}}


# --------------------------------------------------------------------------- the key

def test_key_is_a_sha256_hex():
    k = cache.request_key(_body())
    assert len(k) == 64 and int(k, 16) >= 0


@pytest.mark.parametrize("change", [
    {"model": "qwen3:32b"},
    {"messages": [MESSAGES[0], {"role": "user", "content": "VALUE: 13"}]},
    {"messages": [{"role": "user", "content": MESSAGES[0]["content"]}, MESSAGES[1]]},
    {"messages": list(reversed(MESSAGES))},
    {"messages": MESSAGES + [{"role": "user", "content": "PEERS: 9; 10"}]},
    {"temperature": 0.7},
    {"max_tokens": 600},
    {"seed": 1},
    {"think": True},
    {"top_p": 0.9},
    {"top_k": 40},
    {"stop": ["\n"]},
    {"response_format": {"type": "json_object"}},
])
def test_key_covers_model_messages_and_every_output_changing_parameter(change):
    assert cache.request_key(_body(**change)) != cache.request_key(_body())


@pytest.mark.parametrize("same", [
    {"temperature": 0},                                      # 0 and 0.0 are one value
    {"max_tokens": 300.0},
    {"user": "someone"},                                     # fields the gateway ignores
    {"metadata": {"a": 1}},
    {"store": False},
    {"service_tier": "auto"},
    {"stream_options": {"include_usage": True}},
    {"parallel_tool_calls": False},
    {"top_p": None},                                         # null means absent
])
def test_key_ignores_what_cannot_change_the_answer(same):
    assert cache.request_key(_body(**same)) == cache.request_key(_body())


def test_key_does_not_depend_on_field_order():
    body = _body()
    reordered = dict(reversed(list(body.items())))
    assert cache.request_key(reordered) == cache.request_key(body)


def test_key_follows_the_gateway_normalization():
    body = _body()
    dev = dict(body, messages=[{"role": "developer", "content": MESSAGES[0]["content"]}, MESSAGES[1]])
    parts = dict(body, messages=[MESSAGES[0], {"role": "user", "content": [{"type": "text", "text": "VALUE:"},
                                                                         {"type": "text", "text": "12"}]}])
    joined = dict(body, messages=[MESSAGES[0], {"role": "user", "content": "VALUE:\n12"}])
    assert cache.request_key(dev) == cache.request_key(body)
    assert cache.request_key(parts) == cache.request_key(joined)
    alias = {k: v for k, v in body.items() if k != "max_tokens"}
    alias["max_completion_tokens"] = 300
    assert cache.request_key(alias) == cache.request_key(body)
    assert cache.request_key(dict(body, stop="x")) == cache.request_key(dict(body, stop=["x"]))


def test_key_does_not_read_the_headers_or_the_gateway_url(stub_gateway, monkeypatch: pytest.MonkeyPatch):
    stub_gateway.enqueue("critic", content="one answer")
    llm.chat("critic", MESSAGES, model="qwen3:8b", max_tokens=300, experiment="a/CR/1")
    monkeypatch.setattr(config, "GATEWAY_URL", "http://127.0.0.1:9")
    text, meta = llm.chat("critic", MESSAGES, model="qwen3:8b", max_tokens=300, experiment="b/REFLECT/2")
    assert text == "one answer" and meta.cached


# --------------------------------------------------------------------------- store and replay

def test_put_get_contains_len(tmp_path: Path):
    c = cache.ResponseCache(tmp_path / "r.jsonl")
    assert len(c) == 0 and c.get(_body()) is None and _body() not in c
    key = c.put(_body(), _answer("twelve"))
    assert key == cache.request_key(_body())
    assert c.get(_body()) == _answer("twelve")
    assert _body() in c and key in c and "not a key" not in c and 3 not in c
    assert len(c) == 1
    e = c.entry(key)
    assert e["key"] == key and e["body"] == _body() and isinstance(e["ts"], float)


def test_get_returns_a_fresh_copy(tmp_path: Path):
    c = cache.ResponseCache(tmp_path / "r.jsonl")
    c.put(_body(), _answer("x"))
    got = c.get(_body())
    got["choices"][0]["message"]["content"] = "changed by a caller"
    assert c.get(_body())["choices"][0]["message"]["content"] == "x"


def test_replay_without_the_gateway(stub_gateway, monkeypatch: pytest.MonkeyPatch):
    stub_gateway.enqueue("task", content='{"price": "12"}')
    text1, meta1 = llm.chat("task", MESSAGES, model="qwen2.5:1.5b", max_tokens=128, prompt_version="v0aaaaaa")
    stub_gateway.stop()
    monkeypatch.setattr(config, "GATEWAY_URL", "http://127.0.0.1:9")
    text2, meta2 = llm.chat("task", MESSAGES, model="qwen2.5:1.5b", max_tokens=128, prompt_version="v0aaaaaa")
    assert text2 == text1 == '{"price": "12"}'
    assert meta2.cached and meta2.call_id == meta1.call_id and meta2.request_sha == meta1.request_sha
    stub_gateway.stop = lambda: None      # already stopped; the fixture's teardown calls it again


def test_replay_from_a_new_process_view(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    cache.ResponseCache(path).put(_body(), _answer("persisted"))
    assert cache.ResponseCache(path).get(_body()) == _answer("persisted")


def test_default_cache_follows_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    a = cache.default_cache()
    assert a.path == (Path(config.CACHE_DIR) / cache.CACHE_FILE).resolve()
    assert cache.default_cache() is a
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "elsewhere")
    b = cache.default_cache()
    assert b is not a and b.path.parent == (tmp_path / "elsewhere").resolve()


# --------------------------------------------------------------------------- append-only

def test_lines_are_only_ever_appended(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    c = cache.ResponseCache(path)
    c.put(_body(), _answer("a"))
    first = path.read_bytes()
    c.put(_body(seed=1), _answer("b"))
    second = path.read_bytes()
    assert second.startswith(first) and second.count(b"\n") == 2
    c.put(_body(), _answer("a different answer"))          # same request again: nothing is written
    assert path.read_bytes() == second
    assert c.get(_body()) == _answer("a")


def test_first_line_of_a_key_wins(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    key = cache.request_key(_body())
    lines = [json.dumps({"key": key, "ts": 1.0, "body": _body(), "response": _answer("first")}),
             json.dumps({"key": key, "ts": 2.0, "body": _body(), "response": _answer("second")})]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    c = cache.ResponseCache(path)
    assert c.get(_body()) == _answer("first") and len(c) == 1 and c.duplicates == 1


def test_a_partial_last_line_is_skipped_and_closed(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    c = cache.ResponseCache(path)
    c.put(_body(), _answer("whole"))
    with open(path, "ab") as f:
        f.write(b'{"key": "abc", "response": {"cut')           # a crash in the middle of a write
    c2 = cache.ResponseCache(path)
    assert len(c2) == 1
    c2.put(_body(seed=5), _answer("after the crash"))
    c3 = cache.ResponseCache(path)
    assert c3.get(_body()) == _answer("whole")
    assert c3.get(_body(seed=5)) == _answer("after the crash")
    assert c3.bad_lines == 1
    assert path.read_bytes().endswith(b"\n")


def test_lines_that_are_not_entries_are_skipped(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    path.write_text('not json\n{"key": "short", "response": {}}\n[1, 2]\n', encoding="utf-8")
    c = cache.ResponseCache(path)
    assert len(c) == 0 and c.bad_lines == 3


def test_another_writer_s_lines_are_seen_before_a_miss(tmp_path: Path):
    path = tmp_path / "r.jsonl"
    reader, writer = cache.ResponseCache(path), cache.ResponseCache(path)
    assert reader.get(_body()) is None
    writer.put(_body(), _answer("from the other one"))
    assert reader.get(_body()) == _answer("from the other one")
    reader.put(_body(), _answer("not written"))
    assert path.read_text(encoding="utf-8").count("\n") == 1


def _refused_answers() -> list[dict]:
    served = _answer("from a smaller model")
    served["gateway"]["served_model"] = "qwen2.5:1.5b"
    fell = _answer("from a fallback")
    fell["gateway"]["fallback"] = True
    bare = _answer("no gateway object")
    del bare["gateway"]
    empty = _answer()
    empty["choices"] = []
    return [served, fell, bare, empty]


@pytest.mark.parametrize("which", range(4))
def test_put_refuses_an_answer_the_client_would_refuse(tmp_path: Path, which: int):
    c = cache.ResponseCache(tmp_path / "r.jsonl")
    with pytest.raises(ValueError, match="not cached"):
        c.put(_body(), _refused_answers()[which])
    assert not (tmp_path / "r.jsonl").exists() and len(c) == 0


def test_refusal_is_the_client_check():
    assert cache.refusal("qwen3:8b", _answer()) == ""
    for bad in _refused_answers():
        assert cache.refusal("qwen3:8b", bad) == llm._refusal("qwen3:8b", bad) != ""
    assert cache.refusal("qwen3:32b", _answer()).startswith("refused: served_model")


def test_a_cached_line_that_fails_the_checks_is_not_trusted_and_is_replaced(stub_gateway):
    body = llm.request_body("qwen3:8b", MESSAGES, max_tokens=300)
    path = cache.default_cache().path
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = _refused_answers()[0]          # a line written by hand or by another tool, not by put()
    path.write_text(json.dumps({"key": cache.request_key(body), "ts": 1.0, "body": body, "response": bad}) + "\n",
                    encoding="utf-8")
    stub_gateway.enqueue("critic", content="asked again")
    text, meta = llm.chat("critic", MESSAGES, model="qwen3:8b", max_tokens=300)
    assert text == "asked again" and not meta.cached
    again, meta2 = llm.chat("critic", MESSAGES, model="qwen3:8b", max_tokens=300)
    assert again == "asked again" and meta2.cached and meta2.call_id == meta.call_id
    assert len(stub_gateway.calls("critic")) == 1                 # the accepted answer was stored
    fresh = cache.ResponseCache(path)
    assert fresh.get(body)["choices"][0]["message"]["content"] == "asked again"
    assert fresh.refused_lines == 1 and fresh.duplicates == 0 and len(fresh) == 1


# --------------------------------------------------------------------------- rebuilding from the gateway call log

def _log_line(**kw) -> dict:
    body = llm.request_body("qwen3:8b", MESSAGES, max_tokens=300)
    rec = {"ts": 1766966400.5, "call_id": "e" * 32, "client": "checked-reasons", "prompt_id": "critic",
           "prompt_version": "12345678", "experiment": "run/CR/1", "requested": "qwen3:8b",
           "messages_sha256": "x", "params": {"max_tokens": 300, "temperature": 0.0, "top_p": None, "top_k": None,
                                              "seed": 0, "stop": None, "format": None, "think": False,
                                              "reasoning_effort": None, "deadline_ms": 300000},
           "messages": body["messages"], "status": 200, "outcome": "ok", "latency_ms": 900, "served": "qwen3:8b",
           "attempts": [{"model": "qwen3:8b", "outcome": "ok", "latency_ms": 899}],
           "usage": {"prompt_tokens": 40, "completion_tokens": 6}, "done_reason": "stop", "finish_reason": "stop",
           "think_sent": False, "response": '{"verdict": "ok"}'}
    rec.update(kw)
    return rec


@pytest.mark.parametrize("compressed", [False, True])
def test_rebuild_from_call_log(tmp_path: Path, compressed: bool, monkeypatch: pytest.MonkeyPatch):
    lines = [_log_line(), _log_line(call_id="f" * 32, outcome="fallback", served="qwen2.5:1.5b"),
             _log_line(status=429, outcome="client_limited"), _log_line(messages=None)]
    text = "".join(json.dumps(r) + "\n" for r in lines) + "not json\n"
    log = tmp_path / ("night.jsonl.gz" if compressed else "night.jsonl")
    if compressed:
        with gzip.open(log, "wt", encoding="utf-8") as f:
            f.write(text)
    else:
        log.write_text(text, encoding="utf-8")
    c = cache.default_cache()
    assert cache.rebuild_from_call_log(log, c) == 1
    assert cache.rebuild_from_call_log(log, c) == 0
    monkeypatch.setattr(config, "GATEWAY_URL", "http://127.0.0.1:9")
    reply, meta = llm.chat("critic", MESSAGES, model="qwen3:8b", max_tokens=300)
    assert reply == '{"verdict": "ok"}' and meta.cached and meta.call_id == "e" * 32
