"""The shared contract: modules import, dataclasses carry the expected fields, settings hold their fixed values,
the task data fits the types, and the test fixtures behave as documented."""
from __future__ import annotations

import dataclasses
import importlib
import json
import math
import pickle
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from checked_reasons import config, instruct, task as task_module, verdicts
from checked_reasons.types import (
    Allowance,
    BadFormat,
    Choice,
    Critique,
    Decision,
    Effect,
    Error,
    FieldSpec,
    Item,
    KEEP_CHECKS,
    NumberFormat,
    NumberSpec,
    ParseProfile,
    PromptSpec,
    PromptVersion,
    Rule,
    Task,
    WorkItem,
    archetype_of,
    decode_value,
    derived_archetype,
    encode_value,
    is_empty,
    key_str,
    parse_key,
    to_jsonable,
)

from conftest import STUB_SPEC, StubServer, StubTask, placebo_version, stub_v0_outputs

REPO = Path(__file__).resolve().parent.parent
TASK_IDS = ("squad2", "e2e", "banking77", "cord")

METHOD_MODULES = (
    "types", "config", "llm", "cache", "evidence", "task", "verdicts", "critic", "retrieve", "second", "instruct",
    "prompts", "induce", "verify", "apply", "records", "loop", "conditions", "reflect", "critique_only",
    "studytask", "witness", "repair",
)
EVAL_MODULES = ("reference", "score", "stats", "audit", "planted", "oracle", "room_gate")


# --------------------------------------------------------------------------- modules

@pytest.mark.parametrize("name", METHOD_MODULES)
def test_method_module_imports(name: str):
    assert (REPO / "checked_reasons" / f"{name}.py").is_file()
    importlib.import_module(f"checked_reasons.{name}")


@pytest.mark.parametrize("name", EVAL_MODULES)
def test_eval_module_imports(name: str):
    assert (REPO / "cr_eval" / f"{name}.py").is_file()
    importlib.import_module(f"cr_eval.{name}")


def test_no_extra_method_modules():
    found = {p.stem for p in (REPO / "checked_reasons").glob("*.py")} - {"__init__"}
    assert found == set(METHOD_MODULES)


# --------------------------------------------------------------------------- dataclass fields

def _names(cls) -> set[str]:
    return {f.name for f in dataclasses.fields(cls)}


def test_fieldspec_attributes():
    assert _names(FieldSpec) >= {
        "name", "label", "definition", "value_type", "grounding", "choices", "item_type", "separator",
        "max_words", "number", "aliases", "archetype", "queries", "venture", "null_words", "empty_allowed",
        "empty_rule", "format", "settled_by", "seed_rules", "number_format",
    }
    f = FieldSpec(name="x", label="X", definition="d", value_type="span", grounding="quoted")
    assert f.settled_by == "critic" and f.empty_allowed is True and f.format == "" and f.separator == "; "
    hash(f)


def test_small_types():
    assert _names(Choice) == {"value", "description", "aliases"}
    assert _names(NumberSpec) == {"integer", "min", "max"}
    assert _names(Item) == {"id", "parts", "evidence_parts", "query"}
    assert _names(PromptSpec) >= {"system", "user", "field_block", "layout"}
    assert _names(ParseProfile) == {"task", "number", "aliases"}
    assert _names(NumberFormat) == {"decimal_mark", "group_marks", "group_needs_3_digits", "currency_tokens",
                                    "unit_tokens", "drop_trailing"}


def test_critique_rule_version_effect_decision_fields():
    assert _names(Critique) >= {"item_id", "field", "value", "verdict", "status", "quote", "found_in_window",
                                "found_in_input", "witness", "should_be", "other_field", "claim_checked", "note",
                                "model", "call_id"}
    assert _names(Rule) >= {"id", "verdict", "archetype", "detail", "instruction_kind", "instructions",
                            "pattern", "fields", "members", "status", "outcome", "source"}
    assert _names(PromptVersion) >= {"id", "parent", "round", "rule_id", "field", "rules_by_field",
                                     "instructions", "prompt_sha8", "variant", "instruction",
                                     "block_sha8_before", "block_sha8_after", "effect", "members", "checks"}
    assert _names(Effect) >= {"flag", "accepted", "protected", "fixed", "unfixed", "broke", "vetoed",
                              "side_fixed", "side_broke", "emptied", "filled", "support_emptied", "stale",
                              "errors", "drift", "flag_emptied", "other_emptied", "strict_breaks"}
    assert _names(Decision) >= {"run_id", "round", "rule_id", "base_version", "staged_version", "field",
                                "item_id", "pre_class", "old_value", "new_value", "transition", "target_verdict",
                                "target_quote", "target_found_in_window", "target_found_in_input",
                                "target_witness", "new_verdict", "new_quote", "agree_before", "agree_after",
                                "call_ids", "kept", "decided_by", "strict_break"}
    assert _names(WorkItem) >= {"kind", "field", "verdict", "item_id", "rule_id", "check"}
    assert KEEP_CHECKS == ("recurrence", "non_vacuous", "disc_test", "fixes", "breaks", "kind", "floor", "net",
                           "errors")


def test_validation():
    with pytest.raises(ValueError):
        FieldSpec(name="x", label="X", definition="d", value_type="string", grounding="quoted")
    with pytest.raises(ValueError):
        FieldSpec(name="x", label="X", definition="d", value_type="span", grounding="quoted", settled_by="code only")
    with pytest.raises(ValueError):
        FieldSpec(name="a::b", label="X", definition="d", value_type="span", grounding="quoted")
    with pytest.raises(ValueError):
        Item(id="a::b", parts={"text": "t"}, evidence_parts=("text",))
    with pytest.raises(ValueError):
        Item(id="a", parts={"text": "t"}, evidence_parts=("context",))


def test_values_round_trip():
    for v in ("", "a value", ["x", "y"], [], Error("timeout"), BadFormat("about five", "not a number")):
        back = decode_value(json.loads(json.dumps(encode_value(v))))
        assert type(back) is type(v) and back == v
    bf = decode_value(encode_value(BadFormat("x", "why")))
    assert bf.witness == "why"
    assert pickle.loads(pickle.dumps(BadFormat("x", "w"))).witness == "w"
    assert is_empty("") and is_empty([]) and not is_empty(Error("")) and not is_empty(BadFormat(""))
    assert parse_key(key_str(("s01", "price"))) == ("s01", "price")


def test_critique_checked():
    c = Critique("s06", "price", "5", "wrong_kind_of_thing", "fault", quote="plus 5 dollars shipping",
                 found_in_window=True)
    assert c.checked
    assert not dataclasses.replace(c, quote="").checked
    assert not dataclasses.replace(c, found_in_window=False).checked
    assert not dataclasses.replace(c, claim_checked=False).checked
    assert dataclasses.replace(c, quote="", found_in_window=False, witness="missing: classic, mug").checked
    assert not dataclasses.replace(c, status="unparsed").checked


def test_allowance_is_exact():
    a = Allowance(task="t", fold="1", variant="natural", protected_v0=60, breaks_v0=3, filled_v0=100,
                  emptied_v0=7)
    assert a.breaks_allowed(60) == 3 and a.breaks_allowed(12) == 0 and a.breaks_allowed(40) == 2
    assert a.emptied_allowed(100) == 7 and a.emptied_allowed(50) == 3
    assert dataclasses.replace(a, mode="zero").breaks_allowed(60) == 0
    assert Allowance("t", "1", "natural", 0, 0, 0, 0).breaks_allowed(10) == 0
    assert math.isclose(a.break_rate, 0.05)


def test_effect_net():
    e = Effect(fixed=4, side_fixed=1, filled=1, broke=1, vetoed=1, side_broke=1)
    assert e.net == 3


def test_archetypes():
    assert derived_archetype("label", "assigned") == "label"
    assert derived_archetype("boolean", "assigned") == "label"
    assert derived_archetype("number", "quoted") == "number"
    assert derived_archetype("span", "quoted") == "short_span"
    assert derived_archetype("span", "derived") == "free_text"
    assert derived_archetype("text", "quoted") == "free_text"
    assert derived_archetype("list", "quoted") == "list"
    f = FieldSpec(name="near", label="Near", definition="d", value_type="span", grounding="quoted",
                  archetype="entity_name")
    assert archetype_of(f) == "entity_name"


def test_to_jsonable():
    v = PromptVersion(id="v1", parent="v0", round=1, rule_id="r", field="price",
                      rules_by_field={"price": ["r"]}, instructions={"r": "text"}, effect=Effect(fixed=2))
    data = to_jsonable(v)
    json.dumps(data)
    assert data["effect"]["fixed"] == 2
    assert to_jsonable({("s01", "price"): Error("x")}) == {"s01::price": {"error": "x"}}


# --------------------------------------------------------------------------- the fixed settings

EXPECTED_SETTINGS = {
    "MIN_SUPPORT": 3, "HIT_RATE": 0.6, "MAX_FALSE_FIRE": 0.0, "BREAK_ALLOWANCE": "placebo",
    "MAX_COLUMN_REVOLT": 0.34, "COVERAGE_FLOOR": 0.34, "ACT_ON_SUPPORT": False, "CONFIRM_CLEARS": True,
    "CONFIRM_MIN_WORDS": 8, "SECOND_ANSWER": True, "SELF_CONSISTENCY": True, "RESPECT_VENTURE": True,
    "NO_RECOVERY": False, "MENU_BY_TYPE": True, "ARCHETYPE_SCOPE": False,
    "WINDOW": 1800, "WINDOW_BEFORE": 900, "WINDOW_AFTER": 1800, "WHOLE_INPUT_MAX_CHARS": 2400,
    "PRESENCE_SHARE": 0.8, "PRESENCE_MIN_TOKEN_CHARS": 3, "QUOTE_MAX_WORDS": 25, "SAME_JACCARD": 0.6,
    "PEERS": 8, "PEER_CHARS": 40, "INDUCER_REJECTED": 12, "INDUCER_ACCEPTED": 12, "INDUCER_VALUE_CHARS": 160,
    "CHUNK_CHARS": 900, "CHUNK_OVERLAP": 300, "PASSAGE_WIDTH": 2400, "RETRIEVE_K": 2, "RETRIEVE_MIN_GAP": 2,
    "QUERY_PEERS": 12, "QUERY_PEER_TOKENS": 6, "DISC_TARGETS": 12, "DISC_CONTROLS": 12, "ROUNDS": 3,
    "SEED": 0, "FOLD_SEEDS": (1, 2, 3), "LANES": 1,
    "QUOTE_CHECK": True, "DISC_TEST": True, "REVERIFY": True, "REVOLT_GUARD": True,
    "TASK_MODEL": "qwen2.5:1.5b", "CRITIC_MODEL": "qwen3:8b", "CONFIRM_MODEL": "qwen3:8b",
    "INDUCER_MODEL": "qwen3:8b", "SECOND_MODEL": "qwen3:8b", "CONTRADICTION_MODEL": "qwen3:8b",
    "REFLECT_MODEL": "qwen3:8b", "STRONG_CRITIC_MODEL": "qwen3:32b",
    "TASK_MAX_TOKENS": {"squad2": 128, "banking77": 128, "e2e": 256, "cord": 256},
    "CRITIC_MAX_TOKENS": 300, "CONFIRM_MAX_TOKENS": 300, "INDUCER_MAX_TOKENS": 250,
    "CONTRADICTION_MAX_TOKENS": 120, "REFLECT_FEEDBACK_MAX_TOKENS": 300, "REFLECT_EDIT_MAX_TOKENS": 800,
    "LENGTH_RETRY_FACTOR": 2, "SECOND_MAX_TOKENS": None,
    "EXPERIMENT_GATEWAY_URL": "http://localhost:8100", "CHAT_PATH": "/v1/chat/completions",
    "CLIENT_ID": "checked-reasons", "TEMPERATURE": 0.0, "EDIT_TEMPERATURE": 0.7, "THINK": False,
    "MAX_TRIES": 5, "RETRY_STATUSES": (429, 503), "NO_RETRY_STATUSES": (400, 404),
    "MODEL_TIMEOUT_S": {"qwen3:8b": 300, "qwen2.5:1.5b": 300, "qwen3:32b": 600},
    "MODEL_DIGESTS": {"qwen3:8b": "500a1f067a9f", "qwen2.5:1.5b": "65ec06548149", "qwen3:32b": "030ee887880f"},
    "OLLAMA_VERSION": "0.32.1",
    "ROLES": ("task", "critic", "confirm", "inducer", "second", "contradiction", "reflect_feedback",
              "reflect_edit"),
    "REFLECT_ROUNDS": 3, "REFLECT_MINIBATCHES": 2, "REFLECT_MINIBATCH_SIZE": 6, "REFLECT_EXCERPT_CHARS": 600,
    "REFLECT_EVAL_MIN_ITEMS": 10, "REFLECT_CARRY_VALUES_OVER": 20,
    "ROOM_GATE": {"squad2": ("items", 0.10), "banking77": ("items", 0.10), "e2e": ("cells", 0.03),
                  "cord": ("cells", 0.035)},
    "BOOTSTRAP_RESAMPLES": 10000,
}


@pytest.mark.parametrize("name,value", sorted(EXPECTED_SETTINGS.items()))
def test_setting(name: str, value):
    assert getattr(config, name) == value


def test_gateway_defaults():
    src = (REPO / "checked_reasons" / "config.py").read_text(encoding="utf-8")
    assert 'os.environ.get("CR_GATEWAY_URL", "http://localhost:8000")' in src
    env = config.EXPERIMENT_GATEWAY_ENV
    assert env["GATEWISE_PORT"] == "8100" and env["GATEWISE_CHAIN"] == "qwen3:8b"
    assert env["GATEWISE_DEFAULT_NUM_CTX"] == "8192" and env["GATEWISE_DEFAULT_MAX_INFLIGHT"] == "1"
    buckets = json.loads(env["GATEWISE_MODEL_BUCKETS"])
    assert buckets == {m: [200000, 4000] for m in ("qwen3:8b", "qwen2.5:1.5b", "qwen3:32b")}
    assert config.CALL_LOG.name.endswith(".jsonl")
    assert config.deadline_ms("qwen3:8b") == 300000 and config.task_max_tokens("e2e") == 256


def test_tests_never_reach_a_real_gateway():
    assert config.GATEWAY_URL == "http://127.0.0.1:9"
    assert REPO not in config.RESULTS_DIR.parents and REPO not in config.REFERENCE_DIR.parents


def test_override_restores():
    before = config.MIN_SUPPORT
    with config.override({"MIN_SUPPORT": 1, "DISC_TEST": False}):
        assert config.MIN_SUPPORT == 1 and config.DISC_TEST is False
    assert config.MIN_SUPPORT == before and config.DISC_TEST is True
    with pytest.raises(KeyError):
        with config.override({"NOT_A_SETTING": 1}):
            pass


def test_settings_serialize_and_hash():
    json.dumps(config.as_dict())
    assert config.sha256() == config.sha256()
    assert "RUN_ID" in config.names()


# --------------------------------------------------------------------------- verdict and template constants

def test_verdict_constants():
    keys = verdicts.VERDICT_KEYS
    assert len(keys) == 15 and len(set(keys)) == 15 and keys[0] == "ok"
    for table in (verdicts.KIND_OF, verdicts.SETTLED_BY_OF, verdicts.INSTRUCTION_OF):
        assert set(table) == set(keys)
    assert set(verdicts.INSTRUCTION_OF.values()) - {"none"} == set(instruct.INSTRUCTION_KINDS)
    assert {k for k, v in verdicts.SETTLED_BY_OF.items() if v == "code"} == {
        "not_in_input", "not_in_vocabulary", "bad_format"}
    assert verdicts.KIND_OF["contradicted"] == "support" and verdicts.KIND_OF["missing_but_present"] == "recovery"


# --------------------------------------------------------------------------- the task data fits the types

def _spec(task_id: str) -> dict:
    return json.loads((REPO / "tasks" / f"{task_id}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_spec_keys_are_classified(task_id: str):
    spec = _spec(task_id)
    known = set(task_module.SPEC_METHOD_KEYS) | set(task_module.SPEC_EVALUATION_KEYS) | set(task_module.SPEC_NOTE_KEYS)
    assert set(spec) <= known
    for f in spec["fields"]:
        assert set(f) <= set(task_module.FIELD_METHOD_KEYS) | set(task_module.FIELD_EVALUATION_KEYS)


@pytest.mark.parametrize("task_id", TASK_IDS)
def test_spec_fields_build_fieldspecs(task_id: str):
    spec = _spec(task_id)
    profile = ParseProfile.from_dict(json.loads((REPO / "tasks" / f"{task_id}.parse.json").read_text("utf-8")))
    for f in spec["fields"]:
        kw = {k: v for k, v in f.items() if k in task_module.FIELD_METHOD_KEYS}
        kw["choices"] = tuple(Choice(c) for c in kw.get("choices", ()))
        if "number" in kw:
            kw["number"] = NumberSpec(**kw["number"])
        kw["settled_by"] = {"code only": "code", None: "critic"}.get(kw.get("settled_by"), kw.get("settled_by"))
        kw["null_words"] = tuple(spec["null_words"])
        kw["aliases"] = dict(profile.aliases.get(f["name"], {}))
        kw["number_format"] = profile.number
        fs = FieldSpec(**kw)
        if fs.closed:
            assert fs.choices, fs.name
        for canonical in fs.aliases:
            assert canonical in fs.choice_values


def test_parse_profiles():
    profiles = {t: ParseProfile.from_dict(json.loads((REPO / "tasks" / f"{t}.parse.json").read_text("utf-8")))
                for t in TASK_IDS}
    default = NumberFormat()
    assert profiles["squad2"].number == default and not profiles["squad2"].aliases
    assert profiles["banking77"].number == default and not profiles["banking77"].aliases
    assert profiles["e2e"].number == default
    assert profiles["e2e"].aliases == {"area": {"city centre": ("city center",)},
                                       "eatType": {"coffee shop": ("coffeeshop",)}}
    cord = profiles["cord"].number
    assert set(cord.group_marks) == {",", "."} and cord.group_needs_3_digits
    assert set(cord.currency_tokens) == {"Rp", "Rp.", "IDR"} and set(cord.drop_trailing) == {",00", ",-", ".00"}
    for t, p in profiles.items():
        assert p.task == t
        assert ParseProfile.from_dict(p.to_dict()) == p


# --------------------------------------------------------------------------- the stub Task

def test_stub_task_is_a_task(stub_task: StubTask):
    assert isinstance(stub_task, Task)
    items = stub_task.items("dev")
    assert len(items) == 12 and len({i.id for i in items}) == 12
    kinds = [(f.name, f.value_type, f.grounding) for f in stub_task.fields]
    assert kinds == [("product", "span", "quoted"), ("status", "label", "assigned"), ("price", "number", "quoted")]


def test_stub_task_renders_by_the_convention(stub_task: StubTask):
    item = stub_task.items("dev")[0]
    msgs = stub_task.render(None, item)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert "{rules:" not in msgs[0]["content"] and "RULES FOR" not in msgs[0]["content"]
    assert " ".join(stub_task.evidence(item).split()) in " ".join(msgs[1]["content"].split())
    v = PromptVersion(id="v1", parent="v0", round=1, rule_id="wrong_kind_of_thing-money-01", field="price",
                      rules_by_field={"price": ["wrong_kind_of_thing-money-01"]},
                      instructions={"wrong_kind_of_thing-money-01": "Price must be the price of one unit."})
    system = stub_task.system_text(v)
    block = "RULES FOR Price:\n- (wrong_kind_of_thing-money-01) Price must be the price of one unit.\nFORMAT:"
    assert block in system and system.count("RULES FOR") == 1
    p = stub_task.system_text(placebo_version(stub_task))
    assert f"RULES FOR Product:\n- ({config.PLACEBO_RULE_ID}) {stub_task.placebo}\n" in p
    assert len(stub_task.placebo.split()) in (28, 29)
    assert "shipping cost" in stub_task.system_text(dataclasses.replace(v, variant="planted"))


def test_stub_task_parse(stub_task: StubTask):
    out = stub_task.parse('{"product": "Blue Kettle", "status": "In Stock", "price": "24"}')
    assert out == {"product": "Blue Kettle", "status": "in stock", "price": "24"}
    bad = stub_task.parse("no json here")
    assert all(isinstance(v, BadFormat) and v.witness == "reply is not JSON" for v in bad.values())
    assert isinstance(stub_task.parse('{"price": "about five"}')["price"], BadFormat)
    assert all(isinstance(v, Error) for v in stub_task.parse(Error("timeout")).values())
    assert stub_task.parse('{"product": "none"}')["product"] == ""


def test_stub_spec_carries_evaluation_keys():
    assert {"planted", "score"} <= set(STUB_SPEC)
    assert all("gold" in f for f in STUB_SPEC["fields"])


def test_stub_faults_are_real_quotes(stub_world):
    for f in stub_world.faults:
        text = stub_world.texts[f.item_id]
        if f.quote:
            assert f.quote in text and f.wrong in f.quote
        else:
            assert f.wrong not in text
    v0 = stub_v0_outputs(stub_world)
    assert v0[("s06", "price")] == "5" and v0[("s10", "product")] == "Classic Mug" and v0[("s01", "price")] == "24"


# --------------------------------------------------------------------------- the stub server

def _post(url: str, role: str, messages: list[dict], model: str = "qwen2.5:1.5b") -> tuple[int, dict, dict]:
    body = json.dumps({"model": model, "messages": messages, "max_tokens": 64, "temperature": 0,
                       "think": False, "seed": 0}).encode("utf-8")
    req = urllib.request.Request(url + config.CHAT_PATH, data=body, method="POST",
                                 headers={"Content-Type": "application/json", "X-Prompt-Id": role,
                                          "X-Client-Id": config.CLIENT_ID})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read()), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read()), dict(e.headers)


def test_stub_server_task_role(stub_gateway: StubServer, stub_task: StubTask):
    item = stub_task.item("s06")
    status, ans, _ = _post(config.GATEWAY_URL, "task", stub_task.render(None, item))
    assert status == 200
    assert json.loads(ans["choices"][0]["message"]["content"])["price"] == "5"
    assert ans["gateway"]["served_model"] == "qwen2.5:1.5b" and ans["gateway"]["fallback"] is False
    assert ans["gateway"]["call_id"] and ans["choices"][0]["finish_reason"] == "stop"
    v = PromptVersion(id="v1", parent="v0", round=1, rule_id="r1", field="price", rules_by_field={"price": ["r1"]},
                      instructions={"r1": "Price is the price of one unit, not a shipping fee."})
    _, ans, _ = _post(config.GATEWAY_URL, "task", stub_task.render(v, item))
    assert stub_task.parse(ans["choices"][0]["message"]["content"]) == {
        "product": "Linen Apron", "status": "in stock", "price": "18"}
    assert stub_gateway.calls("task")[0]["headers"]["x-client-id"] == config.CLIENT_ID


def test_stub_server_critic_and_second(stub_gateway: StubServer, stub_task: StubTask):
    item = stub_task.item("s06")
    user = f"FIELD: Price (price)\nVALUE: \"5\"\nINPUT:\n{stub_task.evidence(item)}"
    _, ans, _ = _post(config.GATEWAY_URL, "critic", [{"role": "system", "content": "judge"},
                                                     {"role": "user", "content": user}], model="qwen3:8b")
    c = json.loads(ans["choices"][0]["message"]["content"])
    assert c["verdict"] == "wrong_kind_of_thing" and c["quote"] in stub_task.evidence(item)
    ok_user = user.replace('VALUE: "5"', 'VALUE: "18"')
    _, ans, _ = _post(config.GATEWAY_URL, "critic", [{"role": "user", "content": ok_user}], model="qwen3:8b")
    assert json.loads(ans["choices"][0]["message"]["content"])["verdict"] == "ok"
    _, ans, _ = _post(config.GATEWAY_URL, "second", [{"role": "user", "content": stub_task.evidence(item)}],
                      model="qwen3:8b")
    assert json.loads(ans["choices"][0]["message"]["content"]) == stub_gateway.world.gold["s06"]


def test_stub_server_scripted_answers(stub_gateway: StubServer):
    msgs = [{"role": "user", "content": "anything"}]
    stub_gateway.enqueue("critic", status=429, headers={"Retry-After": "1"}, error_code="rate_limit_exceeded")
    status, ans, headers = _post(config.GATEWAY_URL, "critic", msgs)
    assert status == 429 and headers.get("Retry-After") == "1" and "error" in ans
    stub_gateway.enqueue("task", status=504, headers={"x-should-retry": "false"}, error_code="deadline_exceeded")
    status, _, headers = _post(config.GATEWAY_URL, "task", msgs)
    assert status == 504 and headers.get("x-should-retry") == "false"
    stub_gateway.enqueue("*", content="cut", finish_reason="length", served_model="qwen3:8b", fallback=True)
    status, ans, _ = _post(config.GATEWAY_URL, "task", msgs)
    assert status == 200 and ans["choices"][0]["finish_reason"] == "length"
    assert ans["gateway"]["served_model"] == "qwen3:8b" and ans["gateway"]["fallback"] is True
    status, _, _ = _post(config.GATEWAY_URL, "no_such_role", msgs)
    assert status == 400
    assert len(stub_gateway.calls()) == 4
