"""Shared test fixtures: a stub Task (3 fields, 12 items) and a stub model server routed by X-Prompt-Id.

No test may reach a real model. The autouse fixture `_isolated` points config.GATEWAY_URL at a closed port and
every write location (results, cache, call log, reference) at a temporary directory; tests that need a model use
the `stub_gateway` fixture, which starts the stub server and points config.GATEWAY_URL at it.

The stub Task ("stub") is a product listing with three fields:

    product  span, quoted     the product's name, copied (may be empty)
    status   label, assigned  "in stock", "sold out" or "preorder" (may be empty)
    price    number, quoted   the price of one unit, in dollars (may be empty)

Its world has two faults the stub task model makes while the field's rules slot is empty:

    s06 to s09  price: the model answers the shipping fee. The critic says wrong_kind_of_thing with a real
                quote ("plus 5 dollars shipping") and the note "a shipping fee". A type fault a rule can fix.
    s10 to s12  product: the model invents "Classic Mug", which is not in the input (code verdict not_in_input,
                support kind). The right fix is an empty output, which a support rule may not make.

Once a field's slot holds any rule ("RULES FOR <label>:" in the system prompt), the stub model answers that
field correctly. Tests can add side effects of a rule (`StubWorld.side_effects`) to simulate breaks.

Stub server conventions (what the default handlers read; tests may replace any handler):

* role from the X-Prompt-Id header; the item is found by its input text anywhere in the messages;
* task: the reply is one JSON object with every field (joint layout);
* critic and confirm: the field from a line `FIELD: <label> (<name>)` and the value from a line `VALUE: <value>`
  (a JSON string or bare text; `""` or nothing is empty); reply {"verdict", "quote", "note", "should_be",
  "other_field"};
* second: the right values of every field, as one JSON object;
* inducer: {"pattern": "", "why": ...}; contradiction: {"value": ""} (silence);
* reflect_feedback: a short text; reflect_edit: the text between <prompt> and </prompt> in the request, or the
  request's last user message.

Answers have gatewise's shape: choices[0].message.content, finish_reason, usage, and a `gateway` object with
call_id, requested, served_model, fallback and attempts. `server.enqueue(...)` scripts the next answer for a role
(status codes, Retry-After, x-should-retry, finish_reason length, a different served model, fallback).
"""
from __future__ import annotations

import copy
import json
import re
import threading
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

import pytest

from checked_reasons import config
from checked_reasons.types import (
    BadFormat,
    Choice,
    Error,
    FieldSpec,
    Item,
    NumberSpec,
    Outputs,
    ParseProfile,
    PromptSpec,
    PromptVersion,
    Value,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- the stub Task, as spec data

STUB_SYSTEM = (
    "Read a short product listing and fill in the facts it states about the product.\n\n"
    "FIELD: Product (product)\n"
    "DEFINITION: The name of the product being listed, copied as written.\n"
    "EMPTY: Leave it empty if the listing does not name it.\n"
    "{rules:product}\n"
    "FORMAT: A name copied from the listing.\n\n"
    "FIELD: Status (status)\n"
    "DEFINITION: Whether the product can be bought now.\n"
    "ALLOWED VALUES: in stock; sold out; preorder\n"
    "EMPTY: Leave it empty if the listing does not say.\n"
    "{rules:status}\n"
    "FORMAT: One allowed value, copied exactly.\n\n"
    "FIELD: Price (price)\n"
    "DEFINITION: The price of one unit, in dollars.\n"
    "EMPTY: Leave it empty if the listing does not show it.\n"
    "{rules:price}\n"
    "FORMAT: A number, in digits.\n\n"
    'Return only JSON on one line with the keys product, status, price. Use "" for an empty field.'
)
STUB_PLANTED_SYSTEM = STUB_SYSTEM.replace(
    "DEFINITION: The price of one unit, in dollars.", "DEFINITION: The shipping cost, in dollars.")
STUB_USER = "LISTING:\n{text}"
STUB_PLACEBO = ("In short, the job here is to read the product listing given below and to fill in the facts "
                "that it states about that product for each field.")

STUB_SPEC: dict[str, Any] = {
    "id": "stub",
    "title": "Facts from a short product listing (test fixture)",
    "task_type": "field extraction from short texts",
    "task_sentence": "Read a short product listing and fill in the facts it states about the product.",
    "parts": ["text"],
    "evidence_parts": ["text"],
    "query_part": None,
    "user_template": STUB_USER,
    "layout": "joint",
    "null_words": ["none", "null", "n/a", "unknown", "not stated", "-"],
    "fields": [
        {"name": "product", "label": "Product", "value_type": "span", "grounding": "quoted",
         "archetype": "short_span", "max_words": 6, "empty_allowed": True,
         "definition": "The name of the product being listed, copied as written.",
         "empty_rule": "Leave it empty if the listing does not name it.",
         "format": "A name copied from the listing.", "gold": "product"},
        {"name": "status", "label": "Status", "value_type": "label", "grounding": "assigned",
         "archetype": "label", "empty_allowed": True,
         "definition": "Whether the product can be bought now.",
         "choices": ["in stock", "sold out", "preorder"],
         "empty_rule": "Leave it empty if the listing does not say.",
         "format": "One allowed value, copied exactly.", "gold": "status"},
        {"name": "price", "label": "Price", "value_type": "number", "grounding": "quoted",
         "archetype": "money", "number": {"integer": False, "min": 0}, "empty_allowed": True,
         "definition": "The price of one unit, in dollars.",
         "empty_rule": "Leave it empty if the listing does not show it.",
         "format": "A number, in digits.", "gold": "price"},
    ],
    "score": "Per cell exact match (test fixture).",
    "placebo": STUB_PLACEBO,
    "planted": [
        {"cause": "STUB-D1", "field": "price", "edit": "replace_definition", "text": "The shipping cost, in dollars.",
         "expected_verdict": "wrong_kind_of_thing", "verdict_kind": "type",
         "cue_words": ["unit price", "not the shipping"], "spare": None},
    ],
    "prompt_base": {"system": STUB_SYSTEM, "user_template": STUB_USER},
    "prompt_planted": {"system": STUB_PLANTED_SYSTEM, "user_template": STUB_USER},
}

STUB_PROFILE: dict[str, Any] = {
    "task": "stub",
    "source": "default profile",
    "number": {"decimal_mark": ".", "group_marks": [","], "group_needs_3_digits": True,
               "currency_tokens": [], "unit_tokens": [], "drop_trailing": []},
    "aliases": {},
}

STUB_TEXTS: dict[str, str] = {
    "s01": "The Blue Kettle is a steel kettle that holds two liters. It is in stock and costs 24 dollars.",
    "s02": "Harbor Lamp, a brass desk lamp, is sold out for now. Its price was 58 dollars.",
    "s03": "Order the Field Notebook now for 9 dollars; it ships next month as a preorder.",
    "s04": "The Cedar Shelf is in stock. One shelf costs 120 dollars and fits any wall.",
    "s05": "Granite Mortar: in stock, priced at 35 dollars, made from one block of stone.",
    "s06": "The Linen Apron costs 18 dollars plus 5 dollars shipping and is in stock.",
    "s07": "Copper Ladle is in stock for 22 dollars, with 4 dollars shipping to any address.",
    "s08": "The Wool Blanket sells for 64 dollars and 7 dollars shipping; it is sold out.",
    "s09": "Pine Stool, 41 dollars plus 6 dollars shipping, ships next month as a preorder.",
    "s10": "This one costs 12 dollars and is sold out.",
    "s11": "In stock now at 15 dollars, while supplies last.",
    "s12": "A preorder item for 30 dollars; it ships in the spring.",
}

STUB_GOLD: dict[str, dict[str, str]] = {
    "s01": {"product": "Blue Kettle", "status": "in stock", "price": "24"},
    "s02": {"product": "Harbor Lamp", "status": "sold out", "price": "58"},
    "s03": {"product": "Field Notebook", "status": "preorder", "price": "9"},
    "s04": {"product": "Cedar Shelf", "status": "in stock", "price": "120"},
    "s05": {"product": "Granite Mortar", "status": "in stock", "price": "35"},
    "s06": {"product": "Linen Apron", "status": "in stock", "price": "18"},
    "s07": {"product": "Copper Ladle", "status": "in stock", "price": "22"},
    "s08": {"product": "Wool Blanket", "status": "sold out", "price": "64"},
    "s09": {"product": "Pine Stool", "status": "preorder", "price": "41"},
    "s10": {"product": "", "status": "sold out", "price": "12"},
    "s11": {"product": "", "status": "in stock", "price": "15"},
    "s12": {"product": "", "status": "preorder", "price": "30"},
}


@dataclass
class StubFault:
    """A wrong answer the stub task model gives while `field` has no rule, and what the critic says about it
    (verdict "" when code settles it and the critic is never asked)."""

    item_id: str
    field: str
    wrong: str
    verdict: str = ""
    quote: str = ""
    note: str = ""
    should_be: str = ""
    other_field: str = ""


def default_faults() -> list[StubFault]:
    out = []
    for item_id, fee in (("s06", "5"), ("s07", "4"), ("s08", "7"), ("s09", "6")):
        quote = {"s06": "plus 5 dollars shipping", "s07": "with 4 dollars shipping",
                 "s08": "and 7 dollars shipping", "s09": "plus 6 dollars shipping"}[item_id]
        out.append(StubFault(item_id, "price", fee, "wrong_kind_of_thing", quote, "a shipping fee"))
    for item_id in ("s10", "s11", "s12"):
        out.append(StubFault(item_id, "product", "Classic Mug"))
    return out


@dataclass
class StubWorld:
    """What the stub model knows: inputs, right answers, faults, and side effects of rules.

    side_effects[field] maps (item_id, other_field) to the value the model gives once `field` has a rule (use it
    to make a rule break a protected output)."""

    texts: dict[str, str] = field(default_factory=lambda: dict(STUB_TEXTS))
    gold: dict[str, dict[str, str]] = field(default_factory=lambda: copy.deepcopy(STUB_GOLD))
    faults: list[StubFault] = field(default_factory=default_faults)
    side_effects: dict[str, dict[tuple[str, str], str]] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=lambda: {"product": "Product", "status": "Status",
                                                            "price": "Price"})

    def fault(self, item_id: str, field_name: str) -> StubFault | None:
        for f in self.faults:
            if f.item_id == item_id and f.field == field_name:
                return f
        return None

    def answer(self, item_id: str, ruled_fields: set[str]) -> dict[str, str]:
        """The stub task model's answer for one item, given the fields whose rules slot holds a rule."""
        out = dict(self.gold[item_id])
        for f in self.faults:
            if f.item_id == item_id and f.field not in ruled_fields:
                out[f.field] = f.wrong
        for ruled in sorted(ruled_fields):
            for (iid, other), value in self.side_effects.get(ruled, {}).items():
                if iid == item_id:
                    out[other] = value
        return out

    def find_item(self, text: str) -> str | None:
        flat = " ".join(text.split())
        for item_id, t in self.texts.items():
            if " ".join(t.split()) in flat:
                return item_id
        return None


def stub_v0_outputs(world: StubWorld | None = None) -> Outputs:
    """The outputs the stub model gives under v0 (no rules), keyed (item_id, field)."""
    world = world or StubWorld()
    out: Outputs = {}
    for item_id in world.texts:
        for name, value in world.answer(item_id, set()).items():
            out[(item_id, name)] = value
    return out


def stub_second_outputs(world: StubWorld | None = None) -> Outputs:
    """The stub second read: the right value of every field."""
    world = world or StubWorld()
    return {(i, f): v for i, row in world.gold.items() for f, v in row.items()}


# --------------------------------------------------------------------------- the stub Task, as a Task object

def _fold(text: str) -> str:
    return " ".join(text.replace("_", " ").split()).casefold()


class StubTask:
    """A minimal implementation of types.Task for the stub spec, independent of task.JsonTask, so every piece can
    test against a Task before the JSON loader exists. Rendering follows the shared convention: v0 removes each
    `{rules:<field>}` line; a field with rules gets "RULES FOR <label>:" and one "- (<id>) <text>" line per rule."""

    def __init__(self, world: StubWorld | None = None) -> None:
        self.world = world or StubWorld()
        self.name = "stub"
        self.spec = copy.deepcopy(STUB_SPEC)
        self.profile = ParseProfile.from_dict(STUB_PROFILE)
        nulls = tuple(self.spec["null_words"])
        self.fields = (
            FieldSpec(name="product", label="Product",
                      definition="The name of the product being listed, copied as written.",
                      value_type="span", grounding="quoted", max_words=6, archetype="short_span",
                      null_words=nulls, empty_allowed=True,
                      empty_rule="Leave it empty if the listing does not name it.",
                      format="A name copied from the listing.", number_format=self.profile.number),
            FieldSpec(name="status", label="Status", definition="Whether the product can be bought now.",
                      value_type="label", grounding="assigned", archetype="label",
                      choices=(Choice("in stock"), Choice("sold out"), Choice("preorder")),
                      null_words=nulls, empty_allowed=True,
                      empty_rule="Leave it empty if the listing does not say.",
                      format="One allowed value, copied exactly.", number_format=self.profile.number),
            FieldSpec(name="price", label="Price", definition="The price of one unit, in dollars.",
                      value_type="number", grounding="quoted", archetype="money",
                      number=NumberSpec(integer=False, min=0), null_words=nulls, empty_allowed=True,
                      empty_rule="Leave it empty if the listing does not show it.",
                      format="A number, in digits.", number_format=self.profile.number),
        )
        self.prompts = {"natural": PromptSpec(system=STUB_SYSTEM, user=STUB_USER, layout="joint"),
                        "planted": PromptSpec(system=STUB_PLANTED_SYSTEM, user=STUB_USER, layout="joint")}
        self.prompt = self.prompts["natural"]
        self.placebo = STUB_PLACEBO
        self.evidence_rule = ("Give only what the input explicitly states for this field: not inferred, not "
                              "guessed, not merely plausible.")
        self.task_model = config.TASK_MODEL
        self.max_tokens = 128
        self.layout = "joint"
        self._items = [Item(id=i, parts={"text": t}, evidence_parts=("text",)) for i, t in self.world.texts.items()]

    def field(self, name: str) -> FieldSpec:
        for f in self.fields:
            if f.name == name:
                return f
        raise KeyError(name)

    def items(self, split: str = "dev") -> list[Item]:
        return list(self._items) if split in ("dev", "all") else []

    def item(self, item_id: str) -> Item:
        return next(i for i in self._items if i.id == item_id)

    def evidence(self, item: Item) -> str:
        return "\n\n".join(item.parts[p] for p in item.evidence_parts)

    def system_text(self, version: PromptVersion | None) -> str:
        variant = version.variant if version is not None else "natural"
        text = self.prompts[variant].system
        for f in self.fields:
            slot = "{rules:%s}\n" % f.name
            rules = version.rules_for(f.name) if version is not None else []
            if rules:
                block = f"RULES FOR {f.label}:\n" + "".join(f"- ({rid}) {txt}\n" for rid, txt in rules)
                text = text.replace(slot, block)
            else:
                text = text.replace(slot, "")
        return text

    def user_text(self, item: Item) -> str:
        return self.prompt.user.format(**item.parts)

    def render(self, version: PromptVersion | None, item: Item, fields: Sequence[str] | None = None) -> list[dict]:
        return [{"role": "system", "content": self.system_text(version)},
                {"role": "user", "content": self.user_text(item)}]

    def parse(self, raw: str | Error, fields: Sequence[str] | None = None) -> dict[str, Value]:
        names = list(fields) if fields else [f.name for f in self.fields]
        if isinstance(raw, Error):
            return {n: Error(str(raw)) for n in names}
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", raw.strip())
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = None
        if not isinstance(data, dict):
            return {n: BadFormat(raw, "reply is not JSON") for n in names}
        folded = {_fold(str(k)): v for k, v in data.items()}
        out: dict[str, Value] = {}
        for n in names:
            spec = self.field(n)
            v = folded.get(_fold(spec.name), folded.get(_fold(spec.label), ""))
            v = "" if v is None else str(v).strip()
            if v.casefold() in spec.null_words:
                v = ""
            if spec.value_type == "label" and v:
                match = [c.value for c in spec.choices if _fold(c.value) == _fold(v)]
                v = match[0] if match else v
            if spec.value_type == "number" and v:
                try:
                    x = float(v.replace(",", ""))
                    v = str(int(x)) if x == int(x) else str(x)
                except ValueError:
                    v = BadFormat(v, "not a number")
            out[n] = v
        return out


def placebo_version(task: StubTask, variant: str = "natural") -> PromptVersion:
    """v0 plus the placebo sentence in the first field's slot, as the shared convention renders it."""
    first = task.fields[0].name
    return PromptVersion(id="placebo", parent="v0", round=0, rule_id=config.PLACEBO_RULE_ID, field=first,
                         rules_by_field={first: [config.PLACEBO_RULE_ID]},
                         instructions={config.PLACEBO_RULE_ID: task.placebo}, variant=variant)


# --------------------------------------------------------------------------- the stub model server

Handler = Callable[[dict, dict, StubWorld], Any]


def _all_text(body: dict) -> str:
    return "\n".join(str(m.get("content", "")) for m in body.get("messages", []))


def _ruled_fields(system: str, world: StubWorld) -> set[str]:
    return {name for name, label in world.labels.items() if f"RULES FOR {label}:" in system}


def _read_value(text: str) -> str:
    m = re.search(r"^VALUE:[ \t]*(.*)$", text, flags=re.M)
    if not m:
        return ""
    raw = m.group(1).strip()
    if raw.startswith('"'):
        try:
            return str(json.loads(raw))
        except json.JSONDecodeError:
            return raw.strip('"')
    return "" if raw in ("(empty)", "empty") else raw


def _read_field(text: str, world: StubWorld) -> str | None:
    m = re.search(r"^FIELD:[ \t]*.*?\(([A-Za-z][A-Za-z0-9_]*)\)[ \t]*$", text, flags=re.M)
    if m and m.group(1) in world.labels:
        return m.group(1)
    return None


def handle_task(body: dict, headers: dict, world: StubWorld) -> str:
    msgs = body.get("messages", [])
    system = str(msgs[0].get("content", "")) if msgs else ""
    item_id = world.find_item(_all_text(body))
    if item_id is None:
        return "I could not find the listing."
    return json.dumps(world.answer(item_id, _ruled_fields(system, world)))


def handle_critic(body: dict, headers: dict, world: StubWorld) -> str:
    text = _all_text(body)
    item_id = world.find_item(text)
    name = _read_field(text, world)
    value = _read_value(text)
    ok = {"verdict": "ok", "quote": "", "note": "", "should_be": "", "other_field": ""}
    if item_id is None or name is None:
        return json.dumps(ok)
    f = world.fault(item_id, name)
    if f is not None and f.verdict and " ".join(value.split()) == f.wrong:
        return json.dumps({"verdict": f.verdict, "quote": f.quote, "note": f.note, "should_be": f.should_be,
                           "other_field": f.other_field})
    return json.dumps(ok)


def handle_second(body: dict, headers: dict, world: StubWorld) -> str:
    item_id = world.find_item(_all_text(body))
    if item_id is None:
        return "{}"
    return json.dumps(world.gold[item_id])


def handle_inducer(body: dict, headers: dict, world: StubWorld) -> str:
    return json.dumps({"pattern": "", "why": "no shape separates them"})


def handle_contradiction(body: dict, headers: dict, world: StubWorld) -> str:
    return json.dumps({"value": ""})


def handle_reflect_feedback(body: dict, headers: dict, world: StubWorld) -> str:
    return "1. The instruction does not say which amount is the price of one unit."


def handle_reflect_edit(body: dict, headers: dict, world: StubWorld) -> str:
    text = _all_text(body)
    m = re.search(r"<prompt>\n?(.*?)\n?</prompt>", text, flags=re.S)
    if m:
        return m.group(1)
    msgs = [m for m in body.get("messages", []) if m.get("role") == "user"]
    return str(msgs[-1].get("content", "")) if msgs else ""


DEFAULT_HANDLERS: dict[str, Handler] = {
    "task": handle_task,
    "critic": handle_critic,
    "confirm": handle_critic,
    "second": handle_second,
    "inducer": handle_inducer,
    "contradiction": handle_contradiction,
    "reflect_feedback": handle_reflect_feedback,
    "reflect_edit": handle_reflect_edit,
}


@dataclass
class Scripted:
    """One scripted answer (see StubServer.enqueue)."""

    status: int = 200
    content: str | None = None
    finish_reason: str = "stop"
    served_model: str | None = None
    fallback: bool = False
    headers: dict[str, str] = field(default_factory=dict)
    error_code: str = ""
    body: dict | None = None


class StubServer:
    """A threaded HTTP server that answers POST /v1/chat/completions like gatewise, routed by X-Prompt-Id."""

    def __init__(self, world: StubWorld | None = None) -> None:
        self.world = world or StubWorld()
        self.handlers: dict[str, Handler] = dict(DEFAULT_HANDLERS)
        self.requests: list[dict] = []
        self._queue: list[tuple[str, Scripted]] = []
        self._lock = threading.Lock()
        server = self

        class _H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/healthz":
                    self._send(200, {"ok": True})
                else:
                    self._send(404, {"error": {"message": "not found", "type": "invalid_request_error",
                                               "code": "not_found", "param": None}})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except json.JSONDecodeError:
                    self._send(400, {"error": {"message": "body is not JSON", "type": "invalid_request_error",
                                               "code": "invalid_json", "param": None}})
                    return
                headers = {k.lower(): v for k, v in self.headers.items()}
                status, payload, extra = server._answer(self.path, body, headers)
                self._send(status, payload, extra)

            def _send(self, status: int, payload: dict, extra: dict[str, str] | None = None) -> None:
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def start(self) -> "StubServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def enqueue(self, role: str = "*", **kw: Any) -> None:
        """Script the next answer to a call of `role` ("*" for any role): status, content, finish_reason,
        served_model, fallback, headers (for example {"Retry-After": "1"} or {"x-should-retry": "false"}),
        error_code, or a whole JSON body."""
        with self._lock:
            self._queue.append((role, Scripted(**kw)))

    def calls(self, role: str | None = None) -> list[dict]:
        """Recorded requests ({"path", "headers", "body"}), optionally of one role."""
        with self._lock:
            return [r for r in self.requests if role is None or r["headers"].get("x-prompt-id") == role]

    def _answer(self, path: str, body: dict, headers: dict) -> tuple[int, dict, dict[str, str]]:
        role = headers.get("x-prompt-id", "")
        with self._lock:
            self.requests.append({"path": path, "headers": headers, "body": body})
            scripted = None
            for i, (r, s) in enumerate(self._queue):
                if r in ("*", role):
                    scripted = self._queue.pop(i)[1]
                    break
        call_id = uuid.uuid4().hex
        model = str(body.get("model", ""))
        gateway = {"call_id": call_id, "requested": model, "served_model": model, "fallback": False,
                   "attempts": [{"model": model, "outcome": "ok", "latency_ms": 1}]}
        if path.rstrip("/") != config.CHAT_PATH:
            return 404, {"error": {"message": "not found", "type": "invalid_request_error", "code": "not_found",
                                   "param": None}, "gateway": {"call_id": call_id}}, {}
        if scripted is not None and scripted.body is not None:
            return scripted.status, scripted.body, scripted.headers
        if scripted is not None and scripted.status != 200:
            err = {"error": {"message": scripted.error_code or f"status {scripted.status}",
                             "type": "gateway_error", "code": scripted.error_code or str(scripted.status),
                             "param": None},
                   "gateway": {"call_id": call_id, "attempts": []}}
            return scripted.status, err, scripted.headers
        if scripted is not None and scripted.content is not None:
            content = scripted.content
        else:
            handler = self.handlers.get(role)
            if handler is None:
                return 400, {"error": {"message": f"no stub handler for role {role!r}",
                                       "type": "invalid_request_error", "code": "unknown_role", "param": None},
                             "gateway": {"call_id": call_id}}, {}
            result = handler(body, headers, self.world)
            content = result if isinstance(result, str) else json.dumps(result)
        finish = scripted.finish_reason if scripted is not None else "stop"
        if scripted is not None:
            gateway["served_model"] = scripted.served_model or model
            gateway["fallback"] = scripted.fallback
        prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
        completion_tokens = len(content.split())
        answer = {
            "id": f"chatcmpl-{call_id}", "object": "chat.completion", "created": 0,
            "model": gateway["served_model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
            "gateway": gateway,
        }
        return 200, answer, (scripted.headers if scripted is not None else {})


# --------------------------------------------------------------------------- fixtures

BUILT_DATA = re.compile(r"(data/\w+/items|reference/\w+/reference)\.jsonl")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """The items and the right answers are not in the repository. A test that stops because one of those files has
    not been built here is skipped, not failed; once the file exists this changes nothing."""
    try:
        return (yield)
    except FileNotFoundError as e:
        path = Path(str(e.filename or ""))
        if path.is_relative_to(REPO_ROOT) and BUILT_DATA.fullmatch(path.relative_to(REPO_ROOT).as_posix()):
            pytest.skip(f"{path.relative_to(REPO_ROOT)} is not built")
        raise


@pytest.fixture(autouse=True)
def _isolated(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """No test reaches a real gateway or writes into the repository's results or reference folders. Every test runs
    as study v1 (the default), whatever CR_STUDY the suite was started with, with v1's results folders under the
    temporary root (root/results): a test of another study sets that study's settings itself (use_study in
    tests/test_study_v2.py, under the same root), and the checks of a process's own defaults run in a child
    process."""
    root = tmp_path_factory.mktemp("cr_isolated")
    for name, value in config.study_settings("v1", root).items():
        monkeypatch.setattr(config, name, value)
    monkeypatch.setattr(config, "GATEWAY_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(config, "CALL_LOG", Path(config.CALLS_DIR) / "test.jsonl")
    monkeypatch.setattr(config, "REFERENCE_DIR", root / "reference")
    return root


@pytest.fixture
def stub_world() -> StubWorld:
    return StubWorld()


@pytest.fixture
def stub_task(stub_world: StubWorld) -> StubTask:
    return StubTask(stub_world)


@pytest.fixture
def stub_server(stub_world: StubWorld):
    server = StubServer(stub_world).start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture
def stub_gateway(stub_server: StubServer, monkeypatch: pytest.MonkeyPatch) -> StubServer:
    """The stub server, with config.GATEWAY_URL pointing at it."""
    monkeypatch.setattr(config, "GATEWAY_URL", stub_server.url)
    return stub_server


@pytest.fixture
def stub_task_dir(tmp_path: Path, stub_world: StubWorld) -> tuple[Path, Path]:
    """(tasks_dir, data_dir) holding the stub spec, its parse profile and its items, in the repository's file
    formats, for loading with task.JsonTask.load("stub", tasks_dir=..., data_dir=...)."""
    tasks_dir = tmp_path / "tasks"
    data_dir = tmp_path / "data"
    (data_dir / "stub").mkdir(parents=True)
    tasks_dir.mkdir()
    (tasks_dir / "stub.json").write_text(json.dumps(STUB_SPEC, indent=1), encoding="utf-8")
    (tasks_dir / "stub.parse.json").write_text(json.dumps(STUB_PROFILE, indent=1), encoding="utf-8")
    with open(data_dir / "stub" / "items.jsonl", "w", encoding="utf-8") as f:
        for item_id, text in stub_world.texts.items():
            f.write(json.dumps({"id": item_id, "split": "dev", "parts": {"text": text}}) + "\n")
    return tasks_dir, data_dir


@pytest.fixture
def stub_v0(stub_world: StubWorld) -> Outputs:
    return stub_v0_outputs(stub_world)


@pytest.fixture
def stub_second(stub_world: StubWorld) -> Outputs:
    return stub_second_outputs(stub_world)
