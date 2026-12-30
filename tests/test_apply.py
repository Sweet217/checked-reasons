"""Staging, re-verification and the keep rule (apply.py, verify.py) against the stub model server.

The base of every staging here is v0 of the stub task on its 12 items. Under v0 the stub model answers the
shipping fee for price on s06 to s09 (a checked wrong_kind_of_thing fault) and invents "Classic Mug" for product
on s10 to s12 (a code verdict, support kind). Once a field's slot holds a rule the model answers that field right;
`StubWorld.side_effects` and replaced critic handlers make a rule break, veto or fail its targets.

Classes at the base: 29 outputs are ACC (every one of them agrees with the second read), 4 are FLAG (price, when
the price rule is staged) and 3 are OTHER (product on s10 to s12). One failing fixture per keep check K1 to K9
follows the baseline, then the cases the method names: errors refuse, a refusal changes nothing, vetoes, drift is
not a break, the strict counterfactual, the cumulative floor, the switches, the placebo allowance, records.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass

import pytest

from checked_reasons import apply, config, critic, prompts, records, second, verify
from checked_reasons.types import (Allowance, BadFormat, Critique, Effect, Error, Item, KEEP_CHECKS, Rule,
                                   TRANSITIONS)
from conftest import (StubTask, _all_text, _read_field, _read_value, handle_critic, stub_second_outputs,
                      stub_v0_outputs)

PRICE_MEMBERS = ("s06", "s07", "s08", "s09")
PRODUCT_MEMBERS = ("s10", "s11", "s12")


# --------------------------------------------------------------------------- the setting

@dataclass
class Env:
    task: StubTask
    server: object
    items: list
    v0: dict
    peers: dict
    crits: dict
    second: dict
    agreement: dict
    history: prompts.PromptHistory
    allowance: Allowance | None = None

    def rule(self, verdict: str = "wrong_kind_of_thing", fld: str = "price", members=PRICE_MEMBERS, *,
             cluster_size: int | None = None, pattern: str = "", rid: str = "") -> Rule:
        ms = [self.crits[(i, fld)] for i in members]
        return Rule(id=rid or f"{verdict}-{fld}-01", verdict=verdict, archetype=fld, detail=ms[0].note if ms else "",
                    fields=[fld], members=ms, cluster_size=len(ms) if cluster_size is None else cluster_size,
                    pattern=pattern, round=1)

    def filled_in_v0(self, fld: str) -> int:
        return sum(1 for k, v in self.v0.items() if k[1] == fld and v)

    def stage(self, rule: Rule, fld: str = "price", **kw) -> apply.StageResult:
        args = dict(items=self.items, outputs=self.v0, critiques=self.crits, agreement=self.agreement,
                    second=self.second, peers=self.peers, allowance=self.allowance, fold_seed=11, run_id="run-t",
                    round=1, emptied_since_v0=0, filled_in_v0=self.filled_in_v0(fld), condition="CR", fold="dev")
        args.update(kw)
        return apply.stage(self.task, self.history, rule, fld, **args)

    def calls(self, role: str) -> int:
        return len(self.server.calls(role))


def allowance(breaks_v0: int = 0, emptied_v0: int = 0, mode: str = "placebo", protected_v0: int = 29,
              filled_v0: int = 32) -> Allowance:
    return Allowance(task="stub", fold="dev", variant="natural", protected_v0=protected_v0, breaks_v0=breaks_v0,
                     filled_v0=filled_v0, emptied_v0=emptied_v0, mode=mode)


@pytest.fixture
def env(stub_gateway, stub_task) -> Env:
    task = stub_task
    items = task.items()
    v0 = stub_v0_outputs(task.world)
    peers = critic.peers_for(task, v0)
    crits = critic.critique_outputs(task, items, v0, peers=peers)
    sec = stub_second_outputs(task.world)
    return Env(task=task, server=stub_gateway, items=items, v0=v0, peers=peers, crits=crits, second=sec,
               agreement=second.agreement(task, v0, sec), history=prompts.PromptHistory(task),
               allowance=allowance())


def fault_critic(faults: dict[tuple[str, str], set[str]]):
    """A critic handler that calls the given (item, field) values faults and defers to the stub otherwise."""
    def handler(body, headers, world):
        text = _all_text(body)
        item_id, name, value = world.find_item(text), _read_field(text, world), _read_value(text)
        if value in faults.get((item_id, name), set()):
            return json.dumps({"verdict": "wrong_kind_of_thing", "quote": "", "note": "not the unit price",
                               "should_be": "", "other_field": ""})
        return handle_critic(body, headers, world)

    return handler


# --------------------------------------------------------------------------- the baseline

def test_base_classes(env):
    classes, agree = apply.pre_classes(env.task, env.rule(), "price", env.v0, env.crits, env.agreement)
    counts = {c: sum(1 for v in classes.values() if v == c) for c in ("FLAG", "ACC", "OTHER", "WEAK", "ERROR")}
    assert counts == {"FLAG": 4, "ACC": 29, "OTHER": 3, "WEAK": 0, "ERROR": 0}
    assert len(agree) == 29 and all(classes[k] == "ACC" for k in agree)


def test_baseline_is_kept_and_commit_moves_the_head(env):
    rule = env.rule()
    before = copy.deepcopy(env.v0)
    r = env.stage(rule)
    assert r.kept and r.decided_by == "kept" and r.strict_kept
    assert list(r.checks) == list(KEEP_CHECKS) and all(r.checks.values())
    e = r.effect
    assert (e.flag, e.fixed, e.unfixed, e.accepted, e.protected) == (4, 4, 0, 8, 29)
    assert (e.broke, e.side_broke, e.vetoed, e.errors, e.net) == (0, 0, 0, 0, 4)
    assert e.sample_targets == 4 and e.sample_changed == 4 and e.sample_controls == 8
    assert {(d.item_id, d.transition) for d in r.decisions} == {(i, "fixed") for i in PRICE_MEMBERS}
    assert env.v0 == before                                    # staging changes nothing by itself
    assert env.history.head.id == "v0"
    assert rule.status == "kept" and rule.outcome["price"]["kept"] is True
    v = apply.commit(env.history, r)
    assert env.history.head.id == v.id == r.staged.id and v.effect is r.effect
    now = apply.next_outputs(r, env.v0)
    assert [now[(i, "price")] for i in PRICE_MEMBERS] == ["18", "22", "64", "41"]
    assert apply.work_items(r, 1) == []


def test_sample_keys_are_seeded_and_secure_first(env):
    classes, agree = apply.pre_classes(env.task, env.rule(), "price", env.v0, env.crits, env.agreement)
    a = apply.sample_keys(classes, agree, "price", 3)
    assert a == apply.sample_keys(classes, agree, "price", 3)
    targets, controls = a
    assert sorted(targets) == [(i, "price") for i in PRICE_MEMBERS]
    assert all(classes[k] == "ACC" for k in controls) and len(controls) == 8


# --------------------------------------------------------------------------- one failing fixture per check

def test_k1_recurrence_refuses_before_any_call(env):
    rule = env.rule(members=("s06", "s07"))
    n = env.calls("task")
    r = env.stage(rule)
    assert not r.kept and r.decided_by == "recurrence" and r.stopped_at == "pre_checks"
    assert env.calls("task") == n
    assert list(r.checks) == ["recurrence"]
    assert env.history.refusals[-1]["check"] == "recurrence"
    assert [w.kind for w in apply.work_items(r, 1)] == ["refused"]
    # the FLAG outputs are recorded, marked as never re-run
    assert [(d.item_id, d.transition, d.new_status) for d in r.decisions] == [
        ("s06", "unfixed", "not_run"), ("s07", "unfixed", "not_run")]
    assert all(d.call_ids == [] and d.new_value == d.old_value for d in r.decisions)


def test_partly_stale_members_are_dropped_and_the_rest_staged(env):
    outputs = dict(env.v0)
    outputs[("s06", "price")] = "18"                         # an earlier version already fixed s06
    r = env.stage(env.rule(), outputs=outputs)
    assert r.effect.stale == 1 and r.effect.flag == 3 and r.kept
    assert [m.item_id for m in r.rule.members] == ["s07", "s08", "s09"]
    assert {d.item_id for d in r.decisions} == {"s07", "s08", "s09"}


def test_all_members_stale_defers_the_field(env):
    rule = env.rule()
    outputs = dict(env.v0)
    for i in PRICE_MEMBERS:
        outputs[(i, "price")] = "1"
    r = env.stage(rule, outputs=outputs)
    assert r.deferred and not r.kept and r.decided_by == "recurrence"
    assert r.effect.stale == 4 and r.staged is r.base
    assert env.history.refusals == [] and env.history.head.id == "v0"
    assert apply.work_items(r, 1) == []


def test_k2_non_vacuous(env):
    crits = {k: c for k, c in env.crits.items() if not (k[1] == "price" and k[0] not in ("s01", "s02")
                                                        and k[0] not in PRICE_MEMBERS)}
    n = env.calls("task")
    r = env.stage(env.rule(), critiques=crits)
    assert r.decided_by == "non_vacuous" and r.effect.accepted == 2
    assert env.calls("task") == n


def test_k3_targets_unchanged_stop_at_the_sample(env, monkeypatch):
    world = env.task.world
    plain = type(world).answer
    monkeypatch.setattr(world, "answer", lambda item_id, ruled: plain(world, item_id, ruled - {"price"}))
    monkeypatch.setattr(config, "DISC_TARGETS", 2)
    monkeypatch.setattr(config, "DISC_CONTROLS", 2)
    n = env.calls("task")
    r = env.stage(env.rule())
    assert r.decided_by == "disc_test" and r.stopped_at == "sample"
    assert len(r.targets) == 2 and len(r.controls) == 2
    assert env.calls("task") - n == len({k[0] for k in r.targets + r.controls}) <= 4
    assert list(r.checks) == ["recurrence", "non_vacuous", "disc_test"] and not r.checks["disc_test"]
    assert r.outputs == {}
    assert apply.next_outputs(r, env.v0) is env.v0
    sampled = {k[0] for k in r.targets}
    flag = {d.item_id: d for d in r.decisions if d.pre_class == "FLAG"}
    assert set(flag) == set(PRICE_MEMBERS)
    for item_id, d in flag.items():
        assert d.transition == "unfixed"
        assert (d.new_status == "not_run") == (item_id not in sampled)


def test_k3_control_break(env):
    env.task.world.side_effects["price"] = {("s01", "price"): "99"}
    env.server.handlers["critic"] = fault_critic({("s01", "price"): {"99"}})
    r = env.stage(env.rule())
    assert r.decided_by == "disc_test" and r.effect.sample_control_breaks == 1
    assert r.strict_sample_breaks == 1


def test_k4_fixes(env):
    env.task.world.side_effects["price"] = {("s06", "price"): "23", ("s07", "price"): "25"}
    env.server.handlers["critic"] = fault_critic({("s06", "price"): {"23"}, ("s07", "price"): {"25"}})
    r = env.stage(env.rule())
    assert r.checks["disc_test"]                     # both targets changed: the sample passes
    assert r.decided_by == "fixes" and r.effect.fixed == 2 and r.effect.unfixed == 2


def test_k5_breaks_a_veto_and_the_allowance(env):
    env.task.world.side_effects["price"] = {("s01", "status"): "sold out"}
    r = env.stage(env.rule())
    assert r.decided_by == "breaks"
    d = next(d for d in r.decisions if d.item_id == "s01" and d.field == "status")
    assert d.transition == "vetoed" and d.agree_before is True and d.agree_after is False and d.strict_break
    assert r.effect.vetoed == 1 and r.effect.broke == 0


def test_k5_allowance_permits_one_break(env):
    env.task.world.side_effects["price"] = {("s01", "status"): "sold out"}
    env.allowance = allowance(breaks_v0=1)
    r = env.stage(env.rule())
    assert r.kept and r.effect.vetoed == 1 and r.effect.net == 3
    assert not r.strict_kept and r.strict_decided_by == "breaks"


def test_k5_side_break(env):
    env.task.world.side_effects["price"] = {("s02", "product"): "Steel Chair"}
    r = env.stage(env.rule())
    d = next(d for d in r.decisions if d.item_id == "s02" and d.field == "product")
    assert d.transition == "side_broke" and r.decided_by == "breaks" and r.effect.side_broke == 1


# a side effect that still agrees with the second read ("Blue Kettle" is inside it) but is not in the input
NOT_IN_INPUT_BUT_AGREES = {("s01", "product"): "Blue Kettle Deluxe Edition"}


def test_k5_side_break_that_still_agrees(env):
    env.task.world.side_effects["price"] = dict(NOT_IN_INPUT_BUT_AGREES)
    r = env.stage(env.rule())
    d = next(d for d in r.decisions if d.item_id == "s01" and d.field == "product")
    assert d.transition == "side_broke" and d.agree_after is True and d.new_verdict == "not_in_input"
    assert r.decided_by == "breaks" and r.effect.vetoed == 0


def test_k6_support_rule_may_not_empty(env, monkeypatch):
    rule = env.rule("not_in_input", "product", PRODUCT_MEMBERS)
    r = env.stage(rule, "product")
    assert r.effect.flag_emptied == 3 and r.effect.fixed == 3
    assert r.decided_by == "kind"
    kinds = [w.kind for w in apply.work_items(r, 1)]
    assert kinds.count("refused") == 1 and kinds.count("needs_emptying") == 3


def test_k6_act_on_support_keeps_it(env, monkeypatch):
    monkeypatch.setattr(config, "ACT_ON_SUPPORT", True)
    r = env.stage(env.rule("not_in_input", "product", PRODUCT_MEMBERS), "product")
    assert r.kept and r.effect.emptied == 3 and r.emptied_since_v0 == 3


def test_k6_other_emptied_against_the_placebo_rate():
    rule = Rule(id="not_in_input-x-01", verdict="not_in_input", archetype="x", cluster_size=3)
    e = Effect(flag=3, fixed=3, accepted=5, protected=20, other_emptied=2, filled_before=30)
    base = dict(kind="support", emptied_since_v0=0, filled_in_v0=10, transfer=True)
    assert not apply.checks(e, rule, "x", allowance(emptied_v0=1, filled_v0=30), **base)["kind"]
    assert apply.checks(e, rule, "x", allowance(emptied_v0=2, filled_v0=30), **base)["kind"]
    assert not apply.checks(e, rule, "x", allowance(emptied_v0=2, filled_v0=30, mode="zero"), **base)["kind"]


def test_k7_floor_is_cumulative(env):
    r = env.stage(env.rule(), emptied_since_v0=5)            # 5 of 12 emptied before: 0.42 > 0.34
    assert r.effect.emptied == 0 and r.decided_by == "floor" and r.emptied_since_v0 == 5


def test_k7_floor_under_the_limit(env):
    r = env.stage(env.rule(), emptied_since_v0=4)            # 4 of 12: 0.33
    assert r.kept


def test_k7_adds_this_stagings_emptied_outputs():
    rule = Rule(id="r-x-01", verdict="wrong_kind_of_thing", archetype="x", cluster_size=3)
    e = Effect(flag=3, fixed=3, accepted=5, protected=10, emptied=1, filled_before=12)
    ok = apply.checks(e, rule, "x", allowance(), kind="type", emptied_since_v0=4, filled_in_v0=12, transfer=True)
    bad = apply.checks(e, rule, "x", allowance(), kind="type", emptied_since_v0=5, filled_in_v0=12, transfer=True)
    assert ok["floor"] and not bad["floor"]


def test_k7_exact_count_with_v0_outputs(env):
    head = dict(env.v0)
    for i in ("s01", "s02", "s03", "s04", "s05"):
        head[(i, "price")] = ""                              # emptied by earlier versions
    r = env.stage(env.rule(), outputs=head, emptied_since_v0=5, v0_outputs=env.v0)
    assert r.emptied_since_v0 == 0                           # the staged prompt fills them again
    assert r.effect.filled == 5 and r.kept
    filled = [d for d in r.decisions if d.transition == "filled"]
    assert len(filled) == 5 and all(d.contradiction == "skipped" for d in filled)   # short inputs: one window
    assert all(d.contradiction == "" for d in r.decisions if d.transition == "fixed")


def test_k8_net(env):
    env.task.world.side_effects["price"] = {(i, "status"): "preorder" for i in ("s01", "s02", "s04", "s05")}
    env.allowance = allowance(breaks_v0=29)
    r = env.stage(env.rule())
    assert r.checks["breaks"] and r.effect.vetoed == 4 and r.effect.fixed == 4
    assert r.effect.net == 0 and r.decided_by == "net"


def test_k9_task_call_error_refuses_and_changes_nothing(env):
    env.server.enqueue("task", status=400, error_code="bad_request")
    before = copy.deepcopy(env.v0)
    head_text = env.history.system_text()
    r = env.stage(env.rule())
    assert not r.kept and r.decided_by == "errors" and r.stopped_at == "errors"
    assert r.effect.errors >= 1 and r.errors
    assert env.v0 == before and apply.next_outputs(r, env.v0) is env.v0
    assert env.history.head.id == "v0" and env.history.system_text() == head_text
    assert env.history.refusals[-1]["check"] == "errors"
    assert not env.history.was_refused(env.rule(rid="wrong_kind_of_thing-price-02"), "price")
    wi = apply.work_items(r, 1)
    assert [w.kind for w in wi] == ["refused"] and wi[0].check == "errors"
    with pytest.raises(ValueError):
        apply.commit(env.history, r)


def test_k9_critic_error_in_reverification_refuses(env):
    env.server.enqueue("critic", status=400, error_code="bad_request")
    r = env.stage(env.rule())
    assert r.decided_by == "errors" and r.effect.errors == 1
    assert any(d.transition == "error" for d in r.decisions)


def test_errors_take_precedence_over_earlier_checks():
    rule = Rule(id="r-x-01", verdict="wrong_kind_of_thing", archetype="x", cluster_size=1)
    e = Effect(errors=1)
    assert apply.keep(e, rule, "x", allowance(), kind="type", emptied_since_v0=0, filled_in_v0=1) == (False,
                                                                                                    "errors")


# --------------------------------------------------------------------------- vetoes, drift, the strict reading

def test_flag_that_agreed_and_stops_agreeing_is_fixed_and_vetoed(env):
    env.second[("s06", "price")] = "5"                      # the second read agrees with the wrong value
    env.agreement = second.agreement(env.task, env.v0, env.second)
    r = env.stage(env.rule())
    d = next(d for d in r.decisions if d.item_id == "s06" and d.field == "price")
    assert d.pre_class == "FLAG" and d.transition == "fixed" and d.agree_before and d.agree_after is False
    assert r.effect.fixed == 4 and r.effect.vetoed == 1 and r.decided_by == "breaks"


def test_drift_is_not_a_break(env):
    env.task.world.side_effects["price"] = {("s05", "product"): "Granite Mortar: in stock, priced at"}
    r = env.stage(env.rule())
    d = next(d for d in r.decisions if d.item_id == "s05" and d.field == "product")
    assert d.transition == "drift" and d.agree_after is True
    assert r.kept and r.effect.drift == 1 and r.effect.broke == 0
    assert r.effect.strict_breaks == 1 and not r.strict_kept and r.strict_decided_by == "breaks"


def test_zero_mode_decides_by_the_strict_reading(env):
    env.task.world.side_effects["price"] = {("s05", "product"): "Granite Mortar: in stock, priced at"}
    env.allowance = allowance(breaks_v0=29, mode="zero")
    r = env.stage(env.rule())
    assert not r.kept and r.decided_by == "breaks" and r.strict_decided_by == "breaks"


def test_records_carry_the_strict_decision(env):
    env.task.world.side_effects["price"] = {("s05", "product"): "Granite Mortar: in stock, priced at"}
    r = env.stage(env.rule())
    assert r.kept and not r.strict_kept
    assert r.decisions and all(d.kept is True and d.decided_by == "kept" and d.strict_kept is False
                               and d.strict_decided_by == "breaks" for d in r.decisions)


def test_strict_k3_counts_a_control_that_drifts(env, monkeypatch):
    """A control that changes, passes and still agrees is drift: no break for K3, a break for the strict K3."""
    monkeypatch.setattr(config, "ACT_ON_SUPPORT", True)
    env.task.world.side_effects["product"] = {("s05", "product"): "Granite Mortar: in stock, priced at"}
    r = env.stage(env.rule("not_in_input", "product", PRODUCT_MEMBERS), "product")
    assert ("s05", "product") in r.controls
    assert r.effect.sample_control_breaks == 0 and r.strict_sample_breaks == 1
    assert r.kept and not r.strict_kept and r.strict_decided_by == "disc_test"


def test_strict_k3_any_changed_control(env):
    env.task.world.side_effects["price"] = {("s01", "price"): "24.0"}   # same number: not a change
    r = env.stage(env.rule())
    assert r.strict_sample_breaks == 0 and r.strict_kept


# --------------------------------------------------------------------------- switches

def test_disc_test_off_skips_the_sample(env, monkeypatch):
    monkeypatch.setattr(config, "DISC_TEST", False)
    world = env.task.world
    plain = type(world).answer
    monkeypatch.setattr(world, "answer", lambda item_id, ruled: plain(world, item_id, ruled - {"price"}))
    r = env.stage(env.rule())
    assert r.checks["disc_test"] and r.targets == [] and r.decided_by == "fixes"
    assert r.effect.sample_targets == 0


def test_reverify_off_makes_no_critic_call(env, monkeypatch):
    monkeypatch.setattr(config, "REVERIFY", False)
    n = env.calls("critic")
    r = env.stage(env.rule())
    assert r.kept and env.calls("critic") == n and env.calls("contradiction") == 0


def test_reverify_off_judges_nothing_again(env, monkeypatch):
    """CR-noreverify: a changed output passes without code checks, pattern or critic; only its agreement is
    recomputed (K4 counts changed targets, K5 counts vetoes only)."""
    monkeypatch.setattr(config, "REVERIFY", False)
    item = env.task.item("s01")
    rule = env.rule(pattern=r"^9\d$")
    rv = verify.reverify(env.task, item, env.task.field("price"), "24", "99", rule=rule, peers=[],
                         second_value="24")
    assert rv.passes and not rv.pattern_matched and rv.code_verdict is None and not rv.critic_called
    assert rv.agrees is False                                # still read against the second read
    rv = verify.reverify(env.task, item, env.task.field("price"), "", "99", rule=rule, peers=[],
                         second_value="24")
    assert rv.passes and rv.contradiction == "off"


def test_reverify_off_counts_vetoes_only(env, monkeypatch):
    env.task.world.side_effects["price"] = dict(NOT_IN_INPUT_BUT_AGREES)
    monkeypatch.setattr(config, "REVERIFY", False)
    r = env.stage(env.rule())
    d = next(d for d in r.decisions if d.item_id == "s01" and d.field == "product")
    assert d.transition == "drift" and r.kept and r.effect.side_broke == 0
    env.task.world.side_effects["price"] = {("s02", "product"): "Steel Chair"}       # no longer agrees
    r = env.stage(env.rule(rid="wrong_kind_of_thing-price-02"))
    assert r.decided_by == "breaks" and r.effect.vetoed == 1 and r.effect.side_broke == 0


def test_pattern_marks_flag_outputs_beyond_the_members(env):
    rule = env.rule(members=("s06", "s07", "s08"), pattern=r"^[4-7]$")
    assert apply.flag_keys(env.task, rule, "price", env.v0) == {(i, "price") for i in PRICE_MEMBERS}
    r = env.stage(rule)
    d = next(d for d in r.decisions if d.item_id == "s09")
    assert d.pre_class == "FLAG" and "pattern" in d.target_witness and d.transition == "fixed"
    assert r.effect.flag == 4 and r.kept


def test_pattern_match_fails_reverification(env):
    rule = env.rule(pattern=r"^9\d$")
    env.task.world.side_effects["price"] = {("s01", "price"): "99"}
    r = env.stage(rule)
    d = next(d for d in r.decisions if d.item_id == "s01" and d.field == "price")
    assert d.transition == "broke" and r.decided_by == "disc_test"


def test_pattern_judges_only_the_staged_field(env):
    """The pattern detects the staged field's fault; a side effect in another field that it happens to match
    is judged by the critic and the code checks alone."""
    rule = env.rule(pattern=r"priced at")
    assert apply.flag_keys(env.task, rule, "price", env.v0) == {(i, "price") for i in PRICE_MEMBERS}
    env.task.world.side_effects["price"] = {("s05", "product"): "Granite Mortar: in stock, priced at"}
    r = env.stage(rule)
    d = next(d for d in r.decisions if d.item_id == "s05" and d.field == "product")
    assert d.transition == "drift" and r.kept and r.effect.side_broke == 0


def _with_field(rule: Rule, fld: str) -> Rule:
    rule.fields.append(fld)
    return rule


def test_archetype_scope_transfers_and_defers_without_it(env, monkeypatch):
    r = env.stage(_with_field(env.rule(), "product"), "product")
    assert r.deferred and env.history.refusals == []
    monkeypatch.setattr(config, "ARCHETYPE_SCOPE", True)
    r = env.stage(_with_field(env.rule(rid="wrong_kind_of_thing-price-02"), "product"), "product")
    assert r.transferred and not r.deferred and r.checks["recurrence"] and r.checks["fixes"]


def test_a_persons_rule_is_staged_without_members(env):
    """A seed rule (source "person") has no members and no cluster: recurrence holds by provenance, the
    FLAG-dependent checks do not apply, and the rest decide."""
    rule = Rule(id="seed-money-01", verdict="", archetype="money", fields=["price"], source="person",
                instructions={"price": "Give the price of one unit, not a shipping fee."}, round=1)
    r = env.stage(rule)
    assert not r.deferred and r.kept and r.decided_by == "kept" and r.effect.flag == 0
    assert r.checks["recurrence"] and r.checks["fixes"] and r.checks["net"]
    assert r.targets == [] and r.controls
    env.task.world.side_effects["price"] = {("s02", "product"): "Steel Chair"}
    r = env.stage(Rule(id="seed-money-02", verdict="", archetype="money", fields=["price"], source="person",
                       instructions={"price": "Give the unit price only."}, round=1))
    assert r.decided_by == "breaks"


def test_per_field_layout_reruns_only_the_field(env):
    env.task.layout = "per_field"
    n = env.calls("task")
    r = env.stage(env.rule())
    assert env.calls("task") - n == 12 and r.kept
    for i in ("s01", "s10"):
        for f in ("product", "status"):
            assert r.outputs[(i, f)] == env.v0[(i, f)]


def test_error_at_base_is_not_a_new_error(env):
    outputs = dict(env.v0)
    outputs[("s01", "status")] = Error("timeout")
    classes, _ = apply.pre_classes(env.task, env.rule(), "price", outputs, env.crits, env.agreement)
    assert classes[("s01", "status")] == "ERROR"
    r = env.stage(env.rule(), outputs=outputs)
    assert r.kept and r.effect.errors == 0
    d = next(d for d in r.decisions if d.item_id == "s01" and d.field == "status")
    assert d.transition == "changed" and d.pre_class == "ERROR"


# --------------------------------------------------------------------------- pieces

def test_pre_classes_weak_and_stale_critiques(env):
    crits = dict(env.crits)
    del crits[("s01", "price")]
    crits[("s02", "price")] = Critique(item_id="s02", field="price", value="57", verdict="ok", status="ok")
    crits[("s03", "price")] = Critique(item_id="s03", field="price", value="9", verdict="wrong_kind_of_thing",
                                       status="fault", quote="")       # an unchecked fault
    classes, _ = apply.pre_classes(env.task, env.rule(), "price", env.v0, crits, env.agreement)
    assert classes[("s01", "price")] == classes[("s02", "price")] == classes[("s03", "price")] == "WEAK"
    assert classes[("s10", "product")] == "OTHER"


def test_agree_needs_the_second_answer(env, monkeypatch):
    monkeypatch.setattr(config, "SECOND_ANSWER", False)
    _, agree = apply.pre_classes(env.task, env.rule(), "price", env.v0, env.crits, env.agreement)
    assert agree == set()


def test_refresh_stale_only_touches_the_field(env):
    rule = env.rule()
    rule.members.append(env.crits[("s10", "product")])
    outputs = dict(env.v0)
    outputs[("s06", "price")] = "18"
    outputs[("s10", "product")] = ""
    fresh, dropped = apply.refresh_stale(rule, "price", outputs, env.task)
    assert dropped == 1 and len(fresh.members) == 4 and len(rule.members) == 5
    assert ("s10", "product") in {m.key for m in fresh.members}


def test_classify_transition_names(env):
    for t in ("fixed", "unfixed", "broke", "side_broke", "vetoed", "drift", "side_fixed", "filled", "emptied",
              "changed", "unchanged", "error"):
        assert t in TRANSITIONS
    ok = verify.Reverification(passes=True, agrees=True)
    o = apply.classify(("s01", "status"), "price", "OTHER", None, "in stock", "sold out", True, ok)
    assert o.transition == "side_fixed"
    o = apply.classify(("s01", "price"), "price", "WEAK", None, "", "24", True, ok)
    assert o.transition == "filled"
    o = apply.classify(("s01", "price"), "price", "WEAK", None, "24", "", True, ok)
    assert o.transition == "emptied"


# --------------------------------------------------------------------------- re-verification details

LONG = ("The Oak Table costs 45 dollars per unit and seats six people around it. "
        + "The workshop sits near the river, and the wood comes from old barns in the valley. " * 70
        + "A later page of the same listing says the unit price is now 99 dollars after the spring change. "
        + "Delivery takes two weeks and the legs come wrapped in cloth for the trip. " * 6)


def test_contradiction_on_a_long_input(env):
    assert len(LONG) > config.WHOLE_INPUT_MAX_CHARS
    item = Item(id="x01", parts={"text": LONG}, evidence_parts=("text",))
    spec = env.task.field("price")
    env.server.handlers["contradiction"] = lambda body, headers, world: json.dumps({"value": "99"})
    rv = verify.reverify(env.task, item, spec, "", "45", rule=env.rule(), peers=["24", "58"], second_value=None)
    assert rv.contradicted is True and not rv.passes and env.calls("contradiction") == 1
    assert rv.contradiction == "contradicted"
    window = verify.second_window(LONG, spec, "45", item)
    assert window is not None and "99" in window and "45 dollars" not in window


FILLER = "The workshop sits near the river, and the wood comes from old barns in the valley. "
REPEATED = ("Item 145 in the catalog is the Oak Table. The Oak Table costs 45 dollars, the price of one unit. "
            + FILLER * 30
            + "Again, the price of one unit of the table is 45 dollars. "
            + FILLER * 30
            + "A later page says the price is now 99 dollars. "
            + FILLER * 30)


def test_second_window_skips_every_passage_that_states_the_value(env):
    """The second window is the best passage that does not state the value, wherever else the value is written
    ("145" earlier in the input does not state 45)."""
    spec = env.task.field("price")
    item = Item(id="x02", parts={"text": REPEATED}, evidence_parts=("text",))
    from checked_reasons import retrieve
    passages = retrieve.ranked_passages(REPEATED, retrieve.query_terms(spec),
                                        k=len(retrieve.chunks(REPEATED)))
    assert "45 dollars" in passages[0] and "45 dollars" in passages[1]     # the fixture's premise
    window = verify.second_window(REPEATED, spec, "45", item)
    assert window is not None and "99 dollars" in window and "45 dollars" not in window


def test_silence_is_not_contradiction(env):
    item = Item(id="x01", parts={"text": LONG}, evidence_parts=("text",))
    rv = verify.reverify(env.task, item, env.task.field("price"), "", "45", rule=env.rule(), peers=[],
                         second_value=None)
    assert rv.contradicted is False and rv.passes and rv.contradiction == "clear"


def test_short_input_skips_the_contradiction_check(env):
    item = env.task.item("s01")
    rv = verify.reverify(env.task, item, env.task.field("price"), "", "24", rule=env.rule(), peers=[],
                         second_value="24")
    assert rv.contradicted is None and rv.passes and rv.agrees is True
    assert rv.contradiction == "skipped"
    assert env.calls("contradiction") == 0


def test_contradiction_check_switched_off(env, monkeypatch):
    monkeypatch.setattr(config, "SELF_CONSISTENCY", False)
    item = Item(id="x01", parts={"text": LONG}, evidence_parts=("text",))
    rv = verify.reverify(env.task, item, env.task.field("price"), "", "45", rule=env.rule(), peers=[],
                         second_value=None)
    assert rv.passes and rv.contradiction == "off" and env.calls("contradiction") == 0


def test_a_failed_contradiction_call_is_an_error(env):
    env.server.enqueue("contradiction", status=400, error_code="bad_request")
    item = Item(id="x01", parts={"text": LONG}, evidence_parts=("text",))
    rv = verify.reverify(env.task, item, env.task.field("price"), "", "45", rule=env.rule(), peers=[],
                         second_value=None)
    assert rv.error and not rv.passes and rv.contradiction == "error" and rv.contradicted is None


def test_an_empty_new_output_passes_only_if_the_critic_says_ok(env):
    item = env.task.item("s10")
    spec = env.task.field("product")
    rv = verify.reverify(env.task, item, spec, "Classic Mug", "", rule=env.rule(), peers=[], second_value="")
    assert rv.passes and rv.critic_called and rv.critique.status == "ok"
    env.server.handlers["critic"] = lambda body, headers, world: json.dumps(
        {"verdict": "missing_but_present", "quote": "This one costs 12 dollars", "note": "", "should_be": "",
         "other_field": ""})
    rv = verify.reverify(env.task, item, spec, "Classic Mug", "", rule=env.rule(), peers=["x"], second_value="")
    assert not rv.passes and rv.critic_called and rv.critique.verdict == "missing_but_present"


def test_differs_reads_values_by_type(env):
    price, status = env.task.field("price"), env.task.field("status")
    assert verify.differs(price, "45", "99", "the price is 99 dollars")
    assert not verify.differs(price, "45", "45.0", "the price is 45.0 dollars")
    assert not verify.differs(price, "45", "99", "no number here")       # quoted: must be in the window
    assert not verify.differs(price, "45", "", "the price is 99 dollars")
    assert not verify.differs(status, "in stock", "In Stock", "in stock")


def test_a_failed_critic_call_is_an_error_not_a_judgment(env):
    env.server.enqueue("critic", status=400, error_code="bad_request")
    rv = verify.reverify(env.task, env.task.item("s06"), env.task.field("price"), "5", "18", rule=env.rule(),
                         peers=[], second_value="18")
    assert rv.error and not rv.passes and rv.critic_called


# --------------------------------------------------------------------------- the placebo allowance

def test_measure_allowance(env):
    placebo = dict(env.v0)
    placebo[("s01", "status")] = "sold out"                  # an agreed output stops agreeing: a break
    placebo[("s10", "product")] = ""                         # an OTHER output emptied
    placebo[("s02", "price")] = Error("timeout")             # left out
    pcrit = {("s01", "status"): Critique(item_id="s01", field="status", value="sold out", verdict="ok",
                                         status="ok"),
             ("s10", "product"): Critique(item_id="s10", field="product", value="", verdict="ok", status="ok")}
    a = apply.measure_allowance(env.task, fold="dev", variant="natural", v0_outputs=env.v0,
                                placebo_outputs=placebo, critiques=env.crits, agreement=env.agreement,
                                placebo_critiques=pcrit, second=env.second)
    assert (a.protected_v0, a.breaks_v0, a.emptied_v0, a.filled_v0, a.mode) == (28, 1, 1, 35, "placebo")
    assert a.breaks_allowed(28) == 1 and a.breaks_allowed(27) == 0


def test_measure_allowance_without_a_judgment_raises(env):
    placebo = dict(env.v0)
    placebo[("s01", "status")] = "sold out"
    with pytest.raises(ValueError):
        apply.measure_allowance(env.task, fold="dev", variant="natural", v0_outputs=env.v0,
                                placebo_outputs=placebo, critiques=env.crits, agreement=env.agreement,
                                placebo_critiques={}, second=env.second)


def test_measure_allowance_leaves_a_failed_judgment_out(env):
    placebo = dict(env.v0)
    placebo[("s01", "status")] = "sold out"                  # judged by the critic: that call fails
    placebo[("s02", "product")] = "Steel Chair"              # settled by code: a break
    env.server.enqueue("critic", status=400, error_code="bad_request")
    a = apply.measure_allowance(env.task, fold="dev", variant="natural", v0_outputs=env.v0,
                                placebo_outputs=placebo, critiques=env.crits, agreement=env.agreement,
                                placebo_critiques={}, second=env.second, items=env.items, peers=env.peers)
    assert (a.protected_v0, a.breaks_v0) == (28, 1)


def test_measure_allowance_reverifies_and_follows_the_mode(env, monkeypatch):
    monkeypatch.setattr(config, "BREAK_ALLOWANCE", "zero")
    placebo = dict(env.v0)
    placebo[("s02", "product")] = "Steel Chair"              # not in the input: a code fault, a break
    a = apply.measure_allowance(env.task, fold="dev", variant="natural", v0_outputs=env.v0,
                                placebo_outputs=placebo, critiques=env.crits, agreement=env.agreement,
                                placebo_critiques={}, second=env.second, items=env.items, peers=env.peers)
    assert a.breaks_v0 == 1 and a.mode == "zero" and a.breaks_allowed(29) == 0


# --------------------------------------------------------------------------- records and the worklist

def test_decision_records(env, tmp_path):
    env.task.world.side_effects["price"] = {("s09", "price"): "6"}
    r = env.stage(env.rule())
    assert r.kept and r.effect.unfixed == 1
    flag = [d for d in r.decisions if d.pre_class == "FLAG"]
    assert {d.item_id for d in flag} == set(PRICE_MEMBERS)
    for d in r.decisions:
        assert d.transition in TRANSITIONS and d.call_ids and d.kept is True and d.decided_by == "kept"
        assert d.base_version == "v0" and d.staged_version == r.staged.id and d.staged_field == "price"
        assert d.run_id == "run-t" and d.condition == "CR" and d.fold == "dev" and d.variant == "natural"
    fixed = next(d for d in flag if d.item_id == "s06")
    assert fixed.target_verdict == "wrong_kind_of_thing" and fixed.target_quote == "plus 5 dollars shipping"
    assert fixed.target_found_in_window and fixed.new_status == "ok" and fixed.new_value == "18"
    assert r.call_ids and all(isinstance(c, str) and len(c) == 32 for c in r.call_ids)
    path = tmp_path / "decisions_round1.jsonl"
    records.write_decisions(path, r.decisions)
    assert records.read_decisions(path) == r.decisions
    wl = records.Worklist()
    wl.extend(apply.work_items(r, 1))
    assert [w.item_id for w in wl.entries if w.kind == "persists_under_rule"] == ["s09"]


def test_an_unchanged_output_with_new_text_keeps_its_judgment(env):
    """An output the staging calls unchanged (evidence.same) whose text differs is not judged again. Its base
    critique is carried to the new text, so once the staging is committed it keeps its class (here ACC) for the
    later stagings of the round instead of falling to WEAK."""
    key = ("s01", "product")
    env.task.world.side_effects["price"] = {key: "The Blue Kettle"}
    r = env.stage(env.rule())
    assert r.kept and key not in r.critiques and key not in {(d.item_id, d.field) for d in r.decisions}
    carried = r.carried[key]
    assert carried.value == "The Blue Kettle" and carried.status == "ok"
    assert set(r.carried) == {key}                       # identical outputs need nothing carried
    now = apply.next_outputs(r, env.v0)
    crits = dict(env.crits)
    crits.update(r.carried)
    crits.update(r.critiques)
    later = env.rule("not_in_input", "product", PRODUCT_MEMBERS)
    agreement = second.agreement(env.task, now, env.second)
    classes, _ = apply.pre_classes(env.task, later, "product", now, crits, agreement)
    assert classes[key] == "ACC"
    # a base critique that judged another value judges nothing now: it is not carried
    stale = {k: c for k, c in env.crits.items() if k != key}
    stale[key] = Critique(item_id="s01", field="product", value="Kettle", verdict="ok", status="ok")
    r = env.stage(env.rule(rid="wrong_kind_of_thing-price-02"), critiques=stale)
    assert r.kept and key not in r.carried


def test_a_bad_format_output_made_empty_is_not_coverage_lost(env):
    """A missing key (BadFormat "") that the staged prompt answers with an empty output was never a parsed value:
    the emptied counts (K6, K7) and their populations leave it out, so K7 does not refuse a correct format fix."""
    key = ("s01", "price")
    outputs = dict(env.v0)
    outputs[key] = BadFormat("", "the reply has no key for price")
    env.agreement = second.agreement(env.task, outputs, env.second)
    env.task.world.side_effects["price"] = {key: ""}
    r = env.stage(env.rule(), outputs=outputs, emptied_since_v0=4)          # 4 of 12 before: at the floor
    d = next(d for d in r.decisions if (d.item_id, d.field) == key)
    assert d.old_value == "" and isinstance(d.old_value, BadFormat) and d.new_value == ""
    assert d.pre_class == "WEAK" and d.new_status == "ok"
    assert r.effect.emptied == 0 and r.effect.other_emptied == 0 and r.effect.filled_before == 31
    assert r.emptied_since_v0 == 4 and r.kept
    r = env.stage(env.rule(rid="wrong_kind_of_thing-price-02"), outputs=outputs, v0_outputs=outputs)
    assert r.emptied_since_v0 == 0
    o = apply.Outcome(key=("s10", "product"), cls="FLAG", agree_before=None, old=BadFormat("", "no key"), new="",
                      changed=True, rv=verify.Reverification(passes=True), transition="fixed")
    e = apply.tally(Effect(), [o], "product", "support")
    assert (e.emptied, e.flag_emptied, e.support_emptied, e.strict_support_emptied) == (0, 0, 0, 0)


def test_a_deferred_field_writes_no_decision_records(env):
    """Every member is stale, so the field is deferred; the outputs its pattern still matches get no record (a
    deferral refuses nothing and the field may be staged later)."""
    rule = env.rule(pattern=r"^[4-7]$")
    outputs = dict(env.v0)
    for i, fee in zip(PRICE_MEMBERS, ("4", "5", "6", "7")):          # each differs from its judged value
        outputs[(i, "price")] = fee
    assert apply.flag_keys(env.task, rule, "price", outputs) == {(i, "price") for i in PRICE_MEMBERS}
    r = env.stage(rule, outputs=outputs)
    assert r.deferred and not r.kept and r.effect.stale == 4
    assert r.decisions == [] and apply.work_items(r, 1) == []
    assert rule.outcome["price"]["deferred"] is True and env.history.refusals == []


@pytest.mark.parametrize("effects, decided", [({("s02", "product"): "Steel Chair"}, "disc_test"),
                                              ({("s01", "status"): "sold out"}, "breaks")])
def test_needs_emptying_whatever_check_refuses(env, monkeypatch, effects, decided):
    """A support rule whose re-run empties FLAG outputs puts them on the worklist even when an earlier check than
    K6 refuses it (here K3's control break, or K5's veto)."""
    env.task.world.side_effects["product"] = dict(effects)
    r = env.stage(env.rule("not_in_input", "product", PRODUCT_MEMBERS), "product")
    assert r.decided_by == decided
    wi = apply.work_items(r, 1)
    assert [w.check for w in wi if w.kind == "refused"] == [decided]
    needs = [w for w in wi if w.kind == "needs_emptying"]
    assert sorted(w.item_id for w in needs) == list(PRODUCT_MEMBERS)
    assert all(w.check == "kind" and w.field == "product" for w in needs)
    monkeypatch.setattr(config, "ACT_ON_SUPPORT", True)                 # emptying allowed: nothing to record
    env.history = prompts.PromptHistory(env.task)                      # (the same text was refused on v0)
    r = env.stage(env.rule("not_in_input", "product", PRODUCT_MEMBERS), "product")
    assert r.decided_by == decided and not [w for w in apply.work_items(r, 1) if w.kind == "needs_emptying"]


def test_refused_staging_records_every_flag_output(env):
    rule = env.rule()
    env.task.world.side_effects["price"] = {("s01", "status"): "sold out"}
    r = env.stage(rule)
    assert r.decided_by == "breaks"
    assert all(d.kept is False and d.decided_by == "breaks" for d in r.decisions)
    assert {d.item_id for d in r.decisions if d.pre_class == "FLAG"} == set(PRICE_MEMBERS)
    assert rule.status == "refused" and rule.outcome["price"]["decided_by"] == "breaks"
    assert env.history.was_refused(rule, "price")
    # a refusal changes neither the prompt nor the outputs
    assert env.history.head.id == "v0" and env.history.versions == [env.history.head]
    assert apply.next_outputs(r, env.v0) is env.v0
    with pytest.raises(ValueError):
        apply.commit(env.history, r)
